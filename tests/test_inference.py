import unittest
import numpy as np
import torch
from exact_bindings import BindingFilter, NumpyAlgebra, TorchAlgebra
from exact_bindings.engine import KEYS, RESETS
from exact_bindings.learning import (initial_logits, episode_batch, owner_log_likelihood,
    batched_log_likelihood, ObservationGRU, gru_features, probabilities)

torch.set_num_threads(1)


def reference_step(state, x, e, op, m):
    out = {}
    def add(key, value):
        out[key] = out.get(key, op.zeros(m)) + value
    for (a, b), value in state.items():
        if a is None and b is None:
            for k, dest in [("z0", (None, None)), ("zA", (x, None)),
                            ("zB", (None, x)), ("zD", (x, x))]:
                add(dest, e[k] @ value)
        elif b is None:
            flag = "1" if a == x else "0"
            add((a, None), e["a" + flag] @ value)
            add((a, x), e["aD" + flag] @ value)
        elif a is None:
            flag = "1" if b == x else "0"
            add((None, b), e["b" + flag] @ value)
            add((x, b), e["bD" + flag] @ value)
        elif a == b:
            add((a, b), e["d1" if a == x else "d0"] @ value)
        else:
            add((a, b), e["g1" if a == x else "g2" if b == x else "g0"] @ value)
        if "rZ" in e:
            i = (0 if a is None and b is None else 1 if b is None else
                 2 if a is None else 3 if a == b else 4)
            add((None, None), e[RESETS[i]] @ value)
    return out


def phase_totals(state, op, m):
    totals = [op.zeros(m) for _ in range(5)]
    for (a, b), value in state.items():
        i = (0 if a is None and b is None else 1 if b is None else
             2 if a is None else 3 if a == b else 4)
        totals[i] = totals[i] + value
    return totals


class InferenceTests(unittest.TestCase):
    def test_wider_control_dimensions_against_configuration_dp(self):
        rng = np.random.default_rng(22939)
        for states in [4, 8]:
            op = NumpyAlgebra()
            model = BindingFilter(5, states, op)
            initial = op.zeros(states)
            initial[0] = 1
            reference = {(None, None): initial}
            for x in [0, 1, 2, 3, 4, 0, 2, 4, 1, 3, 0, 4]:
                e = {key: rng.random((states, states))*.05 for key in KEYS + RESETS}
                model.step(x, e)
                reference = reference_step(reference, x, e, op, states)
                for actual, expected in zip(model.totals(), phase_totals(reference, op, states)):
                    np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-14)

    def test_general_online_forward_normalization_and_pair_readout(self):
        for seed in [22901, 22913, 22921, 22939]:
            rng = np.random.default_rng(seed)
            for capacity in [1, 2, 7]:
                op = NumpyAlgebra()
                model = BindingFilter(capacity, 2, op)
                state = {(None, None): np.array([1., 0.])}
                ids = list(range(capacity)) + rng.integers(0, capacity, 20).tolist()
                for x in ids:
                    e = {k: rng.random((2, 2)) * .2 for k in KEYS + RESETS}
                    e["g0"][0] = 0  # singular updates do not require inverses
                    model.step(x, e)
                    state = reference_step(state, x, e, op, 2)
                    mass = model.normalize()
                    expected_mass = sum(v.sum() for v in state.values())
                    self.assertAlmostEqual(mass, expected_mass, places=11)
                    state = {k: v / expected_mass for k, v in state.items()}
                    for got, expected in zip(model.totals(), phase_totals(state, op, 2)):
                        np.testing.assert_allclose(got, expected, rtol=1e-11, atol=1e-14)
                for a in model.last:
                    for b in model.last:
                        np.testing.assert_allclose(model.pair(a, b), state.get((a, b), np.zeros(2)), rtol=1e-11, atol=1e-14)
                self.assertEqual(model.pair_moves, 2 * model.sum_rho)

    def test_distinct_prior_then_oldest_name_is_read(self):
        op = NumpyAlgebra()
        names = ["early", "middle", "late"]
        model = BindingFilter.distinct_prior(names, 2, op)
        e = {k: op.zeros(2, 2) for k in KEYS}
        for k, factor in [("g0", .1), ("g1", .3), ("g2", .7)]:
            e[k] = factor * op.eye(2)
        model.step("early", e)
        # Prior construction supplies a virtual initial order. The oldest
        # name's first physical read must migrate both more-recent partners.
        self.assertEqual(model.sum_rho, 2)
        self.assertEqual(model.pair_moves, 4)
        for a in names:
            for b in names:
                expected = 0 if a == b else (.3 if a == "early" else .7 if b == "early" else .1) / 6
                self.assertAlmostEqual(float(model.pair(a, b)[0]), expected, places=14)

    def test_zero_value_nonzero_derivative_is_not_pruned(self):
        op = TorchAlgebra()
        parameter = torch.tensor(0., dtype=torch.float64, requires_grad=True)
        e = {k: op.zeros(2, 2) for k in KEYS}
        e["zA"] = parameter * op.eye(2)
        model = BindingFilter(2, 2, op)
        model.step("a", e)
        second = {k: op.zeros(2, 2) for k in KEYS}
        second["aD0"] = op.eye(2)
        model.step("b", second)
        derivative = torch.autograd.grad(model.totals()[-1].sum(), parameter)[0]
        self.assertEqual(float(derivative), 1.)

    def test_invalid_capacity_and_unsupported_event_rejected(self):
        op = NumpyAlgebra()
        with self.assertRaises(ValueError):
            BindingFilter(0, 2, op)
        model = BindingFilter(1, 2, op)
        e = {k: op.eye(2) for k in KEYS}
        with self.assertRaises(ValueError):
            model.step(1, dict(e, overwrite_r1=op.eye(2)))
        model.step(1, e)
        with self.assertRaises(ValueError):
            model.step(2, e)

    def test_joint_reset_normalized_gradient_matches_configuration_dp(self):
        op = TorchAlgebra()
        rng = np.random.default_rng(22913)
        theta = torch.tensor(rng.normal(size=(22, 2, 2)), dtype=torch.float64, requires_grad=True)
        weights = .2 * theta.sigmoid()
        e = dict(zip(KEYS + RESETS, weights.unbind()))
        model = BindingFilter(3, 2, op)
        state = {(None, None): torch.tensor([1., 0.], dtype=torch.float64)}
        log_owner = log_dense = torch.zeros((), dtype=torch.float64)
        for x in [0, 1, 2, 0, 2, 1, 0]:
            model.step(x, e)
            log_owner = log_owner + model.normalize().log()
            state = reference_step(state, x, e, op, 2)
            mass = sum(v.sum() for v in state.values())
            log_dense = log_dense + mass.log()
            state = {k: v/mass for k, v in state.items()}
        lp = log_owner + model.totals()[-1][0].log()
        ld = log_dense + phase_totals(state, op, 2)[-1][0].log()
        gp = torch.autograd.grad(lp, theta, retain_graph=True)[0]
        gd = torch.autograd.grad(ld, theta)[0]
        torch.testing.assert_close(lp, ld, rtol=1e-11, atol=1e-11)
        torch.testing.assert_close(gp, gd, rtol=1e-10, atol=1e-11)


class LearningTests(unittest.TestCase):
    def episode(self):
        return dict(names=[123, 3301, 98, 60000], ids=[0, 1, 2, 3, 0, 2, 1, 0, 3, 1], y=[0, 0, 1, 1, 0, 1, 1, 0, 0, 1])

    def test_observation_model_is_proper(self):
        table = probabilities(initial_logits(22901))
        torch.testing.assert_close(table.sum((1, 2)), torch.ones((3, 2), dtype=torch.float64))

    def test_owner_dense_likelihood_and_all_gradients_match(self):
        theta = initial_logits(22913).requires_grad_()
        episode = self.episode()
        x, y = episode_batch([episode])
        lp = owner_log_likelihood(theta, episode)
        ld = batched_log_likelihood(theta, x, y)[0]
        gp = torch.autograd.grad(lp, theta, retain_graph=True)[0]
        gd = torch.autograd.grad(ld, theta)[0]
        torch.testing.assert_close(lp, ld, rtol=1e-11, atol=1e-11)
        torch.testing.assert_close(gp, gd, rtol=1e-10, atol=1e-11)

    def test_stratified_complete_prior_matches_exact_gradient(self):
        theta = initial_logits(22921).requires_grad_()
        x, y = episode_batch([self.episode(), self.episode()])
        ld = batched_log_likelihood(theta, x, y).sum()
        ls = batched_log_likelihood(theta, x, y, particles=8, generator=torch.Generator().manual_seed(5)).sum()
        gd = torch.autograd.grad(ld, theta, retain_graph=True)[0]
        gs = torch.autograd.grad(ls, theta)[0]
        torch.testing.assert_close(ld, ls, rtol=1e-11, atol=1e-11)
        torch.testing.assert_close(gd, gs, rtol=1e-10, atol=1e-11)

    def test_sampled_objective_gradient_has_correct_fixed_draw_derivative(self):
        theta = initial_logits(22939).requires_grad_()
        x, y = episode_batch([self.episode()])
        def f(value):
            return batched_log_likelihood(value, x, y, particles=2, generator=torch.Generator().manual_seed(99)).sum()
        value = f(theta)
        grad = torch.autograd.grad(value, theta)[0]
        direction = torch.linspace(-1, 1, theta.numel(), dtype=torch.float64).reshape_as(theta)
        direction /= direction.norm()
        eps = 1e-5
        with torch.no_grad():
            fd = (f(theta + eps * direction) - f(theta - eps * direction)) / (2 * eps)
        self.assertAlmostEqual(float(fd), float((grad * direction).sum()), places=7)

    def test_raw_identifier_renaming_is_exactly_invariant(self):
        theta = initial_logits(22901)
        a = self.episode()
        b = dict(a, names=[8, 1, 17, 999])
        torch.testing.assert_close(owner_log_likelihood(theta, a), owner_log_likelihood(theta, b), rtol=0, atol=0)

    def test_gru_cannot_see_current_or_future_observation(self):
        torch.manual_seed(22901)
        model = ObservationGRU()
        a = self.episode()
        b = dict(a, y=a["y"][:4] + [1-v for v in a["y"][4:]])
        xa, xb = gru_features(a), gru_features(b)
        n = len(a["names"])
        ha, _ = model.gru(xa.unsqueeze(0))
        hb, _ = model.gru(xb.unsqueeze(0))
        torch.testing.assert_close(ha[:, :n+5], hb[:, :n+5], rtol=0, atol=0)

    def test_role_independent_control_is_sampling_invariant(self):
        theta = initial_logits(22901)
        theta = theta[0].expand_as(theta)
        x, y = episode_batch([self.episode()])
        exact = batched_log_likelihood(theta, x, y)
        sampled = batched_log_likelihood(theta, x, y, particles=1, generator=torch.Generator().manual_seed(2))
        torch.testing.assert_close(exact, sampled, rtol=1e-11, atol=1e-11)


if __name__ == "__main__":
    unittest.main()
