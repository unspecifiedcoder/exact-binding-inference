"""Synthetic latent-role observation model and honest exact/IS/GRU baselines.

The sampled estimator stratifies a FIXED, parameter-independent first-role
prior and exactly integrates the second role/control. There is no resampling
or omitted resampling gradient. Likelihood estimates are unbiased; their logs
and stochastic log-loss gradients generally are not unbiased for exact NLL.
This is a training baseline, not the earlier fully adapted online RB filter.
"""
import numpy as np
import torch
from torch import nn
from .algebra import TorchAlgebra
from .engine import BindingFilter, KEYS


def teacher_tables():
    """P(y,next_control | previous_control, equality_class), fully specified."""
    out = np.zeros((3, 2, 2, 2), dtype=np.float64)
    for eq in range(3):
        for old in range(2):
            probability_next_one = (.02 if old == 0 else .98) if eq == 0 else .95 if eq == 1 else .05
            for new in range(2):
                transition = probability_next_one if new else 1 - probability_next_one
                emission = .10 if new == 0 else .90
                out[eq, 1, new, old] = transition * emission
                out[eq, 0, new, old] = transition * (1 - emission)
    return out


def initial_logits(seed):
    rng = np.random.default_rng(seed)
    table = np.zeros((3, 2, 2, 2))
    for eq in range(3):
        for old in range(2):
            for new in range(2):
                trans = .8 if new == old else .2
                emission = .2 if new == 0 else .8
                table[eq, 1, new, old] = trans * emission
                table[eq, 0, new, old] = trans * (1 - emission)
    # Same generic sticky-HMM initialization for every latent estimator. It is
    # not the teacher, and it assigns no privileged semantics to either role.
    return torch.tensor(np.log(table) + rng.normal(scale=.15, size=table.shape), dtype=torch.float64)


def probabilities(theta):
    return theta.reshape(3, 4, 2).softmax(dim=1).reshape(3, 2, 2, 2)


def batched_log_likelihood(theta, ids, observations, particles=None, generator=None,
                           return_prefix=False):
    """IDs are episode-local candidate indices. Uniform ordered distinct prior."""
    table = probabilities(theta)
    batch, length = ids.shape
    # Explicit candidate count accompanies episodes, including unqueried IDs.
    if not hasattr(ids, "candidate_count"):
        raise ValueError("use episode_batch: candidate count must be explicit")
    count = ids.candidate_count
    if particles is None:
        first = torch.arange(count).expand(batch, count)
    else:
        # Systematic stratification. N divisible by V enumerates the prior
        # equally, an important exactness control, not a sampling defeat.
        offset = torch.rand((batch, 1), generator=generator, dtype=torch.float64)
        first = (((torch.arange(particles) + offset) / particles) * count).floor().long()
    hypotheses = first.shape[1]
    second = torch.arange(count)[None, None, :]
    prior = (second != first[:, :, None]).to(torch.float64)
    prior /= hypotheses * (count - 1)
    state = torch.stack([prior, torch.zeros_like(prior)], dim=-1)
    log_probability = torch.zeros(batch, dtype=torch.float64)
    prefix = []
    for t in range(length):
        current = ids[:, t, None, None]
        equality = torch.where(first[:, :, None] == current, 1,
                               torch.where(second == current, 2, 0))
        matrix = table[equality, observations[:, t, None, None]]
        state = (matrix @ state.unsqueeze(-1)).squeeze(-1)
        mass = state.sum((1, 2, 3))
        log_probability = log_probability + mass.log()
        state = state / mass[:, None, None, None]
        prefix.append(log_probability)
    return torch.stack(prefix, dim=1) if return_prefix else log_probability


def episode_batch(episodes):
    count = len(episodes[0]["names"])
    length = len(episodes[0]["ids"])
    if any(len(e["names"]) != count or len(e["ids"]) != length for e in episodes):
        raise ValueError("batch must have a common capacity and length")
    ids = torch.tensor([e["ids"] for e in episodes], dtype=torch.long)
    ids.candidate_count = count
    observations = torch.tensor([e["y"] for e in episodes], dtype=torch.long)
    return ids, observations


def owner_log_likelihood(theta, episode):
    table = probabilities(theta)
    op = TorchAlgebra()
    model = BindingFilter.distinct_prior(episode["names"], 2, op)
    events = []
    for observation in range(2):
        e = {key: op.zeros(2, 2) for key in KEYS}
        for eq in range(3):
            e["g" + str(eq)] = table[eq, observation]
        events.append(e)
    log_probability = torch.zeros((), dtype=torch.float64)
    for index, observation in zip(episode["ids"], episode["y"]):
        model.step(episode["names"][index], events[observation])
        log_probability = log_probability + model.normalize().log()
    return log_probability


def gru_features(episode):
    """All models receive the candidate set. Bits allow unseen raw identifiers.

    Body input at t contains x_t and y_(t-1), never y_t or future observations.
    The GRU has a larger parameter budget; wall time is the matched resource.
    """
    names = np.asarray(episode["names"], dtype=np.uint32)
    names_bits = ((names[:, None] >> np.arange(16)) & 1).astype(np.float64) * 2 - 1
    header = np.zeros((len(names), 19))
    header[:, :16] = names_bits
    body = np.zeros((len(episode["ids"]), 19))
    body[:, :16] = names_bits[episode["ids"]]
    body[:, 16] = 1
    body[1:, 17] = np.asarray(episode["y"][:-1])
    body[1:, 18] = 1
    return torch.tensor(np.concatenate([header, body]), dtype=torch.float64)


class ObservationGRU(nn.Module):
    def __init__(self, hidden=32):
        super().__init__()
        self.gru = nn.GRU(19, hidden, batch_first=True, dtype=torch.float64)
        self.readout = nn.Linear(hidden, 2, dtype=torch.float64)

    def log_likelihood(self, episodes):
        count = len(episodes[0]["names"])
        inputs = torch.stack([gru_features(e) for e in episodes])
        h, _ = self.gru(inputs)
        logits = self.readout(h[:, count:])
        targets = torch.tensor([e["y"] for e in episodes], dtype=torch.long)
        return logits.log_softmax(-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1).sum(-1)
