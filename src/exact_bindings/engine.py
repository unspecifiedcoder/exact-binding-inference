"""Online positive two-register evaluator; identifiers arrive without lookahead.

Named author: Ravi. Derived from the local December7 reference implementation.
Recency ownership, companion snapshots and owner-forest provenance are described
in DESIGN.txt. Phase-only joint reset is supported; independent overwrite is not.
"""
from .trees import PersistentTree, OwnerForest

KEYS = ("z0", "zA", "zB", "zD", "a0", "aD0", "a1", "aD1",
        "b0", "bD0", "b1", "bD1", "d0", "d1", "g0", "g1", "g2")
RESETS = ("rZ", "rA", "rB", "rD", "rP")


class BindingFilter:
    def __init__(self, capacity, states, algebra):
        if capacity < 1 or states < 1:
            raise ValueError("capacity and states must be positive")
        self.capacity, self.m, self.op = capacity, states, algebra
        self.slot = {}
        self.store = PersistentTree(algebra, capacity)
        self.A = self.store.zero(states)
        self.B = self.store.zero(states)
        self.D = self.store.zero(states)
        self.Z = algebra.zeros(states)
        self.Z[0] = 1
        self.owners = OwnerForest(algebra, self.store, states)
        self.last, self.prev, self.next = {}, {}, {}
        self.head = None
        self.tokens = self.sum_rho = self.pair_moves = 0
        self._clock = 0

    def _block(self, a, b, c):
        m = self.m
        out = self.op.zeros(2 * m, 2 * m)
        out[:m, :m], out[:m, m:], out[m:, m:] = a, b, c
        return out

    def _lift(self):
        out = self.op.zeros(2 * self.m, self.m)
        out[self.m:] = self.op.eye(self.m)
        return out

    def _recent(self, x):
        if x not in self.last:
            return []
        out, y = [], self.head
        while y != x:
            out.append(y)
            y = self.next[y]
        return out

    def _touch(self, x):
        if x in self.last:
            before, after = self.prev[x], self.next[x]
            if before is None:
                self.head = after
            else:
                self.next[before] = after
            if after is not None:
                self.prev[after] = before
        self.prev[x], self.next[x] = None, self.head
        if self.head is not None:
            self.prev[self.head] = x
        self.head = x
        self.last[x] = self._clock

    def totals(self):
        return self.Z, self.A.value, self.B.value, self.D.value, self.owners.pairs()

    def step(self, identifier, event):
        missing = set(KEYS) - event.keys()
        extra = event.keys() - set(KEYS + RESETS)
        reset_count = len(set(RESETS) & event.keys())
        if missing or extra or reset_count not in (0, 5):
            raise ValueError(f"unsupported event keys: missing={missing}, extra={extra}, resets={reset_count}")
        if any(v.shape != (self.m, self.m) for v in event.values()):
            raise ValueError("event matrices must have shape (states,states)")
        x, e, m, op, st = identifier, event, self.m, self.op, self.store
        if x not in self.slot:
            if len(self.slot) == self.capacity:
                raise ValueError("identifier capacity exceeded")
            self.slot[x] = len(self.slot)
        ix = self.slot[x]
        reset = op.zeros(m)
        if reset_count:
            for key, value in zip(RESETS, self.totals()):
                reset = reset + e[key] @ value
        ax, bx, dx = st.get(self.A, ix), st.get(self.B, ix), st.get(self.D, ix)
        if x not in self.last:
            row, col = st.apply(self.B, self._lift()), st.apply(self.A, self._lift())
        else:
            row, col = self.owners.get(ix)
        self.owners.set(ix, None, None)
        others = self._recent(x)
        self.sum_rho += len(others)
        for y in others:
            iy = self.slot[y]
            yr, yc = self.owners.get(iy)
            yx, yr = st.take(yr, ix)
            xy, yc = st.take(yc, ix)
            self.owners.set(iy, yr, yc)
            row = st.set(row, iy, op.cat([xy[:m], st.get(self.B, iy)]))
            col = st.set(col, iy, op.cat([yx[:m], st.get(self.A, iy)]))
            self.pair_moves += 2
        zero = op.zeros(m, m)
        self.owners.apply(self._block(e["g0"], zero, e["b0"]),
                          self._block(e["g0"], zero, e["a0"]))
        row = st.apply(row, self._block(e["g1"], e["bD0"], e["b0"]))
        col = st.apply(col, self._block(e["g2"], e["aD0"], e["a0"]))
        self.owners.set(ix, row, col)
        aa = e["a1"] @ ax + e["zA"] @ self.Z
        bb = e["b1"] @ bx + e["zB"] @ self.Z
        dd = e["d1"] @ dx + e["aD1"] @ ax + e["bD1"] @ bx + e["zD"] @ self.Z
        for name, value, key in (("A", aa, "a0"), ("B", bb, "b0"), ("D", dd, "d0")):
            root = st.set(getattr(self, name), ix, op.zeros(m))
            root = st.set(st.apply(root, e[key]), ix, value)
            setattr(self, name, root)
        self.Z = e["z0"] @ self.Z + reset
        self.tokens += 1
        self._clock += 1
        self._touch(x)
        return self.totals()

    def pair(self, a, b):
        if a not in self.last or b not in self.last:
            return self.op.zeros(self.m)
        if a == b:
            return self.store.get(self.D, self.slot[a])
        owner = a if self.last[a] > self.last[b] else b
        row, col = self.owners.get(self.slot[owner])
        return (self.store.get(row, self.slot[b])[:self.m] if owner == a else
                self.store.get(col, self.slot[a])[:self.m])

    def normalize(self):
        """Normalize all masses and companion snapshots; return normalizer."""
        mass = sum(v.sum() for v in self.totals())
        if float(mass.detach() if hasattr(mass, "detach") else mass) <= 0:
            raise ValueError("cannot normalize zero evidence mass")
        single = self.op.eye(self.m) / mass
        both = self.op.eye(2 * self.m) / mass
        self.Z = self.Z / mass
        for key in ("A", "B", "D"):
            setattr(self, key, self.store.apply(getattr(self, key), single))
        self.owners.apply(both, both)
        return mass

    @classmethod
    def distinct_prior(cls, names, states, algebra):
        """Uniform prior on ordered distinct pairs, control0. O(V²logV) setup."""
        names = list(names)
        if len(names) < 2 or len(set(names)) != len(names):
            raise ValueError("distinct prior requires at least two unique names")
        out = cls(len(names), states, algebra)
        out.Z = algebra.zeros(states)
        weight = algebra.zeros(states)
        weight[0] = 1 / (len(names) * (len(names) - 1))
        for i, x in enumerate(names):
            out.slot[x] = i
            row = out.store.zero(2 * states)
            col = out.store.zero(2 * states)
            for j in range(i):
                value = algebra.cat([weight, algebra.zeros(states)])
                row = out.store.set(row, j, value)
                col = out.store.set(col, j, value)
            out.owners.set(i, row, col)
            out._clock += 1
            out._touch(x)
        return out
