"""Persistent inner operator trees and a mutable lazy forest over owners."""


class Node:
    __slots__ = ("value", "tag", "left", "right")

    def __init__(self, value, tag=None, left=None, right=None):
        self.value, self.tag = value, tag
        self.left, self.right = left, right


class PersistentTree:
    def __init__(self, algebra, capacity):
        self.op = algebra
        self.depth = (capacity - 1).bit_length()
        self._zeros = {}
        self.nodes_created = 0

    def make(self, *args):
        self.nodes_created += 1
        return Node(*args)

    def zero(self, dim, depth=None):
        depth = self.depth if depth is None else depth
        key = (dim, depth)
        if key not in self._zeros:
            child = None if depth == 0 else self.zero(dim, depth - 1)
            self._zeros[key] = self.make(self.op.zeros(dim), None, child, child)
        return self._zeros[key]

    def apply(self, node, matrix, depth=None):
        depth = self.depth if depth is None else depth
        if self.op.empty(node.value):
            return self.zero(matrix.shape[0], depth)
        value = matrix @ node.value
        if depth == 0:
            return self.make(value)
        tag = matrix if node.tag is None else matrix @ node.tag
        return self.make(value, tag, node.left, node.right)

    def children(self, node, depth):
        if node.tag is None:
            return node.left, node.right
        return (self.apply(node.left, node.tag, depth - 1),
                self.apply(node.right, node.tag, depth - 1))

    def set(self, node, index, value, depth=None):
        depth = self.depth if depth is None else depth
        if depth == 0:
            return self.make(self.op.clone(value))
        left, right = self.children(node, depth)
        bit = 1 << (depth - 1)
        if index < bit:
            left = self.set(left, index, value, depth - 1)
        else:
            right = self.set(right, index - bit, value, depth - 1)
        return self.make(left.value + right.value, None, left, right)

    def get(self, node, index, depth=None):
        depth = self.depth if depth is None else depth
        if depth == 0:
            return node.value
        # Vector-only point read: no matrix-matrix composition or path copies.
        bit = 1 << (depth - 1)
        value = (self.get(node.left, index, depth - 1) if index < bit else
                 self.get(node.right, index - bit, depth - 1))
        return value if node.tag is None else node.tag @ value

    def take(self, node, index):
        return self.get(node, index), self.set(node, index, self.op.zeros(len(node.value)))


class OwnerForest:
    def __init__(self, algebra, inner, states):
        self.op, self.inner, self.m = algebra, inner, states
        self.n = 1 << inner.depth
        self.row = [None] * (2 * self.n)
        self.col = [None] * (2 * self.n)
        self.rowsum = [algebra.zeros(2 * states) for _ in range(2 * self.n)]
        self.colsum = [algebra.zeros(2 * states) for _ in range(2 * self.n)]
        self.rowtag = [None] * (2 * self.n)
        self.coltag = [None] * (2 * self.n)

    def _apply(self, i, row, col):
        self.rowsum[i] = row @ self.rowsum[i]
        self.colsum[i] = col @ self.colsum[i]
        self.rowtag[i] = row if self.rowtag[i] is None else row @ self.rowtag[i]
        self.coltag[i] = col if self.coltag[i] is None else col @ self.coltag[i]

    def apply(self, row, col):
        self._apply(1, row, col)

    def _push(self, i):
        if self.rowtag[i] is None:
            return
        if i >= self.n:
            if self.row[i] is not None:
                self.row[i] = self.inner.apply(self.row[i], self.rowtag[i])
                self.col[i] = self.inner.apply(self.col[i], self.coltag[i])
        else:
            self._apply(2 * i, self.rowtag[i], self.coltag[i])
            self._apply(2 * i + 1, self.rowtag[i], self.coltag[i])
        self.rowtag[i] = self.coltag[i] = None

    def _path(self, index):
        i, path = 1, []
        for depth in range(self.inner.depth, 0, -1):
            self._push(i)
            path.append(i)
            bit = 1 << (depth - 1)
            if index < bit:
                i *= 2
            else:
                index -= bit
                i = 2 * i + 1
        self._push(i)
        return i, path

    def get(self, index):
        i, _ = self._path(index)
        return self.row[i], self.col[i]

    def set(self, index, row, col):
        i, path = self._path(index)
        self.row[i], self.col[i] = row, col
        self.rowsum[i] = self.op.zeros(2 * self.m) if row is None else row.value
        self.colsum[i] = self.op.zeros(2 * self.m) if col is None else col.value
        for i in reversed(path):
            self.rowsum[i] = self.rowsum[2 * i] + self.rowsum[2 * i + 1]
            self.colsum[i] = self.colsum[2 * i] + self.colsum[2 * i + 1]

    def pairs(self):
        return self.rowsum[1][:self.m] + self.colsum[1][:self.m]
