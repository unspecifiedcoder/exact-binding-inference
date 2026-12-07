"""Nonnegative sum-product backends; zero pruning preserves AD derivatives."""
import numpy as np
import torch


class NumpyAlgebra:
    def zeros(self, *shape):
        return np.zeros(shape, dtype=np.float64)

    def eye(self, n):
        return np.eye(n, dtype=np.float64)

    def cat(self, values):
        return np.concatenate(values)

    def clone(self, value):
        return value.copy()

    def empty(self, value):
        return bool(np.all(value == 0))


class TorchAlgebra:
    def zeros(self, *shape):
        return torch.zeros(shape, dtype=torch.float64)

    def eye(self, n):
        return torch.eye(n, dtype=torch.float64)

    def cat(self, values):
        return torch.cat(values)

    def clone(self, value):
        return value.clone()

    def empty(self, value):
        # A zero value can have a nonzero derivative. Constant zero inputs to
        # a linear map, however, have identically zero output and derivatives.
        return not value.requires_grad and not bool(torch.count_nonzero(value))
