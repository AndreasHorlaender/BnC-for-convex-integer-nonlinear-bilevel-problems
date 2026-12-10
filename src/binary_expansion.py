"""Two's-complement binary expansion v = -2^(n-1) b_(n-1) + sum_{k<n-1} 2^k b_k of bounded integer variables (for the INGCs)."""
import math
import numpy as np


def number_of_binaries(lb, ub):
    # minimal width n such that [lb, ub] is contained in [-2^(n-1), 2^(n-1) - 1]
    lo = math.ceil(lb - 1e-9)
    hi = math.floor(ub + 1e-9)
    n_pos = int(hi).bit_length() if hi > 0 else 0
    n_neg = int(-lo - 1).bit_length() if lo < 0 else 0
    return 1 + max(n_pos, n_neg)


class Binary_Expansion:
    # bit columns of a list of variables with number_of_binaries[i] bits each, ordered variable by variable (bit 0 first)

    def __init__(self, number_of_binaries):
        self.number_of_binaries = np.asarray(number_of_binaries, dtype=np.int64)
        self.owner = np.repeat(np.arange(len(self.number_of_binaries)), self.number_of_binaries)
        self.position = np.concatenate([np.arange(n) for n in self.number_of_binaries]) if len(self.number_of_binaries) else np.zeros(0, dtype=np.int64)
        self.weight = np.where(self.position == self.number_of_binaries[self.owner] - 1,
                               -(2.0 ** self.position), 2.0 ** self.position) if len(self.position) else np.zeros(0)

    def bits(self, values):
        # bit pattern of the integer vector values (bit n-1 is 1 iff the value is negative)
        v = np.rint(np.asarray(values, dtype=float)).astype(np.int64)[self.owner]
        return (v >> self.position) & 1
