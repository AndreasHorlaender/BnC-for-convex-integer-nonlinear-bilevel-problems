"""Adds the integer no-good cut (INGC) on the node solution (x^j, y^j): the variables with bounds [0, 1] enter directly, all other variables with their binary expansion."""
import numpy as np
import global_vars
from cut_pool import append_cut


def use_integer_no_good_cut(self):
    # sum_{v = 0} v + sum_{v = 1} (1 - v) >= 1, where v runs over the variables with bounds [0, 1] and over the bits of the
    # binary expansion of all other variables
    xy_01 = np.rint(np.concatenate([self.x_j, self.y_j])[self.ingc_01_cols])
    bit_values = self.node_values[self.ingc_bit_cols]
    coeff = np.concatenate([np.where(xy_01 <= global_vars.EPS_BINARY, 1.0, -1.0),
                            np.where(bit_values <= global_vars.EPS_BINARY, 1.0, -1.0)])
    cols = np.concatenate([self.ingc_01_cols, self.ingc_bit_cols])
    lhs_constant = int(np.sum(coeff == -1))

    self.add_local(constraint=[cols.tolist(), coeff.tolist()], sense='G', rhs=1 - lhs_constant)

    self.number_of_INGC += 1
    append_cut(self, 'INGC', cols, coeff, 1 - lhs_constant)
