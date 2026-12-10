"""Reads the node solution, the node bounds, and the slack of the quadratic lower-level constraint in a callback."""
import numpy as np
import global_vars


def get_node_info(self):
    # x^j, y^j: rounded values of x and y
    self.node_values = np.array(self.get_values())
    self.x_j = np.round(self.node_values[self.x_idx])
    self.y_j = np.round(self.node_values[self.y_idx])

    # bounds of all columns (x, y, x_bin, y_bin) of the node, only needed for Theta of the subproblems (and the error report)
    if not global_vars.use_only_INGCs or global_vars.diagnose:
        self.node_lb = np.array(self.get_lower_bounds())
        self.node_ub = np.array(self.get_upper_bounds())

    # slack of the quadratic lower-level constraint at the node solution
    if self.has_quad_cnstr:
        x = self.node_values[self.x_idx]
        y = self.node_values[self.y_idx]
        q = self.quad_row
        self.quad_slack = float(self.b[q] - self.C[q] @ x - self.D[q] @ y - 0.5 * (y @ self.Q_cnstr @ y))
    else:
        self.quad_slack = float('inf')
