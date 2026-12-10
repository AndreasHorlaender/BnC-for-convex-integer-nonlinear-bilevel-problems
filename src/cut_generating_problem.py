"""Solves the relaxed cut-generating problem (RCGP, an LP) for the points Z found so far to obtain a hyperplane."""
import numpy as np
import cplex
import time
import global_vars
from diagnostics import solver_call, RCGP


def generate_DC(self, Z):
    # Z only grows within one DC computation; a call with an empty Z starts a new computation
    self.Z = Z

    cgp_model_start_time = time.time()
    if time.time() >= global_vars.end_time:
        self.abort()
        self.aborted = True
        return None, self.Z

    n = self.plane_n
    if len(self.Z) == 0:
        # new DC computation: objective alpha^T x_j + beta^T y_j - tau, no rows for points of Z
        if self.plane.linear_constraints.get_num() > 1:
            self.plane.linear_constraints.delete(1, self.plane.linear_constraints.get_num() - 1)
        self.plane_rows_added = 0
        obj = np.concatenate([self.x_j, self.y_j, [-1.0]])
        self.plane.objective.set_linear([(i, float(obj[i])) for i in range(n)] + [(n + i, -float(obj[i])) for i in range(n)])

    # rows of the new points of Z: alpha^T x' + beta^T y' - tau <= 0
    rows = []
    for k in range(self.plane_rows_added, len(self.Z)):
        z = np.concatenate([np.asarray(self.Z[k], dtype=float), [-1.0]])
        nz = np.flatnonzero(z)
        rows.append(cplex.SparsePair(ind=nz.tolist() + (n + nz).tolist(), val=z[nz].tolist() + (-z[nz]).tolist()))
    if rows:
        self.plane.linear_constraints.add(lin_expr=rows, senses='L' * len(rows), rhs=[0.0] * len(rows))
    self.plane_rows_added = len(self.Z)
    self.plane.parameters.timelimit.set(max(0, self.get_end_time() - self.get_time()))
    global_vars.cgp_model_time += time.time() - cgp_model_start_time

    cgp_solve_start_time = time.time()
    with solver_call(RCGP, self.plane):
        self.plane.solve()
    status = self.plane.solution.get_status()
    global_vars.cgp_solve_time += time.time() - cgp_solve_start_time

    if status != self.plane.solution.status.optimal:
        if self.get_time() >= self.get_end_time():
            self.abort()
            self.aborted = True
        # no optimal hyperplane (numerical trouble): the caller falls back to an INGC
        return None, self.Z

    v = np.array(self.plane.solution.get_values())
    coefficients = v[:n] - v[n:]
    self.alpha_opt = coefficients[:self.x_len]
    self.beta_opt = coefficients[self.x_len:self.x_len + self.y_len]
    self.tau_opt = coefficients[-1]

    return [self.alpha_opt, self.beta_opt, self.tau_opt], self.Z
