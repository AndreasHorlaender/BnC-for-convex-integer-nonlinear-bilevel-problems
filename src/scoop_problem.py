"""Solves the scoop problem at the node solution; its optimal Delta y defines the bilevel-free set for DC+Scoop."""
import numpy as np
import cplex
from cplex._internal import _constants as cpx_cst
from subproblem_modeler import ll_objective
import global_vars
from diagnostics import solve_with_retry, SCOOP
import time

SCOOP_OPTIMAL_STATUSES = (cpx_cst.CPXMIP_OPTIMAL, cpx_cst.CPXMIP_OPTIMAL_TOL)
TIME_LIMIT_STATUSES = (cpx_cst.CPXMIP_TIME_LIM_FEAS, cpx_cst.CPXMIP_TIME_LIM_INFEAS)
CPXERR_NO_SOLN = 1217


def modify_scoop_constrs(self):
    self.scoop.parameters.timelimit.set(max(0, self.get_end_time() - self.get_time()))
    # (x_j, y_j) only enter right-hand sides and the fixed auxiliary variables r_q, r_0
    rhs = self.b - self.C @ self.x_j
    if self.scoop_lin_rows:
        self.scoop.linear_constraints.set_rhs([(self.scoop_first_lin_row + k, float(rhs[i])) for k, i in enumerate(self.scoop_lin_rows)])
    f_y_j = ll_objective(self, self.y_j)
    fixed = [(self.r_obj_scoop, f_y_j)]
    if self.has_quad_cnstr:
        fixed.append((self.r_quad_scoop, float(rhs[self.quad_row])))
    self.scoop.variables.set_lower_bounds(fixed)
    self.scoop.variables.set_upper_bounds(fixed)

    self.scoop.MIP_starts.delete()
    self.scoop.solution.pool.delete()
    # MIP starts: y_hat = y_j with s = 0, t = 0, and y_hat = lower-level response with its slacks
    starts = []
    for y_start in (self.y_j, self.y_hat):
        slack = rhs - self.D @ y_start
        if self.has_quad_cnstr:
            slack[self.quad_row] -= 0.5 * (y_start @ self.Q_cnstr @ y_start)
        s_start = np.maximum(np.concatenate([[f_y_j - ll_objective(self, y_start)], slack]), 0.0)
        ind = list(self.y_scoop) + list(self.s) + [v for v, _ in fixed]
        val = list(y_start) + s_start.tolist() + [r for _, r in fixed]
        ind.append(self.t)
        val.append(float(s_start.min()))
        starts.append((cplex.SparsePair(ind=ind, val=val), self.scoop.MIP_starts.effort_level.check_feasibility, None))
    self.scoop.MIP_starts.add(starts)


def solve_scoop(self):
    # returns Delta y of the optimal solution (y_hat = y_j + Delta y)
    if self.get_time() >= self.get_end_time():
        self.abort()
        self.aborted = True
        return np.zeros(self.y_len)

    key = self.x_j.astype(np.int64).tobytes() + self.y_j.astype(np.int64).tobytes()
    Delta_y_opt = self.scoop_cache.get(key)
    if Delta_y_opt is not None:
        self.scoop_cache.move_to_end(key)
        global_vars.nr_scoop_cache_hits += 1
    else:
        scoop_modify_start_time = time.time()
        modify_scoop_constrs(self)
        global_vars.scoop_modify_time += time.time() - scoop_modify_start_time
        scoop_solve_start_time = time.time()
        try:
            solve_with_retry(SCOOP, self.scoop)
        except cplex.exceptions.CplexSolverError as e:
            if e.args[-1] != CPXERR_NO_SOLN:
                raise
            # CPLEX 22.2.0.0 can fail with error 1217 in presolve on a feasible scoop problem: solve again without presolve
            global_vars.nr_cplex_presolve_off_1217 += 1
            self.scoop.parameters.preprocessing.presolve.set(0)
            try:
                solve_with_retry(SCOOP, self.scoop)
            finally:
                self.scoop.parameters.preprocessing.presolve.reset()
        status = self.scoop.solution.get_status()
        global_vars.scoop_solve_time += time.time() - scoop_solve_start_time
        global_vars.nr_scoop_solves += 1

        if status in SCOOP_OPTIMAL_STATUSES:
            Delta_y_opt = np.round(self.scoop.solution.get_values(self.y_scoop)) - self.y_j
        else:
            if status in TIME_LIMIT_STATUSES or self.get_time() >= self.get_end_time():
                self.abort()
                self.aborted = True
                return np.zeros(self.y_len)
            # no optimal solution (e.g. feasible with unscaled infeasibilities): Delta y = 0
            Delta_y_opt = np.zeros(self.y_len)
        self.scoop_cache[key] = Delta_y_opt
        if len(self.scoop_cache) > global_vars.SCOOP_CACHE_SIZE:
            self.scoop_cache.popitem(last=False)

    return Delta_y_opt.copy()
