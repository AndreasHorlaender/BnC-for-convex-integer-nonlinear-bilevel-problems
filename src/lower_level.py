"""Solves the lower level at the node solution (bilevel-feasibility check) and offers bilevel-feasible points as incumbents."""
import numpy as np
import time
from cplex._internal import _constants as cpx_cst
from subproblem_modeler import ll_objective
import global_vars
from diagnostics import solve_with_retry, LOWER_LEVEL

LL_OPTIMAL_STATUSES = (cpx_cst.CPXMIP_OPTIMAL, cpx_cst.CPXMIP_OPTIMAL_TOL, cpx_cst.CPXMIP_OPTIMAL_INFEAS)
TIME_LIMIT_STATUSES = (cpx_cst.CPXMIP_TIME_LIM_FEAS, cpx_cst.CPXMIP_TIME_LIM_INFEAS)
MEMORY_LIMIT_STATUSES = (cpx_cst.CPXMIP_MEM_LIM_FEAS, cpx_cst.CPXMIP_MEM_LIM_INFEAS)


def modify_LL_constrs(self):
    self.ll.parameters.timelimit.set(max(0, self.get_end_time() - self.get_time()))
    # x_j only enters the right-hand sides; the quadratic row via the bounds of r
    rhs = self.b - self.C @ self.x_j
    if self.ll_lin_rows:
        self.ll.linear_constraints.set_rhs([(k, float(rhs[i])) for k, i in enumerate(self.ll_lin_rows)])
    if self.has_quad_cnstr:
        r = float(rhs[self.quad_row])
        self.ll.variables.set_lower_bounds(self.r_ll, r)
        self.ll.variables.set_upper_bounds(self.r_ll, r)
    self.ll.MIP_starts.delete()
    self.ll.solution.pool.delete()


def store_bilevel_feasible_point(self, ll_entry):
    # offer a bilevel-feasible point (x_j, y_bf) to the heuristic callback; it is posted there if it improves the incumbent
    found_bilevel_feas_point = False
    self.x_bf = self.x_j
    self.y_bf = []

    if self.node_sol_is_bilevel_feas:
        found_bilevel_feas_point = True
        self.y_bf = self.y_j

    elif ll_entry['ul_feasible'] and not ll_entry['offered']:
        # (x_j, y_hat) satisfies the upper-level constraints and, hence, is bilevel feasible; offered once per x
        found_bilevel_feas_point = True
        ll_entry['offered'] = True
        self.y_bf = self.y_hat

    if found_bilevel_feas_point:
        # values of all columns [x, y, x_bin, y_bin]
        bil_feas_point = [*np.asarray(self.x_bf, dtype=float), *np.asarray(self.y_bf, dtype=float),
                          *self.x_expansion.bits(self.x_bf).astype(float), *self.y_expansion.bits(self.y_bf).astype(float)]

        UL_obj = float(self.c_x @ self.x_bf + self.c_y @ self.y_bf)

        # keep the best point that has not been posted yet
        if not global_vars.found_new_bil_feas_point or UL_obj < global_vars.bil_feas_UL_obj_val:
            global_vars.found_new_bil_feas_point = True
            global_vars.var_names = list(range(self.number_of_columns))
            global_vars.bil_feas_point = bil_feas_point
            global_vars.bil_feas_UL_obj_val = UL_obj


def solve_LL(self):
    self.node_sol_is_bilevel_feas = False
    if self.get_time() >= self.get_end_time():
        # time limit: abort without a decision
        self.abort()
        self.aborted = True
        self.y_hat = np.array(self.y_j, dtype=float)
        return (True, self.y_hat)

    key = self.x_j.astype(np.int64).tobytes()
    ll_entry = self.ll_cache.get(key)
    if ll_entry is not None:
        self.ll_cache.move_to_end(key)
        global_vars.nr_ll_cache_hits += 1
    else:
        ll_modify_start_time = time.time()
        modify_LL_constrs(self)
        global_vars.ll_modify_time += time.time() - ll_modify_start_time
        ll_solve_start_time = time.time()
        solve_with_retry(LOWER_LEVEL, self.ll)
        status = self.ll.solution.get_status()
        if status == cpx_cst.CPXMIP_OPTIMAL_INFEAS:
            # integer optimal with unscaled infeasibilities: solve again with aggressive scaling
            self.ll.parameters.read.scale.set(1)
            solve_with_retry(LOWER_LEVEL, self.ll)
            status = self.ll.solution.get_status()
            self.ll.parameters.read.scale.set(0)
        global_vars.ll_solve_time += time.time() - ll_solve_start_time
        global_vars.nr_ll_solves += 1

        if status not in LL_OPTIMAL_STATUSES:
            if status in MEMORY_LIMIT_STATUSES:
                raise MemoryError("CPLEX memory limit in a lower-level solve")
            if status not in TIME_LIMIT_STATUSES and self.get_time() < self.get_end_time():
                raise RuntimeError("lower-level problem ended with CPLEX status %d: %s" % (status, self.ll.solution.get_status_string()))
            # time limit: Phi(x_j) unknown; returning True makes cut_procedure add no cut
            self.abort()
            self.aborted = True
            self.y_hat = np.array(self.y_j, dtype=float)
            return (True, self.y_hat)

        y_hat = np.round(self.ll.solution.get_values(self.y_ll))
        phi = ll_objective(self, y_hat)
        cplex_phi = self.ll.solution.get_objective_value()
        if abs(cplex_phi - phi) > 1e-6 * max(1.0, abs(phi)):
            print("LL WARNING: objective of the rounded LL solution differs from cplex' value:", phi, cplex_phi)
        ll_entry = {'phi': phi, 'y_hat': y_hat,
                    'ul_feasible': bool(np.all(self.A @ self.x_j + self.B @ y_hat - self.a <= global_vars.EPS_UL_FEAS)),
                    'offered': False}
        self.ll_cache[key] = ll_entry
        if len(self.ll_cache) > global_vars.LL_CACHE_SIZE:
            self.ll_cache.popitem(last=False)

    self.ll_obj_value = ll_entry['phi']
    self.y_hat = ll_entry['y_hat'].copy()

    # bilevel-feasibility test (one-sided): f(x_j, y_j) <= Phi(x_j) + EPS_BILEVEL
    ll_obj_at_y_j = ll_objective(self, self.y_j)
    if ll_obj_at_y_j <= self.ll_obj_value + global_vars.EPS_BILEVEL:
        self.node_sol_is_bilevel_feas = True
        if ll_obj_at_y_j < self.ll_obj_value - global_vars.EPS_BILEVEL:
            # y_j beats the computed optimum: inexact solve or y_j infeasible for the lower level.
            # The node is not accepted; the run stops with an error (never happened in the reported runs).
            global_vars.nr_ll_anomalies += 1
            raise RuntimeError(f"LL ANOMALY: f(x_j, y_j) = {ll_obj_at_y_j} < Phi(x_j) = {self.ll_obj_value}")

    store_bilevel_feasible_point(self, ll_entry)

    return (self.node_sol_is_bilevel_feas, self.y_hat)
