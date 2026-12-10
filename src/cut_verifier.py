"""Checks a hyperplane with the subproblems (11)/(12): each returns a point violating it, or proves validity or infeasibility."""
import time

from add_user_cuts_to_CVP_model import add_relevant_user_cuts
from gurobi_subproblem_model import POINT, VALID, INFEASIBLE, TIME_LIMIT
import global_vars


def ingc_on_node_solution_needed(self, y_hat):
    # An INGC on (x_j, y_j) is needed in subproblem i iff (x_j, y_j) is in D_i(y_hat); otherwise it does not change the
    # feasible set of subproblem i.   i = 0: f(x_j, y_j) <= f(x_j, y_hat);   i = r + 1: g_r(x_j, y_hat) >= 0
    tol = global_vars.EPS_INGC_MEMBERSHIP
    f_j = self.d_y @ self.y_j + 0.5 * (self.y_j @ self.Q_obj @ self.y_j)
    f_hat = self.d_y @ y_hat + 0.5 * (y_hat @ self.Q_obj @ y_hat)
    g = self.C @ self.x_j + self.D @ y_hat - self.b
    if self.has_quad_cnstr:
        g[self.quad_row] += 0.5 * (y_hat @ self.Q_cnstr @ y_hat)
    return [bool(f_j <= f_hat + tol)] + [bool(g[r] >= -tol) for r in range(self.b_len)]


def modify_cvp_model(self):
    if self.dc_iteration == 0:
        # fixed during one DC computation: Theta, the INGC on the node solution, the disjuncts
        self.subproblem_feasibility = [None] * (self.b_len + 1)   # None = not known yet
        self.valid_value = [None] * (self.b_len + 1)   # largest value found by a subproblem proven valid
        self.Z_index = {}
        self.y_hat_bf_set = self.y_j + self.Delta_y_opt
        self.use_INGC_on_node_sol = ingc_on_node_solution_needed(self, self.y_hat_bf_set)
        self.cvp_model.set_bounds(self.node_lb, self.node_ub)
        add_relevant_user_cuts(self.cvp_model, self.theta_cuts, self.x_len + self.y_len)
        self.cvp_model.set_node_solution(self.x_j, self.y_j)
        self.cvp_model.set_disjuncts(self.y_hat_bf_set)
    self.cvp_model.set_objective(self.alpha_opt, self.beta_opt, self.tau_opt)


def solve_one(self, i):
    # a subproblem known to be feasible is solved with a cutoff; in the iteration that decides feasibility the callback
    # terminates at a non-positive bound (infeasible and cutoff cannot be told apart)
    cutoff_mode = self.subproblem_feasibility[i] is True
    return self.cvp_model.solve_subproblem(i, self.use_INGC_on_node_sol[i], cutoff_mode, use_callback=not cutoff_mode,
                                           time_limit=global_vars.end_time - time.time(), cutoff=global_vars.EPS_CUTOFF)


def solve_cvp(self):
    start_time_solve_all_CVPs = time.time()
    times_for_each_CVP = []
    n_Z_before = len(self.Z)   # the current hyperplane satisfies the rows of these points

    for i in range(self.b_len + 1):
        start_time_current_CVP = time.time()
        if time.time() >= global_vars.end_time:
            self.abort()
            self.aborted = True
            return
        if self.subproblem_feasibility[i] is False:
            # feasibility of a subproblem does not depend on the hyperplane: never solve it again
            self.hyperplane_was_valid_for_subproblem[i] = True
            global_vars.nr_cvp_solves_skipped_infeasible += 1
            continue
        outcome, point, value = solve_one(self, i)
        time_current_CVP = time.time() - start_time_current_CVP
        global_vars.total_nr_of_subproblems += 1

        if outcome == POINT:
            self.subproblem_feasibility[i] = True
            key = tuple(point)
            if key not in self.Z_index:
                self.Z_index[key] = len(self.Z)
                self.Z.append(point)
            elif self.Z_index[key] < n_Z_before:
                # the point violates a hyperplane that satisfies its row of the cut-generating problem: the loop would stall
                self.dc_failed = True
                return
            # else: another subproblem returned the same point in this iteration
        elif outcome == VALID:
            if self.subproblem_feasibility[i] is None:
                self.subproblem_feasibility[i] = True
            self.valid_value[i] = value
            self.hyperplane_was_valid_for_subproblem[i] = True
        elif outcome == INFEASIBLE:
            self.subproblem_feasibility[i] = False
            self.hyperplane_was_valid_for_subproblem[i] = True
        elif outcome == TIME_LIMIT:
            self.abort()
            self.aborted = True
            return
        else:  # FAILED: no proof that the hyperplane is valid or that the subproblem is infeasible
            self.dc_failed = True
            return

        times_for_each_CVP.append(time_current_CVP)

    # total time and idealized parallel time (maximum over the subproblems)
    global_vars.total_time_to_solve_CVPs += time.time() - start_time_solve_all_CVPs
    if times_for_each_CVP:
        global_vars.idealized_time_to_solve_CVPs += max(times_for_each_CVP)

    if all(self.subproblem_feasibility[i] is False for i in range(self.b_len+1)):
        self.every_subproblem_is_infeasible = True


def check_plane(self, hyperplane_was_valid_for_subproblem, alpha, beta, tau, Z):
    self.every_subproblem_is_infeasible = False
    self.hyperplane_was_valid_for_subproblem = hyperplane_was_valid_for_subproblem
    self.alpha_opt = alpha
    self.beta_opt = beta
    self.tau_opt = tau
    self.Z = Z

    check_modify_start_time = time.time()
    modify_cvp_model(self)
    global_vars.cvp_modify_time += time.time() - check_modify_start_time
    cvp_solve_start_time = time.time()
    solve_cvp(self)
    global_vars.cvp_solve_time += time.time() - cvp_solve_start_time
    if self.aborted or self.dc_failed:
        return self.hyperplane_was_valid_for_subproblem, self.Z, False

    return self.hyperplane_was_valid_for_subproblem, self.Z, self.every_subproblem_is_infeasible
