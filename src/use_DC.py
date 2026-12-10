"""Adversarial computation of a disjunctive cut (DC): cut-generating problem and subproblems are solved alternately."""
import time
import numpy as np
from cut_generating_problem import generate_DC
from cut_verifier import check_plane
import global_vars
from use_INGC import use_integer_no_good_cut
from cut_pool import append_cut


def use_disjunctive_cut(self):
    Z = []
    self.dc_iteration = 0    # adversarial iteration of this DC computation
    self.dc_failed = False   # a subproblem ended without a proof: INGC instead of a DC

    hyperplane_was_valid_for_subproblem = [False] * (self.b_len + 1)

    while True:
        hyperplane_parameters, Z = generate_DC(self, Z)
        if hyperplane_parameters is None:
            if self.aborted:
                return
            # no optimal solution of the cut-generating problem (numerical trouble): INGC
            global_vars.nr_dc_fallback_ingc += 1
            use_integer_no_good_cut(self)
            return
        alpha = hyperplane_parameters[0]
        beta = hyperplane_parameters[1]
        tau = hyperplane_parameters[2]

        hyperplane_was_valid_for_subproblem, Z, every_subproblem_is_infeasible = check_plane(self, hyperplane_was_valid_for_subproblem, alpha, beta, tau, Z)
        global_vars.number_of_iters_to_generate_DC += 1
        self.dc_iteration += 1
        if self.aborted:
            return
        if self.dc_failed:
            global_vars.nr_dc_fallback_ingc += 1
            use_integer_no_good_cut(self)
            return

        if every_subproblem_is_infeasible or all(hyperplane_was_valid_for_subproblem):
            break
        # some subproblem returned a point violating the hyperplane: all subproblems are solved again
        hyperplane_was_valid_for_subproblem = [False] * (self.b_len + 1)

    if time.time() >= self.get_end_time():
        # time limit: CPLEX processes no cut of this callback call after abort()
        self.abort()
        self.aborted = True
        return

    if every_subproblem_is_infeasible:
        # prune the subtree
        self.add_local(constraint=[[0], [0.0]], sense='E', rhs=1.0)
        self.nodes_pruned += 1
    else:
        # DC alpha^T x + beta^T y <= tau + shift: the subproblems only proved alpha^T x + beta^T y - tau < EPS_PLANE, so the
        # shift is the largest value found (no integer point is cut off, also under CPLEX's feasibility tolerance)
        shift = max([0.0] + [v for v in self.valid_value if v is not None])
        rhs = tau + shift
        coeff = np.concatenate([alpha, beta])
        cols = np.concatenate([self.x_idx, self.y_idx])
        violation = float(coeff[:self.x_len] @ self.x_j + coeff[self.x_len:] @ self.y_j - rhs)
        if violation <= global_vars.EPS_USELESS_CUT:
            # the cut does not separate the node solution
            print("USELESS CUT: ", violation)
            global_vars.number_of_useless_cuts += 1
            use_integer_no_good_cut(self)
        else:
            nz = np.flatnonzero(coeff)
            global_vars.dc_rhs_shift_max = max(global_vars.dc_rhs_shift_max, shift)
            self.add_local(constraint=[cols[nz].tolist(), coeff[nz].tolist()], sense='L', rhs=rhs)
            append_cut(self, 'DC', cols[nz], coeff[nz], rhs)
            self.number_of_DC += 1
            global_vars.DC_depth_list[min(global_vars.current_node_depth, 1001)] += 1
