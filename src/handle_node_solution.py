"""Decides what happens at a node solution: bilevel feasible, or cut it off by an INGC or a disjunctive cut."""
from lower_level import solve_LL
from scoop_problem import solve_scoop
from use_DC import use_disjunctive_cut
from use_INGC import use_integer_no_good_cut
import global_vars


def cut_procedure(self):
    node_sol_is_bil_feas, self.y_hat = solve_LL(self)
    if node_sol_is_bil_feas:
        return

    if global_vars.use_only_INGCs:
        use_integer_no_good_cut(self)
    else:
        if global_vars.use_scoop:
            # bilevel-free set from the scoop problem
            self.Delta_y_opt = solve_scoop(self)
            if self.aborted:
                return
        else:
            # bilevel-free set from the follower's response
            self.Delta_y_opt = self.y_hat - self.y_j
        use_disjunctive_cut(self)
