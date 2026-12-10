"""CPLEX callbacks: lazy constraints (bilevel-feasibility check and cuts), branching (cut inheritance), and incumbent posting."""
import time
import weakref

from cplex.callbacks import LazyConstraintCallback
from cplex.callbacks import BranchCallback
from cplex.callbacks import HeuristicCallback

from subproblem_modeler import get_data
from subproblem_modeler import build_lower_level
from subproblem_modeler import build_scoop_problem
from subproblem_modeler import build_cut_generating_problem
from subproblem_modeler import build_CVP_model

from get_node_info import get_node_info
from handle_node_solution import cut_procedure
import global_vars
import diagnostics


class update_incumbent_callback(HeuristicCallback):
    # posts the best bilevel-feasible point found by the lazy callback

    def __init__(self, env):
        HeuristicCallback.__init__(self, env)

    def __call__(self):
        if global_vars.found_new_bil_feas_point:
            incumbent = global_vars.inc_obj_val
            if self.has_incumbent():
                incumbent = min(incumbent, self.get_incumbent_objective_value())
            if global_vars.bil_feas_UL_obj_val <= incumbent - global_vars.EPS_INCUMBENT_IMPROVE:
                global_vars.inc_obj_val = global_vars.bil_feas_UL_obj_val
                self.set_solution([global_vars.var_names, global_vars.bil_feas_point])

        global_vars.found_new_bil_feas_point = False


class branch_callback(BranchCallback):
    # recreates the CPLEX branches with the node data, so that the children inherit the cuts

    def __init__(self, env):
        BranchCallback.__init__(self, env)

    def __call__(self):
        if not global_vars.use_only_INGCs:
            cut_ids = node_data_of(self)
            for k in range(self.get_num_branches()):
                self.make_cplex_branch(k, node_data=cut_ids)


def node_data_of(callback):
    # node data: ids of the cuts valid at the node
    data = callback.get_node_data()
    return data if data is not None else ()


class my_callback(LazyConstraintCallback):
    # at every integer node solution: bilevel-feasibility check and, if infeasible, a disjunctive cut or an INGC

    def __init__(self, env):
        LazyConstraintCallback.__init__(self, env)

    def read_info(self, packed_data):
        self.packed_data = packed_data
        self.next_cut_id = 0
        self.cut_pool = {}    # cut id -> Cut_Entry
        diagnostics.callback = weakref.ref(self)

        self.number_of_DC = 0
        self.number_of_INGC = 0
        self.nodes_pruned = 0

    def build_models(self):
        get_data(self)
        build_lower_level(self)
        if not global_vars.use_only_INGCs:
            if global_vars.use_scoop:
                build_scoop_problem(self)
            build_cut_generating_problem(self)
            build_CVP_model(self)

    def return_info(self):
        return self.number_of_DC, self.number_of_INGC, self.nodes_pruned

    def __call__(self):
        if global_vars.end_time == None:
            global_vars.end_time = self.get_end_time()

        cb_start_time = time.time()
        global_vars.in_callback = True
        self.aborted = False  # set when abort() is called (time limit)
        if self.get_solution_source() == 111:  # the point is a node solution
            global_vars.current_node_depth = self.get_current_node_depth()
            if global_vars.diagnose:
                global_vars.current_node_number = self.get_num_nodes()
            node_info_start_time = time.time()
            get_node_info(self)
            global_vars.node_info_time += time.time() - node_info_start_time

            if self.quad_slack >= -global_vars.EPS_QUAD_SLACK:
                if not global_vars.use_only_INGCs:
                    # cuts valid at this node (Theta of the subproblems)
                    self.node_data = node_data_of(self)
                    self.theta_cuts = [self.cut_pool[i] for i in self.node_data]
                cut_procedure(self)

        global_vars.in_callback = False
        global_vars.cb_time += time.time() - cb_start_time
