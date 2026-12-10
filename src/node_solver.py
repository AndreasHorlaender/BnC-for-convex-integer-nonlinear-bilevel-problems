"""Registers the callbacks, solves the node problem with CPLEX and returns the statistics of the run."""
import traceback
import numpy as np
import global_vars
from diagnostics import solver_call, capture_log, MASTER
from cplex._internal import _constants as cpx_cst
from cplex_callbacks import my_callback
from cplex_callbacks import branch_callback
from cplex_callbacks import update_incumbent_callback

# statuses with a feasible solution, for which the MIP gap and the best bound are reported
SOLUTION_STATUSES = {cpx_cst.CPXMIP_OPTIMAL, cpx_cst.CPXMIP_OPTIMAL_TOL, cpx_cst.CPXMIP_SOL_LIM, cpx_cst.CPXMIP_NODE_LIM_FEAS,
                     cpx_cst.CPXMIP_TIME_LIM_FEAS, cpx_cst.CPXMIP_DETTIME_LIM_FEAS, cpx_cst.CPXMIP_MEM_LIM_FEAS,
                     cpx_cst.CPXMIP_FAIL_FEAS, cpx_cst.CPXMIP_ABORT_FEAS, cpx_cst.CPXMIP_FAIL_FEAS_NO_TREE,
                     cpx_cst.CPXMIP_OPTIMAL_POPULATED, cpx_cst.CPXMIP_OPTIMAL_POPULATED_TOL, cpx_cst.CPXMIP_POPULATESOL_LIM}


class Node_Solver:

    def __init__(self, node_model, x, packed_data):
        self.m = node_model
        self.x = x
        self.packed_data = packed_data

    def solve(self):
        self.cb = self.m.register_callback(my_callback)
        self.m.register_callback(branch_callback)
        self.m.register_callback(update_incumbent_callback)
        self.exception = None

        nan = float('nan')
        try:
            self.cb.read_info(self.packed_data)
            self.cb.build_models()
            capture_log(self.m, MASTER)
            with solver_call(MASTER, self.m):
                self.m.solve()
            status = self.m.solution.get_status()
            status_string = self.m.solution.get_status_string(status)
        except Exception as e:
            # the run still reports its statistics; main.py maps the exception to the status of the result row
            traceback.print_exc()
            self.exception = e
            status = -2
            status_string = 'Internal error: ' + (' '.join(str(e).split()) or type(e).__name__)

        number_of_DC, number_of_INGC, nodes_pruned = self.cb.return_info()
        try:
            number_of_nodes = self.m.solution.progress.get_num_nodes_processed()
        except Exception:
            number_of_nodes = nan

        if status in SOLUTION_STATUSES:
            rel_mip_gap = self.m.solution.MIP.get_mip_relative_gap()
            best_upper_bound = self.m.solution.MIP.get_best_objective()
            # objective of the incumbent rounded to integers (CPLEX' incumbent is integral only within its tolerance)
            c = np.concatenate([np.asarray(self.packed_data[8], dtype=float), np.asarray(self.packed_data[9], dtype=float)])
            values = np.array(self.m.solution.get_values(0, len(c) - 1))
            global_vars.objective_rounded_incumbent = float(c @ np.round(values))
        else:
            rel_mip_gap = nan
            best_upper_bound = nan

        print(status_string)
        if status_string == 'integer optimal solution' or status_string == 'integer optimal, tolerance':
            objective_value = self.m.solution.get_objective_value()
            print("objective: " + str(objective_value))

            return round(objective_value, 2), rel_mip_gap, best_upper_bound, number_of_nodes, number_of_DC, number_of_INGC, nodes_pruned
        else:
            return status_string, rel_mip_gap, best_upper_bound, number_of_nodes, number_of_DC, number_of_INGC, nodes_pruned
