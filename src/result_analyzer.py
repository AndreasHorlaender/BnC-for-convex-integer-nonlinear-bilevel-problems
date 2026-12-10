"""Collects the statistics of a run and writes them as one row of <prefix>.csv and <prefix>_DC_depth_list.csv."""
import csv
import os
import resource
import sys
import global_vars
import numpy as np
from scipy.linalg import eigh

NO_RESULT = 9999999999999   # entry of runs that reached the time limit
CPLEX_OUT_OF_MEMORY = 1001  # CPXERR_NO_MEMORY
GUROBI_OUT_OF_MEMORY = 10001


def solver_versions():
    import cplex
    import gurobipy
    return "CPLEX " + cplex.__version__ + "; Gurobi " + ".".join(map(str, gurobipy.gurobi.version())) + "; Python " + sys.version.split()[0]


def status_of(label, time_limit_reached, exception):
    # status of a run: optimal, infeasible, time_limit, oom, cplex_error, gurobi_error or crash
    if exception is not None:
        import cplex
        import gurobipy
        if isinstance(exception, MemoryError):
            return 'oom'
        if isinstance(exception, cplex.exceptions.CplexError):
            return 'oom' if exception.args[-1] == CPLEX_OUT_OF_MEMORY else 'cplex_error'
        if isinstance(exception, gurobipy.GurobiError):
            return 'oom' if exception.errno == GUROBI_OUT_OF_MEMORY else 'gurobi_error'
        return 'crash'
    if time_limit_reached or 'time limit' in str(label) or 'abort' in str(label):
        return 'time_limit'
    if isinstance(label, (int, float)):
        return 'optimal'
    if label == 'integer infeasible':
        return 'infeasible'
    return 'cplex_error'


def peak_memory_mb():
    # peak resident memory of this process (ru_maxrss is in kB on Linux, in bytes on macOS)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(peak / (1024 * 1024 if sys.platform == 'darwin' else 1024))


def write_csv(filename, header, row):
    with open(filename, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile, delimiter=';')
        writer.writerow(header)
        writer.writerow(row)


class Result_Analyzer():

    def __init__(self, packed_data, current_file_name, solution, solving_time, rel_mip_gap, best_upper_bound, number_of_nodes, number_of_DC, number_of_INGC, nodes_pruned, exception=None):
        self.packed_data = packed_data
        if packed_data is not None:
            self.x_len = self.packed_data[0]
            self.y_len = self.packed_data[1]
            self.a_len = self.packed_data[6]
            self.b_len = self.packed_data[7]
            self.c_x = np.array(self.packed_data[8])
            self.c_y = np.array(self.packed_data[9])
            self.d_y = np.array(self.packed_data[10])

            self.min_ulo = min(min(self.c_x), min(self.c_y))
            self.max_ulo = max(max(self.c_x), max(self.c_y))
            self.min_llo = min(self.d_y)
            self.max_llo = max(self.d_y)

            self.Q_obj = self.packed_data[11]
            self.Q_cnstr = self.packed_data[12]
            self.Q_eig_min = min(eigh(self.Q_obj, eigvals_only=True))
            self.Q_eig_max = max(eigh(self.Q_obj, eigvals_only=True))
            self.P_eig_min = min(eigh(self.Q_cnstr, eigvals_only=True))
            self.P_eig_max = max(eigh(self.Q_cnstr, eigvals_only=True))
        else:  # the instance could not be read
            self.x_len = self.y_len = self.a_len = self.b_len = ''
            self.min_ulo = self.max_ulo = self.min_llo = self.max_llo = ''
            self.Q_eig_min = self.Q_eig_max = self.P_eig_min = self.P_eig_max = ''

        self.current_file_name = current_file_name

        self.solution = solution
        self.solving_time = solving_time
        self.rel_mip_gap = rel_mip_gap
        self.best_upper_bound = best_upper_bound
        self.number_of_nodes = number_of_nodes
        self.number_of_DC = number_of_DC
        self.number_of_INGC = number_of_INGC
        self.nodes_pruned = nodes_pruned
        self.total_nr_of_subproblems = global_vars.total_nr_of_subproblems
        self.total_time_to_solve_CVPs = global_vars.total_time_to_solve_CVPs
        self.idealized_time_to_solve_CVPs = global_vars.idealized_time_to_solve_CVPs
        self.number_of_useless_cuts = global_vars.number_of_useless_cuts

        self.node_info_time = global_vars.node_info_time
        self.ll_model_time = global_vars.ll_model_time
        self.ll_modify_time = global_vars.ll_modify_time
        self.ll_solve_time = global_vars.ll_solve_time
        self.scoop_model_time = global_vars.scoop_model_time
        self.scoop_modify_time = global_vars.scoop_modify_time
        self.scoop_solve_time = global_vars.scoop_solve_time
        self.cgp_model_time = global_vars.cgp_model_time
        self.cgp_solve_time = global_vars.cgp_solve_time
        self.cvp_model_time = global_vars.cvp_model_time
        self.cvp_modify_time = global_vars.cvp_modify_time
        self.cvp_solve_time = global_vars.cvp_solve_time
        self.cb_time = global_vars.cb_time
        self.number_of_iters_to_generate_DC = global_vars.number_of_iters_to_generate_DC

        self.time_without_ref = self.solving_time
        self.idealized_solving_time = self.solving_time - self.total_time_to_solve_CVPs + self.idealized_time_to_solve_CVPs

        self.subproblems_time = (self.ll_model_time + self.ll_modify_time + self.ll_solve_time +
                                 self.scoop_model_time + self.scoop_modify_time + self.scoop_solve_time +
                                 self.cgp_model_time + self.cgp_solve_time +
                                 self.cvp_model_time + self.cvp_modify_time + self.cvp_solve_time)

        time_limit_reached = self.solving_time >= global_vars.time_limit + 0.001
        if time_limit_reached and exception is None:
            self.solution = 'time limit exceeded'
            self.solving_time = NO_RESULT
            self.idealized_solving_time = NO_RESULT
            self.number_of_nodes = NO_RESULT
            self.number_of_DC = NO_RESULT
            self.number_of_useless_cuts = NO_RESULT
            self.number_of_INGC = NO_RESULT
            self.nodes_pruned = NO_RESULT
            self.total_nr_of_subproblems = NO_RESULT
            self.time_without_ref = NO_RESULT
            if self.rel_mip_gap is None or not np.isfinite(self.rel_mip_gap):
                self.rel_mip_gap = NO_RESULT
        self.status = status_of(self.solution, time_limit_reached, exception)

    def save_results(self, out_prefix):
        # columns ref_time, snp_time, modify_cut_list_time and time_without_ref are kept for the format of the result files
        header = ['name', 'objective value', 'status', 'method', 'time', 'idealized_time', 'nodes', 'DCs', 'useless DCs', 'INGCs',
                  'Nr_total_CVPs', 'Nodes_pruned',
                  'cb_time', 'node_info_time', 'modify_cut_list_time',
                  'subproblems_time', 'll_model_time', 'll_modify_time', 'll_solve_time', 'scoop_model_time', 'scoop_modify_time',
                  'scoop_solve_time', 'cgp_model_time',
                  'cgp_solve_time', 'cvp_model_time', 'cvp_modify_time', 'cvp_solve_time', 'ref_time', 'time_without_ref', 'snp_time', 'rel_mip_gap',
                  'total_time_CVPs',
                  'idealized_time_CVPs', 'total_nr_iter_adversarial', 'best_upper_bound', 'nr_UL_vars',
                  'nr_LL_vars', 'nr_UL_cnstrs', 'nr_LL_cnstrs', 'min_UL_obj_coeff', 'max_UL_obj_coeff',
                  'min_LL_obj_coeff', 'max_LL_obj_coeff', 'Q_eig_min', 'Q_eig_max', 'P_eig_min', 'P_eig_max',
                  'solver_versions', 'time_limit', 'nr_ll_solves', 'nr_ll_cache_hits',
                  'nr_scoop_solves', 'nr_scoop_cache_hits', 'nr_ll_anomalies', 'nr_dc_fallback_ingc',
                  'nr_cvp_solves_skipped_infeasible',
                  'objective_rounded_incumbent', 'max_dc_rhs_shift', 'peak_memory_mb',
                  'nr_cplex_retry_3019', 'nr_cplex_retry_reloaded', 'nr_cplex_presolve_off_1217']

        data = [self.current_file_name, self.solution, self.status, global_vars.method, self.solving_time, self.idealized_solving_time,
                self.number_of_nodes, self.number_of_DC, self.number_of_useless_cuts, self.number_of_INGC,
                self.total_nr_of_subproblems, self.nodes_pruned,
                self.cb_time, self.node_info_time, 0, self.subproblems_time, self.ll_model_time,
                self.ll_modify_time, self.ll_solve_time, self.scoop_model_time, self.scoop_modify_time, self.scoop_solve_time,
                self.cgp_model_time, self.cgp_solve_time,
                self.cvp_model_time, self.cvp_modify_time, self.cvp_solve_time, 0, self.time_without_ref, 0,
                self.rel_mip_gap,
                self.total_time_to_solve_CVPs, self.idealized_time_to_solve_CVPs, self.number_of_iters_to_generate_DC,
                self.best_upper_bound, self.x_len, self.y_len, self.a_len, self.b_len,
                self.min_ulo, self.max_ulo, self.min_llo, self.max_llo, self.Q_eig_min, self.Q_eig_max,
                self.P_eig_min, self.P_eig_max,
                solver_versions(), global_vars.time_limit,
                global_vars.nr_ll_solves, global_vars.nr_ll_cache_hits, global_vars.nr_scoop_solves,
                global_vars.nr_scoop_cache_hits, global_vars.nr_ll_anomalies, global_vars.nr_dc_fallback_ingc,
                global_vars.nr_cvp_solves_skipped_infeasible,
                global_vars.objective_rounded_incumbent, global_vars.dc_rhs_shift_max, peak_memory_mb(),
                global_vars.nr_cplex_retry_3019, global_vars.nr_cplex_retry_reloaded, global_vars.nr_cplex_presolve_off_1217]

        header_2 = ['name', 'Nr DCs', *[i for i in range(1001)], '> 1000']
        data_2 = [self.current_file_name, self.number_of_DC, *global_vars.DC_depth_list]

        os.makedirs(os.path.dirname(os.path.abspath(out_prefix)), exist_ok=True)
        write_csv(out_prefix + '.csv', header, data)
        write_csv(out_prefix + '_DC_depth_list.csv', header_2, data_2)
