"""Run settings, tolerances, and the counters and timers shared by all modules."""

# run settings (set by main.py)
method = None             # 'INGC', 'DC_FR' or 'DC_Scoop'
use_only_INGCs = None
use_scoop = None          # DC_Scoop (otherwise DC_FR)
quad_ll_cnstr = None
first_cnstr_quad = None   # the quadratic lower-level row is the first (True) or the last (False)
time_limit = 7200         # seconds
diagnose = False          # see diagnostics.py

# tolerances and sizes
EPS_BILEVEL = 1e-4            # (x_j,y_j) is bilevel feasible if f(x_j,y_j) <= Phi(x_j) + EPS_BILEVEL
EPS_UL_FEAS = 1e-4            # (x_j,y_hat) satisfies the upper-level constraints if A x_j + B y_hat - a <= EPS_UL_FEAS
EPS_PLANE = 1e-5              # a subproblem point with alpha x + beta y - tau >= EPS_PLANE violates the hyperplane
EPS_CUTOFF = 1e-9             # Gurobi cutoff of subproblems already known to be feasible
EPS_USELESS_CUT = 1e-5        # a DC is useless (INGC instead) if alpha x_j + beta y_j - rhs <= EPS_USELESS_CUT
EPS_QUAD_SLACK = 1e-3         # node solutions with quadratic slack < -EPS_QUAD_SLACK are skipped
EPS_INGC_MEMBERSHIP = 1e-5    # (x_j,y_j) in D_i(y_hat) up to this tolerance
EPS_INCUMBENT_IMPROVE = 1e-5  # minimal improvement for posting a bilevel-feasible point
EPS_BINARY = 1e-4             # binary value <= EPS_BINARY counts as 0 (INGC)
LL_ABSMIPGAP_HALF_INTEGRAL = 0.25  # absolute gap of the lower level if its objective takes values in 1/2 Z
LL_CACHE_SIZE = 100000        # number of cached lower-level solutions
SCOOP_CACHE_SIZE = 20000      # number of cached scoop solutions

# counters and timers (written to the result csv)
number_of_useless_cuts = 0
number_of_iters_to_generate_DC = 0
total_nr_of_subproblems = 0
nr_ll_solves = 0
nr_ll_cache_hits = 0
nr_scoop_solves = 0
nr_scoop_cache_hits = 0
nr_ll_anomalies = 0
nr_dc_fallback_ingc = 0
nr_cplex_retry_3019 = 0          # CPLEX workaround: solves repeated after error 3019 (lower level and scoop)
nr_cplex_retry_reloaded = 0      # of these, repeated on a reloaded model
nr_cplex_presolve_off_1217 = 0   # CPLEX workaround: scoop problems solved again without presolve after error 1217
nr_cvp_solves_skipped_infeasible = 0
dc_rhs_shift_max = 0.0
objective_rounded_incumbent = float('nan')
DC_depth_list = [0]*1002   # DCs per node depth; the last entry counts depths > 1000

node_info_time = 0
ll_model_time = 0
ll_modify_time = 0
ll_solve_time = 0
scoop_model_time = 0
scoop_modify_time = 0
scoop_solve_time = 0
cgp_model_time = 0
cgp_solve_time = 0
cvp_model_time = 0
cvp_modify_time = 0
cvp_solve_time = 0
cb_time = 0
total_time_to_solve_CVPs = 0
idealized_time_to_solve_CVPs = 0

# state shared between the callbacks
end_time = None
current_node_depth = 0
current_node_number = 0   # only with --diagnose
in_callback = False       # stays True if a callback call raises
found_new_bil_feas_point = False
var_names = []
bil_feas_point = []
bil_feas_UL_obj_val = float('inf')
inc_obj_val = float('inf')
