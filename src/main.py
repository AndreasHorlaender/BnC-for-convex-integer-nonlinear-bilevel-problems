"""Solves one instance with one method of the paper.

    python src/main.py <instance> <method> [--no-quad] [--50-50] [--time-limit S] [--out PREFIX] [--diagnose]

The instance is a name in data/ (without extension). Methods: INGC (integer no-good cuts only), DC_FR (disjunctive cuts from the
follower's response), DC_Scoop (disjunctive cuts from the scoop problem). The result is written to PREFIX.csv and
PREFIX_DC_depth_list.csv (one row each). If a run ends with an error, the failing solver call and model are written to PREFIX_errors/
(see diagnostics.py); --diagnose also keeps solver logs and writes the call statistics.
"""
import argparse
import os
import sys
import time
import traceback
import diagnostics
import global_vars
from data_reader import Data_Reader
from node_builder import Node_Builder
from node_solver import Node_Solver
from result_analyzer import Result_Analyzer

DATA_DIRECTORY = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')


def seconds(text):
    value = float(text)
    return int(value) if value == int(value) else value


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('instance')
    parser.add_argument('method', choices=['INGC', 'DC_FR', 'DC_Scoop'])
    parser.add_argument('--no-quad', dest='no_quad', action='store_true', help='no quadratic lower-level constraint')
    parser.add_argument('--50-50', dest='fifty_fifty', action='store_true', help='QBMKP_50/50: the last lower-level row is the quadratic one')
    parser.add_argument('--time-limit', type=seconds, default=global_vars.time_limit, help='seconds (default: %(default)s)')
    parser.add_argument('--out', help='prefix of the result files')
    parser.add_argument('--diagnose', action='store_true', help='keep solver logs and call statistics for the error report')
    return parser.parse_args()


def main():
    args = parse_arguments()

    global_vars.method = args.method
    global_vars.use_only_INGCs = args.method == 'INGC'
    global_vars.use_scoop = args.method == 'DC_Scoop'
    global_vars.quad_ll_cnstr = not args.no_quad
    global_vars.time_limit = args.time_limit
    global_vars.diagnose = args.diagnose
    # 50/50 instances: the quadratic row is the last lower-level row
    global_vars.first_cnstr_quad = not args.fifty_fifty

    instance_name = args.instance + "_50_50" if args.fifty_fifty else args.instance
    mps_file = args.instance + ".mps"
    aux_file = instance_name + ".aux"
    txt_file = args.instance + "_first_cnstr.txt"   # matrices of the quadratic terms
    if not os.path.isfile(os.path.join(DATA_DIRECTORY, aux_file)):
        sys.exit("instance not found: " + os.path.join(DATA_DIRECTORY, aux_file))

    # an exception still yields a result row, see result_analyzer.status_of
    packed_data, node_model, exception = None, None, None
    start_time = time.time()
    nan = float('nan')
    solution, rel_mip_gap, best_upper_bound, number_of_nodes, number_of_DC, number_of_INGC, nodes_pruned = None, nan, nan, nan, nan, nan, nan
    try:
        packed_data = Data_Reader().read_from_files(DATA_DIRECTORY, mps_file, aux_file, txt_file)
        node_model, x = Node_Builder(packed_data).build()
        start_time = time.time()
        node_solver = Node_Solver(node_model, x, packed_data)
        solution, rel_mip_gap, best_upper_bound, number_of_nodes, number_of_DC, number_of_INGC, nodes_pruned = node_solver.solve()
        exception = node_solver.exception
    except Exception as e:
        traceback.print_exc()
        exception = e
        solution = 'Internal error: ' + (' '.join(str(e).split()) or type(e).__name__)
    solving_time = time.time() - start_time
    if args.out:
        if exception is not None:
            diagnostics.write_report(args.out, instance_name, args.method, exception, node_model)
        if args.diagnose:
            diagnostics.write_calls(os.path.dirname(os.path.abspath(args.out)), instance_name, args.method)

    try:
        result_analyzer = Result_Analyzer(packed_data, instance_name, solution, solving_time, rel_mip_gap, best_upper_bound,
                                          number_of_nodes, number_of_DC, number_of_INGC, nodes_pruned, exception)
        if args.out:
            result_analyzer.save_results(args.out)
    except Exception:
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
