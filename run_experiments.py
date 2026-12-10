"""Runs the experiments of the paper (experiment_config.py) and writes one csv per instance set and method to results/,
named <set>_<method>.csv (plus <set>_<method>_DC_depth_list.csv with the depths of the disjunctive cuts).
A run is one call of src/main.py. Finished runs are skipped, so an interrupted command can be restarted.

  python run_experiments.py                         all experiments, time limit 7200 s (about 100 CPU days)
  python run_experiments.py --experiment bc_best --jobs 8
  python run_experiments.py --instances 3 --time-limit 60      small test

On a cluster, run k of the numbered list (--dry-run) per array task, each into its own folder:
  python run_experiments.py --task K --out parts/K
"""
import argparse
import csv
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor

import experiment_config

TIME_LIMIT = 7200  # seconds per run in the paper
MAIN = os.path.join(experiment_config.ROOT, "src", "main.py")
lock = threading.Lock()
stop = threading.Event()  # set on Ctrl-C or SIGTERM: runs in progress are killed and not stored
running = set()


def read_rows(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f, delimiter=";"))


def store_rows(path, new_rows):
    """Replaces the rows of the same instances in the csv (or appends them); the header is the union of all columns."""
    with lock:
        names = {r["name"] for r in new_rows}
        rows = [r for r in read_rows(path) if r["name"] not in names] + new_rows
        header = list(dict.fromkeys(k for r in rows for k in r))
        tmp = path + ".tmp"
        with open(tmp, "w", newline="") as f:
            writer = csv.DictWriter(f, header, delimiter=";", restval="")
            writer.writeheader()
            writer.writerows(rows)
        os.replace(tmp, path)


def store_row(path, row):
    store_rows(path, [row])


def command(instance_set, method, instance, args, prefix):
    options = experiment_config.SETS[instance_set]
    cmd = [sys.executable, MAIN, instance, method, "--time-limit", str(args.time_limit)] + ["--out", prefix] * bool(prefix)
    return cmd + ["--no-quad"] * (not options["quad"]) + ["--50-50"] * options["fifty"]


def run(instance_set, method, instance, args):
    path = os.path.join(args.out, experiment_config.csv_name(instance_set, method, args.quick_test))
    with tempfile.TemporaryDirectory() as tmp:
        prefix = os.path.join(tmp, "run")
        with lock:
            if stop.is_set():
                return
            # own session: Ctrl-C reaches only this script, which then kills the runs (see main)
            proc = subprocess.Popen(command(instance_set, method, instance, args, prefix), stdout=subprocess.PIPE,
                                    stderr=subprocess.PIPE, text=True, start_new_session=True)
            running.add(proc)
        _, stderr = proc.communicate()
        with lock:
            running.discard(proc)
        if stop.is_set():
            return
        rows = read_rows(prefix + ".csv")
        depth = read_rows(prefix + "_DC_depth_list.csv")
        if os.path.isdir(prefix + "_errors"):  # report and failing model of a run that raised an exception
            shutil.copytree(prefix + "_errors", os.path.join(args.out, "errors", f"{instance_set}_{method}_{instance}"), dirs_exist_ok=True)
    if rows:
        row = rows[0]
    else:  # no row: killed by the operating system (SIGKILL, typically the memory limit) or crashed
        status = "oom" if proc.returncode == -9 else "crash"
        row = {"name": experiment_config.row_name(instance_set, instance), "objective value": status, "status": status, "method": method}
        print(f"  {instance} {method}: no result (exit code {proc.returncode}), stored as {status}", flush=True)
        print("    " + "\n    ".join(stderr.strip().splitlines()[-5:]), flush=True)
    store_row(path, row)
    if depth:
        store_row(path.replace(".csv", "_DC_depth_list.csv"), depth[0])
    print(f"  {instance_set}/{method}/{instance}: {row['status']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", nargs="+", choices=list(experiment_config.EXPERIMENTS), help="default: all")
    parser.add_argument("--instances", type=int, help="only the first N instances of each set")
    parser.add_argument("--time-limit", type=int, default=TIME_LIMIT, help="seconds per run (paper: 7200)")
    parser.add_argument("--jobs", type=int, default=1, help="runs in parallel (paper: one run per core)")
    parser.add_argument("--out", default=os.path.join(experiment_config.ROOT, "results"))
    parser.add_argument("--dry-run", action="store_true", help="only list the numbered runs")
    parser.add_argument("--redo", nargs="+", metavar="STATUS", help="also repeat finished runs with these statuses (e.g. oom)")
    parser.add_argument("--task", type=int, help="only run number K of the list (for cluster arrays), regardless of finished runs")
    args = parser.parse_args()
    # runs with fewer instances or another time limit than the paper go to <set>_<method>_quick_test.csv,
    # so that they never count as finished runs of the full study
    args.quick_test = args.instances is not None or args.time_limit != TIME_LIMIT

    os.makedirs(args.out, exist_ok=True)
    all_runs = [(s, m, n) for s, m in experiment_config.runs(args.experiment) for n in experiment_config.instances(s)[: args.instances]]
    if args.task is not None:
        if not 0 <= args.task < len(all_runs):
            sys.exit(f"--task {args.task}: there are only {len(all_runs)} runs")
        todo = [(args.task, all_runs[args.task])]
    else:
        done = {}
        for s, m, _ in all_runs:
            path = os.path.join(args.out, experiment_config.csv_name(s, m, args.quick_test))
            done[path] = done.get(path) or {r["name"] for r in read_rows(path) if r.get("status") not in (args.redo or ())}
        todo = [(i, (s, m, n)) for i, (s, m, n) in enumerate(all_runs)
                if experiment_config.row_name(s, n) not in done[os.path.join(args.out, experiment_config.csv_name(s, m, args.quick_test))]]
    print(f"{len(todo)} runs to do, results in {args.out}")
    if args.dry_run:
        for i, (instance_set, method, n) in todo:
            print(i, " ".join(["python", "src/main.py"] + command(instance_set, method, n, args, None)[2:]))
        return
    signal.signal(signal.SIGTERM, signal.default_int_handler)  # like Ctrl-C
    pool = ThreadPoolExecutor(args.jobs)
    try:
        for job in [pool.submit(run, s, m, n, args) for _, (s, m, n) in todo]:
            job.result()
    except KeyboardInterrupt:
        stop.set()
        with lock:
            for proc in running:
                proc.kill()
        pool.shutdown(cancel_futures=True)
        sys.exit("interrupted: the runs in progress were killed and not stored, finished runs are kept")
    pool.shutdown()


if __name__ == "__main__":
    main()
