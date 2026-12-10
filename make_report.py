"""Figures, tables and facts of the numerical results, from the result csvs of the experiments.

  python make_report.py [--results results] [--out report] [--time-limit 7200]

Reads <results>/<instance set>_<method>.csv (written by run_experiments.py) and writes into <out>:
  figures/*.tikz  ECDFs of the paper (pgfplots; ecdf_tikz.py)
  tables/*.tex    the tables of the paper, with the same layout
  summary.txt     the numbers quoted in the text, failed runs, warnings and consistency checks
  instances_excluded.txt  every excluded instance with its reason (set, name, reason)
  missing_runs.txt        runs that were never executed (set, method, name)
  report.tex      all figures and tables as in the paper (and report.pdf, if pdflatex is installed)
Table 'Instanz_Infos' (sizes of the unmodified benchmark instances) is not reproduced.

The outcome of a run is the csv column 'status' (derived from 'objective value' for old csvs, with a
warning). optimal and infeasible (proof of infeasibility) count as solved, everything else as unsolved.
A missing csv or row counts as an unsolved run (with a warning). Which instances are presented is
decided in select_instances. Medians are exact; min/max/median of a method are taken over the
non-trivial instances it solves.
"""
import argparse
import os
import shutil
import subprocess

import numpy as np
import pandas as pd

import ecdf_tikz as ecdf
import experiment_config

METHODS = experiment_config.METHODS
DC_METHODS = ["DC_FR", "DC_Scoop"]
BC_SET, BC_METHOD = next(iter(experiment_config.EXTERNAL.items()))
MAIN_SETS = list(experiment_config.EXPERIMENTS["main"])
QUICK_TEST = False  # time limit other than 7200 s: read the <set>_<method>_quick_test.csv files
NAME = {"INGC": "INGC", "DC_FR": "DC+FR", "DC_Scoop": "DC+Scoop", BC_METHOD: BC_METHOD}
SET_NAME = {"QBMKP": r"\textsf{QBMKP}", "QBMKP_50_50": r"\textsf{QBMKP\_50/50}", "Denegre": r"\textsf{Denegre}",
            "XU": r"\textsf{XU}"}
PAIRS = [("DC_FR", "INGC"), ("DC_Scoop", "INGC"), ("DC_FR", "DC_Scoop")]
NUMERIC = ["time", "idealized_time", "nodes", "DCs", "useless DCs", "INGCs", "Nr_total_CVPs", "Nodes_pruned",
           "total_nr_iter_adversarial", "ll_model_time", "ll_modify_time", "ll_solve_time", "scoop_model_time",
           "scoop_modify_time", "scoop_solve_time", "cgp_model_time", "cgp_solve_time", "cvp_model_time",
           "cvp_modify_time", "idealized_time_CVPs", "rel_mip_gap", "best_upper_bound", "peak_memory_mb",
           "nr_cplex_retry_3019", "nr_cplex_retry_reloaded", "nr_cplex_presolve_off_1217"]
SOLVED = ecdf.SOLVED
messages = []  # warnings and notes, also written to summary.txt
missing_runs = []  # (instance set, method, instance) of runs that were never executed


def warn(text):
    messages.append(text)
    print("WARNING", text)


# ------------------------------------------------------------------ reading the results
def complete(d, names, method, tag, time_limit):
    """Runs of one method on all instances, with status and cuts; instances without a row are 'missing'."""
    d = d.drop_duplicates("name", keep="last").set_index("name")
    missing = [n for n in names if n not in d.index]
    if "status" not in d.columns and len(d):
        warn(f"{tag}: no status column, status derived from the objective value")
        d["status"] = [ecdf.status_from_label(o) for o in d["objective value"]]
    d = d.reindex(names).reindex(columns=["objective value", "status"] + NUMERIC)
    d[NUMERIC] = d[NUMERIC].apply(pd.to_numeric, errors="coerce")
    d["cuts"] = d["DCs"].fillna(0) + d["INGCs"].fillna(0)
    results = [("missing", None) if n in missing else ecdf.run_status(st, t, time_limit)
               for n, st, t in zip(names, d["status"], d["time"])]
    d["status"] = [st for st, _ in results]
    notes = [f"{n}: {note}" for n, (_, note) in zip(names, results) if note]
    if missing:
        warn(f"{tag}: {len(missing)} of {len(names)} runs missing (counted as unsolved, see missing_runs.txt)")
        missing_runs.extend((tag.split("/")[0], method, n) for n in missing)
    if notes:
        warn(f"{tag}: {len(notes)} odd rows, e.g. {notes[0]}")
    d["method"] = method
    return d.rename_axis("name").reset_index()


def read_csv(path, instance_set):
    """A result csv; the instance names of QBMKP_50_50 carry the suffix _50_50 there, which is removed."""
    d = pd.read_csv(path, sep=";")
    if experiment_config.SETS[instance_set]["fifty"]:
        d["name"] = d.name.str.replace("_50_50$", "", regex=True)
    return d


def read_runs(results, instance_set, method, time_limit):
    path = os.path.join(results, experiment_config.csv_name(instance_set, method, QUICK_TEST))
    if os.path.exists(path):
        d = read_csv(path, instance_set)
    else:
        d = pd.DataFrame({"name": []})  # every run counts as missing
    return complete(d, experiment_config.instances(instance_set), method, f"{instance_set}/{method}", time_limit)


def read_bc_best(path, names, time_limit):
    """Raw output of BC-Best (Gaar et al.): one STAT row per instance, converted to our columns."""
    raw = pd.read_csv(path)
    raw = raw[raw.fullname.notna() & (raw.STAH != "STAH")].drop_duplicates("filename", keep="last")
    rows = []
    for _, r in raw.iterrows():
        # cplexStat: 1 optimal, 3 infeasible, 0/11/13 time limit or abort, >= 50 numerical error
        status = {1: "optimal", 3: "infeasible", 0: "time_limit", 11: "time_limit", 13: "time_limit"}.get(int(r.cplexStat), "crash")
        cuts = r.nRootDC + r.nIntegerDC + r.nFracDC
        rows.append({"name": r.filename, "status": status, "objective value": r.incumbentObjCplex, "time": r.runtimeCplex,
                     "idealized_time": r.runtimeCplex, "nodes": r.nBBnodes, "DCs": cuts, "INGCs": 0})
    columns = ["name", "status", "objective value", "time", "idealized_time", "nodes", "DCs", "INGCs"]
    return complete(pd.DataFrame(rows, columns=columns), names, BC_METHOD, f"{BC_SET}/{BC_METHOD}", time_limit)


def bc_best_path(results):
    """BC-Best is not run by run_experiments.py: use results/ if the file is there, else the shipped one."""
    name = experiment_config.csv_name(BC_SET, BC_METHOD)
    for folder in (results, os.path.join(experiment_config.ROOT, "results_paper")):
        if os.path.exists(os.path.join(folder, name)):
            return os.path.join(folder, name)
    return os.path.join(results, name)


# ------------------------------------------------------------------ classification of instances
def pivot(runs, column):
    return runs.pivot(index="name", columns="method", values=column)


def select_instances(runs, methods):
    """Which instances of a set are presented (the same for all its figures and tables).

    Only trivial instances are excluded, with a reason: all methods solve it in < 1 s, or both DC methods solve it
    without a DC and without pruning a node. The others are 'solvable' if a method solves them, else 'timelimit'
    (also if runs failed or are missing).
    Returns a DataFrame indexed by instance with the columns cls (trivial, solvable, timelimit) and reason."""
    solved = pivot(runs, "status")[methods].isin(SOLVED)
    fast = (solved & (pivot(runs, "time")[methods] < 1)).all(axis=1)
    dc = [m for m in methods if m in DC_METHODS]
    nocut = (solved[dc] & (pivot(runs, "DCs")[dc] == 0) & (pivot(runs, "Nodes_pruned")[dc] == 0)).all(axis=1)
    cls = pd.Series("timelimit", index=solved.index)
    cls[solved.any(axis=1)] = "solvable"
    cls[fast | nocut] = "trivial"
    reason = pd.Series("", index=solved.index)
    reason[fast] = "all methods solve it in < 1 s"
    reason[nocut] = "the DC methods solve it without a disjunctive cut and without pruning a node"
    reason[fast & nocut] = "all methods solve it in < 1 s, and the DC methods solve it without a DC and without pruning"
    return pd.DataFrame({"cls": cls, "reason": reason})


def presented(sel):
    return list(sel.index[sel.cls != "trivial"])


# ------------------------------------------------------------------ figures
def sub(runs, method, instances):
    return runs[runs.method == method].set_index("name").loc[instances]


def figure(path, runs, methods, kept, metric, time_limit, **options):
    values = [ecdf.metric_values(sub(runs, m, kept), metric) for m in methods]
    labels = [r"\textsf{%s}" % NAME[m] for m in methods]
    if kept and ecdf.write_ecdf(path, values, labels, len(kept), metric, time_limit, **options):
        print("wrote", path)
    else:
        warn(f"{path}: no instance or no solved run, figure skipped")


# ------------------------------------------------------------------ tables
def num(x, dec=0):
    return "--" if pd.isna(x) else r"\largenum{%.*f}" % (dec, x)


def count(x):
    """A count or its exact median (a median of integers is whole or ends in .5)."""
    return num(x, 0 if pd.isna(x) or x == int(x) else 1)


def stats(s):
    return s.min(), s.max(), s.median()


def with_midrules(blocks):
    lines = []
    for i, block in enumerate(blocks):
        lines += (["      \\midrule"] if i else []) + block
    return lines


def write_table(path, caption, head, rows, spec, resize=True):
    box = ["  \\resizebox{\\columnwidth}{!}{%"] if resize else []
    lines = ["\\begin{table}[ht]", f"  \\caption{{{caption}}}", "  \\centering"] + box
    lines += [f"    \\begin{{tabular}}{{{spec}}}", "      \\toprule"] + head + ["      \\midrule"] + rows
    lines += ["      \\bottomrule", "    \\end{tabular}"] + (["  }"] if resize else []) + ["\\end{table}", ""]
    with open(path, "w") as f:
        f.write("\n".join(lines))
    print("wrote", path)


def pct_cell(n, total):
    p = 100 * n / total
    return r"%d %s(%.1f\,\%%)" % (n, r"\hphantom{0}" if p < 10 else "", p)


def method_rows(label, make_cells, methods, own_line=False):
    """One row per method; the first row carries the \\multirow label of the instance set."""
    rows = []
    sep = "\n      " if own_line else " "
    for i, m in enumerate(methods):
        prefix = f"\\multirow{{2}}{{*}}{{{label}}}{sep}& " if i == 0 else "& "
        rows.append("      " + prefix + r"\textsf{%s} & " % NAME[m] + make_cells(m) + r" \\")
    return rows


def table_used_sets(path, info):
    rows = []
    for s, d in info.items():
        cls, total = d["sel"].cls, len(d["sel"])
        cells = [pct_cell((cls == c).sum(), total) for c in ("solvable", "timelimit", "trivial")]
        rows.append(f"    {SET_NAME[s]} & " + " & ".join(cells) + f" & {total} \\\\")
    write_table(path, "Classification of the instances (solvable, time limit, trivial).",
                ["      & Solvable & Time limit & Trivial & $\\sum$ \\\\"], rows, "l r r r r", resize=False)


def table_runtime_nodes_cuts(path_rt, path_cuts, info):
    rt, cuts = [], []
    for s, d in info.items():
        solved = d["solved"]

        def rt_cells(m):
            x = solved[m]
            t, nd = stats(x.idealized_time), stats(x.nodes)
            pct = 100 * len(x) / len(d["names"])
            return " & ".join([num(pct, 1)] + [num(v, 1) for v in t] + [count(v) for v in nd])

        def cut_cells(m):
            x = solved[m]
            return " & ".join(count(v) for c in ("DCs", "INGCs", "Nr_total_CVPs") for v in stats(x[c]))
        rt.append(method_rows(SET_NAME[s], rt_cells, METHODS))
        cuts.append(method_rows(SET_NAME[s], cut_cells, METHODS))
    head = ["      & & & \\multicolumn{3}{c}{Idealized runtime in s} & \\multicolumn{3}{c}{Nodes} \\\\",
            "      \\cmidrule(r){4-6}", "      \\cmidrule(r){7-9}",
            "      & Method & \\% solved & Min & Max & Median & Min & Max & Median \\\\"]
    write_table(path_rt, "Runtime and nodes per instance class for the non-trivial instances solved by the "
                "respective method.", head, with_midrules(rt), "l l r r r r r r r")
    head = ["      & & \\multicolumn{3}{c}{DCs} & \\multicolumn{3}{c}{INGCs} & \\multicolumn{3}{c}{Subproblems} \\\\",
            "      \\cmidrule(r){3-5}", "      \\cmidrule(r){6-8}", "      \\cmidrule(r){9-11}",
            "      & Method & Min & Max & Median & Min & Max & Median & Min & Max & Median \\\\"]
    write_table(path_cuts, "Number of cuts and subproblems per instance class for the non-trivial instances solved "
                "by the respective method.", head, with_midrules(cuts), "l l r r r r r r r r r")


def step_statistics(x, has_scoop):
    """Median shares of the idealized runtime (in %) spent in the steps of Algorithm 1, and per-cut statistics."""
    t = x.idealized_time
    ll = x.ll_model_time + x.ll_modify_time + x.ll_solve_time
    scoop = x.scoop_model_time + x.scoop_modify_time + x.scoop_solve_time
    cgp = x.cgp_model_time + x.cgp_solve_time
    cvp = x.cvp_model_time + x.cvp_modify_time + x.idealized_time_CVPs
    node = ll + scoop + cgp + cvp  # raw timers
    if not has_scoop:
        scoop = 0 * scoop  # DC+FR has no scoop problem
    share = [100 * v / t for v in (ll, scoop, cgp, cvp, node)]
    per_cut = np.maximum(x.DCs + x["useless DCs"] + x.Nodes_pruned, 1)
    branched = x[x.nodes >= 1]
    return ([v.median() for v in share], (100 * branched.Nodes_pruned / branched.nodes).median(),
            (x.Nr_total_CVPs / per_cut).median(), (x.total_nr_iter_adversarial / per_cut).median())


def tables_statistics(path1, path2, info):
    rows1, rows2 = [], []
    for s, d in info.items():
        res = {m: step_statistics(d["solved"][m], m == "DC_Scoop") for m in DC_METHODS}
        pct = lambda v: r"%.2f\,\%%" % v
        shares = lambda m: " & ".join(pct(v) for v in res[m][0])
        indicators = lambda m: f"{pct(res[m][1])} & {res[m][2]:.1f} & {res[m][3]:.1f}"
        rows1.append(method_rows(SET_NAME[s], shares, DC_METHODS, own_line=True))
        rows2.append(method_rows(SET_NAME[s], indicators, DC_METHODS, own_line=True))
    head = ["      & & \\multicolumn{5}{c}{Median percentages of the idealized runtime spent for the} \\\\",
            "      \\cmidrule(r){3-7}",
            "      & & Lower level & Scoop problem & Cut-generating problem & Subproblems & "
            "\\makecell{Entire node\\\\processing} \\\\"]
    write_table(path1, "Medians of the per-instance percentages of the idealized runtime spent in the operations of "
                "Algorithm 1.", head, with_midrules(rows1), "l l r r r r r")
    head = ["      & & \\makecell{Percentage of\\\\nodes pruned} & \\makecell{Median of the average\\\\number of "
            "subproblems per cut} & \\makecell{Median of the average\\\\number of iterations\\\\to compute one cut} \\\\"]
    write_table(path2, "Median values for performance indicators of Algorithm 1.", head, with_midrules(rows2), "l l r r r")


def depth_counts(depth, names):
    """Cuts per depth range 0-10, 11-20, 21-30, 31-40, 41-50, > 50 summed over the instances `names`."""
    d = depth[depth.name.isin(names)]
    cols = [c for c in d.columns if c not in ("name", "Nr DCs")]
    level = pd.Series([1001 if c.startswith(">") else int(c) for c in cols], index=cols)  # '> 1000'
    edges = [(0, 10), (11, 20), (21, 30), (31, 40), (41, 50), (51, 10**4)]
    counts = [int(d[level.index[(level >= lo) & (level <= hi)]].sum().sum()) for lo, hi in edges]
    return counts, int((d[cols].sum(axis=1) != d["Nr DCs"]).sum()), len(d)


def table_depth(path, results, info):
    rows = []
    for s, d in info.items():
        solved = d["solved"]["DC_Scoop"].name
        file = os.path.join(results, experiment_config.csv_name(s, "DC_Scoop", QUICK_TEST).replace(".csv", "_DC_depth_list.csv"))
        if not os.path.exists(file):
            warn(f"{file} not found, depth table incomplete")
            counts = [np.nan] * 6
        else:
            counts, bad, found = depth_counts(read_csv(file, s), set(solved))
            if found != len(solved) or bad:
                warn(f"{s}: depth list has {found} of {len(solved)} rows, {bad} rows with a sum differing from 'Nr DCs'")
        total = np.nansum(counts)
        d["depth_counts"] = counts
        cells = " & ".join(num(c) for c in counts) + f" & {num(total)}"
        share = " & ".join((r"%.2f\,\%%" % (100 * c / total)) if total else "--" for c in counts) + " & "
        rows.append([f"      \\multirow{{2}}{{*}}{{{SET_NAME[s]}}}", f"      & Number of cuts & {cells} \\\\",
                     f"      & In percent & {share} \\\\"])
    head = ["      & & \\multicolumn{6}{c}{Depth of the branch-and-bound tree} & \\\\", "      \\cmidrule(r){3-8}",
            "      & & 0--10 & 11--20 & 21--30 & 31--40 & 41--50 & $>50$ & $\\Sigma$ \\\\"]
    write_table(path, "Number of disjunctive cuts of DC+Scoop per depth range of the branch-and-bound tree, summed over "
                "the instances solved by DC+Scoop.", head, with_midrules(rows), "l l r r r r r r r")


def table_infeasible(path, runs, infeasible):
    """Table 'infeasible': the runs of each method that prove the instances of `infeasible` infeasible."""
    x = runs[runs.name.isin(infeasible)]
    rows = []
    for m in METHODS:
        s = x[(x.method == m) & (x.status == "infeasible")]
        cuts = s.INGCs if m == "INGC" else s.DCs
        t, c = stats(s.idealized_time), stats(cuts)
        cells = [num(len(s)), num((s.nodes == 0).sum()), num(t[0], 2), num(t[1], 2), num(t[2], 2),
                 count(c[0]), count(c[1]), count(c[2])]
        rows.append("      " + r"\textsf{%s} & " % NAME[m] + " & ".join(cells) + r" \\")
    head = ["      & & & \\multicolumn{3}{c}{Idealized runtime in s} & \\multicolumn{3}{c}{INGCs or DCs} \\\\",
            "      \\cmidrule(r){4-6}", "      \\cmidrule(r){7-9}",
            "      Method & \\makecell{Proven\\\\infeasible} & \\makecell{At root\\\\node} & Min & Max & Median & "
            "Min & Max & Median \\\\"]
    write_table(path, f"Runs that prove the {len(infeasible)} infeasible instances of \\textsf{{QBMKP}} infeasible, per "
                "method.", head, rows, "l r r r r r r r r")


# ------------------------------------------------------------------ summary.txt
def finite(runs, method, names, column):
    """Column of a method on the instances; +inf where the run is unsolved."""
    r = sub(runs, method, names)
    return r[column].where(r.status.isin(SOLVED), np.inf)


def pairwise_lines(runs, names, indent="  "):
    lines = []
    for a, b in PAIRS:
        sa, sb = (sub(runs, m, names).status.isin(SOLVED) for m in (a, b))
        lines.append(f"{indent}{NAME[a]} vs {NAME[b]}: both solve {(sa & sb).sum()}, only {NAME[a]} {(sa & ~sb).sum()}, "
                     f"only {NAME[b]} {(~sa & sb).sum()}")
        for metric, column in (("runtime", "idealized_time"), ("nodes", "nodes")):
            xa, xb = finite(runs, a, names, column), finite(runs, b, names, column)
            both = np.isfinite(xa) & np.isfinite(xb)
            lines.append(f"{indent}  {metric:8s} {NAME[a]} better on {(xa < xb).sum()}, worse on "
                         f"{(xa > xb).sum()}; both solve {both.sum()}: better on {(xa < xb)[both].sum()}, worse on "
                         f"{(xa > xb)[both].sum()}")
    return lines


def solved_line(runs, names):
    return ", ".join(f"{NAME[m]} {sub(runs, m, names).status.isin(SOLVED).sum()}" for m in METHODS)


def gap_lines(runs, names):
    out = []
    for m in METHODS:
        r = sub(runs, m, names)
        r = r[~r.status.isin(SOLVED)]
        g = ecdf.metric_values(r, "gaps")
        out.append(f"{NAME[m]}: {len(g)} of {len(r)} unsolved runs report a gap, median {np.median(g) if len(g) else np.nan:.0f} %")
    return "  gap at termination: " + "; ".join(out)


def infeasible_lines(runs, runs_5050, infeasible):
    """Facts on the QBMKP instances that at least one method proves infeasible."""
    if not infeasible:
        return ["  no instance proven infeasible"]
    x = runs[runs.name.isin(infeasible)]
    L = [f"  {len(infeasible)} instances proven infeasible by at least one method"]
    for m in METHODS:
        s = x[(x.method == m) & (x.status == "infeasible")]
        root = s[s.nodes == 0]
        L.append(f"  {NAME[m]}: {len(s)} proofs, {len(root)} at the root, of which {((root.DCs == 0) & (root.Nr_total_CVPs == 2)).sum()} "
                 f"without DC and with 2 subproblems; cuts {s.INGCs.min() if m == 'INGC' else s.DCs.min():.0f} to "
                 f"{s.INGCs.max() if m == 'INGC' else s.DCs.max():.0f}")
    st = pivot(x, "status")
    all3 = list(st.index[(st[METHODS] == "infeasible").all(axis=1)])
    t = {m: finite(runs, m, all3, "idealized_time") for m in METHODS}
    slow = t["DC_Scoop"] >= t["INGC"]
    nodes = pd.concat([finite(runs, m, list(slow.index[slow]), "nodes") for m in DC_METHODS])
    L.append(f"  proven by all three: {len(all3)}; DC+FR faster than INGC on {(t['DC_FR'] < t['INGC']).sum()}, DC+Scoop on "
             f"{(t['DC_Scoop'] < t['INGC']).sum()}; on the {slow.sum()} others both DC methods need {nodes.min():.0f} to "
             f"{nodes.max():.0f} nodes")
    if runs_5050 is not None:
        r = runs_5050[runs_5050.name.isin(infeasible)]
        st = pivot(r, "status")
        solution = (st == "optimal").any(axis=1)
        proof = ~solution & (st == "infeasible").any(axis=1)
        at_root = r[r.status.isin(SOLVED) & (r.nodes == 0)]
        L.append(f"  the same instances in QBMKP_50/50: {solution.sum()} solved with a solution, {proof.sum()} proven "
                 f"infeasible, {(~solution & ~proof).sum()} unresolved; solved at the root node by a method: "
                 f"{at_root.name.nunique()} instances ({', '.join(f'{NAME[m]} {k}' for m, k in at_root.method.value_counts().items())})")
    return L


def bc_lines(runs, kept, methods):
    L = [f"  {len(kept)} non-trivial instances",
         f"  solved: {', '.join(f'{NAME[m]} {sub(runs, m, kept).status.isin(SOLVED).sum()}' for m in methods)}"]
    st = pivot(runs, "status")
    L.append(f"  {(st[BC_METHOD] == 'missing').sum()} instances without a BC-Best result (counted as unsolved)")
    bc, sc = sub(runs, BC_METHOD, kept), sub(runs, "DC_Scoop", kept)
    only = bc.status.isin(SOLVED) & ~sc.status.isin(SOLVED)
    L.append(f"  BC-Best solves {only.sum()} instances that DC+Scoop does not, {(only & (bc.cuts <= 100)).sum()} of them "
             "with at most 100 cuts")
    return L


def failure_lines(runs_by_set):
    """Runs that failed (oom, cplex_error, gurobi_error, crash) per set and method."""
    L = []
    for s, runs in runs_by_set.items():
        for m, r in runs.groupby("method", sort=False):
            c = r.status.value_counts()
            failed = [f"{k} {c[k]}" for k in ("oom", "cplex_error", "gurobi_error", "crash") if k in c]
            if failed:
                L.append(f"  {s} {NAME[m]}: {', '.join(failed)}")
    return L or ["  none"]


def memory_lines(runs_by_set, limit_mb=8192):
    """Peak memory of the runs that recorded it (column peak_memory_mb; runs killed by the system have no row): per set and method."""
    L = []
    for s, runs in runs_by_set.items():
        for m, r in runs.groupby("method", sort=False):
            mem = r.peak_memory_mb.dropna()
            if len(mem):
                L.append(f"  {s} {NAME[m]}: {len(mem)} runs, maximum {mem.max():.0f} MB, {(mem <= limit_mb).sum()} of them up to {limit_mb // 1024} GB")
    return L or ["  not recorded in these results"]


CPLEX_COUNTERS = [("nr_cplex_retry_3019", "solves repeated after CPLEX error 3019"),
                  ("nr_cplex_retry_reloaded", "of these on a reloaded model"),
                  ("nr_cplex_presolve_off_1217", "scoop problems solved again without presolve after CPLEX error 1217")]


def cplex_counter_lines(runs_by_set):
    """Totals over all runs of the counters of the CPLEX workarounds; nothing if no csv has these columns (older results)."""
    runs = pd.concat(runs_by_set.values(), ignore_index=True)
    if all(runs[c].notna().sum() == 0 for c, _ in CPLEX_COUNTERS):
        return []
    n = runs[CPLEX_COUNTERS[0][0]].notna().sum()
    return ["", f"CPLEX workarounds (total over the {n} runs that recorded them)"] + [f"  {text}: {runs[c].sum():.0f}" for c, text in CPLEX_COUNTERS]


def write_excluded(path, sels):
    """instances_excluded.txt: one line per excluded instance; returns the counts per reason."""
    counts = {}
    with open(path, "w") as f:
        f.write("# set, name, reason (tab separated)\n")
        for s, sel in sels.items():
            for n, reason in sel.reason[sel.cls == "trivial"].items():
                f.write(f"{s}\t{n}\t{reason}\n")
                counts[(s, reason)] = counts.get((s, reason), 0) + 1
    print("wrote", path)
    return counts


def write_missing(path):
    with open(path, "w") as f:
        f.write("# set, method, name (tab separated)\n")
        f.writelines(f"{s}\t{m}\t{n}\n" for s, m, n in missing_runs)
    print("wrote", path)


def write_summary(path, results, time_limit, info, bc, excluded, checks):
    L = [f"Results: {results}; time limit {time_limit} s. Table 'Instanz_Infos' is not reproduced (needs the original instances).",
         "", "Classification (Table 'Used_Sets_Info')"]
    for s, d in info.items():
        c = d["sel"].cls.value_counts()
        L.append(f"  {s}: {len(d['sel'])} instances, trivial {c.get('trivial', 0)}, solvable {c.get('solvable', 0)}, "
                 f"time limit {c.get('timelimit', 0)}")
    L += ["", "Excluded instances (the trivial ones; listed in instances_excluded.txt)"]
    L += [f"  {s}: {n} because {reason}" for (s, reason), n in excluded.items()] or ["  none"]
    L += ["", "Failed runs"] + failure_lines({**{s: d["runs"] for s, d in info.items()}, **({BC_SET: bc["runs"]} if bc else {})})
    L += [f"  runs missing: {len(missing_runs)} (missing_runs.txt)"]
    L += ["", "Peak memory of the runs"] + memory_lines({**{s: d["runs"] for s, d in info.items()}, **({BC_SET: bc["runs"]} if bc else {})})
    L += cplex_counter_lines({**{s: d["runs"] for s, d in info.items()}, **({BC_SET: bc["runs"]} if bc else {})})
    for s, d in info.items():
        names = d["names"]
        L += ["", f"{s}: {len(names)} non-trivial instances", f"  solved: {solved_line(d['runs'], names)}"]
        if s != "XU":  # no win counts for the easy set
            L += pairwise_lines(d["runs"], names) + [gap_lines(d["runs"], names)]
        if s == "QBMKP":
            rest = [n for n in names if n not in set(d["infeasible"])]
            L += [f"  without the {len(d['infeasible'])} instances proven infeasible ({len(rest)} remain): "
                  f"solved: {solved_line(d['runs'], rest)}"] + pairwise_lines(d["runs"], rest, "    ")
            L += infeasible_lines(d["runs"], info["QBMKP_50_50"]["runs"] if "QBMKP_50_50" in info else None, d["infeasible"])
    L += ["", "DC+Scoop cuts by depth of the tree (share up to depth 30 / up to 40 / from 31)"]
    for s, d in info.items():
        c = np.array(d["depth_counts"], float)
        L.append(f"  {s}: " + (f"{100 * c[:3].sum() / c.sum():.1f} % / {100 * c[:4].sum() / c.sum():.1f} % / {100 * c[3:].sum() / c.sum():.1f} %"
                                 if c.sum() else "no cuts"))
    L += ["", f"Comparison with {BC_METHOD} ({BC_SET})"]
    if bc:
        L += bc_lines(bc["runs"], bc["names"], [BC_METHOD] + DC_METHODS)
    L += ["", "Checks" if checks or messages else "Checks: nothing to report"] + [f"  {c}" for c in checks + messages]
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")
    print("wrote", path)


# ------------------------------------------------------------------ report.tex
FIGURE = r"""\begin{figure}[ht]
  \centering
  \setlength{\figwidth}{%(fw)s\textwidth}
  \setlength{\figheight}{%(fh)s\textwidth}
%(panels)s
  \caption{%(caption)s}
\end{figure}
"""
PANEL = r"""  \begin{minipage}[b]{%(w)s\textwidth}
    \centering
    \input{figures/%(file)s.tikz}
  \end{minipage}%%"""
PREAMBLE = r"""\documentclass{article}
\usepackage[margin=2.5cm]{geometry}
\usepackage{amsmath,booktabs,multirow,makecell,graphicx,siunitx,pgfplots}
\pgfplotsset{compat=1.18}
\newlength{\figwidth}\newlength{\figheight}
\newcommand{\largenum}[1]{\num[group-separator = {\thinspace}, group-minimum-digits=4]{#1}}
\begin{document}
"""


OUT = ""  # folder of report.tex (set by write_report_tex)


def figure_block(files, caption):
    if not all(os.path.exists(os.path.join(OUT, "figures", f + ".tikz")) for f in files):
        return ""  # figures of a partial study that were not produced are left out
    three = len(files) == 3
    panels = [PANEL % dict(w="0.33" if three else "0.49", file=f) for f in files]
    return FIGURE % dict(fw="0.32" if three else "0.48", fh="0.27" if three else "0.38",
                         panels="\n".join(panels).rstrip("%"), caption=caption)


def table_input(*names):
    return "".join("\\input{tables/%s.tex}\n" % n for n in names if os.path.exists(os.path.join(OUT, "tables", n + ".tex")))


def write_report_tex(path, info, n_infeasible, bc_n, bc_n_all_solved, with_bc):
    global OUT
    OUT = os.path.dirname(path)
    ecdf3 = ("idealized_runtimes", "nodes", "gaps")
    parts = [PREAMBLE, table_input("Used_Sets_Info")]
    for s in MAIN_SETS:
        name = SET_NAME[s]
        files = [f"{s}_{k}" for k in (ecdf3 if s != "XU" else ecdf3[:2])]
        which = "w.r.t.\\ idealized runtime (left), processed nodes (middle), and relative MIP gap at termination (right)."
        if s == "XU":
            which = "w.r.t.\\ idealized runtime (left) and processed nodes (right)."
        parts.append(figure_block(files, f"ECDFs for the non-trivial instances of {name} {which}"))
        if s == "QBMKP":
            parts.append(figure_block(["QBMKP_INFEASIBLE_idealized_runtimes_logx", "QBMKP_INFEASIBLE_nodes"],
                                      f"ECDFs for the {n_infeasible} instances of {name} that at least one method proves "
                                      "infeasible w.r.t.\\ runtime (left; idealized for DC+FR and DC+Scoop) and node counts "
                                      "(right)."))
            parts += [table_input("infeasible", "runtime_nodes", "cuts"), "\\clearpage\n"]
    parts += [table_input("statistics_DC_Scoop", "statistics_DC_Scoop_Part2", "depth_of_cuts"), "\\clearpage\n"]
    if with_bc:
        parts.append(figure_block(["BC_best_idealized_runtimes", "BC_best_nodes"],
                                  f"ECDFs for the {bc_n} non-trivial \\textsf{{QBMKP}} instances without quadratic "
                                  "constraint w.r.t.\\ runtime (left; idealized for DC+FR and DC+Scoop) and node counts (right)."))
        parts.append(figure_block(["BC_best_cuts", "BC_best_cuts_all_solved"],
                                  f"ECDFs for the number of cuts on the {bc_n} non-trivial instances (left) and on the "
                                  f"{bc_n_all_solved} that all three methods solve (right)."))
    parts.append("\\end{document}\n")
    with open(path, "w") as f:
        f.write("\n".join(parts))
    print("wrote", path)


def compile_report(out):
    if not shutil.which("pdflatex"):
        return
    r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "report.tex"], cwd=out,
                       capture_output=True, text=True, timeout=300)
    if r.returncode == 0:
        print("wrote", os.path.join(out, "report.pdf"))
    else:
        warn(f"pdflatex failed, see {os.path.join(out, 'report.log')}")


# ------------------------------------------------------------------ main
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", default=os.path.join(experiment_config.ROOT, "results"), help="folder of the result csvs")
    parser.add_argument("--out", default=os.path.join(experiment_config.ROOT, "report"), help="output folder")
    parser.add_argument("--time-limit", type=float, default=7200, help="seconds of the runs (paper: 7200; any other value reads the *_quick_test.csv files)")
    args = parser.parse_args()
    tl = args.time_limit
    global QUICK_TEST
    QUICK_TEST = tl != 7200
    fig_dir, tab_dir = os.path.join(args.out, "figures"), os.path.join(args.out, "tables")
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(tab_dir, exist_ok=True)
    fig = lambda name: os.path.join(fig_dir, name + ".tikz")
    tab = lambda name: os.path.join(tab_dir, name + ".tex")
    checks, sels = [], {}

    info = {}
    for s in MAIN_SETS:
        runs = pd.concat([read_runs(args.results, s, m, tl) for m in METHODS], ignore_index=True)
        sel = sels[s] = select_instances(runs, METHODS)
        names = presented(sel)
        nt = runs[runs.name.isin(names)]
        solved = {m: nt[(nt.method == m) & nt.status.isin(SOLVED)] for m in METHODS}  # runs the tables are based on
        status = pivot(nt, "status")
        info[s] = dict(runs=runs, sel=sel, names=names, solved=solved,
                       infeasible=list(status.index[(status[METHODS] == "infeasible").any(axis=1)]))
        kinds = [("idealized_runtimes", "runtime"), ("nodes", "nodes")] + ([("gaps", "gaps")] if s != "XU" else [])
        for suffix, metric in kinds:
            figure(fig(f"{s}_{suffix}"), runs, METHODS, names, metric, tl)
        checks += [f"{s}: feasibility conflict (solution and infeasibility proof) on {n}" for n in ecdf.feasibility_conflicts(runs)]
        checks += [f"{s}: objective values differ by {v:.6g} on {n}" for n, v in ecdf.objective_mismatches(runs, names)]

    # the instances of QBMKP that at least one method proves infeasible
    q = info["QBMKP"]
    figure(fig("QBMKP_INFEASIBLE_idealized_runtimes_logx"), q["runs"], METHODS, q["infeasible"], "runtime", tl, xlog=True, xmin=0.01)
    figure(fig("QBMKP_INFEASIBLE_nodes"), q["runs"], METHODS, q["infeasible"], "nodes", tl)

    table_used_sets(tab("Used_Sets_Info"), info)
    table_infeasible(tab("infeasible"), q["runs"], q["infeasible"])
    table_runtime_nodes_cuts(tab("runtime_nodes"), tab("cuts"), info)
    tables_statistics(tab("statistics_DC_Scoop"), tab("statistics_DC_Scoop_Part2"), info)
    table_depth(tab("depth_of_cuts"), args.results, info)

    bc, n_all = None, 0
    path = bc_best_path(args.results)
    if os.path.exists(path):
        bc_methods = [BC_METHOD] + DC_METHODS
        runs = pd.concat([read_bc_best(path, experiment_config.instances(BC_SET), tl)] +
                         [read_runs(args.results, BC_SET, m, tl) for m in DC_METHODS], ignore_index=True)
        sel = sels[BC_SET] = select_instances(runs, bc_methods)
        names = presented(sel)
        bc = dict(runs=runs, names=names)
        for suffix, metric, options in (("idealized_runtimes", "runtime", dict(xlabel="runtime [s]")),
                                        ("nodes", "nodes", {}), ("cuts", "cuts", {})):
            figure(fig(f"BC_best_{suffix}"), runs, bc_methods, names, metric, tl, **options)
        solved_by_all = pivot(runs, "status")[bc_methods].isin(SOLVED).all(axis=1)  # panel of the instances all methods solve
        all_solved = [n for n in names if solved_by_all[n]]
        n_all = len(all_solved)
        figure(fig("BC_best_cuts_all_solved"), runs, bc_methods, all_solved, "cuts", tl)
        checks += [f"{BC_SET}: feasibility conflict on {n}" for n in ecdf.feasibility_conflicts(runs)]
        checks += [f"{BC_SET}: objective values differ by {v:.6g} on {n}" for n, v in ecdf.objective_mismatches(runs, names)]
    else:
        warn(f"{path} not found: BC-Best figures skipped")

    excluded = write_excluded(os.path.join(args.out, "instances_excluded.txt"), sels)
    write_missing(os.path.join(args.out, "missing_runs.txt"))
    write_summary(os.path.join(args.out, "summary.txt"), args.results, tl, info, bc, excluded, checks)
    write_report_tex(os.path.join(args.out, "report.tex"), info, len(q["infeasible"]), len(bc["names"]) if bc else 0, n_all,
                     bc is not None)
    compile_report(args.out)


if __name__ == "__main__":
    main()
