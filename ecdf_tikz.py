"""ECDFs of runtimes, nodes, cuts and MIP gaps as pgfplots/TikZ files (used by make_report.py).

From the csv column 'status', optimal and infeasible count as solved and everything else as unsolved (+infinity), so a
curve ends at the fraction of the plotted instances that the method solved.
The including LaTeX document needs pgfplots and the lengths \\figwidth and \\figheight.
"""
import math

import numpy as np
import pandas as pd

SENTINEL = 1e10        # values >= SENTINEL are failure markers of the csv (9999999999999)
INFEASIBLE_OBJ = 1e17  # numeric objective >= 1e17: infeasible (old csvs without a status column)
SOLVED = ("optimal", "infeasible")
STATUSES = SOLVED + ("time_limit", "oom", "cplex_error", "gurobi_error", "crash")

# colour and line style per plotted method (INGC / BC-Best, DC+FR, DC+Scoop)
STYLES = [("FDAE61", "dashed"), ("D7191C", "dotted"), ("2C7BB6", "solid")]

# metric -> csv column, default x label, kind (time: linear axis, count: log axis, gap: linear or log)
METRICS = {
    "runtime": ("idealized_time", "idealized runtime [s]", "time"),
    "nodes": ("nodes", "number of nodes", "count"),
    "cuts": ("cuts", "number of cuts", "count"),
    "gaps": ("rel_mip_gap", r"gap [\%]", "gap"),
}
GAP_LOG_ABOVE = 100.0  # gaps in %: log axis if the largest gap exceeds this
GAP_LOG_XMIN = 0.01    # % ; left edge of a log gap axis (solved runs and gap 0 sit there)


def to_float(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(v) else v


def status_from_label(label):
    """Status from the objective label, for old csvs without a status column; any other failure is 'crash'."""
    v = to_float(label)
    if v is not None:
        return "infeasible" if abs(v) >= INFEASIBLE_OBJ else "optimal"
    low = str(label).lower()
    return next((s for key, s in (("infeasible", "infeasible"), ("time limit", "time_limit"), ("oom", "oom"))
                 if key in low), "crash")


def run_status(status, time, time_limit):
    """(status, note) of a run; a solved run without a valid time within the limit counts as time_limit."""
    if status not in STATUSES:
        return "crash", f"unknown status {status!r}, counted as crash"
    if status in SOLVED:
        t = to_float(time)
        if t is None or t >= SENTINEL or t > time_limit:
            return "time_limit", f"{status} with time {time}: counted as time_limit"
    return status, None


def feasibility_conflicts(runs):
    """Instances where one method is optimal (feasible) and another proves infeasibility."""
    status = runs.groupby("name").status.agg(set)
    return sorted(n for n, s in status.items() if "optimal" in s and "infeasible" in s)


def objective_mismatches(runs, instances, tol=1e-3):
    """(instance, spread) where methods with status 'optimal' differ by more than tol."""
    r = runs[(runs.status == "optimal") & runs.name.isin(instances)]
    obj = pd.to_numeric(r["objective value"], errors="coerce")
    spread = obj.groupby(r.name).agg(lambda s: s.max() - s.min())
    return sorted((n, v) for n, v in spread.items() if v > tol)


def metric_values(r, metric):
    """Finite values of one method on the plotted instances (r: its runs); unsolved runs are left out."""
    column, _, kind = METRICS[metric]
    x = pd.to_numeric(r[column], errors="coerce")
    if kind == "gap":
        # time-limit runs enter with their real gap, proofs of infeasibility with gap 0;
        # a bound >= 1e17 means no incumbent / no bound: the gap is a placeholder, not a gap
        real = r.status.isin(["optimal", "time_limit"])
        if "best_upper_bound" in r:
            real &= ~(pd.to_numeric(r["best_upper_bound"], errors="coerce").abs() >= INFEASIBLE_OBJ)
        x = (100 * x.clip(lower=0)).where(real).mask(r.status == "infeasible", 0.0)
    else:
        x = x.where(r.status.isin(SOLVED))
        if kind == "count":
            x = x.mask(x <= 0, 1.0)  # 0 becomes 1 on the log axis
    return x[x < SENTINEL].to_numpy()


def round_up_2_digits(x):
    e = 10 ** (math.floor(math.log10(x)) - 1)
    return math.ceil(x / e - 1e-12) * e


def ecdf_points(values, n, xmin, xmax):
    """Steps of the ECDF on [xmin, xmax] ('const plot mark left'); values below xmin sit at xmin."""
    v = np.maximum(np.sort(values), xmin)
    v = v[v <= xmax]
    pts = []
    if len(v):
        ux, cnt = np.unique(v, return_counts=True)
        pts = list(zip(ux, np.cumsum(cnt) / n))
    if not pts or pts[0][0] > xmin:
        pts.insert(0, (xmin, 0.0))
    if pts[-1][0] < xmax:
        pts.append((xmax, pts[-1][1]))
    return pts


def fmt(x):
    return f"{x:.6g}"


def linear_ticks(xmin, xmax, max_ticks=5):
    """Round ticks with the smallest step from 1/2/2.5/5 * 10^k giving at most max_ticks (7200: 2000, 4000, 6000)."""
    for e in range(-6, 12):
        for m in (1, 2, 2.5, 5):
            step = m * 10.0 ** e
            ks = range(math.ceil(xmin / step - 1e-9), math.floor(xmax / step + 1e-9) + 1)
            if 1 <= len(ks) <= max_ticks:
                return [round(k * step, 9) for k in ks]
    return []


def axis_options(kind, xlog, xmin, xmax, xlabel, ymax):
    """Lines of the pgfplots axis options."""
    out = ["axis on top,", "height=\\figheight,", "label style={font=\\footnotesize},",
           "legend cell align={left},", "legend columns=2,",
           "legend style={", "  font=\\tiny,", "  fill opacity=0.8,", "  draw opacity=1,", "  text opacity=1,",
           "  at={(0.5,1.08)},", "  anchor=south,", "  draw=lightgray204", "},",
           "legend image post style={scale=0.5, yshift=0.5ex},"]
    if xlog:
        out.append("log basis x={10},")
    out += ["tick align=outside,", "tick pos=left,", "width=\\figwidth,", "tick label style={font=\\scriptsize},",
            "x grid style={darkgray176},", f"xlabel={{{xlabel}}},", "xmajorgrids,",
            f"xmin={fmt(xmin)}, xmax={fmt(xmax)},"]
    if xlog:
        out.append("xmode=log,")
    out.append("xtick style={color=black},")
    if xlog:
        lo, hi = math.ceil(math.log10(xmin) - 1e-9), math.floor(math.log10(xmax) + 1e-9)
        ks = list(range(lo, hi + 1, 2 if hi - lo > 4 else 1))  # every second decade if there are many
        out += ["xtick={" + ",".join(fmt(10.0 ** k) for k in ks) + "},", "xticklabels={",
                ",\n".join(f"  \\(\\displaystyle {{10^{{{k}}}}}\\)" for k in ks), "},"]
    else:
        out.append("scaled x ticks=false,")
        if kind == "time":
            out += ["xtick={" + ",".join(f"{t:g}" for t in linear_ticks(xmin, xmax)) + "},",
                    "xticklabel style={", "    /pgf/number format/.cd,", "    fixed,", "    precision=0,",
                    "    1000 sep={}", "},"]
    out += ["y grid style={darkgray176},", "ylabel={fraction of instances},", "ymajorgrids,",
            f"ymin=0, ymax={fmt(ymax)},", "ytick style={color=black},",
            "yticklabel style={", "    /pgf/number format/.cd,", "    fixed,", "    fixed zerofill,", "    precision=1", "}"]
    return out


def write_ecdf(path, values, labels, n, metric, time_limit, xlabel=None, xlog=None, xmin=None):
    """One ECDF figure. values: finite metric values per method (metric_values); n: number of plotted
    instances; xlabel, xlog (None: by metric), xmin override the defaults. False if there is nothing to plot."""
    _, default_label, kind = METRICS[metric]
    allv = np.concatenate(values)
    if not len(allv):
        return False
    if xlog is None:
        xlog = kind == "count" or (kind == "gap" and allv.max() > GAP_LOG_ABOVE)
    if xmin is None:
        if kind == "time":
            xmin = 1.0
        elif kind == "gap":
            xmin = GAP_LOG_XMIN if xlog else 0.0
        else:
            xmin = 10.0 ** math.floor(math.log10(allv.min()))  # counts are >= 1
    top = 1.3 * allv.max() if kind == "count" else allv.max()
    xmax = float(time_limit) if kind == "time" else round_up_2_digits(top) if top > 0 else 1.0
    curves = [ecdf_points(v, n, xmin, xmax) for v in values]
    ymax = min(1.0, math.ceil(10 * max(c[-1][1] for c in curves) - 1e-9) / 10)

    out = [f"% ECDF of '{METRICS[metric][0]}' over {n} instances; unsolved runs count as +infinity, "
           "proven infeasibility counts as solved.", "\\begin{tikzpicture}", "", "\\definecolor{darkgray176}{RGB}{176,176,176}",
           "\\definecolor{lightgray204}{RGB}{204,204,204}"]
    out += [f"\\definecolor{{ecdfcolor{chr(97 + k)}}}{{HTML}}{{{c}}}" for k, (c, _) in enumerate(STYLES)]
    out += ["", "\\begin{axis}["] + axis_options(kind, xlog, xmin, xmax, xlabel or default_label, ymax) + ["]"]
    for k, (label, pts) in enumerate(zip(labels, curves)):
        out += [f"\\addplot [ultra thick, ecdfcolor{chr(97 + k)}, const plot mark left, {STYLES[k][1]}]", "table {%"]
        out += [f"{fmt(x)} {fmt(y)}" for x, y in pts]
        out += ["};", f"\\addlegendentry{{{label}}}"]
    out += ["\\end{axis}", "", "\\end{tikzpicture}", ""]
    with open(path, "w") as f:
        f.write("\n".join(out))
    return True
