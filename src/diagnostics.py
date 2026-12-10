"""Diagnostics of a failed run: the solver call that raised, its model, and call statistics (see main.py, --diagnose)."""
import heapq
import os
import time
import traceback
from collections import deque
import global_vars

MASTER, LOWER_LEVEL, SCOOP, RCGP, SUBPROBLEM = 'master', 'lower level', 'scoop', 'RCGP', 'Gurobi subproblem'
CALLBACK = 'master solve, raised in callback code outside the solver calls (the times refer to the master solve)'
KINDS = (MASTER, LOWER_LEVEL, SCOOP, RCGP, SUBPROBLEM)
LONGEST_CALLS = 5     # number of longest calls per kind in the calls file
MASTER_LOG_CHUNKS = 200   # the end of the node-problem log that is kept


class Stats:
    # calls of one kind: count, total and maximal duration; with --diagnose also the longest calls (duration, node number)
    __slots__ = ('count', 'total', 'max', 'longest')

    def __init__(self):
        self.count, self.total, self.max, self.longest = 0, 0.0, 0.0, []

    def add(self, duration):
        self.count += 1
        self.total += duration
        self.max = max(self.max, duration)
        if global_vars.diagnose:
            entry = (duration, global_vars.current_node_number)
            if len(self.longest) < LONGEST_CALLS:
                heapq.heappush(self.longest, entry)
            elif duration > self.longest[0][0]:
                heapq.heapreplace(self.longest, entry)


class Log:
    # CPLEX results stream that keeps the output of the last solve only (reset before each solve)

    def __init__(self, max_chunks=None):
        self.max_chunks = max_chunks
        self.reset()

    def reset(self):
        self.chunks = deque(maxlen=self.max_chunks)

    def write(self, text):
        self.chunks.append(text)

    def flush(self):
        pass

    def text(self):
        return ''.join(self.chunks)


stats = {kind: Stats() for kind in KINDS}
logs = {}
failure = None      # the failing solver call (a dict)
first_call = None   # reference of the times in the report
callback = None     # weak reference to the lazy-constraint callback: its attributes hold the state of its last call


def capture_log(model, kind):
    # --diagnose only: keep the log of the last solve in memory
    if global_vars.diagnose:
        logs[kind] = Log(MASTER_LOG_CHUNKS if kind == MASTER else None)
        model.set_results_stream(logs[kind])


class solver_call:
    # `with solver_call(kind, model): model.solve()`: records the call; exceptions propagate unchanged
    __slots__ = ('kind', 'model', 'start')

    def __init__(self, kind, model):
        self.kind, self.model = kind, model

    def __enter__(self):
        global first_call
        if global_vars.diagnose and self.kind in logs:
            logs[self.kind].reset()
        self.start = time.time()
        if first_call is None:
            first_call = self.start

    def __exit__(self, exc_type, exc, traceback_):
        global failure
        end = time.time()
        stat = stats[self.kind]
        if exc_type is None:
            if failure is not None and failure['solver call'] == self.kind:
                failure = None   # the exception of an earlier call of this kind was handled by a retry
        elif self.kind != MASTER or failure is None:
            # the node problem is the outermost call: a failure recorded by an inner call stays
            kind = CALLBACK if self.kind == MASTER and global_vars.in_callback else self.kind
            failure = {'solver call': kind, 'model': self.model, 'duration': end - self.start, 'start': self.start - first_call,
                       'calls before': stat.count, 'max before': stat.max, 'node number': global_vars.current_node_number}
        stat.add(end - self.start)


CPXERR_SUBPROB_SOLVE = 3019
retries = {kind: [0, 0] for kind in KINDS}   # per kind: solves repeated after error 3019, of these on a reloaded model


def reload_model(model):
    # write and read back into the same object: drops the internal solver state
    import tempfile
    with tempfile.TemporaryDirectory() as folder:
        stem = os.path.join(folder, 'model')
        has_starts = model.MIP_starts.get_num() > 0
        model.write(stem + '.sav')
        if has_starts:
            model.MIP_starts.write(stem + '.mst')
        model.read(stem + '.sav')
        if has_starts:
            model.MIP_starts.read(stem + '.mst')


def solve_with_retry(kind, model):
    # CPLEX 22.2.0.0 sometimes raises error 3019 on a lower-level or scoop model that solves fine on its own:
    # repeat, the second time on a reloaded model
    import cplex
    for attempt in range(3):
        try:
            with solver_call(kind, model):
                model.solve()
            return
        except cplex.exceptions.CplexSolverError as e:
            if e.args[-1] != CPXERR_SUBPROB_SOLVE or attempt == 2:
                raise
            retries[kind][0] += 1
            global_vars.nr_cplex_retry_3019 += 1
            print('CPLEX error 3019 in a %s solve (node %s, %.1f s after the first solver call): solve repeated%s'
                  % (kind, global_vars.current_node_number, time.time() - first_call, ' on a reloaded model' if attempt == 1 else ''), flush=True)
            if attempt == 1:
                retries[kind][1] += 1
                global_vars.nr_cplex_retry_reloaded += 1
                reload_model(model)


def error_code(exception):
    import cplex
    import gurobipy
    if isinstance(exception, cplex.exceptions.CplexError):
        return 'CPLEX error code ' + str(exception.args[-1])
    if isinstance(exception, gurobipy.GurobiError):
        return 'Gurobi error code ' + str(exception.errno)
    return 'no solver error code'


def dump_model(model, stem):
    # writes the model exactly (.sav/.mps) and readable (.lp) with its parameters; returns the non-default ones
    import cplex
    if isinstance(model, cplex.Cplex):
        model.write(stem + '.sav')
        model.write(stem + '.lp')
        model.parameters.write_file(stem + '.prm')
        if model.MIP_starts.get_num() > 0:
            model.MIP_starts.write(stem + '.mst')
        return [str(p) + ' = ' + str(v) for p, v in model.parameters.get_changed()]
    model.write(stem + '.mps')
    model.write(stem + '.lp')
    model.write(stem + '.prm')
    with open(stem + '.prm') as prm:
        return [line.strip() for line in prm if line.strip() and not line.startswith('#')]


def dump_node(stem, node_model):
    # state of the last callback call (node bounds, cuts, node solution); also writes the node problem as <stem>_node.sav/.lp
    import json
    import cplex
    cb = callback()
    lb, ub = getattr(cb, 'node_lb', None), getattr(cb, 'node_ub', None)
    if lb is None:
        return 'no node data (no callback call so far)'
    cuts = [cb.cut_pool[i] for i in getattr(cb, 'node_data', ())]
    data = {'columns': 'x, y, x_bin, y_bin', 'cuts recorded (not in INGC runs)': not global_vars.use_only_INGCs,
            'node number (only with --diagnose)': global_vars.current_node_number,
            'depth': global_vars.current_node_depth, 'lb': lb.tolist(), 'ub': ub.tolist(), 'node_values': cb.node_values.tolist(),
            'x_j': cb.x_j.tolist(), 'y_j': cb.y_j.tolist(),
            'cuts': [{'id': c.id, 'kind': c.kind, 'ind': c.ind.tolist(), 'coef': c.coef.tolist(), 'rhs': float(c.rhs)} for c in cuts]}
    with open(stem + '_node.json', 'w') as out:
        json.dump(data, out)
    result = 'node data written to %s_node.json (%d cuts)' % (os.path.basename(stem), len(cuts))
    # the master model is changed in place (a copy of it makes CPLEX print errors at exit); the run is over
    node_model.variables.set_lower_bounds(list(enumerate(lb.tolist())))
    node_model.variables.set_upper_bounds(list(enumerate(ub.tolist())))
    for c in cuts:
        node_model.linear_constraints.add(lin_expr=[cplex.SparsePair(ind=c.ind.tolist(), val=c.coef.tolist())],
                                          senses='L' if c.kind == 'DC' else 'G', rhs=[float(c.rhs)], names=['cut_%d' % c.id])
    node_model.write(stem + '_node.sav')
    node_model.write(stem + '_node.lp')
    return result + '; node problem (master with these bounds and cuts) written to %s_node.sav/.lp' % os.path.basename(stem)


def report_text(exception, name, method, master_model):
    from result_analyzer import solver_versions
    lines = ['instance: ' + name, 'method: ' + method, 'solvers: ' + solver_versions(),
             'exception: ' + type(exception).__name__ + ': ' + ' '.join(str(exception).split()), error_code(exception)]
    if failure is None:
        lines.append('solver call: none recorded (the exception was raised outside the solver calls; see the traceback)')
    else:
        f = failure
        lines += ['solver call: ' + f['solver call'],
                  'duration of the failing call: %.3f s' % f['duration'],
                  'start of the failing call: %.1f s after the first solver call' % f['start'],
                  'calls of this kind before it: %d' % f['calls before'],
                  'largest duration of an earlier call of this kind: %.3f s' % f['max before']]
    try:
        nodes = master_model.solution.progress.get_num_nodes_processed()
    except Exception:
        nodes = 'unknown'
    lines += ['nodes processed: ' + str(nodes), 'depth of the last node solution handled: ' + str(global_vars.current_node_depth)]
    if global_vars.diagnose:
        lines.append('node number at the last callback: ' + str(global_vars.current_node_number))
    lines += ['', 'traceback:', ''.join(traceback.format_exception(type(exception), exception, exception.__traceback__))]
    for kind, log in logs.items():
        lines += ['CPLEX log of the last solve of the ' + kind + (' model (last %d chunks)' % MASTER_LOG_CHUNKS if kind == MASTER else '')
                  + ':', log.text(), '']
    return '\n'.join(lines)


def write_report(prefix, name, method, exception, master_model):
    # never raises: a failed report must not hide the original error
    global failure
    try:
        folder = prefix + '_errors'
        os.makedirs(folder, exist_ok=True)
        stem = os.path.join(folder, name + '_' + method)
        with open(stem + '_error.txt', 'w') as out:
            out.write(report_text(exception, name, method, master_model))
        if failure is not None:
            try:
                parameters = dump_model(failure['model'], stem + '_model')
                result = ['model written to ' + os.path.basename(stem) + '_model.*', 'non-default parameters of the model:'] + parameters
            except Exception:
                result = ['model dump failed:', traceback.format_exc()]
            if failure['solver call'] in (MASTER, CALLBACK):
                # the failing node is not known: the state of the last callback call is the closest one
                try:
                    result.append(dump_node(stem, failure['model']))
                except Exception:
                    result += ['node dump failed:', traceback.format_exc()]
            with open(stem + '_error.txt', 'a') as out:
                out.write('\n'.join([''] + result) + '\n')
    except Exception:
        traceback.print_exc()
    finally:
        failure = None   # no reference to the models when the interpreter exits (CPLEX prints errors otherwise)
        logs.clear()


def write_calls(directory, name, method):
    try:
        os.makedirs(directory, exist_ok=True)
        with open(os.path.join(directory, name + '_' + method + '_calls.txt'), 'w') as out:
            for kind in KINDS:
                s = stats[kind]
                out.write('%s: %d calls, total %.3f s, max %.3f s\n' % (kind, s.count, s.total, s.max))
                for duration, node in sorted(s.longest, reverse=True):
                    out.write('    %.3f s at node %s\n' % (duration, node))
                if retries[kind][0]:
                    out.write('    solves repeated after error 3019: %d, of these on a reloaded model: %d\n' % tuple(retries[kind]))
    except Exception:
        traceback.print_exc()
