"""Gurobi model of the subproblems (11)/(12) of the cut-generating problem, built once and updated for every node."""
import numpy as np
import scipy.sparse as sp
# Gurobi, since CPLEX cannot handle nonconvex quadratically constrained problems
import gurobipy as gp
from gurobipy import GRB, LinExpr
import global_vars
from binary_expansion import Binary_Expansion
from gurobi_callback_for_CVPs import check_callback
from diagnostics import solver_call, SUBPROBLEM

# outcome of one subproblem solve
POINT = 'point'            # a feasible (x, y) with alpha x + beta y - tau >= EPS_PLANE: it violates the hyperplane
VALID = 'valid'            # proof that no feasible point has alpha x + beta y - tau >= EPS_PLANE
INFEASIBLE = 'infeasible'  # proof that the subproblem is infeasible
TIME_LIMIT = 'time_limit'  # the global time limit was reached
FAILED = 'failed'          # any other status: no proof either way


class Gurobi_Subproblem_Model:
    # Columns: (x, y) and the binaries of the general-integer variables (two's complement as in the node model; a variable
    # with bounds [0, 1] is its own binary, a fixed variable needs none).
    # Rows: HPR (upper-level rows, lower-level rows) and the binary expansion; the cuts of the ancestors of the node
    # (synchronised once per DC computation); and, for subproblem i only, the INGC on the node solution and the
    # disjunct row D_i(y_hat), added before and removed after the solve.

    def __init__(self, cb):
        self.x_len, self.y_len, self.b_len = cb.x_len, cb.y_len, cb.b_len
        self.n = self.x_len + self.y_len
        self.m = gp.Model()
        self.m.Params.LogToConsole = 0
        self.m.Params.OutputFlag = 0
        self.m.Params.Threads = 1

        bounds = np.vstack([np.array(cb.x_bounds, dtype=float).reshape(-1, 2), np.array(cb.y_bounds, dtype=float).reshape(-1, 2)])
        self.global_lb, self.global_ub = bounds[:, 0], bounds[:, 1]
        self.xy = self.m.addMVar(self.n, vtype=GRB.INTEGER, lb=self.global_lb, ub=self.global_ub, name='xy')
        self.xy_list = self.xy.tolist()

        # binary expansion of the general integers only
        nbits = np.array(list(cb.number_of_x_binaries) + list(cb.number_of_y_binaries), dtype=int)
        self.is_01 = (self.global_lb == 0) & (self.global_ub == 1)
        self.is_fixed = self.global_lb == self.global_ub
        self.expanded = np.flatnonzero(~(self.is_01 | self.is_fixed))
        self.expansion = Binary_Expansion(nbits[self.expanded])
        self.n_bits = int(nbits[self.expanded].sum())
        self.bits = self.m.addMVar(self.n_bits, vtype=GRB.BINARY, name='bin') if self.n_bits > 0 else None
        self.var_list = self.xy_list + (self.bits.tolist() if self.n_bits > 0 else [])

        # map of the binaries of the node model (bit p of all variables, x first) to this model: bit = variable (or constant)
        self.first_master_bit = np.concatenate([[0], np.cumsum(nbits)])[:-1]
        n_master_bits = int(nbits.sum())
        self.master_bit_var = np.full(n_master_bits, -1, dtype=int)
        self.master_bit_const = np.zeros(n_master_bits)
        first_bit = self.n + np.concatenate([[0], np.cumsum(nbits[self.expanded])])[:-1]
        self.bit_master_pos = np.zeros(self.n_bits, dtype=int)
        for k, v in enumerate(self.expanded):
            self.master_bit_var[self.first_master_bit[v]:self.first_master_bit[v] + nbits[v]] = first_bit[k] + np.arange(nbits[v])
            self.bit_master_pos[first_bit[k] - self.n:first_bit[k] - self.n + nbits[v]] = self.first_master_bit[v] + np.arange(nbits[v])
        for v in np.flatnonzero(self.is_01):
            self.master_bit_var[self.first_master_bit[v]] = v   # bit 0 = the variable itself, the sign bit is 0
        for v in np.flatnonzero(self.is_fixed):
            self.master_bit_const[self.first_master_bit[v]:self.first_master_bit[v] + nbits[v]] = Binary_Expansion([nbits[v]]).bits([self.global_lb[v]])

        # HPR constraints: upper-level rows, linear lower-level rows, quadratic lower-level row
        if cb.a_len > 0:
            self.m.addMConstr(sp.csr_matrix(np.hstack([cb.A, cb.B])), self.xy, '<', np.asarray(cb.a, dtype=float))
        CD = np.hstack([cb.C, cb.D])
        lin_rows = cb.lin_rows
        if lin_rows:
            self.m.addMConstr(sp.csr_matrix(CD[lin_rows]), self.xy, '<', np.asarray(cb.b, dtype=float)[lin_rows])
        if cb.b_len >= 1:
            q = cb.quad_row
            if cb.has_quad_cnstr:
                y_vars = self.xy_list[self.x_len:]
                self.m.addMQConstr(0.5 * np.asarray(cb.Q_cnstr, dtype=float), CD[q], '<', float(cb.b[q]), y_vars, y_vars, self.xy_list)
            else:
                self.m.addMConstr(sp.csr_matrix(CD[[q]]), self.xy, '<', np.asarray(cb.b, dtype=float)[[q]])

        # binary expansion x_i = - 2^(n-1) b_(n-1) + sum_k 2^k b_k
        if len(self.expanded) > 0:
            rows, cols, vals = [], [], []
            for k, v in enumerate(self.expanded):
                rows.append(k)
                cols.append(v)
                vals.append(1.0)
                w = self.expansion.weight[first_bit[k] - self.n:first_bit[k] - self.n + nbits[v]]
                rows += [k] * nbits[v]
                cols += list(range(first_bit[k], first_bit[k] + nbits[v]))
                vals += (-w).tolist()
            E = sp.csr_matrix((vals, (rows, cols)), shape=(len(self.expanded), len(self.var_list)))
            self.m.addMConstr(E, self.var_list, '=', np.zeros(len(self.expanded)))

        # disjunct rows, built once; only their right-hand sides depend on y_hat
        y_vars = self.xy_list[self.x_len:]
        x_vars = self.xy_list[:self.x_len]
        Q_obj = np.asarray(cb.Q_obj, dtype=float)
        nz = np.nonzero(Q_obj)
        y_Q_obj_y = gp.QuadExpr()
        y_Q_obj_y.addTerms(Q_obj[nz].tolist(), [y_vars[i] for i in nz[0]], [y_vars[j] for j in nz[1]])
        # D_0: f(x, y) <= f(x, y_hat), written as - 0.5 y^T Q y - d^T y >= - f(y_hat)
        self.D0_expr = -0.5 * y_Q_obj_y - LinExpr(np.asarray(cb.d_y, dtype=float).tolist(), y_vars)
        # D_i (i = r + 1 for lower-level row r): g_r(x, y_hat) >= 0, i.e. (C x)_r >= b_r - (D y_hat)_r [- 0.5 y_hat^T P y_hat]
        self.D_lin = [LinExpr(np.asarray(cb.C[r], dtype=float).tolist(), x_vars) for r in range(self.b_len)]
        self.C, self.D, self.b = np.asarray(cb.C, dtype=float), np.asarray(cb.D, dtype=float), np.asarray(cb.b, dtype=float)
        self.d_y, self.Q_obj, self.Q_cnstr = np.asarray(cb.d_y, dtype=float), Q_obj, np.asarray(cb.Q_cnstr, dtype=float)
        self.quad_row, self.has_quad_cnstr = cb.quad_row, cb.has_quad_cnstr

        self.installed_cuts = {}   # cut id -> Constr
        self.coef = np.zeros(self.n)
        self.tau = 0.0
        self.m.update()

    def set_bounds(self, lb, ub):
        # Theta: bounds of the node (lb, ub: bounds of all columns x, y, x_bin, y_bin of the node model)
        xy_lb, xy_ub = np.array(lb[:self.n], dtype=float), np.array(ub[:self.n], dtype=float)
        v01 = np.flatnonzero(self.is_01)
        pos = self.n + self.first_master_bit[v01]
        xy_lb[v01] = np.maximum(xy_lb[v01], lb[pos])
        xy_ub[v01] = np.minimum(xy_ub[v01], ub[pos])
        self.xy.LB = xy_lb
        self.xy.UB = xy_ub
        if self.n_bits > 0:
            self.bits.LB = lb[self.n + self.bit_master_pos]
            self.bits.UB = ub[self.n + self.bit_master_pos]

    def ingc_expr(self, cols, coefs, first_bin_col):
        # sum_k coefs_k * v_k over node-model columns as (linear expression, constant) in this model;
        # a column below first_bin_col is a variable x_i / y_i, any other column is a bit
        cols = np.asarray(cols, dtype=int)
        coefs = np.asarray(coefs, dtype=float)
        is_var = cols < first_bin_col
        p = cols[~is_var] - first_bin_col
        var = self.master_bit_var[p]
        mask = var >= 0
        constant = float(coefs[~is_var] @ self.master_bit_const[p])
        terms = coefs[is_var].tolist() + coefs[~is_var][mask].tolist()
        variables = [self.xy_list[c] for c in cols[is_var]] + [self.var_list[i] for i in var[mask]]
        return LinExpr(terms, variables), constant

    def set_node_solution(self, x_j, y_j):
        # INGC excluding the node solution: sum over the binaries (and [0,1] variables) with value 0 of b + sum with value 1 of (1 - b) >= 1
        v = np.concatenate([x_j, y_j])
        v01 = np.flatnonzero(self.is_01)
        targets = np.concatenate([np.rint(v[v01]), self.expansion.bits(v[self.expanded]) if self.n_bits > 0 else []])
        var_idx = np.concatenate([v01, self.n + np.arange(self.n_bits)]).astype(int)
        self.node_ingc_expr = LinExpr(np.where(targets == 0, 1.0, -1.0).tolist(), [self.var_list[i] for i in var_idx])
        self.node_ingc_rhs = 1.0 - float(np.sum(targets == 1))

    def set_disjuncts(self, y_hat):
        f_hat = float(self.d_y @ y_hat + 0.5 * (y_hat @ self.Q_obj @ y_hat))
        self.D_rhs = [-f_hat]
        for r in range(self.b_len):
            rhs = self.b[r] - self.D[r] @ y_hat
            if self.has_quad_cnstr and r == self.quad_row:
                rhs -= 0.5 * (y_hat @ self.Q_cnstr @ y_hat)
            self.D_rhs.append(float(rhs))

    def set_objective(self, alpha, beta, tau):
        self.coef = np.concatenate([np.asarray(alpha, dtype=float), np.asarray(beta, dtype=float)])
        self.tau = float(tau)
        self.m.setMObjective(None, self.coef, -self.tau, None, None, self.xy, GRB.MAXIMIZE)
        self.m.reset(1)   # discard the previous solution information

    def solve_subproblem(self, i, use_ingc, cutoff_mode, use_callback, time_limit, cutoff):
        # cutoff_mode: subproblem i is known to be feasible; Gurobi then only looks for points with value > cutoff.
        # Returns (outcome, point, value); for VALID, value bounds the largest value alpha z - tau of the feasible points
        # (0 after a cutoff or a non-positive bound), which determines the right-hand-side shift of the DC.
        added = []
        if use_ingc:
            added.append(self.m.addLConstr(self.node_ingc_expr, GRB.GREATER_EQUAL, self.node_ingc_rhs))
        if i >= 1:
            added.append(self.m.addLConstr(self.D_lin[i - 1], GRB.GREATER_EQUAL, self.D_rhs[i]))
        if i == 0:
            added.append(self.m.addQConstr(self.D0_expr, GRB.GREATER_EQUAL, self.D_rhs[0]))
        self.m.Params.Cutoff = cutoff if cutoff_mode else -GRB.INFINITY
        self.m.Params.TimeLimit = max(0.0, time_limit)
        self.m._terminated = None
        with solver_call(SUBPROBLEM, self.m):
            if use_callback:
                self.m.optimize(check_callback)
            else:
                self.m.optimize()
        outcome, point, value = self.classify(cutoff_mode)
        for constr in added:
            self.m.remove(constr)
        return outcome, point, value

    def classify(self, cutoff_mode):
        status = self.m.Status
        point, value = None, None
        if self.m.SolCount > 0 and status in (GRB.OPTIMAL, GRB.INTERRUPTED):
            # subproblem solutions are integer points: stored rounded; the point violates the hyperplane if its value or
            # Gurobi's objective value (at the unrounded solution) is >= EPS_PLANE
            point = np.rint(self.xy.X)
            value = max(float(self.coef @ point - self.tau), float(self.m.ObjVal))
        if status == GRB.OPTIMAL:
            return (POINT if value >= global_vars.EPS_PLANE else VALID), point, value
        if status == GRB.INFEASIBLE or status == GRB.INF_OR_UNBD:
            # bounded model, hence infeasible; with the cutoff: no point with value > cutoff
            return (VALID, None, 0.0) if cutoff_mode else (INFEASIBLE, None, None)
        if status == GRB.CUTOFF and cutoff_mode:
            return VALID, None, 0.0
        if status == GRB.INTERRUPTED:
            if self.m._terminated == 'bound':   # non-positive upper bound at an incumbent: feasible and valid
                return VALID, point, 0.0
            return FAILED, None, None
        if status == GRB.TIME_LIMIT:
            return TIME_LIMIT, None, None
        return FAILED, None, None
