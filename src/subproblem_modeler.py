"""Problem data for the callbacks and the persistent models of the lower level, the scoop problem, the RCGP and the subproblems."""
import numpy as np
import time
import cplex
from collections import OrderedDict
import global_vars
from diagnostics import capture_log, LOWER_LEVEL, SCOOP
from binary_expansion import Binary_Expansion
from gurobi_subproblem_model import Gurobi_Subproblem_Model


def get_data(self):
    self.x_len = self.packed_data[0]
    self.y_len = self.packed_data[1]
    self.x_bounds = self.packed_data[2]
    self.y_bounds = np.array(self.packed_data[3])
    self.number_of_x_binaries = self.packed_data[4]
    self.number_of_y_binaries = self.packed_data[5]

    self.a_len = self.packed_data[6]
    self.b_len = self.packed_data[7]

    self.c_x = np.array(self.packed_data[8])
    self.c_y = np.array(self.packed_data[9])
    self.d_y = np.array(self.packed_data[10])

    self.Q_obj = np.array(self.packed_data[11])
    self.Q_cnstr = np.array(self.packed_data[12])
    self.A = np.array(self.packed_data[13])
    self.B = np.array(self.packed_data[14])
    self.C = np.array(self.packed_data[15])
    self.D = np.array(self.packed_data[16])

    self.a = np.array(self.packed_data[17])
    self.b = np.array(self.packed_data[18])

    # column indices of the node model (order x, y, x_bin, y_bin as in node_builder.py)
    self.x_idx = np.arange(self.x_len)
    self.y_idx = np.arange(self.x_len, self.x_len + self.y_len)
    n_x_bin = int(sum(self.number_of_x_binaries))
    n_y_bin = int(sum(self.number_of_y_binaries))
    self.x_bin_idx = np.arange(self.x_len + self.y_len, self.x_len + self.y_len + n_x_bin)
    self.y_bin_idx = np.arange(self.x_len + self.y_len + n_x_bin, self.x_len + self.y_len + n_x_bin + n_y_bin)
    self.number_of_columns = self.x_len + self.y_len + n_x_bin + n_y_bin

    # columns of the INGC: a variable with bounds [0, 1] enters with itself, every other variable with its binary expansion
    bounds = np.vstack([np.array(self.x_bounds, dtype=float).reshape(-1, 2), self.y_bounds.astype(float).reshape(-1, 2)])
    self.is_01 = (bounds[:, 0] == 0) & (bounds[:, 1] == 1)
    n_bits_of = np.array(list(self.number_of_x_binaries) + list(self.number_of_y_binaries), dtype=int)
    bit_owner = np.repeat(np.arange(self.x_len + self.y_len), n_bits_of)
    self.ingc_01_cols = np.flatnonzero(self.is_01)
    self.ingc_bit_cols = np.concatenate([self.x_bin_idx, self.y_bin_idx])[~self.is_01[bit_owner]]
    self.x_expansion = Binary_Expansion(self.number_of_x_binaries)
    self.y_expansion = Binary_Expansion(self.number_of_y_binaries)

    # the lower-level row with the quadratic term (first or last row) and the other lower-level rows
    self.quad_row = 0 if global_vars.first_cnstr_quad else self.b_len - 1
    self.lin_rows = [i for i in range(self.b_len) if i != self.quad_row]
    self.has_quad_cnstr = self.b_len >= 1 and (global_vars.quad_ll_cnstr or not global_vars.first_cnstr_quad)
    self.Q_obj_sym = 0.5 * (self.Q_obj + self.Q_obj.T)
    # f(y) = d^T y + 0.5 y^T Q y takes values in 1/2 Z at integer points if d and Q are integral
    self.ll_objective_half_integral = bool(np.all(np.mod(self.d_y, 1) == 0) and np.all(np.mod(self.Q_obj, 1) == 0))


def ll_objective(self, y):
    # lower-level objective f(y) = d^T y + 0.5 y^T Q y
    return float(self.d_y @ y + 0.5 * (y @ self.Q_obj @ y))


def quad_triplets(cols, Q):
    # 0.5 y^T Q y as cplex triplets (i >= j)
    ind1, ind2, val = [], [], []
    n = len(cols)
    for i in range(n):
        for j in range(i + 1):
            q = 0.5 * Q[i][i] if i == j else 0.5 * (Q[i][j] + Q[j][i])
            if q != 0:
                ind1.append(int(cols[i]))
                ind2.append(int(cols[j]))
                val.append(float(q))
    return cplex.SparseTriple(ind1=ind1, ind2=ind2, val=val)


def sparse_pair(cols, coefs):
    coefs = np.asarray(coefs, dtype=float)
    nz = np.flatnonzero(coefs)
    return cplex.SparsePair(ind=[int(cols[k]) for k in nz], val=coefs[nz].tolist())


def new_cplex_model():
    m = cplex.Cplex()
    m.set_results_stream(None)
    m.set_log_stream(None)
    m.set_warning_stream(None)
    m.parameters.parallel.set(1)
    m.parameters.threads.set(1)
    return m


################ LOWER LEVEL #######################
# One persistent cplex model of the x-parameterized lower level: x_j only enters right-hand sides. The quadratic row
# (D y)_q + 0.5 y^T P y - r <= 0 has an auxiliary variable r fixed to b_q - (C x_j)_q through its bounds.

def set_LL_parameters(self):
    self.ll = new_cplex_model()
    capture_log(self.ll, LOWER_LEVEL)
    # exact lower level: f takes values in 1/2 Z at integer points if d and Q are integral, so any gap < 0.5 proves optimality
    self.ll.parameters.mip.tolerances.mipgap.set(0.0)
    self.ll.parameters.mip.tolerances.absmipgap.set(global_vars.LL_ABSMIPGAP_HALF_INTEGRAL if self.ll_objective_half_integral else 0.0)


def add_LL_vars(self):
    y_bounds = np.array(self.y_bounds, dtype=float).reshape(-1, 2)
    self.ll.variables.add(lb=y_bounds[:, 0].tolist(), ub=y_bounds[:, 1].tolist(), types='I' * self.y_len,
                          names=["y_ll_" + str(i) for i in range(self.y_len)])
    self.y_ll = list(range(self.y_len))
    if self.has_quad_cnstr:
        self.r_ll = self.y_len
        self.ll.variables.add(lb=[0.0], ub=[0.0], types='C', names=["r_ll"])


def add_LL_lin_constrs(self):
    # linear rows (D y)_i <= b_i - (C x_j)_i, right-hand side set before every solve
    self.ll_lin_rows = self.lin_rows if self.has_quad_cnstr else list(range(self.b_len))
    self.ll.linear_constraints.add(lin_expr=[sparse_pair(self.y_ll, self.D[i]) for i in self.ll_lin_rows],
                                   senses='L' * len(self.ll_lin_rows), rhs=[0.0] * len(self.ll_lin_rows),
                                   names=["ll_lin_cnstr" + str(i) for i in self.ll_lin_rows])
    if self.has_quad_cnstr:
        lin = sparse_pair(self.y_ll, self.D[self.quad_row])
        lin = cplex.SparsePair(ind=lin.ind + [self.r_ll], val=lin.val + [-1.0])
        self.ll.quadratic_constraints.add(lin_expr=lin, quad_expr=quad_triplets(self.y_ll, self.Q_cnstr), sense='L', rhs=0.0,
                                          name="ll_quad_cnstr")


def add_LL_obj(self):
    self.ll.objective.set_sense(self.ll.objective.sense.minimize)
    self.ll.objective.set_linear([(self.y_ll[i], float(self.d_y[i])) for i in range(self.y_len)])
    self.ll.objective.set_quadratic_coefficients([(self.y_ll[i], self.y_ll[j], float(self.Q_obj_sym[i, j]))
                                                  for i in range(self.y_len) for j in range(i, self.y_len) if self.Q_obj_sym[i, j] != 0])


def build_lower_level(self):
    ll_model_start_time = time.time()
    set_LL_parameters(self)
    add_LL_vars(self)
    add_LL_lin_constrs(self)
    add_LL_obj(self)
    # Phi(x) and an optimal response, cached by the integer vector x (LRU)
    self.ll_cache = OrderedDict()
    global_vars.ll_model_time = time.time() - ll_model_start_time


################ SCOOP PROBLEM #############################################
# The scoop problem as one persistent cplex model in y_hat = y_j + Delta y (integer, with the y bounds), s >= 0 and t:
#     t <= s_i,  (D y_hat)_i + s_(i+1) <= b_i - (C x_j)_i  (linear lower-level rows),
#     (D y_hat)_q + 0.5 y_hat^T P y_hat + s_(q+1) - r_q <= 0  (quadratic lower-level row, r_q = b_q - (C x_j)_q fixed by bounds),
#     d^T y_hat + 0.5 y_hat^T Q y_hat + s_0 - r_0 <= 0  (objective row, r_0 = f(x_j, y_j) fixed by bounds),
# maximize t.

def set_scoop_parameters(self):
    self.scoop = new_cplex_model()
    capture_log(self.scoop, SCOOP)


def add_scoop_vars(self):
    y_bounds = np.array(self.y_bounds, dtype=float).reshape(-1, 2)
    self.y_scoop = list(range(self.y_len))
    self.scoop.variables.add(lb=y_bounds[:, 0].tolist(), ub=y_bounds[:, 1].tolist(), types='I' * self.y_len,
                             names=["y_hat_" + str(i) for i in range(self.y_len)])
    self.s = list(range(self.y_len, self.y_len + self.b_len + 1))
    self.scoop.variables.add(lb=[0.0] * (self.b_len + 1), ub=[cplex.infinity] * (self.b_len + 1), types='C' * (self.b_len + 1),
                             names=["s_" + str(i) for i in range(self.b_len + 1)])
    nxt = self.y_len + self.b_len + 1
    self.t = nxt
    self.scoop.variables.add(lb=[-cplex.infinity], ub=[cplex.infinity], types='C', names=['t'])
    nxt += 1
    self.r_obj_scoop = nxt
    self.scoop.variables.add(lb=[0.0], ub=[0.0], types='C', names=['r_0'])
    nxt += 1
    if self.has_quad_cnstr:
        self.r_quad_scoop = nxt
        self.scoop.variables.add(lb=[0.0], ub=[0.0], types='C', names=['r_q'])


def add_scoop_lin_constrs(self):
    self.scoop.linear_constraints.add(lin_expr=[cplex.SparsePair(ind=[self.t, self.s[i]], val=[1.0, -1.0]) for i in range(self.b_len + 1)],
                                      senses='L' * (self.b_len + 1), rhs=[0.0] * (self.b_len + 1))
    # linear lower-level rows with slack s_(i+1); the right-hand side b_i - (C x_j)_i is set before every solve
    self.scoop_lin_rows = self.lin_rows if self.has_quad_cnstr else list(range(self.b_len))
    self.scoop_first_lin_row = self.scoop.linear_constraints.get_num()
    rows = []
    for i in self.scoop_lin_rows:
        row = sparse_pair(self.y_scoop, self.D[i])
        rows.append(cplex.SparsePair(ind=row.ind + [self.s[i + 1]], val=row.val + [1.0]))
    self.scoop.linear_constraints.add(lin_expr=rows, senses='L' * len(rows), rhs=[0.0] * len(rows),
                                      names=["scoop_lin_cnstr" + str(i) for i in self.scoop_lin_rows])
    if self.has_quad_cnstr:
        row = sparse_pair(self.y_scoop, self.D[self.quad_row])
        row = cplex.SparsePair(ind=row.ind + [self.s[self.quad_row + 1], self.r_quad_scoop], val=row.val + [1.0, -1.0])
        self.scoop.quadratic_constraints.add(lin_expr=row, quad_expr=quad_triplets(self.y_scoop, self.Q_cnstr), sense='L', rhs=0.0,
                                             name="scoop_quad_cnstr")
    # objective row: f(x_j, y_hat) - f(x_j, y_j) + s_0 <= 0
    row = sparse_pair(self.y_scoop, self.d_y)
    row = cplex.SparsePair(ind=row.ind + [self.s[0], self.r_obj_scoop], val=row.val + [1.0, -1.0])
    quad = quad_triplets(self.y_scoop, self.Q_obj)
    if len(quad.ind1) > 0:
        self.scoop.quadratic_constraints.add(lin_expr=row, quad_expr=quad, sense='L', rhs=0.0, name="scoop_quad_obj_cnstr")
    else:
        self.scoop.linear_constraints.add(lin_expr=[row], senses='L', rhs=[0.0], names=["scoop_obj_cnstr"])


def add_scoop_obj(self):
    self.scoop.objective.set_sense(self.scoop.objective.sense.maximize)
    self.scoop.objective.set_linear(self.t, 1.0)


def build_scoop_problem(self):
    scoop_model_start_time = time.time()
    set_scoop_parameters(self)
    add_scoop_vars(self)
    add_scoop_lin_constrs(self)
    add_scoop_obj(self)
    # scoop solutions cached by (x_j, y_j) (LRU)
    self.scoop_cache = OrderedDict()
    global_vars.scoop_model_time = time.time() - scoop_model_start_time


############## RCGP #######################################################
# The relaxed cut-generating problem as an LP: alpha = alpha+ - alpha-, beta = beta+ - beta-, tau = tau+ - tau-, all parts >= 0
# with sum <= 1 (the 1-norm ball),
#     max alpha^T x_j + beta^T y_j - tau  s.t.  alpha^T x' + beta^T y' - tau <= 0 for all (x', y') in Z.
# One model for the whole run; only the rows of new points of Z are added (see cut_generating_problem.py).

def build_cut_generating_problem(self):
    cgp_model_start_time = time.time()
    self.plane = new_cplex_model()
    self.plane.parameters.advance.set(0)   # solve from scratch
    n = self.x_len + self.y_len + 1
    # columns: [alpha+, beta+, tau+] (0..n-1) and [alpha-, beta-, tau-] (n..2n-1)
    self.plane.variables.add(lb=[0.0] * (2 * n), ub=[1.0] * (2 * n), names=["plus_" + str(i) for i in range(n)] + ["minus_" + str(i) for i in range(n)])
    self.plane.linear_constraints.add(lin_expr=[cplex.SparsePair(ind=list(range(2 * n)), val=[1.0] * (2 * n))], senses='L', rhs=[1.0],
                                      names=["norm"])
    self.plane.objective.set_sense(self.plane.objective.sense.maximize)
    self.plane_n = n
    self.plane_rows_added = 0
    global_vars.cgp_model_time += time.time() - cgp_model_start_time


############## CVPs #######################################################
# The subproblems (11)/(12) are solved with one Gurobi model for the whole run (gurobi_subproblem_model.py).

def build_CVP_model(self):
    cvp_model_start_time = time.time()
    self.cvp_model = Gurobi_Subproblem_Model(self)
    global_vars.cvp_model_time = time.time() - cvp_model_start_time
