"""Builds the CPLEX model of the node problem (HPR with binary expansions of x and y) for the branch-and-cut."""
import numpy as np
import cplex
import global_vars
from binary_expansion import Binary_Expansion

# columns: x_i, y_i, x_bin_i_k, y_bin_i_k; rows: upper-level rows, lower-level rows (one of them quadratic), binary expansions


class Node_Builder:

    def __init__(self, packed_data):
        self.m = cplex.Cplex()
        self.m.set_results_stream(None)
        self.m.set_log_stream(None)
        self.m.set_warning_stream(None)

        # depth-first search
        self.m.parameters.mip.strategy.nodeselect.set(0)
        self.m.parameters.preprocessing.presolve.set(0)
        self.m.parameters.mip.strategy.heuristiceffort.set(0)

        self.m.parameters.parallel.set(1)
        self.m.parameters.threads.set(1)

        self.m.parameters.timelimit.set(global_vars.time_limit)

        self.packed_data = packed_data
        self.x_len = self.packed_data[0]
        self.y_len = self.packed_data[1]
        self.a_len = self.packed_data[6]
        self.b_len = self.packed_data[7]

        self.x_bounds = np.array(self.packed_data[2], dtype=float).reshape(-1, 2)
        self.y_bounds = np.array(self.packed_data[3], dtype=float).reshape(-1, 2)

        self.number_of_x_binaries = self.packed_data[4]
        self.number_of_y_binaries = self.packed_data[5]

        self.c_x = np.array(self.packed_data[8])
        self.c_y = np.array(self.packed_data[9])
        self.Q_cnstr = self.packed_data[12]

        self.A = self.packed_data[13]
        self.B = self.packed_data[14]
        self.C = self.packed_data[15]
        self.D = self.packed_data[16]

        self.a = np.array(self.packed_data[17])
        self.b = np.array(self.packed_data[18])

    def build(self):

        def sparse_row(coef_x, coef_y):
            # sparse row in the columns x, y
            ix = np.flatnonzero(coef_x)
            iy = np.flatnonzero(coef_y)
            return cplex.SparsePair(ind=ix.tolist() + (self.x_len + iy).tolist(),
                                    val=np.asarray(coef_x)[ix].tolist() + np.asarray(coef_y)[iy].tolist())

        def add_node_vars(self):
            self.x = list(range(self.x_len))
            self.y = list(range(self.x_len, self.x_len + self.y_len))
            self.m.variables.add(lb=self.x_bounds[:, 0].tolist(), ub=self.x_bounds[:, 1].tolist(), types='I' * self.x_len,
                                 names=["x_" + str(i) for i in range(self.x_len)])
            self.m.variables.add(lb=self.y_bounds[:, 0].tolist(), ub=self.y_bounds[:, 1].tolist(), types='I' * self.y_len,
                                 names=["y_" + str(i) for i in range(self.y_len)])

            x_bin_names = ["x_bin_" + str(i) + "_" + str(k) for i in range(self.x_len) for k in range(self.number_of_x_binaries[i])]
            self.m.variables.add(types='B' * len(x_bin_names), names=x_bin_names)
            y_bin_names = ["y_bin_" + str(i) + "_" + str(k) for i in range(self.y_len) for k in range(self.number_of_y_binaries[i])]
            self.m.variables.add(types='B' * len(y_bin_names), names=y_bin_names)

            # branch on x and y first (the binaries keep priority 0)
            self.m.order.set([(i, 1, 0) for i in self.x + self.y])

        def add_node_constrs(self):

            self.m.linear_constraints.add(lin_expr=[sparse_row(self.A[i], self.B[i]) for i in range(self.a_len)],
                                          senses='L' * self.a_len, rhs=[float(self.a[i]) for i in range(self.a_len)])

            if global_vars.first_cnstr_quad:
                lin_rows = list(range(1, self.b_len))
                quad_row = 0
            else:
                lin_rows = list(range(self.b_len - 1))
                quad_row = self.b_len - 1

            self.m.linear_constraints.add(lin_expr=[sparse_row(self.C[i], self.D[i]) for i in lin_rows],
                                          senses='L' * len(lin_rows), rhs=[float(self.b[i]) for i in lin_rows])

            # quadratic lower-level row (linear if there is no quadratic term)
            if self.b_len >= 1:
                if global_vars.quad_ll_cnstr or not global_vars.first_cnstr_quad:
                    # 0.5 y^T P y as a sum over i >= j
                    ind1, ind2, val = [], [], []
                    for i in range(self.y_len):
                        for j in range(i + 1):
                            q = 0.5 * self.Q_cnstr[i][i] if i == j else 0.5 * (self.Q_cnstr[i][j] + self.Q_cnstr[j][i])
                            if q != 0:
                                ind1.append(self.y[i])
                                ind2.append(self.y[j])
                                val.append(float(q))
                    self.m.quadratic_constraints.add(lin_expr=sparse_row(self.C[quad_row], self.D[quad_row]),
                                                     quad_expr=cplex.SparseTriple(ind1=ind1, ind2=ind2, val=val),
                                                     sense='L', rhs=float(self.b[quad_row]))
                else:
                    self.m.linear_constraints.add(lin_expr=[sparse_row(self.C[quad_row], self.D[quad_row])],
                                                  senses='L', rhs=[float(self.b[quad_row])])

            # binary expansion x_i = - 2^(n-1) x_bin_i_(n-1) + sum_k 2^k x_bin_i_k, and the same for y
            first_bin = self.x_len + self.y_len
            expansion = Binary_Expansion(self.number_of_x_binaries)
            rows = []
            start = first_bin
            for i in range(self.x_len):
                n = self.number_of_x_binaries[i]
                rows.append(cplex.SparsePair(ind=[self.x[i]] + list(range(start, start + n)),
                                             val=[1.0] + (-expansion.weight[start - first_bin:start - first_bin + n]).tolist()))
                start += n
            self.m.linear_constraints.add(lin_expr=rows, senses='E' * self.x_len, rhs=[0.0] * self.x_len)

            expansion = Binary_Expansion(self.number_of_y_binaries)
            first_y_bin = start
            rows = []
            for i in range(self.y_len):
                n = self.number_of_y_binaries[i]
                rows.append(cplex.SparsePair(ind=[self.y[i]] + list(range(start, start + n)),
                                             val=[1.0] + (-expansion.weight[start - first_y_bin:start - first_y_bin + n]).tolist()))
                start += n
            self.m.linear_constraints.add(lin_expr=rows, senses='E' * self.y_len, rhs=[0.0] * self.y_len)

        def add_node_obj(self):
            self.m.objective.set_sense(self.m.objective.sense.minimize)
            self.m.objective.set_linear([(self.x[i], float(self.c_x[i])) for i in range(self.x_len) if self.c_x[i] != 0] +
                                        [(self.y[i], float(self.c_y[i])) for i in range(self.y_len) if self.c_y[i] != 0])

        add_node_vars(self)
        add_node_constrs(self)
        add_node_obj(self)
        return self.m, self.x
