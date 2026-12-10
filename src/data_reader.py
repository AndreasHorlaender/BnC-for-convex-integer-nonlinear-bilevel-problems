"""Reads an instance (.mps, .aux, matrix file) and packs the bilevel data (c, d, Q, A, B, C, D, a, b, bounds)."""
import os
import numpy as np
import cplex
import pandas as pd
import global_vars
from binary_expansion import number_of_binaries


class Data_Reader:

    def store_mps_info(self):
        self.UO = self.mps_info.objective.get_linear()
        if self.mps_info.objective.get_sense() == self.mps_info.objective.sense.maximize:
            self.UO = [-c for c in self.UO]  # maximisation instances are solved as minimisation of the negated objective
        self.number_of_vars = self.mps_info.variables.get_num()
        self.number_of_cnstrs = self.mps_info.linear_constraints.get_num()

        rows = self.mps_info.linear_constraints.get_rows()
        self.ABCD_ind = [row.ind for row in rows]
        self.ABCD_values = [row.val for row in rows]

        self.RHS = self.mps_info.linear_constraints.get_rhs()
        self.sense = self.mps_info.linear_constraints.get_senses()

        # variable bounds (infinite upper bounds are capped at 1e5)
        lower_bounds = self.mps_info.variables.get_lower_bounds()
        upper_bounds = self.mps_info.variables.get_upper_bounds()
        self.bounds = []
        for i in range(self.number_of_vars):
            if upper_bounds[i] <= 1e5:
                self.bounds.append([lower_bounds[i], upper_bounds[i]])
            else:
                self.bounds.append([lower_bounds[i], 1e5])

    def store_aux_info(self):
        self.UC = []  # upper-level variables
        self.LC = []  # lower-level variables
        self.UR = []  # upper-level constraints
        self.LR = []  # lower-level constraints
        self.a = []   # upper-level right-hand sides
        self.b = []   # lower-level right-hand sides
        self.a_sense = []
        self.b_sense = []

        self.d_y = []  # linear part of the lower-level objective
        self.OS = 1    # objective scaling of the lower level

        for key, value in zip(self.LL_info[0].tolist(), self.LL_info[1].tolist()):
            if key == "LC":
                self.LC.append(int(value))
            elif key == "LR":
                self.LR.append(int(value))
            elif key == "LO":
                self.d_y.append(value)
            elif key == "OS":
                self.OS = value

        self.d_y = np.multiply(self.d_y, self.OS)

        self.c_x = []
        self.c_y = []
        self.x_bounds = []
        self.y_bounds = []

        # lower-level variables and rows keep the order of the .aux file, the upper-level ones the index order
        LC_set = set(self.LC)
        LR_set = set(self.LR)
        for i in range(self.number_of_vars):
            if i not in LC_set:
                self.UC.append(i)
                self.c_x.append(self.UO[i])
                self.x_bounds.append(self.bounds[i])
        for i in self.LC:
            self.c_y.append(self.UO[i])
            self.y_bounds.append(self.bounds[i])

        for i in range(self.number_of_cnstrs):
            if i not in LR_set:
                self.UR.append(i)
                self.a.append(self.RHS[i])
                self.a_sense.append(self.sense[i])
        for i in self.LR:
            self.b.append(self.RHS[i])
            self.b_sense.append(self.sense[i])

    def init_rest(self):
        self.x_len = len(self.c_x)
        self.y_len = len(self.c_y)
        self.a_len = len(self.a)
        self.b_len = len(self.b)

        self.number_of_x_binaries = [number_of_binaries(lb, ub) for lb, ub in self.x_bounds]
        self.number_of_y_binaries = [number_of_binaries(lb, ub) for lb, ub in self.y_bounds]

    def split_matrix_ABCD(self):
        self.ABCD = np.zeros((self.a_len + self.b_len, self.x_len + self.y_len))

        for row_ind in range(self.a_len + self.b_len):
            self.ABCD[row_ind][self.ABCD_ind[row_ind]] = self.ABCD_values[row_ind]

        UR = np.array(self.UR, dtype=int)
        LR = np.array(self.LR, dtype=int)
        UC = np.array(self.UC, dtype=int)
        LC = np.array(self.LC, dtype=int)
        self.A = self.ABCD[np.ix_(UR, UC)].copy()
        self.B = self.ABCD[np.ix_(UR, LC)].copy()
        self.C = self.ABCD[np.ix_(LR, UC)].copy()
        self.D = self.ABCD[np.ix_(LR, LC)].copy()

    def transform_problem_in_standard_form(self):
        # all rows in <= form; 'G' rows are negated, an 'E' row becomes 'L' plus its negation appended at the end
        self.a = np.array(self.a, dtype=float)
        self.b = np.array(self.b, dtype=float)

        G_rows = [i for i in range(self.a_len) if self.a_sense[i] == 'G']
        E_rows = [i for i in range(self.a_len) if self.a_sense[i] == 'E']
        assert all(s in ('L', 'G', 'E') for s in self.a_sense)
        self.A[G_rows] *= -1
        self.B[G_rows] *= -1
        self.a[G_rows] *= -1
        if E_rows:
            self.A = np.vstack([self.A, -self.A[E_rows]])
            self.B = np.vstack([self.B, -self.B[E_rows]])
            self.a = np.hstack([self.a, -self.a[E_rows]])
            self.a_len += len(E_rows)

        G_rows = [i for i in range(self.b_len) if self.b_sense[i] == 'G']
        E_rows = [i for i in range(self.b_len) if self.b_sense[i] == 'E']
        assert all(s in ('L', 'G', 'E') for s in self.b_sense)
        self.C[G_rows] *= -1
        self.D[G_rows] *= -1
        self.b[G_rows] *= -1
        if E_rows:
            self.C = np.vstack([self.C, -self.C[E_rows]])
            self.D = np.vstack([self.D, -self.D[E_rows]])
            self.b = np.hstack([self.b, -self.b[E_rows]])
            self.b_len += len(E_rows)

    def read_other_matrices(self, file):
        # Q of the lower-level objective and P of the quadratic lower-level constraint
        lines = [line.rstrip() for line in file.readlines()]

        self.Q_obj, self.Q_cnstr = [], []

        for i in range(1, 1+self.y_len):
            self.Q_obj.append(list(map(int, lines[i].split())))
        self.Q_obj = np.array(self.Q_obj)

        if global_vars.quad_ll_cnstr:
            for i in range(3 + self.y_len, 3 + self.y_len + self.y_len):
                self.Q_cnstr.append(list(map(int, lines[i].split())))
            self.Q_cnstr = np.array(self.Q_cnstr)

            # relax the right-hand side of the quadratic constraint
            if global_vars.first_cnstr_quad:
                self.b[0] += abs(self.b[0])
            else:
                self.b[self.b_len-1] += abs(self.b[self.b_len-1])
        else:
            self.Q_cnstr = np.zeros((self.y_len, self.y_len))
            global_vars.first_cnstr_quad = True

    def read_from_files(self, data_directory, mps_file, aux_file, txt_file):
        self.mps_info = cplex.Cplex()
        self.mps_info.set_results_stream(None)
        self.mps_info.set_log_stream(None)
        self.mps_info.set_warning_stream(None)
        self.mps_info.read(os.path.join(data_directory, mps_file))
        self.LL_info = pd.read_csv(os.path.join(data_directory, aux_file), sep=" ", header=None)
        self.store_mps_info()
        self.store_aux_info()
        self.init_rest()
        self.split_matrix_ABCD()
        self.transform_problem_in_standard_form()
        with open(os.path.join(data_directory, txt_file)) as file:
            self.read_other_matrices(file)
        self.mps_info.end()

        return [self.x_len, self.y_len, self.x_bounds, self.y_bounds, self.number_of_x_binaries, self.number_of_y_binaries,
                self.a_len, self.b_len, self.c_x, self.c_y, self.d_y, self.Q_obj, self.Q_cnstr,
                self.A, self.B, self.C, self.D, self.a, self.b]
