"""Gurobi callback of the subproblems: stops at an incumbent when the objective bound is non-positive."""
from gurobipy import GRB


def check_callback(check, where):
    if where == GRB.Callback.MIPSOL:
        obj_upper_bound = check.cbGet(GRB.Callback.MIPSOL_OBJBND)

        if obj_upper_bound <= 0:  # no point with positive objective value: the hyperplane is valid
            check._terminated = 'bound'
            check.terminate()
