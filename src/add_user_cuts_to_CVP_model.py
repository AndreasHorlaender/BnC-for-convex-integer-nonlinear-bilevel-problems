"""Adds the cuts of the ancestors of the current node (Theta) to the Gurobi subproblem model."""
from gurobipy import GRB, LinExpr
import numpy as np


def add_relevant_user_cuts(model, cuts, first_bin_col):
    # cuts: Cut_Entry objects (cut_pool.py); installs the new ones and removes those no longer valid, by id
    wanted = set(c.id for c in cuts)
    for cut_id in [cut_id for cut_id in model.installed_cuts if cut_id not in wanted]:
        model.m.remove(model.installed_cuts.pop(cut_id))
    for c in cuts:
        if c.id in model.installed_cuts:
            continue
        if c.kind == 'DC':
            nz = np.flatnonzero(c.coef)
            constr = model.m.addLConstr(LinExpr(c.coef[nz].tolist(), [model.xy_list[j] for j in c.ind[nz]]), GRB.LESS_EQUAL, c.rhs)
        else:  # INGC
            expr, constant = model.ingc_expr(c.ind, c.coef, first_bin_col)
            constr = model.m.addLConstr(expr, GRB.GREATER_EQUAL, c.rhs - constant)
        model.installed_cuts[c.id] = constr
