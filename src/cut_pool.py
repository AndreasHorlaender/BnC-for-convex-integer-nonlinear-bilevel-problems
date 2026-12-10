"""The local cuts (DC or INGC) added at the nodes; the node data of CPLEX holds the ids of the cuts valid at a node."""
import global_vars


class Cut_Entry:
    # a local cut with id; ind/coef: columns and coefficients in the node model, rhs: right-hand side
    # kind 'DC': coef * (x, y) <= rhs;  kind 'INGC': coef * (binaries) >= rhs
    __slots__ = ('id', 'kind', 'ind', 'coef', 'rhs')

    def __init__(self, cut_id, kind, ind, coef, rhs):
        self.id = cut_id
        self.kind = kind
        self.ind = ind
        self.coef = coef
        self.rhs = rhs


def append_cut(self, kind, ind, coef, rhs):
    # stores the cut added at the current node; the children inherit it through the node data
    if not global_vars.use_only_INGCs:
        self.next_cut_id += 1
        entry = Cut_Entry(self.next_cut_id, kind, ind, coef, rhs)
        self.cut_pool[entry.id] = entry
        self.node_data = self.node_data + (entry.id,)
        self.set_node_data(self.node_data)
