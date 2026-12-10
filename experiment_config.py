"""Experiments of the paper: instance sets, methods, and which methods each figure/table uses."""
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
LISTS = os.path.join(ROOT, "instance_lists")  # instances_<set>.txt: the instances of each set, one name per line

METHODS = ["INGC", "DC_FR", "DC_Scoop"]  # INGC, DC+FR, DC+Scoop of the paper

# instance set -> options of src/main.py (quad: quadratic lower-level constraint; fifty: constraints split 50/50)
SETS = {
    "QBMKP": dict(quad=True, fifty=False),
    "QBMKP_50_50": dict(quad=True, fifty=True),
    "Denegre": dict(quad=True, fifty=False),
    "XU": dict(quad=True, fifty=False),
    "QBMKP_300_noquad": dict(quad=False, fifty=False),
}

# external methods: results of other authors' code, delivered as a raw file results_paper/<set>_<method>.csv (not run here)
EXTERNAL = {"QBMKP_300_noquad": "BC-Best"}  # BC-Best of Gaar et al.

# experiment -> {instance set: methods}
EXPERIMENTS = {
    "main": {s: METHODS for s in ("QBMKP", "QBMKP_50_50", "Denegre", "XU")},  # Sections QBMKP, QBMKP_50/50, Denegre and XU
    "bc_best": {"QBMKP_300_noquad": ["DC_FR", "DC_Scoop"]},  # comparison with BC-Best
}


def instances(instance_set):
    with open(os.path.join(LISTS, f"instances_{instance_set}.txt")) as f:
        return [line.strip() for line in f if line.strip()]


def row_name(instance_set, instance):
    """Name under which main.py stores the instance in the result csv."""
    return instance + "_50_50" if SETS[instance_set]["fifty"] else instance


def runs(selected=None):
    """(instance set, method) pairs of the selected experiments (default: all), in a fixed order."""
    return [(s, m) for name, sets in EXPERIMENTS.items() if not selected or name in selected
            for s, methods in sets.items() for m in methods]


def csv_name(instance_set, method, quick_test=False):
    """Name of the result csv; shortened runs (quick tests) are stored apart from the full study."""
    return f"{instance_set}_{method}{'_quick_test' * quick_test}.csv"
