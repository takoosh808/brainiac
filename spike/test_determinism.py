"""Regression test (NFR-SCI-4): the same inputs must give the same result, run to run.
Bug: spike runs left neurolib's `seed` unset, so two identical runs gave different rates (17.708 vs 16.882)."""
import numpy as np
from neurolib.utils.loadData import Dataset
from neurolib.models.aln import ALNModel
from sim import make_model

ds = Dataset("hcp")

def rates():
    m = make_model(ds); m.params["duration"] = 1000; m.run()
    return m.output

a, b = rates(), rates()
assert np.array_equal(a, b), f"identical runs differ: max |diff| {np.abs(a - b).max():.4f}"
print("PASS: identical runs give identical rates")
