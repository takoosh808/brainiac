"""A faster neurolib ALN kernel with bit-identical output (tested by test_fastaln.py), so existing cached results stay valid.

Only the interareal coupling changes: delayed rates are read from a small per-area ring buffer, and the 80 row sums accumulate
side by side instead of one long chain. Each sum still adds its terms in the same order, which is why no bit changes.
The kernel is made by patching the installed neurolib source (MIT); if neurolib changes, install() fails loudly."""
import inspect
import numba
import neurolib.models.aln.timeIntegration as TI

original = TI.timeIntegration_njit_elementwise


def _between(src, start, end, new):
    a, b = src.index(start), src.index(end)
    return src[:a] + new + src[b:]


def _build():
    src = inspect.getsource(original.py_func)
    src = src[src.index("def "):]
    src = _between(src, "        if not distr_delay:\n            # Get the input", "        # loop through all the nodes", """\
        for no in range(N):
            hist[no, (i - 1) & mask] = rates_exc[no, i - 1]
            rd_inh[no] = rates_inh[no, i - ndt_di - 1] * 1e-3
            rowsums[no] = 0.0
            rowsumsqs[no] = 0.0
        for col in range(N):
            for no in range(N):
                r = hist[col, (i - DT[col, no] - 1) & mask] * 1e-3
                rowsums[no] += CT[col, no] * r
                rowsumsqs[no] += CT2[col, no] * r
""")
    src = _between(src, "            # compute row sum of Cmat*rd_exc", "            # z1: weighted sum of delayed rates", """\
            rowsum = rowsums[no]
            rowsumsq = rowsumsqs[no]
            self_rd = hist[no, (i - DT[no, no] - 1) & mask] * 1e-3
""")
    src = src.replace("rd_exc[no, no]", "self_rd")
    head = "    ### integrate ODE system:"
    assert src.count(head) == 1
    src = src.replace(head, """\
    if distr_delay:
        raise ValueError("fastaln does not support distr_delay")
    H = 1
    while H < startind + 2:
        H *= 2
    mask = H - 1
    hist = np.zeros((N, H))
    hist[:, :startind] = rates_exc[:, :startind]
    DT = np.ascontiguousarray(Dmat_ndt.T)
    CT = np.ascontiguousarray(Cmat.T)
    CT2 = CT ** 2
    rowsums = np.zeros(N)
    rowsumsqs = np.zeros(N)
""" + head)
    ns = dict(TI.__dict__)
    exec(src, ns)
    i64 = numba.int64
    return numba.njit(locals={"idxX": i64, "idxY": i64, "idx1": i64, "idy1": i64})(ns[original.py_func.__name__])


fast = _build()


def install():
    TI.timeIntegration_njit_elementwise = fast
