"""Check that srcm-lite gives the same runs as the author's development code (srcm 1.7.1),
which produced the results in the paper.

Hybrid: same seed -> identical particles, PDE and balance at every recorded time.
SSA: identical sequence of events (srcm records the state just after the event that
     passes each grid time, srcm-lite the state just before it, so the recorded
     arrays differ; we compare the event sequences by recording both ways).
PDE: srcm-lite's pure PDE against srcm's PDEModel on the same cells.

Run:  python verification/compare_with_srcm.py      (needs srcm installed)
"""
import sys
import time as clock
import warnings

import numpy as np
import srcm

import srcm_lite
from systems import CASES

warnings.filterwarnings("ignore")
SEEDS = [0, 1, 2]
ok = True


def report(name, passed, detail=""):
    global ok
    ok &= passed
    print(f"  {'PASS' if passed else 'FAIL'}  {name} {detail}")


print(f"srcm {srcm.__version__ if hasattr(srcm, '__version__') else ''} vs srcm-lite {srcm_lite.__version__}")
print("\nHybrid runs, same seed:")
for name, (build, kw) in CASES.items():
    for seed in SEEDS:
        t0 = clock.time()
        full, fmeta = build(srcm.SRCMModel).run(mode="hybrid", seed=seed, progress=False, **kw)
        t1 = clock.time()
        lite, lmeta = build(srcm_lite.SRCMModel).run(mode="hybrid", seed=seed, progress=False, **kw)
        t2 = clock.time()
        same = (np.array_equal(full.ssa, lite.ssa) and np.array_equal(full.pde, lite.pde)
                and np.array_equal(full.balance, lite.balance))
        marked_same = fmeta["cleanup"]["species"] == lmeta["cleanup"]["species"]
        first_diff = ""
        if not same:
            bad = np.where(np.any(full.ssa != lite.ssa, axis=(0, 1)))[0]
            first_diff = f"(first different time index {bad[0] if bad.size else '?'})"
        report(f"{name:24s} seed {seed}", same and marked_same,
               f"marked={lmeta['cleanup']['species']}  srcm {t1-t0:5.1f}s  lite {t2-t1:5.1f}s {first_diff}")


print("\nPure SSA, same seed: the same events as srcm, and the compiled loop equals the Python loop:")


def lite_ssa_post_event(engine, X0, total_time, dt, seed, before=False):
    """srcm-lite's SSA event loop in plain Python (same propensities and random draws).
    Records as srcm does, the state after the event that passes each grid time, or with
    before=True as srcm-lite does, the state just before it."""
    from srcm_lite import _kernels as kernels
    rng = np.random.default_rng(seed)
    n, K, h = engine.n_species, engine.domain.K, engine.domain.h
    params, reactions = engine.params, engine.reactions
    X = np.asarray(X0).astype(np.int64).copy()
    n_steps = int(np.floor(total_time / dt)) + 1
    out = np.zeros((n_steps,) + X.shape, dtype=np.int64)
    out[0] = X
    propensities = np.zeros((n + len(reactions.kind)) * K)

    def refresh(k):
        kernels.ssa_refresh_compartment(k, X, propensities, K, h, params, reactions)

    for k in range(K):
        refresh(k)
    t = 0.0
    while t < total_time:
        total = float(propensities.sum())
        if total <= 0.0:
            out[int(t / dt) + 1:] = X
            break
        r_wait, r_choose, r_direction = rng.random(3)
        old, t = t, t + (1.0 / total) * np.log(1.0 / r_wait)
        lo, hi = int(old / dt), int(t / dt)
        if before and hi > lo:
            out[lo + 1:min(hi + 1, n_steps)] = X
        block, k = divmod(int(np.searchsorted(np.cumsum(propensities), r_choose * total)), K)
        if block < n:
            i = block
            if X[i, k] > 0:
                go_left = r_direction * params.jump_total[i] < params.jump[i]
                if engine.domain.boundary == "periodic":
                    target = (k - 1) % K if go_left else (k + 1) % K
                else:
                    target = 1 if k == 0 else K - 2 if k == K - 1 else (k - 1 if go_left else k + 1)
                X[i, k] -= 1
                X[i, target] += 1
                refresh(k)
                refresh(target)
        else:
            X[:, k] += reactions.stoichiometry[:, block - n]
            refresh(k)
        if not before and hi > lo:
            out[lo + 1:min(hi + 1, n_steps)] = X
    if before:
        out[min(int(t / dt), n_steps - 1) + 1:] = X
    return np.transpose(out, (1, 2, 0))


from srcm_lite.domain import Domain  # noqa: E402
from srcm_lite.ssa import SSAEngine  # noqa: E402

for name, (build, kw) in CASES.items():
    m = build(srcm_lite.SRCMModel)
    d = Domain(kw["L"], kw["K"], 1, m.boundary)
    engine = SSAEngine(d, m.species, np.array([m._D[s] for s in m.species]), m._reactions, m._rates)
    X0 = m._per_species_array(kw["init_counts"], kw["K"], int, "init_counts")
    for seed in SEEDS:
        full, _ = build(srcm.SRCMModel).run(mode="ssa", seed=seed, progress=False, **kw)
        post = lite_ssa_post_event(engine, X0, kw["total_time"], kw["dt"], seed)
        lite, _ = build(srcm_lite.SRCMModel).run(mode="ssa", seed=seed, progress=False, **kw)
        pre = lite_ssa_post_event(engine, X0, kw["total_time"], kw["dt"], seed, before=True)
        report(f"{name:24s} seed {seed}", np.array_equal(full.ssa, post) and np.array_equal(lite.ssa, pre),
               f"(recorded frames that differ from srcm's: "
               f"{int(np.any(full.ssa != lite.ssa, axis=(0, 1)).sum())}/{full.ssa.shape[-1]})")

print("\nPure PDE against srcm's PDEModel:")
for name, (build, kw) in CASES.items():
    lite, _ = build(srcm_lite.SRCMModel).run(mode="pde", **kw)
    m = build(srcm.SRCMModel)
    d = Domain(kw["L"], kw["K"], kw["pde_multiple"], m.boundary)
    fn, rates = m._rhs_user, m._reaction_rates
    pm = srcm.PDEModel(species=list(m.species), boundary=m.boundary)
    pm.diffusion(**m._diffusion_rates).pde(lambda *a: fn(*a[:-1], rates))
    init = {s: np.repeat(np.asarray(kw["init_counts"][s], float) / d.h, d.P) for s in m.species}
    full, _ = pm.run(L=kw["L"], K=d.n_pde, total_time=kw["total_time"], dt=kw["dt"], init=init)
    T = full.pde.shape[-1]
    err = np.max(np.abs(full.pde - lite.pde[..., :T])) / max(1.0, np.max(np.abs(full.pde)))
    report(f"{name:24s}", err < 1e-10, f"max relative difference {err:.1e}")

print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
sys.exit(0 if ok else 1)
