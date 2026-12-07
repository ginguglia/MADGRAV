#!/usr/bin/env python
"""treesel.py -- stage-1 trees and prefilter selection for a tag whose injection bank is a subset of the base tag's.

The trees of pool.py fit are fitted again (same settings, seed 0) on the slide rows of the base tag (TS_BASE) and on the injection
seeds of the pass TS_INJ that a random subset of the injections keeps: fraction per bank from TS_BF ("bank:fraction,..."), for bank 0
optionally by total mass from TS_BM ("lo:hi:fraction+..."). The draw is the one pool.py train makes with COHPOOL_BANK_FRAC /
COHPOOL_BANK_MASS and the default COHPOOL_DRAW. The prefilter threshold is the score exceeded by the pooled slide rows at the rate
stored with the base trees.
Reads  WORK/madgrav4/cohpool/trees_<base>.joblib; under WORK/cohchan: o4a/trees.joblib (lr99), <run>/<base>/feats,
       <run>/<TS_INJ>/{feats,chunk}_<i>.npz, <run>/far/read_<run>_C.json (slide time) and, when TS_INJ is cmh_inj,
       <run>/<base>_d2/injtab.npz (otherwise the injection table is built from the chunk files).
Writes WORK/madgrav4/cohpool/trees_<TS_TAG>.joblib, <run>/sel_<TS_TAG>.npz (every row that passes the guards and the new trees) and
       <run>/<TS_TAG>/{feats,chunks} as links to the base tag's. Stops if one of these exists.
Environment: TS_TAG (required), TS_BF (required), TS_BM (unset), TS_BASE (cmh), TS_INJ (cmh_inj). No arguments. CPU.
usage: TS_TAG=T TS_BF=0:0.1,2:0.1 treesel.py"""
import settings as _S
import os, sys, glob, json, time, numpy as np, joblib
import coh_lib as CL
from sklearn.ensemble import HistGradientBoostingClassifier
H = _S.CODE; OUT = f"{CL.M2SC}/madgrav4/cohpool"; RUNS = ("o3a", "o3b", "o4a", "o4b"); TAG = os.environ.get("TS_BASE", "cmh"); INJ = os.environ.get("TS_INJ", "cmh_inj")
T0 = time.time()
NT = os.environ["TS_TAG"]; BFRAC = {int(a.split(":")[0]): float(a.split(":")[1]) for a in os.environ["TS_BF"].split(",")}; L = []
def say(s): print(s, flush=True)
def out(s): L.append(s); say(s)
def Tbg(run): return float(json.load(open(f"{CL.ROOT}/{run}/far/read_{run}_C.json"))["Tbg_yr"])
def load_inj(run):
    R = f"{CL.ROOT}/{run}/{INJ}"; o = {k: [] for k in CL.COL + ("inj", "file", "frow", "clus")}
    for f in sorted(glob.glob(f"{R}/feats_*.npz")):
        z = np.load(f, allow_pickle=True)
        if "rho" not in z.files or len(z["rho"]) == 0: continue
        c = int(os.path.basename(f).split("_")[1][:5]); n = len(z["rho"]); cl = np.asarray(np.load(f"{R}/chunk_{c:05d}.npz", allow_pickle=True)["inj_trig_clustered"]).astype(bool)
        for k in CL.COL + ("inj",): o[k].append(np.asarray(z[k]))
        o["file"].append(np.full(n, c)); o["frow"].append(np.arange(n)); o["clus"].append(cl[np.asarray(z["inj"]).astype(int)])
    return {k: np.concatenate(v) for k, v in o.items()}
BMASS = [tuple(float(x) for x in a.split(":")) for a in os.environ.get("TS_BM", "").split("+") if a]
def pkeep(bank, mtot):
    p = np.array([BFRAC.get(int(b), 1.0) for b in bank])
    if BMASS: p = np.where(np.asarray(bank) == 0, np.minimum(sum(f * ((mtot >= lo) & (mtot <= hi)) for lo, hi, f in BMASS), 1.0), p)
    return p
def injtab(run):
    """injection table of the pass TS_INJ, built as pool.py collectinj builds <tag>_d2/injtab.npz (same files, same order), so that the draw of the subset is the one pool.py train makes on that table"""
    R = f"{CL.ROOT}/{run}/{INJ}"; I = {k: [] for k in ("gps", "bank", "mtot", "snr", "ctx", "chunk", "idx", "clus")}
    for f in sorted(glob.glob(f"{R}/chunk_*.npz")):
        c = int(os.path.basename(f)[6:11])
        if not os.path.exists(f"{R}/feats_{c:05d}.npz"): continue
        z = np.load(f, allow_pickle=True); n = len(z["inj_gps"])
        for k, kk in (("gps", "inj_gps"), ("bank", "inj_bank"), ("mtot", "inj_mtot"), ("snr", "inj_snr"), ("ctx", "inj_ctx_ok"), ("clus", "inj_trig_clustered")): I[k].append(np.asarray(z[kk]))
        I["chunk"].append(np.full(n, c)); I["idx"].append(np.arange(n))
    return {k: np.concatenate(v) for k, v in I.items()}
J0 = joblib.load(f"{OUT}/trees_{TAG}.joblib"); lr99 = joblib.load(f"{CL.ROOT}/o4a/trees.joblib")["lr99"]; rate = float(J0["rate"]); assert abs(lr99 - J0["lr99"]) < 1e-12
S = {}; P = {}; IT = {}; ROW = {}; KEEP = {}
for ri, r in enumerate(RUNS):
    D = CL.load_dir(f"{CL.ROOT}/{r}/{TAG}/feats"); g = CL.guards(D, lr99, None); S[r] = (D, g); Pi = load_inj(r); gp = CL.guards(Pi, lr99, inj=True) & Pi["clus"]; P[r] = (Pi, gp)
    I = np.load(f"{CL.ROOT}/{r}/{TAG}_d2/injtab.npz") if INJ == "cmh_inj" else injtab(r); IT[r] = {k: I[k] for k in (I.files if hasattr(I, "files") else I)}; key = {(int(c), int(i)): n for n, (c, i) in enumerate(zip(I["chunk"], I["idx"]))}
    ROW[r] = np.array([key[(int(c), int(i))] for c, i in zip(Pi["file"], Pi["inj"])]); u = np.random.default_rng([20261203, ri]).random(len(I["gps"]))
    KEEP[r] = u[ROW[r]] < pkeep(I["bank"][ROW[r]], I["mtot"][ROW[r]])
    say(f"[treesel] {r}: slide rows guarded {int((g & (D['slide'] >= 1)).sum())}; injection seeds guarded and clustered {int(gp.sum())}, of the reduced bank {int((gp & KEEP[r]).sum())} ({time.time()-T0:.0f} s)")
XS = np.concatenate([CL.X17(S[r][0])[S[r][1] & (S[r][0]["slide"] >= 1)] for r in RUNS]); fS = np.concatenate([CL.fold_of(S[r][0]["gps"])[S[r][1] & (S[r][0]["slide"] >= 1)] for r in RUNS])
def fit(seed, red):
    XP = np.concatenate([CL.X17(P[r][0])[P[r][1] & (KEEP[r] if red else True)] for r in RUNS]); fP = np.concatenate([CL.fold_of(P[r][0]["gps"])[P[r][1] & (KEEP[r] if red else True)] for r in RUNS]); rg = np.random.default_rng(seed); models = []
    for k in range(CL.NFOLD):
        a = np.where(fS != k)[0]; a = rg.choice(a, min(400000 * len(RUNS), len(a)), replace=False); b = np.where(fP != k)[0]
        m = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.06, max_leaf_nodes=31, min_samples_leaf=50, l2_regularization=1.0, early_stopping=True, validation_fraction=0.15, class_weight="balanced", random_state=k + 1000 * seed)
        m.fit(np.vstack([XS[a], XP[b]]), np.concatenate([np.zeros(len(a)), np.ones(len(b))])); models.append(m); say(f"[treesel] seed {seed} {'reduced' if red else 'full'} fold {k}: {len(a)} slide rows + {len(b)} injection seeds, {m.n_iter_} iterations ({time.time()-T0:.0f} s)")
    return models
MOD = {"N0": J0["models"], "T": fit(0, True)}; Tp = sum(Tbg(r) for r in RUNS); K = int(round(rate * Tp)); TS = {}; THR = {}
for n, models in MOD.items():
    TS[n] = {r: CL.tree_score(S[r][0], models, S[r][1]) for r in RUNS}; a = np.sort(np.concatenate([TS[n][r][S[r][1] & (S[r][0]["slide"] >= 1)] for r in RUNS]))[::-1]; THR[n] = float(a[K])
assert abs(THR["N0"] - float(J0["pre_thr"])) < 1e-6
f = f"{OUT}/trees_{NT}.joblib"; assert not os.path.exists(f), f; joblib.dump(dict(models=MOD["T"], feat=CL.FEAT, lr99=lr99, pre_thr=THR["T"], rate=rate), f)
for r in RUNS:
    D, g = S[r]; a = g & (TS["N0"][r] > THR["N0"]); b = g & (TS["T"][r] > THR["T"]); R = f"{CL.ROOT}/{r}"; assert not os.path.exists(f"{R}/sel_{NT}.npz") and not os.path.islink(f"{R}/{NT}")
    np.savez(f"{R}/sel_{NT}.npz", chunk=D["file"][b], frow=D["frow"][b], slide=D["slide"][b], gps=D["gps"][b], gps_L=D["gps_L"][b], tree=TS["T"][r][b], lr99=lr99, pre_thr=THR["T"])
    os.makedirs(f"{R}/{NT}", exist_ok=True)
    for k in ("feats", "chunks"):
        if not os.path.lexists(f"{R}/{NT}/{k}"): os.symlink(os.path.realpath(f"{R}/{TAG}/{k}"), f"{R}/{NT}/{k}")
    say(f"[treesel] {NT} {r}: pass the trees of {TAG} {int(a.sum())}, pass the new trees {int(b.sum())} (written), both {int((a & b).sum())}")
say(f"[treesel] {NT} bank fractions {BFRAC} mass ranges {BMASS}: prefilter {THR['T']:.4f} ({TAG} {THR['N0']:.4f}); done in {time.time()-T0:.0f} s")
