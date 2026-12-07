"""gscore.py -- CNN scores of the rows of an extra injection field under stored models.

Every row of <run>/<field>_d2/inj.npz (maps in inj_maps.npy) is scored by the fold model that holds its UTC day out, as pool.py train
does for its own rows; rows without a valid map get 0. With several model tags the score is their mean.
Reads  WORK/madgrav4/cohpool/cnn_<tag>_fold<k>.pt, WORK/cohchan/<run>/<field>_d2/{inj.npz,inj_maps.npy}
Writes WORK/cohchan/<run>/<field>_d2/scores_<name>.npz (C = the mean, C_<tag> = one column per model tag, mok)
--check: the same code on the injection rows of the first model tag in the first run, compared with the stored
<run>/<tag>_d2/cnn_scores.npz; nothing is written; exit 4 if the largest difference reaches 1e-2.
CPU or GPU; OMP_NUM_THREADS (default 8) sets the number of torch threads.
usage: gscore.py --field F --models t1,t2,... --name N [--runs o3a,o3b,o4a,o4b] [--check]"""
import settings as _S
import os, sys, time, argparse, numpy as np, torch
import coh_lib as CL
from coh_cnn import Net, score
ap = argparse.ArgumentParser(); ap.add_argument("--field", required=True); ap.add_argument("--models", required=True); ap.add_argument("--name", required=True); ap.add_argument("--runs", default=",".join(_S.RUNS)); ap.add_argument("--check", action="store_true"); A = ap.parse_args()
OUT = f"{CL.M2SC}/madgrav4/cohpool"; dev = "cuda" if torch.cuda.is_available() else "cpu"; T0 = time.time(); MT = A.models.split(","); torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
def say(s): print(s, flush=True)
def models(t):
    out = []
    for k in range(CL.NFOLD): m = Net().to(dev); m.load_state_dict(torch.load(f"{OUT}/cnn_{t}_fold{k}.pt", map_location=dev)); out.append(m)
    return out
def run_field(D2, M, good=None):
    P = np.load(f"{D2}/inj.npz"); MP = np.load(f"{D2}/inj_maps.npy", mmap_mode="r"); g = P["mok"].astype(bool) if good is None else good(P); f = CL.fold_of(P["gps"]); c = np.zeros(len(g), np.float32)
    for k in range(CL.NFOLD):
        i = np.where(g & (f == k))[0]
        if len(i): c[i] = score(M[k], MP, i, dev)
    return c, g
MM = {t: models(t) for t in MT}; say(f"[gscore] device {dev}; models {MT} loaded ({time.time() - T0:.0f} s)")
if A.check:
    t = MT[0]; r = A.runs.split(",")[0]; D2 = f"{CL.ROOT}/{r}/{t}_d2"; c, g = run_field(D2, MM[t], lambda P: P["mok"].astype(bool) & P["clus"].astype(bool)); ref = np.load(f"{D2}/cnn_scores.npz")["inj"]
    d = np.abs(c - ref)[g]; say(f"[gscore] check {r} {t}: {int(g.sum())} rows, largest difference to the stored scores {d.max():.2e}, median {np.median(d):.2e}; rows outside the fit set equal: {bool(np.array_equal(c[~g], ref[~g]))}")
    sys.exit(0 if d.max() < 1e-2 else 4)
for r in A.runs.split(","):
    D2 = f"{CL.ROOT}/{r}/{A.field}_d2"; cols = {}
    for t in MT: cols[t], g = run_field(D2, MM[t])
    C = np.mean([cols[t] for t in MT], 0).astype(np.float32); np.savez(f"{D2}/scores_{A.name}.npz", C=C, mok=g, **{f"C_{t}": v for t, v in cols.items()})
    say(f"[gscore] {r} {A.field} under {A.name}: {len(C)} rows, {int(g.sum())} with a map; median {np.median(C[g]) if g.any() else np.nan:.2f}, above 0: {int((C[g] > 0).sum())} ({time.time() - T0:.0f} s)")
