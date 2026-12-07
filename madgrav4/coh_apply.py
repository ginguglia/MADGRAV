"""Applies the trained two-stage selection of the coherent channel to a set of rows of a run (one tag directory of the run).

The stage-1 models and the guard value lr99 are read from <WORK>/cohchan/o4a/trees.joblib, the stage-1 threshold is coh_lib.PRE_THR, and
the catalogue times used by the guards come from the events JSON. Nothing here prints a zero-lag row.

Usage: coh_apply.py CMD --run R --tag T, with CMD one of (paths relative to <WORK>/cohchan):
  sel      guards and stage-1 score on <R>/<T>/feats/feats_*.npz -> <R>/sel_<T>.npz (the rows that go to the maps)
  collect  <R>/<T>/maps/maps_*.npz, <R>/<T>/feats and <R>/sel_<T>.npz -> <R>/<T>_d2/slides.npz, slides_maps.npy (slides >= 1) and
           zl.npz, zl_maps.npy (slide 0, written and not read)
  pack     <R>/<T>_d2/cnn_scores.npz (written by coh_cnn.py --score-only) -> <R>/<T>_d2/slide_scores.npz, zl_scores.npz"""
import os, sys, glob, json, argparse, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import coh_lib as CL
from coh_maps import SCOLS, NF, NTB
ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--run", required=True); ap.add_argument("--tag", required=True); A = ap.parse_args()
R = f"{CL.ROOT}/{A.run}"; D = f"{R}/{A.tag}"; D2 = f"{R}/{A.tag}_d2"; os.makedirs(D2, exist_ok=True)
if A.cmd == "sel":
    import joblib
    J = joblib.load(f"{CL.ROOT}/o4a/trees.joblib"); F = CL.load_dir(f"{D}/feats"); EV = CL.catalogue(); g = CL.guards(F, J["lr99"], EV); t = CL.tree_score(F, J["models"], g); keep = g & (t > CL.PRE_THR); sl = F["slide"] >= 1
    np.savez(f"{R}/sel_{A.tag}.npz", chunk=F["fidx"] if "fidx" in F else F["file"], frow=F["frow"], slide=F["slide"], gps=F["gps"], gps_L=F["gps_L"], tree=t, keep=keep)
    S = np.load(f"{R}/sel_{A.tag}.npz"); k = S["keep"]; np.savez(f"{R}/sel_{A.tag}.npz", **{n: S[n][k] for n in ("chunk", "frow", "slide", "gps", "gps_L", "tree")}, lr99=J["lr99"], pre_thr=CL.PRE_THR)
    print(f"[sel] {A.run} {A.tag}: {len(glob.glob(f'{D}/feats/feats_*.npz'))} column files, slide rows {int(sl.sum())} on {len(np.unique(F['slide'][sl]))} slides, guarded {int((g & sl).sum())}, stage-1 survivors {int((keep & sl).sum())}; slide-0 rows carried mechanically", flush=True)
elif A.cmd == "collect":
    S = {k: [] for k in CL.COL + SCOLS + ("fidx", "frow", "mok")}; M = []
    for f in sorted(glob.glob(f"{D}/maps/maps_*.npz")):
        z = np.load(f); idx = int(os.path.basename(f).split("_")[1][:5]); fr = z["frow"]; ft = np.load(f"{D}/feats/feats_{idx:05d}.npz")
        for k in CL.COL: S[k].append(np.asarray(ft[k])[fr])
        for k in SCOLS: S[k].append(z[k])
        S["fidx"].append(np.full(len(fr), idx)); S["frow"].append(fr); S["mok"].append(z["mok"]); M.append(z["maps"])
    S = {k: np.concatenate(v) for k, v in S.items()}; M = np.concatenate(M); sel = np.load(f"{R}/sel_{A.tag}.npz"); key = {(int(c), int(r)): t for c, r, t in zip(sel["chunk"], sel["frow"], sel["tree"])}
    S["tree"] = np.array([key[(int(c), int(r))] for c, r in zip(S["fidx"], S["frow"])]); z0 = S["slide"] == 0
    assert len(S["frow"]) == len(sel["frow"]), f"maps rows {len(S['frow'])} != selected rows {len(sel['frow'])}: a maps task is missing"
    np.savez(f"{D2}/slides.npz", **{k: v[~z0] for k, v in S.items()}); np.save(f"{D2}/slides_maps.npy", M[~z0]); np.savez(f"{D2}/zl.npz", **{k: v[z0] for k, v in S.items()}); np.save(f"{D2}/zl_maps.npy", M[z0])
    print(f"[collect] {A.run} {A.tag}: slide rows with maps {int((~z0).sum())} ({int(S['mok'][~z0].sum())} ok); slide 0 written, not read", flush=True)
elif A.cmd == "pack":
    C = np.load(f"{D2}/cnn_scores.npz")
    for nm, out in (("slides", "slide_scores"), ("zl", "zl_scores")):
        S = np.load(f"{D2}/{nm}.npz"); assert len(C[nm]) == len(S["gps"])
        np.savez(f"{D2}/{out}.npz", fidx=S["fidx"], frow=S["frow"], slide=S["slide"], gps=S["gps"], gps_L=S["gps_L"], ok=S["mok"].astype(bool), C=C[nm], T1=S["tree"], fcen=S["fcen"])
    print(f"[pack] {A.run} {A.tag}: scores written", flush=True)
