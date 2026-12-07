"""apply_models.py -- the stored trees and networks applied to the rows of a seed scan. Nothing is fitted.

  sel --run R --scan S --trees T
      Rows of WORK/cohchan/<R>/<S>/feats (zero lag and time slides) through the guards, the stored trees
      (trees_<T>.joblib; each row by the model that did not see its UTC day) and the stored prefilter threshold.
      Writes <R>/sel_<T>.npz and the links <R>/<T>/{feats,chunks}; the maps are then cut by coh_maps.py and gathered
      by coh_apply.py collect into <R>/<T>_d2/.
  score --run R --tag T --models t1,t2,...
      Rows of <R>/<T>_d2/ (slides.npz, zl.npz and, when present, inj.npz, with their maps) scored by the stored
      networks cnn_<t>_fold<k>.pt of every model tag: each row by the fold that holds its UTC day out; slide rows
      without a valid map and injection rows outside the clustered set get 0. Writes <R>/<t>_d2/cnn_scores.npz for
      every model tag (the directories of the other tags are made by seed_mean.py --out <t> --base <T>).
  --kinds slides,zl,inj (score): the row tables to score; a subset only with --check.
  --check (both commands): nothing is written; the result is compared with the stored files. Exit 4 when the
      selection differs or a score differs by 1e-3 or more.
CPU or GPU; OMP_NUM_THREADS sets the number of threads.
usage: apply_models.py sel --run o4a --scan cml --trees cmlf [--check]
       apply_models.py score --run o4a --tag cmlf --models cmlf,cmlf1,cmlf2,cmlf3 [--check [--kinds slides,zl]]"""
import settings as _S
import os, sys, time, argparse, numpy as np
import coh_lib as CL

ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--run", required=True); ap.add_argument("--scan", default=""); ap.add_argument("--trees", default="")
ap.add_argument("--tag", default=""); ap.add_argument("--models", default=""); ap.add_argument("--kinds", default="slides,zl,inj"); ap.add_argument("--check", action="store_true"); A = ap.parse_args()
OUT = f"{CL.M2SC}/madgrav4/cohpool"; R = f"{CL.ROOT}/{A.run}"; T0 = time.time(); TOL = 1e-3
def say(s): print(s, flush=True)

if A.cmd == "sel":
    import joblib
    assert A.scan and A.trees, "sel needs --scan and --trees"
    J = joblib.load(f"{OUT}/trees_{A.trees}.joblib"); D = CL.load_dir(f"{R}/{A.scan}/feats"); g = CL.guards(D, J["lr99"], None); t = CL.tree_score(D, J["models"], g); keep = g & (t > J["pre_thr"])
    new = dict(chunk=D["file"][keep], frow=D["frow"][keep], slide=D["slide"][keep], gps=D["gps"][keep], gps_L=D["gps_L"][keep], tree=t[keep], lr99=J["lr99"], pre_thr=J["pre_thr"])
    say(f"[apply sel] {A.run}: rows {len(g)}, guarded {int(g.sum())}, selected {int(keep.sum())} (zero lag {int((new['slide'] == 0).sum())}), prefilter {float(J['pre_thr']):.4f} ({time.time() - T0:.0f} s)")
    if A.check:
        old = np.load(f"{R}/sel_{A.trees}.npz"); same = len(old["gps"]) == len(new["gps"]) and all(np.array_equal(old[k], new[k]) for k in ("chunk", "frow", "slide", "gps", "gps_L"))
        dt = float(np.abs(old["tree"] - new["tree"]).max()) if same else float("nan")
        say(f"[apply sel] check {A.run}: stored rows {len(old['gps'])}, same rows: {same}; largest difference of the tree score {dt:.2e}"); sys.exit(0 if same and dt < TOL else 4)
    np.savez(f"{R}/sel_{A.trees}.npz", **new); os.makedirs(f"{R}/{A.trees}", exist_ok=True)
    for k in ("feats", "chunks"):
        if not os.path.lexists(f"{R}/{A.trees}/{k}"): os.symlink(os.path.realpath(f"{R}/{A.scan}/{k}"), f"{R}/{A.trees}/{k}")
elif A.cmd == "score":
    import torch
    from coh_cnn import Net, score
    assert A.tag and A.models, "score needs --tag and --models"
    dev = "cuda" if torch.cuda.is_available() else "cpu"; torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8"))); D2 = f"{R}/{A.tag}_d2"; K = {}
    for kind in A.kinds.split(","):
        if not os.path.exists(f"{D2}/{kind}.npz"): continue
        P = np.load(f"{D2}/{kind}.npz"); n = len(P["gps"])
        good = P["mok"].astype(bool) if kind == "slides" else np.ones(n, bool) if kind == "zl" else P["mok"].astype(bool) & P["clus"].astype(bool)
        K[kind] = (good, CL.fold_of(P["gps"]), np.load(f"{D2}/{kind}_maps.npy", mmap_mode="r"))
    assert K, f"no rows in {D2}"; assert A.check or ("slides" in K and "zl" in K), "writing needs the slide and zero-lag rows"; bad = 0
    for t in A.models.split(","):
        c = {kind: np.zeros(len(g), np.float32) for kind, (g, f, M) in K.items()}
        for k in range(CL.NFOLD):
            m = Net().to(dev); m.load_state_dict(torch.load(f"{OUT}/cnn_{t}_fold{k}.pt", map_location=dev))
            for kind, (g, f, M) in K.items():
                i = np.where(g & (f == k))[0]
                if len(i): c[kind][i] = score(m, M, i, dev)
        if "inj" not in c: c["inj"] = np.zeros(0, np.float32)
        if A.check:
            ref = np.load(f"{R}/{t}_d2/cnn_scores.npz"); d = {kind: (float(np.abs(c[kind] - ref[kind]).max()) if len(c[kind]) else 0.0) for kind in K}; bad += int(max(d.values()) >= TOL)
            say(f"[apply score] check {A.run} {t} on {dev}: largest difference to the stored scores " + ", ".join(f"{kind} {d[kind]:.2e} ({len(c[kind])} rows)" for kind in K) + f" ({time.time() - T0:.0f} s)")
        else:
            np.savez(f"{R}/{t}_d2/cnn_scores.npz", **c); say(f"[apply score] {A.run} {t} on {dev}: " + ", ".join(f"{kind} {len(c[kind])} rows" for kind in K) + f" ({time.time() - T0:.0f} s)")
    sys.exit(4 if bad else 0)
else: sys.exit(f"unknown command {A.cmd}")
