"""seed_mean.py -- tags that share the rows of a base tag.

  --out T                  : WORK/cohchan/<run>/<T>_d2 = links to the rows and maps of the base tag, so that pool.py train can run with
                             COHPOOL_TAG=T and another COHPOOL_SEED
  --out T --of t1,t2,...   : the same links, and <T>_d2/cnn_scores.npz = mean over the tags t1,... of their CNN scores (same rows, checked)
  --base B                 : the base tag (default p4n)
<run>/<T> is a link to <run>/<base>. Reads <run>/<base>_d2/{slides,inj,zl}.npz and <run>/<t>_d2/cnn_scores.npz.
usage: seed_mean.py --out T [--of t1,t2,...] [--base B]"""
import settings as _S
import os, sys, argparse, numpy as np
import coh_lib as CL
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--of", default=""); ap.add_argument("--base", default="p4n"); A = ap.parse_args()
assert A.out != A.base and not A.out in A.of.split(",")
for r in _S.RUNS:
    B = f"{CL.ROOT}/{r}/{A.base}_d2"; D = f"{CL.ROOT}/{r}/{A.out}_d2"; os.makedirs(D, exist_ok=True)
    for f in ("slides.npz", "inj.npz", "zl.npz", "injtab.npz", "slides_maps.npy", "inj_maps.npy", "zl_maps.npy"):
        if os.path.exists(f"{B}/{f}") and not os.path.lexists(f"{D}/{f}"): os.symlink(f"{B}/{f}", f"{D}/{f}")
    if not os.path.lexists(f"{CL.ROOT}/{r}/{A.out}"): os.symlink(f"{CL.ROOT}/{r}/{A.base}", f"{CL.ROOT}/{r}/{A.out}")
    if A.of:
        Z = [np.load(f"{CL.ROOT}/{r}/{t}_d2/cnn_scores.npz") for t in A.of.split(",")]; n = {k: len(np.load(f"{B}/{f}")["gps"]) for k, f in (("slides", "slides.npz"), ("inj", "inj.npz"), ("zl", "zl.npz")) if os.path.exists(f"{B}/{f}")}
        for z in Z: assert all(len(z[k]) == n[k] for k in n), "tags do not share the rows of the base"
        np.savez(f"{D}/cnn_scores.npz", **{k: np.mean([z[k] for z in Z], 0).astype(np.float32) for k in n}, **({} if "inj" in n else {"inj": np.zeros(0, np.float32)})); print(f"[seed_mean] {r} {A.out}: mean of {A.of} on {n}", flush=True)
    else: print(f"[seed_mean] {r} {A.out}: links to {A.base}", flush=True)
