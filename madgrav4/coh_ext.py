"""Excess-power scan of 1 h chunks with a parametrised set of time slides, followed by the centred coherent columns of its triggers.

The scan is nxe_scan.scan_chunk; its slide list is set in this process only (nxe_scan.NSLIDE, nxe_scan.SLIDES), as coh_inject.py does.
Slides are s_j = 11 j s for j = J0..J1 (circular inside the chunk; the scan skips those with s_j >= the chunk's window span).
Reads the chunk list <WORK>/nettrig/lt_<run>/chunks.json (or <WORK>/cohchan/<run>/chunks.json when the first does not exist), the
strain files named in it and the run thresholds (nxe_scan.load_thr).
Writes per chunk, under <WORK>/cohchan/<run>/<tag>/: chunks/chunk_<idx>.npz (the scan's file, slide index local: 1..J1-J0+1; the zero lag
is recomputed by the scan and kept in that file) and feats/feats_<idx>.npz in the format of coh_feats (slide = global j; NXE >= 8;
clustered per slide at +-2 s loudest-first with nxe_bprep.tcluster, inside the chunk), plus npairs per global slide (livetime =
npairs * 0.25 s). --zl 1 keeps the zero-lag rows (slide 0) in the feats file; --zl 0 drops them. CPU only.
Usage: coh_ext.py --run o4a --j0 31 --j1 320 --tag ext --zl 0 --task T --ntask N [--only IDX ...]"""
import settings as _S
import os, sys, time, json, argparse, numpy as np
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import coh_feats as cf, coh_lib as CL
sc = cf.sc
from nxe_bprep import tcluster

def done(f):
    try: return os.path.exists(f) and bool(np.load(f)["done"])
    except Exception: return False

def feats_chunk(c, zf, out_f, j0, zl):
    idx, path, gs, ge, t0, t1 = c; z = np.load(zf); nk = int(z["nk"]); slides = z["slides"]; sl = z["slide"].astype(int); nxe = z["nxe"]; keep = np.zeros(len(sl), bool)
    for s in np.unique(sl):
        if s == 0 and not zl: continue
        m = np.where((sl == s) & (nxe >= CL.NXE_MIN))[0]
        if len(m): keep[m[tcluster(z["gps"][m], nxe[m])]] = True
    m = np.where(keep)[0]; n = len(m); gps = z["gps"][m]; tcen = z["tcen"][m].astype(np.float64); k0 = np.round((gps - t0 - 2.0) / sc.STRIDE).astype(np.int64) - 1
    gps_L = t0 + 2.0 + (cf.l1_window(k0, sl[m], nk, slides) + 1) * sc.STRIDE if n else np.zeros(0); tH = gps + tcen; tL = gps_L + tcen
    res = {k: np.full(n, np.nan, np.float32) for k in cf.COLS}; ok = np.zeros(n, bool)
    if n:
        yH, yL = cf.whitened(c); cuts = []
        for y, tc in ((yH, tH), (yL, tL)):
            nfin = np.concatenate([[0], np.cumsum(np.isfinite(y), dtype=np.int64)]); cuts.append(cf.cut(cf.bandlimit(y), np.round((tc - t0) * cf.FS).astype(np.int64), nfin))
        ok = cuts[0][1] & cuts[1][1]
        if ok.any():
            F = cf.feats(cuts[0][0][ok], cuts[1][0][ok])
            for k in cf.COLS: res[k][ok] = F[k]
    gsl = np.where(sl[m] == 0, 0, sl[m] + j0 - 1).astype(np.int16); gl = np.r_[0, np.arange(j0, j0 + len(slides) - 1)]
    tmp = out_f[:-4] + f".tmp{os.getpid()}.npz"
    np.savez(tmp, chunk=np.full(n, idx, np.int32), slide=gsl, gps=gps, gps_L=gps_L, tH=tH, tL=tL, ok=ok, **{k: z[k][m].astype(np.float32) for k in ("nxe", "s2", "tcen", "fcen", "R", "fracH")}, **res,
             nrow=n, npairs=z["npairs"], gslide=gl, t0=t0, t1=t1, nk=nk, done=True)
    os.replace(tmp, out_f); return n, int(ok.sum())

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--run", default="o4a"); ap.add_argument("--j0", type=int, default=31); ap.add_argument("--j1", type=int, default=320); ap.add_argument("--tag", default="ext")
    ap.add_argument("--zl", type=int, default=0); ap.add_argument("--task", type=int, default=0); ap.add_argument("--ntask", type=int, default=1); ap.add_argument("--only", type=int, nargs="*"); A = ap.parse_args()
    run = A.run; NT = f"{CL.M2SC}/nettrig"; D = f"{CL.ROOT}/{run}/{A.tag}"; os.makedirs(f"{D}/chunks", exist_ok=True); os.makedirs(f"{D}/feats", exist_ok=True)
    sc.SLIDES = [11.0 * j for j in range(A.j0, A.j1 + 1)]; sc.NSLIDE = len(sc.SLIDES)
    mf = f"{NT}/lt_{run}/chunks.json" if os.path.exists(f"{NT}/lt_{run}/chunks.json") else f"{CL.ROOT}/{run}/chunks.json"; L = [tuple(c) for c in json.load(open(mf))["chunks"]]; thr = sc.load_thr(run); T0 = time.time(); nd = 0
    todo = [c for c in L if ((c[0] in A.only) if A.only is not None else (c[0] % A.ntask == A.task)) and not done(f"{D}/feats/feats_{c[0]:05d}.npz")]
    print(f"[ext] {run} {A.tag} slides j = {A.j0}..{A.j1} zl {A.zl} task {A.task}/{A.ntask}: {len(todo)} chunks to do -> {D}", flush=True)
    for c in todo:
        idx, path, gs, ge, t0, t1 = c; zf = f"{D}/chunks/chunk_{idx:05d}.npz"; t = time.time()
        if not os.path.exists(zf):
            tmpd = f"{D}/chunks/tmp_{os.getpid()}"; os.makedirs(tmpd, exist_ok=True); sc.scan_chunk((run, idx, path, gs, ge, t0, t1, tmpd, thr, None)); os.replace(f"{tmpd}/chunk_{idx:05d}.npz", zf); os.rmdir(tmpd)
        ts = time.time() - t; n, nok = feats_chunk(c, zf, f"{D}/feats/feats_{idx:05d}.npz", A.j0, A.zl); nd += 1
        print(f"[ext] chunk {idx:05d} rows {n} ok {nok} | scan {ts:.0f} s feats {time.time()-t-ts:.0f} s | {nd}/{len(todo)} {time.time()-T0:.0f} s", flush=True)
    print(f"[ext] task {A.task} done {nd} chunks in {time.time()-T0:.0f} s", flush=True)
