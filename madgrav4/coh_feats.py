"""Centred coherent columns for the clustered excess-power (NXE) triggers of one 1 h chunk.

For a chunk of <WORK>/nettrig/lt_<run>: whiten H1 and L1 exactly as the scan does (nxe_scan.whiten_chunk: gwpy median whitening, 64 s
contexts at a 32 s hop), band-limit to 16-512 Hz (Butterworth order 4, zero-phase, whole chunk), and for every clustered trigger of the
chunk (triggers_clustered.npz, zero-lag and all slides) with nxe >= COH_NXE_MIN cut 1 s of H1 and 1 s of L1 and call cohpix.feats.

Conventions (those of nxe_scan.py; --verify checks the slide convention):
- trigger row: gps = t0 + 2 + k*0.25 is the CENTRE of the scan's 1 s analysis window (k = 1..nk; zero-based window index k0 = k - 1);
  tcen is the energy-weighted centroid time of the best cluster relative to that centre, in [-0.5, 0.5] s.
  Cluster time: tH = gps + tcen. Accuracy: the centroid is an average over columns of hop R/2 (7.8-62.5 ms) of the H1 + delay-maximised
  L1 map, so it follows the energy centroid, not the merger (long chirps: centroid earlier than the peak by tens of ms). Grid.t1 labels
  the first column -0.5 + hop/2FS while the frame centre is at -0.5 exactly (frame i spans samples [i*hop, i*hop+2*hop)), so tcen is
  late by R/4 = 3.9 / 7.8 / 15.6 / 31.2 ms for R = 1/64 .. 1/8 s. COH_TCORR=1 subtracts R/4 (default 0: the cut is centred on
  gps + tcen as written in the trigger file; the offset is <= 3 % of the 1 s window).
- slide j (s_j = 11*j s, q = 44*j windows): the scan pairs H1 window k0 with L1 window (k0 + q) mod nk (Lq = np.roll(Lm, -q, axis=1)).
  So the L1 data are LATER by s_j, wrapping at the end of the window grid onto its start (period nk*0.25 s, not the chunk length):
  gps_L = t0 + 2 + (((k0 + q) mod nk) + 1)*0.25, and the L1 cut is centred on tL = gps_L + tcen (same tcen: the centroid is measured
  on the paired map). Zero-lag: gps_L = gps.
- ok = False when the 1 s cut +- COH_MARGIN s (default 0.25) leaves the chunk or touches samples the scan does not whiten (NaN) in
  either detector; the statistics of such rows are NaN.
- COH_PHYS=1 (default): the lag search of cohpix is restricted to +-41 samples (10.0 ms at 4096 Hz, the H1-L1 light travel time) by
  setting cohpix.LAG in this process only (the default of cohpix is +-45). The sign of the correlation stays free (|C|) and is
  returned in csign. The off-source control keeps the 92 lags of cohpix at 60-105 samples (83 on-source lags under COH_PHYS=1).

Reads <WORK>/nettrig/lt_<run>/chunks.json, triggers_clustered.npz, chunks/chunk_<chunk:05d>.npz and the strain files named in chunks.json.
Writes <WORK>/cohchan/<run>/feats/feats_<chunk:05d>.npz, rows in the order of triggers_clustered.npz.
CPU only. Usage: coh_feats.py --run o4a --only 82 | --task T --ntask N [--force] ; --verify IDX for the slide-convention check."""
import settings as _S
import os, sys, time, json, argparse, numpy as np
os.environ.setdefault("OMP_NUM_THREADS", "1")
MG = _S.DATA; M2SC = _S.WORK; NT = f"{M2SC}/nettrig"
os.environ.setdefault("MADGRAV_ROOT", MG)
import nxe_scan as sc, cohpix
FS = sc.FS; HALF = FS // 2
NXE_MIN = float(os.environ.get("COH_NXE_MIN", 9.0)); PHYS = os.environ.get("COH_PHYS", "1") == "1"; TCORR = os.environ.get("COH_TCORR", "0") == "1"
MARGIN = float(os.environ.get("COH_MARGIN", 0.25)); BAND = (16.0, 512.0); LAG_PHYS = 41
COLS = ("rho", "cc", "enpix", "lratio", "csign", "alag", "ires", "rho_off", "cc_off", "rho_r0", "rho_r1", "rho_r2", "rho_r3")
TRIG = ("slide", "gps", "nxe", "s2", "tcen", "fcen", "R", "fracH")

def feats(A, B):
    """cohpix.feats with the lag window chosen here (process-local; restored afterwards)."""
    old = cohpix.LAG
    try:
        if PHYS: cohpix.LAG = LAG_PHYS
        return cohpix.feats(A, B, batch=256)
    finally: cohpix.LAG = old

def bandlimit(y):
    """Zero-phase 16-512 Hz on the whole chunk; NaN samples (not whitened) are zero-filled for the filter and restored."""
    from scipy.signal import butter, sosfiltfilt
    bad = ~np.isfinite(y); sos = butter(4, BAND, btype="bandpass", fs=FS, output="sos")
    z = sosfiltfilt(sos, np.where(bad, 0.0, y).astype(np.float64)).astype(np.float32); z[bad] = np.nan
    return z

def l1_window(k0, slide, nk, slides):
    """Zero-based L1 window index the scan paired with H1 window k0 on slide index `slide` (0 = zero-lag)."""
    q = np.round(np.asarray(slides)[slide] / sc.STRIDE).astype(np.int64)
    return (k0 + q) % nk

def whitened(c):
    idx, path, gs, ge, t0, t1 = c
    yH = sc.whiten_chunk(path, gs, ge, t0, t1); yL = sc.whiten_chunk(path.replace("_H1.npz", "_L1.npz"), gs, ge, t0, t1)
    return yH, yL

def cut(y, cen, nfin):
    """[m, FS] float32 cuts centred on sample indices cen; ok where the cut +- margin is inside the chunk and whitened."""
    mg = int(round(MARGIN * FS)); n = len(y); ok = (cen - HALF - mg >= 0) & (cen + HALF + mg <= n)
    c = np.where(ok, cen, HALF + mg); ok &= (nfin[c + HALF + mg] - nfin[c - HALF - mg]) == FS + 2 * mg
    X = np.zeros((len(cen), FS), np.float32)
    for i in np.where(ok)[0]: X[i] = y[cen[i] - HALF: cen[i] + HALF]
    return X, ok

def do_chunk(run, c, T, out_f):
    idx, path, gs, ge, t0, t1 = c; T0 = time.time()
    z = np.load(f"{NT}/lt_{run}/chunks/chunk_{idx:05d}.npz"); nk = int(z["nk"]); slides = z["slides"]; assert float(z["t0"]) == t0
    m = np.where((T["chunk"] == idx) & (T["nxe"] >= NXE_MIN))[0]; n = len(m)
    tr = {k: T[k][m] for k in TRIG}; gps = tr["gps"]; tcen = tr["tcen"].astype(np.float64)
    k0 = np.round((gps - t0 - 2.0) / sc.STRIDE).astype(np.int64) - 1
    assert n == 0 or (np.abs(t0 + 2.0 + (k0 + 1) * sc.STRIDE - gps).max() < 1e-6 and k0.min() >= 0 and k0.max() < nk), (idx, "gps off the window grid")
    gps_L = t0 + 2.0 + (l1_window(k0, tr["slide"].astype(int), nk, slides) + 1) * sc.STRIDE
    dt = tcen - (tr["R"].astype(np.float64) / 4 if TCORR else 0.0); tH = gps + dt; tL = gps_L + dt
    res = {k: np.full(n, np.nan, np.float32) for k in COLS}; ok = np.zeros(n, bool); tw = tf = 0.0
    if n:
        yH, yL = whitened(c); tw = time.time() - T0
        cuts = []
        for y, tc in ((yH, tH), (yL, tL)):
            nfin = np.concatenate([[0], np.cumsum(np.isfinite(y), dtype=np.int64)]); y = bandlimit(y)
            cuts.append(cut(y, np.round((tc - t0) * FS).astype(np.int64), nfin)); del y
        del yH, yL
        ok = cuts[0][1] & cuts[1][1]; T1 = time.time()
        if ok.any():
            F = feats(cuts[0][0][ok], cuts[1][0][ok])
            for k in COLS: res[k][ok] = F[k]
        tf = time.time() - T1
    tmp = out_f[:-4] + f".tmp{os.getpid()}.npz"
    np.savez(tmp, chunk=np.full(n, idx, np.int32), slide=tr["slide"].astype(np.int16), gps=gps, gps_L=gps_L, tH=tH, tL=tL, ok=ok,
             **{k: tr[k].astype(np.float32) for k in ("nxe", "s2", "tcen", "fcen", "R", "fracH")}, **res,
             nrow=n, nxe_min=NXE_MIN, phys=PHYS, lag=LAG_PHYS if PHYS else cohpix.LAG, tcorr=TCORR, margin=MARGIN, band=np.array(BAND), t0=t0, t1=t1, nk=nk,
             sec=time.time() - T0, sec_whiten=tw, sec_feats=tf, done=True)
    os.replace(tmp, out_f)
    return n, int(ok.sum()), time.time() - T0, tw, tf

def complete(f):
    """Output exists, loads, and was written to the end with the present selection."""
    if not os.path.exists(f): return False
    try:
        z = np.load(f); return bool(z["done"]) and len(z["rho"]) == int(z["nrow"]) and float(z["nxe_min"]) == NXE_MIN and bool(z["phys"]) == PHYS and bool(z["tcorr"]) == TCORR
    except Exception: return False

def verify(run, c, T, nex=3):
    """Slide convention: recompute NXE (nettrig.pair_stats, centred window, run thresholds) on 6 s legs cut from this script's whitening,
    with L1 taken at the stated convention (+s, wrapped on the window grid) and at the opposite one (-s); only the first reproduces the file."""
    idx, path, gs, ge, t0, t1 = c; z = np.load(f"{NT}/lt_{run}/chunks/chunk_{idx:05d}.npz"); nk = int(z["nk"]); slides = z["slides"]; thr = sc.load_thr(run)
    yH, yL = whitened(c); m = np.where(T["chunk"] == idx)[0]; n = len(yH)
    def nxe_at(gH, gL):
        a = int(round((gH - t0) * FS)); b = int(round((gL - t0) * FS))
        if min(a, b) < 3 * FS or max(a, b) + 3 * FS > n: return np.nan
        h = yH[a - 3 * FS: a + 3 * FS].astype(np.float64); l = yL[b - 3 * FS: b + 3 * FS].astype(np.float64)
        return float(sc.nt.pair_stats(h, l, thr)["S3"][2]) if np.isfinite(h).all() and np.isfinite(l).all() else np.nan
    for name, sel in (("zero-lag", T["slide"][m] == 0), ("slide", (T["slide"][m] > 0) & (T["slide"][m] <= 15)), ("slide", T["slide"][m] > 15)):
        mm = m[sel]; mm = mm[np.argsort(-T["nxe"][mm])][:nex]
        for i in mm:
            g = T["gps"][i]; s = int(T["slide"][i]); k0 = int(round((g - t0 - 2.0) / sc.STRIDE)) - 1; q = int(round(slides[s] / sc.STRIDE))
            gp = t0 + 2.0 + ((k0 + q) % nk + 1) * sc.STRIDE; gm = t0 + 2.0 + ((k0 - q) % nk + 1) * sc.STRIDE
            print(f"[verify] chunk {idx} {name} slide {s:2d} (s = {slides[s]:5.0f} s) gps_H {g:.2f} file nxe {T['nxe'][i]:6.2f} | L1 at +s (gps_L {gp:.2f}, wrapped {gp < g}): {nxe_at(g, gp):6.2f} | L1 at -s: {nxe_at(g, gm):6.2f}", flush=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--run", default="o4a"); ap.add_argument("--task", type=int, default=0); ap.add_argument("--ntask", type=int, default=1)
    ap.add_argument("--only", type=int, nargs="*"); ap.add_argument("--force", action="store_true"); ap.add_argument("--verify", type=int, nargs="*"); A = ap.parse_args()
    run = A.run; D = f"{NT}/lt_{run}"; out = f"{M2SC}/cohchan/{run}/feats"; os.makedirs(out, exist_ok=True)
    L = [tuple(c) for c in json.load(open(f"{D}/chunks.json"))["chunks"]]; Z = np.load(f"{D}/triggers_clustered.npz"); T = {k: Z[k] for k in ("chunk",) + TRIG}
    if A.verify:
        for c in L:
            if c[0] in A.verify: verify(run, c, T)
        sys.exit(0)
    have = set(int(f[6:11]) for f in os.listdir(D + "/chunks") if f.startswith("chunk_") and f.endswith(".npz"))
    todo = [c for c in L if c[0] in have and (c[0] in A.only if A.only is not None else c[0] % A.ntask == A.task) and (A.force or not complete(f"{out}/feats_{c[0]:05d}.npz"))]
    print(f"[coh] {run} task {A.task}/{A.ntask}: {len(todo)} chunks to do | nxe >= {NXE_MIN} phys {PHYS} (lag +-{LAG_PHYS if PHYS else cohpix.LAG}) tcorr {TCORR} margin {MARGIN} | out {out}", flush=True)
    T0 = time.time(); ntot = 0
    for i, c in enumerate(todo):
        n, nok, sec, tw, tf = do_chunk(run, c, T, f"{out}/feats_{c[0]:05d}.npz"); ntot += n
        print(f"[coh] chunk {c[0]:05d} rows {n} ok {nok} | {sec:.1f}s (whiten {tw:.1f} feats {tf:.1f}) | {i+1}/{len(todo)} {time.time()-T0:.0f}s", flush=True)
    print(f"[coh] task {A.task} done {len(todo)} chunks, {ntot} rows in {time.time()-T0:.0f}s", flush=True)
