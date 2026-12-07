"""Coherent time-frequency maps and shape columns for the rows that pass stage 1 of the coherent channel.

For a row: the same centred 1 s cuts as coh_feats (H1 at tH, L1 at tL, whitened as the scan, 16-512 Hz). Two resolutions (STFT 256 / hop 32
and 1024 / hop 64 samples, Hann, 20-500 Hz), each normalised to its median power. One lag (within +-41 samples) and one sign for the row:
those that maximise the cross-power summed over the loudest 1 % pixels (H1 + L1 power), added over the two resolutions.
Maps [6, 48, 64] (float16, sign * log1p|x|): per resolution power H1, power L1, signed cross-power Re(H conj(L) e^{i phi(lag)}) * sign,
resampled bilinearly on 48 log-spaced frequencies x 64 times.
Columns per resolution (suffix _a = 256, _b = 1024): fpos (coherent fraction of the loud pixels), tcs / dur, fcs / bw (centroid and rms of
the positive cross-power of the loud pixels in time and frequency), conc (share of the positive cross-power in its loudest 1 %),
track columns: for 40 Newtonian chirp masses (2-200 Msun) and every frame as coalescence time, the cross-power summed along
f(t) = K(Mc) (tc - t)^(-3/8) (+-1 frequency bin) over sqrt(number of frames): tr (maximum), trmc (log10 Mc there), trtc (its frame / nt),
trmed (median over Mc of the maximum over tc), rv (the same maximum on the time-reversed map), dtr = tr - rv, dmed = tr - trmed.
Row columns: mlag, msign, cmax (normalised cross-power at the chosen lag).
Waveform content: the one-parameter track f(t) only. CPU only.

Reads the chunk list <lt>/chunks.json (--lt, default <WORK>/nettrig/lt_<run>) and the strain files named in it. Paths below are relative
to <WORK>/cohchan/<run>:
  --kind slides  rows listed in --sel (default sel_stage1.npz) with their times from <dir>/feats_<idx>.npz (--dir, default feats);
                 writes <out>/maps_<idx>.npz (--out, default maps)
  --kind inj     injection seeds of inj/feats_<idx>.npz that pass the guards and stage 1 (<WORK>/cohchan/o4a/trees.joblib), on the
                 strain re-injected by coh_inject; writes inj/maps_<idx>.npz
usage: coh_maps.py --run o4a --kind slides|inj --task T --ntask N [--only IDX ...] [--dir feats2 --sel sel_stage1_x.npz --out maps2] [--lt DIR]"""
import os, sys, time, json, glob, argparse, numpy as np
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
FS = 4096; RESM = ((256, 32), (1024, 64)); FLO, FHI = 20.0, 500.0; NF, NTB = 48, 64; LAG = 41; BPP = 0.01
FGRID = np.geomspace(FLO, FHI, NF); MC = np.geomspace(2.0, 200.0, 40); TSUN = 4.925491e-6
PER = ("fpos", "tcs", "dur", "fcs", "bw", "conc", "tr", "trmc", "trtc", "trmed", "rv", "dtr", "dmed")
SCOLS = tuple(f"{k}_{s}" for s in "ab" for k in PER) + ("mlag", "msign", "cmax")

def stft(x, n, hop):
    nt = (x.shape[1] - n) // hop + 1; idx = np.arange(n)[None, :] + hop * np.arange(nt)[:, None]
    F = np.fft.rfft(x[:, idx] * np.hanning(n).astype(np.float32), axis=2); f = np.fft.rfftfreq(n, 1.0 / FS); k = (f >= FLO) & (f <= FHI)
    return np.transpose(F[:, :, k], (0, 2, 1)).astype(np.complex64), f[k]

def resample(M, f):
    """[m, nf, nt] -> [m, NF, NTB], bilinear."""
    fi = np.clip((FGRID - f[0]) / (f[1] - f[0]), 0, len(f) - 1 - 1e-6); ti = np.linspace(0, M.shape[2] - 1 - 1e-6, NTB)
    f0 = fi.astype(int); wf = (fi - f0)[None, :, None]; t0 = ti.astype(int); wt = (ti - t0)[None, None, :]
    A = M[:, f0][:, :, t0]; B = M[:, f0 + 1][:, :, t0]; C = M[:, f0][:, :, t0 + 1]; D = M[:, f0 + 1][:, :, t0 + 1]
    return (1 - wf) * (1 - wt) * A + wf * (1 - wt) * B + (1 - wf) * wt * C + wf * wt * D

def track_plan(f, nt, hop):
    """per chirp mass: frames-before-coalescence k and frequency bin of the Newtonian track inside the band."""
    df = f[1] - f[0]; plan = []
    for mc in MC:
        K = (1.0 / np.pi) * (5.0 / 256.0) ** 0.375 * (mc * TSUN) ** -0.625; k = np.arange(1, nt); fk = K * (k * hop / FS) ** -0.375
        ok = (fk >= FLO) & (fk <= FHI); plan.append((k[ok], np.clip(np.round((fk[ok] - f[0]) / df).astype(int), 0, len(f) - 1)))
    return plan

def track_max(Xb, plan):
    """Xb [m, nf, nt] band-summed signed cross-power -> per chirp mass the maximum over tc of the normalised track sum, and its frame."""
    m, nf, nt = Xb.shape; best = np.zeros((m, len(plan)), np.float32); arg = np.zeros((m, len(plan)), np.int32)
    for i, (k, b) in enumerate(plan):
        if len(k) < 3: continue
        S = np.zeros((m, nt), np.float32); n = np.zeros(nt, np.float32)
        for kk, bb in zip(k, b): S[:, kk:] += Xb[:, bb, :nt - kk]; n[kk:] += 1
        S = np.where(n[None, :] >= 3, S / np.sqrt(np.maximum(n, 1))[None, :], 0.0); arg[:, i] = S.argmax(1); best[:, i] = S[np.arange(m), arg[:, i]]
    return best, arg

def one_batch(A, B):
    m = len(A); R = []; lags = np.arange(-LAG, LAG + 1); Csum = np.zeros((m, len(lags)), np.float64)
    for n, hop in RESM:
        H, f = stft(A, n, hop); L, _ = stft(B, n, hop); pH = np.abs(H) ** 2; pL = np.abs(L) ** 2
        H = H / np.sqrt(np.median(pH.reshape(m, -1), 1) / np.log(2.0) + 1e-30)[:, None, None]; L = L / np.sqrt(np.median(pL.reshape(m, -1), 1) / np.log(2.0) + 1e-30)[:, None, None]
        pH = np.abs(H) ** 2; pL = np.abs(L) ** 2; P = (pH + pL).reshape(m, -1); npx = P.shape[1]; k = max(4, int(round(BPP * npx)))
        sel = (P >= np.partition(P, npx - k, axis=1)[:, npx - k][:, None]).reshape(pH.shape); G = (H * np.conj(L) * sel).sum(2)
        ph = np.exp(2j * np.pi * np.outer(f, lags) / FS).astype(np.complex64); Ea = (pH * sel).sum((1, 2)); Eb = (pL * sel).sum((1, 2))
        Csum += (G @ ph).real / np.sqrt(Ea * Eb + 1e-30)[:, None]; R.append((H, L, pH, pL, sel, f, ph, n, hop))
    j = np.abs(Csum).argmax(1); sg = np.sign(Csum[np.arange(m), j]).astype(np.float32); sg[sg == 0] = 1
    out = {k: np.zeros(m, np.float32) for k in SCOLS}; out["mlag"] = lags[j].astype(np.float32); out["msign"] = sg; out["cmax"] = (np.abs(Csum[np.arange(m), j]) / len(RESM)).astype(np.float32)
    maps = np.zeros((m, 3 * len(RESM), NF, NTB), np.float16)
    for r, (H, L, pH, pL, sel, f, ph, n, hop) in enumerate(R):
        s = "ab"[r]; X = ((H * np.conj(L)) * ph[:, j].T[:, :, None]).real * sg[:, None, None]; nf, nt = X.shape[1:]
        for c, M in enumerate((pH, pL, X)):
            y = resample(M, f); maps[:, 3 * r + c] = (np.sign(y) * np.log1p(np.abs(y))).astype(np.float16)
        Xs = X * sel; Xp = np.maximum(Xs, 0); tot = Xp.sum((1, 2)) + 1e-30; out[f"fpos_{s}"] = Xs.sum((1, 2)) / (np.abs(Xs).sum((1, 2)) + 1e-30)
        wt = Xp.sum(1) / tot[:, None]; tt = np.arange(nt) / nt; tc = (wt * tt).sum(1); out[f"tcs_{s}"] = tc; out[f"dur_{s}"] = np.sqrt((wt * (tt[None] - tc[:, None]) ** 2).sum(1))
        wf = Xp.sum(2) / tot[:, None]; fc = (wf * f).sum(1); out[f"fcs_{s}"] = fc; out[f"bw_{s}"] = np.sqrt((wf * (f[None] - fc[:, None]) ** 2).sum(1))
        Xa = np.maximum(X, 0).reshape(m, -1); kk = max(4, int(round(BPP * Xa.shape[1]))); out[f"conc_{s}"] = np.partition(Xa, Xa.shape[1] - kk, axis=1)[:, -kk:].sum(1) / (Xa.sum(1) + 1e-30)
        Xb = X.astype(np.float32).copy(); Xb[:, 1:] += X[:, :-1]; Xb[:, :-1] += X[:, 1:]; plan = track_plan(f, nt, hop)
        best, arg = track_max(Xb, plan); rbest, _ = track_max(Xb[:, :, ::-1], plan); i = best.argmax(1); ar = np.arange(m)
        out[f"tr_{s}"] = best[ar, i]; out[f"trmc_{s}"] = np.log10(MC[i]); out[f"trtc_{s}"] = arg[ar, i] / nt; out[f"trmed_{s}"] = np.median(best, 1); out[f"rv_{s}"] = rbest.max(1)
        out[f"dtr_{s}"] = out[f"tr_{s}"] - out[f"rv_{s}"]; out[f"dmed_{s}"] = out[f"tr_{s}"] - out[f"trmed_{s}"]
    return maps, {k: np.asarray(v, np.float32) for k, v in out.items()}

def compute(A, B, batch=128):
    A = np.asarray(A, np.float32); B = np.asarray(B, np.float32); M = []; O = {k: [] for k in SCOLS}
    for c0 in range(0, len(A), batch):
        mp, o = one_batch(A[c0:c0 + batch], B[c0:c0 + batch]); M.append(mp)
        for k in SCOLS: O[k].append(o[k])
    return (np.concatenate(M) if M else np.zeros((0, 3 * len(RESM), NF, NTB), np.float16)), {k: (np.concatenate(v) if v else np.zeros(0, np.float32)) for k, v in O.items()}

def cuts_for(cf, yH, yL, tH, tL, t0):
    C = []
    for y, tc in ((yH, tH), (yL, tL)):
        nfin = np.concatenate([[0], np.cumsum(np.isfinite(y), dtype=np.int64)]); C.append(cf.cut(cf.bandlimit(y), np.round((tc - t0) * FS).astype(np.int64), nfin))
    return C[0][0], C[1][0], C[0][1] & C[1][1]

def save(f, frow, ok, maps, cols, extra):
    full = {k: np.full(len(frow), np.nan, np.float32) for k in SCOLS}; mp = np.zeros((len(frow),) + maps.shape[1:], np.float16); mp[ok] = maps
    for k in SCOLS: full[k][ok] = cols[k]
    tmp = f[:-4] + f".tmp{os.getpid()}.npz"; np.savez(tmp, frow=frow, mok=ok, maps=mp, **full, **extra, done=True); os.replace(tmp, f)

def done(f):
    try: return os.path.exists(f) and bool(np.load(f)["done"])
    except Exception: return False

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--run", default="o4a"); ap.add_argument("--kind", default="slides"); ap.add_argument("--task", type=int, default=0); ap.add_argument("--ntask", type=int, default=1)
    ap.add_argument("--only", type=int, nargs="*"); ap.add_argument("--dir", default="feats"); ap.add_argument("--sel", default="sel_stage1.npz"); ap.add_argument("--out", default="maps")
    ap.add_argument("--lt", default="", help="trigger directory of the run (default nettrig/lt_<run>)"); A = ap.parse_args()
    import coh_feats as cf, coh_lib as CL
    run = A.run; RR = f"{CL.ROOT}/{run}"; NT = A.lt or f"{CL.M2SC}/nettrig/lt_{run}"; L = [tuple(c) for c in json.load(open(f"{NT}/chunks.json"))["chunks"]]; T0 = time.time(); nrow = 0; nch = 0
    mine = lambda i: (i in A.only) if A.only is not None else (i % A.ntask == A.task)
    if A.kind == "slides":
        S = np.load(f"{RR}/{A.sel}"); out = f"{RR}/{A.out}"; os.makedirs(out, exist_ok=True); o = np.argsort(S["chunk"], kind="stable"); ch = S["chunk"][o]; fr = S["frow"][o]
        for c in L:
            idx = c[0]; f = f"{out}/maps_{idx:05d}.npz"
            if not mine(idx) or done(f): continue
            a, b = np.searchsorted(ch, [idx, idx + 1]); frow = fr[a:b]
            if len(frow) == 0: continue
            z = np.load(f"{RR}/{A.dir}/feats_{idx:05d}.npz"); yH, yL = cf.whitened(c); XA, XB, ok = cuts_for(cf, yH, yL, z["tH"][frow], z["tL"][frow], c[4]); del yH, yL
            maps, cols = compute(XA[ok], XB[ok]); save(f, frow, ok, maps, cols, dict(slide=z["slide"][frow], gps=z["gps"][frow], gps_L=z["gps_L"][frow])); nrow += len(frow); nch += 1
            if nch % 20 == 0: print(f"[maps] {nch} chunks {nrow} rows {time.time()-T0:.0f} s", flush=True)
    else:
        import joblib, coh_inject as ci
        J = joblib.load(f"{CL.ROOT}/o4a/trees.joblib"); cat = ci.catalogue(); out = f"{RR}/inj"
        for c in L:
            idx = c[0]; f = f"{out}/maps_{idx:05d}.npz"; ff = f"{out}/feats_{idx:05d}.npz"
            if not mine(idx) or done(f) or not os.path.exists(ff): continue
            z = np.load(ff, allow_pickle=True); D = {k: np.asarray(z[k]) for k in CL.COL}
            if len(D["rho"]) == 0: continue
            g = CL.guards(D, J["lr99"], inj=True); t = CL.tree_score(D, J["models"], g); frow = np.where(g & (t > CL.PRE_THR))[0]
            if len(frow) == 0: continue
            T, start, W = ci.draw(run, c, cat)
            with ci.patched(c, start, W): yH, yL = cf.whitened(c)
            XA, XB, ok = cuts_for(cf, yH, yL, z["tH"][frow], z["tL"][frow], c[4]); del yH, yL
            maps, cols = compute(XA[ok], XB[ok]); save(f, frow, ok, maps, cols, dict(inj=np.asarray(z["inj"])[frow], gps=D["gps"][frow], tree=t[frow])); nrow += len(frow); nch += 1
            if nch % 20 == 0: print(f"[maps] {nch} chunks {nrow} rows {time.time()-T0:.0f} s", flush=True)
    print(f"[maps] {A.kind} task {A.task}/{A.ntask} done: {nch} chunks, {nrow} rows, {time.time()-T0:.0f} s", flush=True)
