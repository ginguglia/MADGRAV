"""Network excess-energy trigger statistics on H1+L1 strain.
Per window pair: gwpy-whiten a long context per leg, multi-resolution Hann STFT energy maps median-normalised per frequency row
(noise mean 1), then S1 (per-detector clusters, coincidence 15 ms), S2 (cWB-like network energy, L1 delay-maximised) and S3 (S2 with a
20 % subnet condition) on the central 1 s, for the centred window and its 4 neighbours at +-0.25, +-0.5 s (best-of-5)."""
import settings as _S
import os, sys, struct, zipfile, functools, numpy as np
from scipy import ndimage
from scipy.signal.windows import hann
os.environ.setdefault("OMP_NUM_THREADS", "1")
MG = _S.DATA; OUT = os.path.join(_S.WORK, "nettrig")
FS = 4096; WIN = 4.0; FLO, FHI = 16.0, 512.0; RES = (1 / 64, 1 / 32, 1 / 16, 1 / 8)
DELAYS_MS = (-10.0, -5.0, 0.0, 5.0, 10.0)
SHIFTS = (-0.5, -0.25, 0.0, 0.25, 0.5)
CTX_HALF = (32.0, 16.0, 8.0)
COINC_MS = 15.0; SUBNET = float(os.environ.get("NT_SUBNET", 0.20)); BPIX = 0.01
LN2 = float(np.log(2))
THR_DEFAULT = {"leg": {R: -np.log(BPIX) for R in RES}, "net": {R: 6.638 for R in RES}}
EDGE_SAMPLES = 2 * FS

_SEGS = {}
def segments(run, det):
    """Sorted (gps_start, path) list of the strain files of a run and detector, from strain.segments (imported on first use)."""
    if (run, det) not in _SEGS:
        os.environ.setdefault("MADGRAV_ROOT", MG)
        import strain
        _SEGS[(run, det)] = strain.segments(run, det)
    return _SEGS[(run, det)]
@functools.lru_cache(maxsize=64)
def strain_mmap(path):
    """(gps_start, gps_end, memmap float32) for an uncompressed .npz -- the strain member is mapped, not read (files are up to 1.9 GB)."""
    z = np.load(path); gs, ge = float(z["gps_start"]), float(z["gps_end"]); assert int(z["fs"]) == FS
    with zipfile.ZipFile(path) as zf:
        info = zf.getinfo("strain.npy"); assert info.compress_type == 0, path
        with zf.open(info) as f:
            ver = np.lib.format.read_magic(f); shape, _, dtype = getattr(np.lib.format, f"read_array_header_{ver[0]}_{ver[1]}")(f); hlen = f.tell()
    with open(path, "rb") as f:
        f.seek(info.header_offset); n, m = struct.unpack("<4s5H3I2H", f.read(30))[-2:]
    off = info.header_offset + 30 + n + m + hlen
    return gs, ge, np.memmap(path, dtype=dtype, mode="r", offset=off, shape=shape)
def find_file(run, det, g, half):
    """Strain file whose segment contains [g-half, g+half] (gps_end read from the npz header, cheap)."""
    for s, p in [sp for sp in segments(run, det) if sp[0] <= g - half][::-1][:4]:
        gs, ge, _ = strain_mmap(p)
        if gs <= g - half and ge >= g + half: return p
    return None
def context(run, det, g):
    """Longest available context (64/32/16 s) centred on g: (float64 array, half) or (None, None)."""
    for half in CTX_HALF:
        p = find_file(run, det, g, half)
        if p is None: continue
        gs, ge, x = strain_mmap(p); i0 = int(round((g - half - gs) * FS)); w = np.asarray(x[i0:i0 + int(2 * half * FS)], np.float64)
        if len(w) == int(2 * half * FS) and np.all(np.isfinite(w)): return w, half
    return None, None

def whiten(x, half):
    """gwpy TimeSeries.whiten(fduration=4) with a 4 s median ASD (overlap 2 s); returns the central 6 s (covers the 5 window centres)."""
    from gwpy.timeseries import TimeSeries
    y = TimeSeries(x, sample_rate=FS).whiten(fftlength=4, overlap=2, method="median", fduration=4).value
    c = len(y) // 2; return np.asarray(y[c - 3 * FS: c + 3 * FS], np.float64)
def leg_whitened(run, det, g):
    """Whitened 6 s around g for one leg, or None when no >= 16 s finite context exists."""
    x, half = context(run, det, g)
    return None if x is None else whiten(x, half)
class Res:
    """One STFT resolution: frames of N samples, hop N/2, Hann; column centre times relative to the 6 s series centre."""
    def __init__(self, R):
        self.R = R; self.N = int(round(R * FS)); self.hop = self.N // 2; self.win = hann(self.N, sym=False)
        f = np.arange(self.N // 2 + 1) * FS / self.N; self.fsel = (f >= FLO) & (f <= FHI); self.f = f[self.fsel]; self.df = FS / self.N
        nfr = (6 * FS - self.N) // self.hop + 1; self.t = (np.arange(nfr) * self.hop + self.N / 2) / FS - 3.0
    def energy(self, y):
        fr = np.lib.stride_tricks.sliding_window_view(y, self.N)[::self.hop] * self.win
        X = np.fft.rfft(fr, axis=1)[:, self.fsel]; return (X.real ** 2 + X.imag ** 2).T
    def norm(self, E, dk):
        """Row-median normalisation over the 4 s window centred at dk (x ln2 -> noise mean 1); returns the central 1 s and its times."""
        m4 = (self.t >= dk - 2) & (self.t < dk + 2); m1 = (self.t >= dk - 0.5) & (self.t < dk + 0.5)
        med = np.median(E[:, m4], axis=1); med[med <= 0] = np.inf
        return E[:, m1] / med[:, None] * LN2, self.t[m1]
RESOLUTIONS = [Res(R) for R in RES]
S8 = np.ones((3, 3), int)
def clusters(En, thr, excess_of, t, f, keep=None):
    """Label pixels En > thr (8-connected); return list of (excess, tcen, fcen, extra) via excess_of(label_img, index)."""
    lab, n = ndimage.label(En > thr, structure=S8)
    if n == 0: return []
    idx = np.arange(1, n + 1); ex, extra = excess_of(lab, idx)
    com = np.array(ndimage.center_of_mass(En, lab, idx)).reshape(-1, 2)
    ti = np.broadcast_to(np.arange(En.shape[1]), En.shape); t0, t1 = ndimage.minimum(ti, lab, idx), ndimage.maximum(ti, lab, idx)
    out = [(float(ex[i]), float(np.interp(com[i, 1], np.arange(len(t)), t)), float(np.interp(com[i, 0], np.arange(len(f)), f)), tuple(e[i] for e in extra),
            (float(t[int(t0[i])]), float(t[int(t1[i])]))) for i in range(n)]
    return [o for o in out if keep is None or keep(o)]
def best(cl):
    return max(cl, key=lambda o: o[0]) if cl else (np.nan, np.nan, np.nan, (), (np.nan, np.nan))

def pair_stats(yH, yL, thr=None):
    """All statistics for the 5 window shifts; dict of (5,) arrays. yH, yL whitened 6 s series (t=0 at the centre)."""
    thr = thr or THR_DEFAULT; K = len(SHIFTS); o = {}
    for k in ("S1", "S1_H", "S1_L", "S1_tH", "S1_tL", "S1_coinc", "S1_coinc_cen", "S1_RH", "S1_RL", "S2", "S2_R", "S2_t", "S2_f", "S2_fracH", "S3", "S3_R", "S3_t", "S3_f", "S3_fracH"):
        o[k] = np.full(K, np.nan)
    o["e1_H"], o["e1_L"] = bb_energy(yH), bb_energy(yL)
    dsh = [int(round(d * 1e-3 * FS)) for d in DELAYS_MS]
    EH = [r.energy(yH) for r in RESOLUTIONS]; EL = [[r.energy(np.roll(yL, -d)) for d in dsh] for r in RESOLUTIONS]
    for ik, dk in enumerate(SHIFTS):
        legbest = {"H": (-np.inf,) * 6, "L": (-np.inf,) * 6}; netbest = (-np.inf,) * 4; subbest = (-np.inf,) * 4
        for ir, r in enumerate(RESOLUTIONS):
            H, t = r.norm(EH[ir], dk); Ls = [r.norm(E, dk)[0] for E in EL[ir]]; L0 = Ls[len(dsh) // 2]; Lmax = np.max(Ls, axis=0)
            for leg, E in (("H", H), ("L", L0)):
                b = best(clusters(E, thr["leg"][r.R], lambda lab, idx, E=E: (ndimage.sum_labels(E - 1, lab, idx), ()), t, r.f))
                if np.isfinite(b[0]) and b[0] > legbest[leg][0]: legbest[leg] = (b[0], b[1], b[2], r.R, b[4][0] - r.hop / FS / 2, b[4][1] + r.hop / FS / 2)
            En = H + Lmax
            def ex_net(lab, idx, H=H, Lmax=Lmax, En=En):
                return ndimage.sum_labels(En - 2, lab, idx), (ndimage.sum_labels(H - 1, lab, idx), ndimage.sum_labels(Lmax - 1, lab, idx))
            cl = clusters(En, thr["net"][r.R], ex_net, t, r.f)
            b = best(cl)
            if np.isfinite(b[0]) and b[0] > netbest[0]: netbest = (b[0], b[1], b[2], r.R, b[3])
            b = best([c for c in cl if c[0] > 0 and min(c[3][0], c[3][1]) / c[0] >= SUBNET])
            if np.isfinite(b[0]) and b[0] > subbest[0]: subbest = (b[0], b[1], b[2], r.R, b[3])
        cH, cL = legbest["H"], legbest["L"]; fin = np.isfinite(cH[0]) and np.isfinite(cL[0])
        coinc = bool(fin and max(cH[4] - cL[5], cL[4] - cH[5]) <= COINC_MS * 1e-3); coinc_cen = bool(fin and abs(cH[1] - cL[1]) <= COINC_MS * 1e-3)
        s1 = (max(cH[0], 0) + max(cL[0], 0)) if coinc else max(cH[0] if np.isfinite(cH[0]) else 0, cL[0] if np.isfinite(cL[0]) else 0, 0)
        o["S1"][ik] = np.sqrt(s1); o["S1_coinc"][ik] = coinc; o["S1_coinc_cen"][ik] = coinc_cen
        for leg, c in (("H", cH), ("L", cL)):
            if np.isfinite(c[0]): o[f"S1_{leg}"][ik], o[f"S1_t{leg}"][ik], o[f"S1_R{leg}"][ik] = c[0], c[1], c[3]
        for name, b in (("S2", netbest), ("S3", subbest)):
            if np.isfinite(b[0]):
                o[name][ik] = np.sqrt(max(b[0], 0)); o[f"{name}_R"][ik], o[f"{name}_t"][ik], o[f"{name}_f"][ik] = b[3], b[1], b[2]
                o[f"{name}_fracH"][ik] = b[4][0] / b[0] if b[0] > 0 else np.nan
            else: o[name][ik] = 0.0
    return o
def bb_energy(y, lo=20.0, hi=300.0):
    """Per-leg broadband 1 s excess-energy proxy: band-pass the centred 4 s window, max over sliding 1 s
    windows (step 1/8 s) of sum(y^2) in the central 2 s. Raw value; z = (e1 - median_bg) / MAD_bg is formed from the background."""
    w = y[FS: 5 * FS]; X = np.fft.rfft(w); f = np.fft.rfftfreq(len(w), 1 / FS); X[(f < lo) | (f > hi)] = 0; v = np.fft.irfft(X, n=len(w))[FS: 3 * FS]
    return float(max(np.sum(v[i:i + FS] ** 2) for i in range(0, FS + 1, FS // 8)))

def window_stats(run, gps_H1, gps_L1, best_of_5=True, thr=None):
    """Flat dict for one window pair (H1 centred at gps_H1, L1 at gps_L1; both shifted together for the best-of-5).
    Keys: S1,S2,S3 (5,) per shift plus *_c (centred) and *_b (best-of-5, max), k_b (argmax shift of S2), ok flag. NaN rows if a leg has
    no >= 16 s finite context."""
    yH = leg_whitened(run, "H1", gps_H1); yL = leg_whitened(run, "L1", gps_L1)
    if yH is None or yL is None:
        o = pair_stats(np.random.default_rng(0).standard_normal(6 * FS), np.random.default_rng(1).standard_normal(6 * FS), thr)
        o = {k: np.full_like(np.asarray(v, float), np.nan) for k, v in o.items()}; o["ok"] = 0
    else:
        o = pair_stats(yH, yL, thr); o["ok"] = 1
    if not best_of_5:
        for k, v in list(o.items()):
            if isinstance(v, np.ndarray) and v.shape == (len(SHIFTS),): v[[0, 1, 3, 4]] = np.nan
    for s in ("S1", "S2", "S3"):
        o[f"{s}_c"] = float(o[s][2]); o[f"{s}_b"] = float(np.nanmax(o[s])) if np.any(np.isfinite(o[s])) else np.nan
    o["k_b"] = int(np.nanargmax(o["S2"])) if np.any(np.isfinite(o["S2"])) else -1
    o["gps_H1"], o["gps_L1"] = gps_H1, gps_L1
    return o

def calibrate_thr(pairs, run, q=1 - BPIX):
    """Black-pixel thresholds per resolution for leg and net maps: the (1-BPIX) quantile of normalised noise pixels (central 1 s,
    centred window) over the given list of (gps_H1, gps_L1) noise pairs."""
    acc = {"leg": {r.R: [] for r in RESOLUTIONS}, "net": {r.R: [] for r in RESOLUTIONS}}; dsh = [int(round(d * 1e-3 * FS)) for d in DELAYS_MS]
    for gH, gL in pairs:
        yH, yL = leg_whitened(run, "H1", gH), leg_whitened(run, "L1", gL)
        if yH is None or yL is None: continue
        for r in RESOLUTIONS:
            H, _ = r.norm(r.energy(yH), 0.0); Ls = [r.norm(r.energy(np.roll(yL, -d)), 0.0)[0] for d in dsh]
            acc["leg"][r.R] += [H.ravel(), Ls[len(dsh) // 2].ravel()]; acc["net"][r.R].append((H + np.max(Ls, axis=0)).ravel())
    thr = {kind: {R: float(np.quantile(np.concatenate(v), q)) for R, v in d.items()} for kind, d in acc.items()}
    thr["net_mean"] = {R: float(np.mean(np.concatenate(v))) for R, v in acc["net"].items()}
    return thr
