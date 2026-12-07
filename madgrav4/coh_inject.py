"""Injections through the seed stage of the coherent channel: simulated signals are added to the strain IN MEMORY and the excess-power
scan (nxe_scan.scan_chunk) is run at ZERO LAG ONLY on the injected data of one 1 h chunk.

How the strain is modified: nxe_scan reads strain only through nettrig.strain_mmap(path) -> (gs, ge, memmap) and only slices it
(x[i0:i0+n]). In this process nettrig.strain_mmap is replaced by a wrapper that returns an InjMmap whose slicing gives a float32 copy of
the memmap slice plus the overlapping scaled float32 waveforms. No file is written or modified; the slides are switched off by setting
nxe_scan.NSLIDE = 0 / SLIDES = [] in this process.

Injection recipe:
- banks: cbc = <DATA>/data/o1_o3_signal_bank_projected_2s_x10 (files signals_*.npz of 1024 rows, H1 and L1 projected, 2 s at 4096 Hz,
  peak at sample 4096, csv with total_mass); um = <DATA>/data/ultramassive_bank (same layout); burst = <WORK>/handbank/bursts, H1 array
  only as the base waveform, L1 = -(amplitude ratio) x the same waveform delayed by a random lag within +-10 ms (the stored L1 is not
  used). The directories can be set with COH_BANK_CBC, COH_BANK_UM, COH_BANK_BURST.
- SNR normalisation: network optimal SNR = sqrt(snr_H1^2 + snr_L1^2), each = sqrt(4 df sum_{f >= 20 Hz} |h(f)|^2 / S(f)) over the
  stored 2 s waveform (df = 0.5 Hz, h(f) = rfft * dt), S(f) = <DATA>/data/<run>_search_prep/reference_psd_<COH_ASD_TAG>_<det>.npz (psd
  floored at 1e-10 x its median, linear interpolation to the rfft grid). f_low = 20 Hz. One common scale factor for both detectors.
- placement: one injection per 32 s slot, random offset in [0, 2) s inside the slot (integer sample) -> spacing >= 30 s; the
  reference sample (4096) is never within 8 s of a chunk edge; slots within 16 s of a catalogue GPS (events JSON) are dropped.
- draw: SNR from {7, 8, 9, 10, 11, 12, 14, 17} with weights W_SNR (COH_SNR_GRID: another grid, equal weights); bank cbc / um / burst
  with P_BANK (COH_P_BANK); seed = base seed (COH_INJ_SEED) + chunk index.
- COH_GLITCH (burst bank only; default empty): "coh" = the bank row is taken in the residue class (row mod 5) of the day fold of the
  slot; "inc" = in addition L1 comes from another row of the bank (same residue), its peak placed on the H1 peak, then the delay, with
  L1 SNR = (ratio) x H1 SNR; the columns inj_file2 / inj_frow2 are then written.

Reads <WORK>/nettrig/lt_<run>/chunks.json, the strain files named in it and the run thresholds (nxe_scan.load_thr).
Output per chunk, <WORK>/cohchan/<run>/inj/:
  chunk_<idx:05d>.npz  all keys of the scan's chunk file (zero-lag rows only; slides = [0]) + clustered (row survives the +-2 s
                       loudest-wins clustering of nxe_bprep.tcluster) + inj_* table + inj_trig (row index of the loudest trigger
                       with |gps + tcen - inj_gps| <= 0.5 s, or -1) + inj_ctx_ok (the scan whitens +-2.5 s around the injection in
                       both detectors; efficiencies are to be counted over inj_ctx_ok only).
                       Rows within 2 s of a catalogue GPS are REMOVED before writing (the zero-lag channel stays blind); n_blind_dropped.
  seeds_<idx:05d>.npz  one row per recovered injection: chunk, inj, row, gps (= gps_H), gps_L, slide = 0, nxe, s2, tcen, fcen, R, fracH.
  feats_<idx:05d>.npz  (--feats) coh_feats columns for the seed rows, computed with the functions of coh_feats on the injected strain.
--merge joins the chunk files into injections_all.npz and seeds_all.npz and prints the recovered fractions; --pick-far lists the chunks
farthest from catalogue times. For other code: `with coh_inject.injected(run, idx): ...` re-creates the injected strain of a chunk
(same seed) for any reader that goes through nettrig.strain_mmap. CPU only.
Usage: coh_inject.py --run o4a --only 1234 | --task T --ntask N [--max M] [--stride S] [--force] [--feats]; --merge; --pick-far."""
import settings as _S
import os, sys, time, json, glob, csv, shutil, argparse, contextlib, numpy as np
os.environ.setdefault("OMP_NUM_THREADS", "1")
MG = _S.DATA; M2SC = _S.WORK; NT = f"{M2SC}/nettrig"
os.environ.setdefault("MADGRAV_ROOT", MG)
import nxe_scan as sc
FS = sc.FS; WL = 2 * FS; REF = FS
BANKS = {"cbc": os.environ.get("COH_BANK_CBC", f"{MG}/data/o1_o3_signal_bank_projected_2s_x10"),
         "um": os.environ.get("COH_BANK_UM", f"{MG}/data/ultramassive_bank"),
         "burst": os.environ.get("COH_BANK_BURST", f"{M2SC}/handbank/bursts")}
BANK_ID = {"cbc": 0, "um": 1, "burst": 2}; BANK_NAMES = np.array(["cbc", "um", "burst"])
P_BANK = tuple(float(x) for x in os.environ["COH_P_BANK"].split(",")) if os.environ.get("COH_P_BANK") else (0.55, 0.15, 0.30)
assert len(P_BANK) == 3 and abs(sum(P_BANK) - 1) < 1e-9
SNR_GRID = np.array([7, 8, 9, 10, 11, 12, 14, 17], np.float32); W_SNR = np.array([0.08, 0.16, 0.16, 0.16, 0.14, 0.12, 0.10, 0.08])
if os.environ.get("COH_SNR_GRID"): SNR_GRID = np.array([float(x) for x in os.environ["COH_SNR_GRID"].split(",")], np.float32); W_SNR = np.ones(len(SNR_GRID)) / len(SNR_GRID)
SLOT, JIT, EDGE_S, CAT_S, MATCH_S, BLIND_S = 32.0, 2.0, 8.0, 16.0, 0.5, 2.0
ASD_TAG = os.environ.get("COH_ASD_TAG", "fixed2"); F_LOW = 20.0; NFILE = 4
BASE_SEED = int(os.environ.get("COH_INJ_SEED", 20261118))
EVJSON = _S.EVENTS
DLY_MAX = 0.010; RATIO_RANGE = (0.5, 2.0)
GLITCH = os.environ.get("COH_GLITCH", "")
assert GLITCH in ("", "coh", "inc")

def catalogue():
    return np.sort(np.array([float(v) for v in json.load(open(EVJSON)).values()]))

def norm_psd(run, det):
    """1/S(f) on the rfft grid of a 2 s waveform (0 below F_LOW and where the PSD is not positive / finite)."""
    z = np.load(f"{MG}/data/{run}_search_prep/reference_psd_{ASD_TAG}_{det}.npz"); psd = z["psd"].astype(np.float64)
    pos = psd[np.isfinite(psd) & (psd > 0)]; psd = np.maximum(psd, np.median(pos) * 1e-10)
    f = np.fft.rfftfreq(WL, 1.0 / FS); p = np.interp(f, z["freq"].astype(np.float64), psd, left=np.inf, right=np.inf)
    ok = np.isfinite(p) & (p > 0) & (f >= F_LOW); return np.where(ok, 1.0 / np.where(ok, p, 1.0), 0.0)

def opt_snr(w, ipsd):
    hf = np.fft.rfft(np.asarray(w, np.float64)) / FS; return float(np.sqrt(4.0 * np.sum(np.abs(hf) ** 2 * ipsd) * (FS / WL)))

def bank_files(name):
    return sorted(glob.glob(os.path.join(BANKS[name], "**", "signals_*.npz"), recursive=True))

def bank_mtot(npz):
    c = os.path.splitext(npz)[0] + ".csv"
    if not os.path.exists(c): return None
    rows = list(csv.DictReader(open(c, newline="")))
    if rows and "total_mass" in rows[0]: return np.array([float(r["total_mass"]) for r in rows])
    if rows and "mass1" in rows[0]: return np.array([float(r["mass1"]) + float(r["mass2"]) for r in rows])
    return None

def shift(w, d):
    """w delayed by d samples (d > 0 = later), zero-filled."""
    o = np.zeros_like(w)
    if d > 0: o[d:] = w[:-d]
    elif d < 0: o[:d] = w[-d:]
    else: o[:] = w
    return o

def draw(run, c, cat):
    """Injection table and scaled float32 waveforms of one chunk; deterministic in (BASE_SEED, chunk index)."""
    idx, path, gs, ge, t0, t1 = c; rng = np.random.default_rng(BASE_SEED + idx)
    nslot = int((t1 - t0 - 2 * EDGE_S - JIT) // SLOT) + 1
    tref = t0 + EDGE_S + np.arange(max(nslot, 0)) * SLOT + rng.integers(0, int(JIT * FS), max(nslot, 0)) / FS
    snr = rng.choice(SNR_GRID, len(tref), p=W_SNR / W_SNR.sum()); bk = rng.choice(3, len(tref), p=P_BANK)
    files = {}; pick = {}
    for b, name in enumerate(BANK_NAMES):
        F = bank_files(name)
        if not F: raise FileNotFoundError(f"bank {name}: no signals_*.npz under {BANKS[name]}")
        files[b] = [F[i] for i in np.sort(rng.choice(len(F), min(NFILE, len(F)), replace=False))]; pick[b] = (rng.integers(0, len(files[b]), len(tref)), rng.random(len(tref)))
    dly = rng.integers(-int(DLY_MAX * FS), int(DLY_MAX * FS) + 1, len(tref)); rat = np.exp(rng.uniform(np.log(RATIO_RANGE[0]), np.log(RATIO_RANGE[1]), len(tref)))
    keep = np.ones(len(tref), bool)
    if GLITCH: fo = (np.floor(tref / 86400).astype(np.int64)) % 5
    if GLITCH == "inc": rg2 = np.random.default_rng([BASE_SEED + idx, 2]); p2 = (rg2.integers(0, len(files[2]), len(tref)), rg2.random(len(tref)))
    if len(cat) and len(tref):
        j = np.clip(np.searchsorted(cat, tref), 1, len(cat) - 1); keep &= np.minimum(np.abs(tref - cat[j - 1]), np.abs(tref - cat[j])) >= CAT_S
    keep &= (tref - t0 >= EDGE_S) & (t1 - tref >= EDGE_S) & (tref - 1.0 >= gs) & (tref + 1.0 <= ge)
    ipsd = {d: norm_psd(run, d) for d in ("H1", "L1")}; cache = {}
    T = {k: [] for k in ("gps", "gps_ref", "bank", "file", "row", "frow", "mtot", "snr", "snr_H", "snr_L", "scale", "delay_ms", "amp_ratio", "slot") + (("file2", "frow2") if GLITCH == "inc" else ())}; WH, WL_ = [], []
    for i in np.where(keep)[0]:
        b = int(bk[i]); f = files[b][pick[b][0][i]]
        if f not in cache: z = np.load(f); cache[f] = (z["H1"], None if b == 2 else z["L1"], bank_mtot(f))
        H, L, mt = cache[f]; r = int(pick[b][1][i] * len(H))
        if GLITCH and b == 2: assert len(H) % 5 == 0; r = 5 * (r // 5) + int(fo[i])
        wH = np.asarray(H[r], np.float32); f2, r2 = "", -1
        if b == 2 and GLITCH == "inc":
            f2 = files[2][p2[0][i]]
            if f2 not in cache: z = np.load(f2); cache[f2] = (z["H1"], None, bank_mtot(f2))
            H2 = cache[f2][0]; r2 = 5 * (int(p2[1][i] * len(H2)) // 5) + int(fo[i])
            if f2 == f and r2 == r: r2 = (r2 + 5) % len(H2)
            w2 = np.asarray(H2[r2], np.float32); wL = shift(w2, int(np.abs(wH).argmax()) - int(np.abs(w2).argmax()) + int(dly[i])); a, c2 = opt_snr(wH, ipsd["H1"]), opt_snr(wL, ipsd["L1"])
            if not (np.isfinite(a) and np.isfinite(c2) and a > 0 and c2 > 0): continue
            wL = (wL * np.float32(rat[i] * a / c2)).astype(np.float32); d_ms, ar = dly[i] / FS * 1e3, rat[i]
        elif b == 2: wL = (-np.float32(rat[i]) * shift(wH, int(dly[i]))).astype(np.float32); d_ms, ar = dly[i] / FS * 1e3, rat[i]
        else: wL = np.asarray(L[r], np.float32); d_ms, ar = np.nan, np.nan
        sH, sL = opt_snr(wH, ipsd["H1"]), opt_snr(wL, ipsd["L1"]); s0 = np.hypot(sH, sL)
        if not np.isfinite(s0) or s0 <= 0: continue
        k = np.float32(snr[i] / s0); wH = wH * k; wL = wL * k; WH.append(wH); WL_.append(wL)
        T["gps"].append(tref[i] + (int(np.abs(wH).argmax()) - REF) / FS); T["gps_ref"].append(tref[i]); T["bank"].append(b); T["file"].append(os.path.basename(f)); T["frow"].append(r)
        T["row"].append(bank_files(BANK_NAMES[b]).index(f) * 1024 + r if len(H) == 1024 else r)
        T["mtot"].append(mt[r] if (mt is not None and b != 2) else np.nan); T["snr"].append(snr[i]); T["snr_H"].append(sH * k); T["snr_L"].append(sL * k); T["scale"].append(k)
        T["delay_ms"].append(d_ms); T["amp_ratio"].append(ar); T["slot"].append(i)
        if GLITCH == "inc": T["file2"].append(os.path.basename(f2)); T["frow2"].append(r2)
    dt = dict(gps=np.float64, gps_ref=np.float64, bank=np.int8, row=np.int64, frow=np.int32, mtot=np.float32, snr=np.float32, snr_H=np.float32, snr_L=np.float32, scale=np.float32,
              delay_ms=np.float32, amp_ratio=np.float32, slot=np.int32, frow2=np.int32)
    T = {k: (np.array(v, dt[k]) if k in dt else np.array(v, str)) for k, v in T.items()}
    start = np.round((T["gps_ref"] - gs) * FS).astype(np.int64) - REF
    return T, start, (np.array(WH, np.float32).reshape(-1, WL), np.array(WL_, np.float32).reshape(-1, WL))

class InjMmap:
    """Read-only view of a strain memmap with waveforms added on slicing (float32, as the stored strain)."""
    def __init__(self, mm, start, W): self.mm = mm; self.start = start; self.W = W; self.shape = mm.shape; self.dtype = mm.dtype
    def __len__(self): return len(self.mm)
    def __getitem__(self, s):
        if not isinstance(s, slice) or s.step not in (None, 1): raise TypeError("InjMmap supports contiguous slices only")
        a, b, _ = s.indices(len(self.mm)); x = np.array(self.mm[a:b], np.float32)
        for i in np.where((self.start < b) & (self.start + WL > a))[0]:
            u, v = max(a, self.start[i]), min(b, self.start[i] + WL); x[u - a: v - a] += self.W[i][u - self.start[i]: v - self.start[i]]
        return x

@contextlib.contextmanager
def patched(c, start, W):
    """nettrig.strain_mmap replaced, for the H1 / L1 files of chunk c, by the injected view. Restored on exit."""
    pH = c[1]; pL = pH.replace("_H1.npz", "_L1.npz"); orig = sc.nt.strain_mmap
    def wrap(path):
        gs, ge, mm = orig(path)
        if path == pH: return gs, ge, InjMmap(mm, start, W[0])
        if path == pL: return gs, ge, InjMmap(mm, start, W[1])
        return gs, ge, mm
    sc.nt.strain_mmap = wrap
    try: yield
    finally: sc.nt.strain_mmap = orig

@contextlib.contextmanager
def injected(run, idx):
    """Injected strain of chunk idx (same draw as the stored table) for any reader going through nettrig.strain_mmap. Yields the table."""
    c = [tuple(x) for x in json.load(open(f"{NT}/lt_{run}/chunks.json"))["chunks"] if x[0] == idx][0]; T, start, W = draw(run, c, catalogue())
    with patched(c, start, W): yield T

def whitened_mask(c):
    """Per-sample bool: the scan's whiten_chunk fills this sample in BOTH detectors (same block / context logic, raw strain finite)."""
    idx, path, gs, ge, t0, t1 = c; n = int(round((t1 - t0) * FS)); ok = np.ones(n, bool)
    for p in (path, path.replace("_H1.npz", "_L1.npz")):
        _, _, x = sc.nt.strain_mmap(p); m = np.zeros(n, bool)
        for b0 in np.arange(t0, t1, sc.BLOCK):
            b1 = min(b0 + sc.BLOCK, t1); cc = (b0 + b1) / 2; c0, c1 = max(cc - sc.CTX / 2, gs), min(cc + sc.CTX / 2, ge)
            if c1 - c0 < 16: continue
            i0 = int(round((c0 - gs) * FS))
            if not np.all(np.isfinite(x[i0:i0 + int(round((c1 - c0) * FS))])): continue
            v0, v1 = max(b0, c0 + sc.EDGE), min(b1, c1 - sc.EDGE)
            if v1 > v0: j = int(round((v0 - t0) * FS)); m[j:j + int(round((v1 - c0) * FS)) - int(round((v0 - c0) * FS))] = True
        ok &= m
    return ok

def do_chunk(run, c, out, thr, cat, feats=False):
    idx, path, gs, ge, t0, t1 = c; T0 = time.time()
    T, start, W = draw(run, c, cat); ninj = len(T["gps"]); td = time.time() - T0
    wm = whitened_mask(c); j = np.round((T["gps"] - t0) * FS).astype(np.int64); h = int(2.5 * FS)
    ctx_ok = np.array([a - h >= 0 and a + h <= len(wm) and bool(wm[a - h:a + h].all()) for a in j], bool); del wm
    tmp = f"{out}/tmp_{os.getpid()}_{idx:05d}"; os.makedirs(tmp, exist_ok=True)
    sv = (sc.NSLIDE, sc.SLIDES); sc.NSLIDE, sc.SLIDES = 0, []
    try:
        with patched(c, start, W): r = sc.scan_chunk((run, idx, path, gs, ge, t0, t1, tmp, thr, None))
        z = np.load(f"{tmp}/chunk_{idx:05d}.npz"); Z = {k: z[k] for k in z.files}
    finally:
        sc.NSLIDE, sc.SLIDES = sv; shutil.rmtree(tmp, ignore_errors=True)
    rows = ("slide", "k", "gps", "nxe", "s2", "tcen", "fcen", "R", "fracH", "exH", "exL"); g = Z["gps"]; nd = 0
    if len(cat) and len(g):
        q = np.clip(np.searchsorted(cat, g), 1, len(cat) - 1); near = np.minimum(np.abs(g - cat[q - 1]), np.abs(g - cat[q])) < BLIND_S; nd = int(near.sum())
        for k in rows: Z[k] = Z[k][~near]
    from nxe_bprep import tcluster
    cl = np.zeros(len(Z["gps"]), bool)
    if len(cl): cl[tcluster(Z["gps"], Z["nxe"])] = True
    tt = Z["gps"] + Z["tcen"].astype(np.float64); o = np.argsort(tt); trig = np.full(ninj, -1, np.int64)
    for i in range(ninj):
        a, b = np.searchsorted(tt[o], [T["gps"][i] - MATCH_S, T["gps"][i] + MATCH_S]); m = o[a:b]
        if len(m): trig[i] = m[np.argmax(Z["nxe"][m])]
    rec = trig >= 0; tr = np.where(rec, trig, 0); sec = time.time() - T0
    f = f"{out}/chunk_{idx:05d}.npz"; ftmp = f[:-4] + f".tmp{os.getpid()}.npz"
    np.savez(ftmp, **Z, clustered=cl, n_blind_dropped=nd, **{f"inj_{k}": v for k, v in T.items()}, inj_trig=trig, inj_ctx_ok=ctx_ok,
             inj_nxe=np.where(rec, Z["nxe"][tr] if len(Z["nxe"]) else 0, np.nan).astype(np.float32), inj_s2=np.where(rec, Z["s2"][tr] if len(Z["s2"]) else 0, np.nan).astype(np.float32),
             inj_trig_clustered=rec & (cl[tr] if len(cl) else False), bank_names=BANK_NAMES, bank_dirs=np.array([BANKS[n] for n in BANK_NAMES]), base_seed=BASE_SEED, seed=BASE_SEED + idx,
             snr_grid=SNR_GRID, w_snr=W_SNR, p_bank=np.array(P_BANK), asd_tag=ASD_TAG, f_low=F_LOW, psd_dir=f"{MG}/data/{run}_search_prep", sec_inj=sec, sec_draw=td, done=True)
    os.replace(ftmp, f)
    m = np.where(rec)[0]; t = trig[m]; fs_ = f"{out}/seeds_{idx:05d}.npz"; stmp = fs_[:-4] + f".tmp{os.getpid()}.npz"
    S = dict(chunk=np.full(len(m), idx, np.int64), inj=m.astype(np.int32), row=t, gps=Z["gps"][t], gps_H=Z["gps"][t], gps_L=Z["gps"][t], slide=np.zeros(len(m), np.int16),
             **{k: Z[k][t] for k in ("nxe", "s2", "tcen", "fcen", "R", "fracH")}, inj_gps=T["gps"][m], inj_snr=T["snr"][m], inj_bank=T["bank"][m], inj_mtot=T["mtot"][m], inj_ctx_ok=ctx_ok[m])
    np.savez(stmp, **S, t0=t0, t1=t1, nk=Z["nk"], seed=BASE_SEED + idx); os.replace(stmp, fs_)
    nf = -1
    if feats: nf = do_feats(run, c, start, W, S, out)
    return dict(idx=idx, ninj=ninj, nctx=int(ctx_ok.sum()), nrec=int(rec.sum()), nrows=len(Z["gps"]), sec=time.time() - T0, sec_scan=r[5], sec_draw=td, nfeats=nf, T=T, trig=trig, ctx_ok=ctx_ok, Z=Z)

def do_feats(run, c, start, W, S, out):
    """Centred coherent columns for the injection seeds with the functions of coh_feats (whitening as in the scan, on the injected strain)."""
    import coh_feats as cf
    idx, path, gs, ge, t0, t1 = c; T0 = time.time(); n = len(S["gps"]); tc = S["gps"] + S["tcen"].astype(np.float64) - (S["R"].astype(np.float64) / 4 if cf.TCORR else 0.0)
    res = {k: np.full(n, np.nan, np.float32) for k in cf.COLS}; ok = np.zeros(n, bool)
    if n:
        with patched(c, start, W): yH, yL = cf.whitened(c)
        cuts = []
        for y in (yH, yL):
            nfin = np.concatenate([[0], np.cumsum(np.isfinite(y), dtype=np.int64)]); cuts.append(cf.cut(cf.bandlimit(y), np.round((tc - t0) * FS).astype(np.int64), nfin))
        ok = cuts[0][1] & cuts[1][1]
        if ok.any():
            F = cf.feats(cuts[0][0][ok], cuts[1][0][ok])
            for k in cf.COLS: res[k][ok] = F[k]
    f = f"{out}/feats_{idx:05d}.npz"; tmp = f[:-4] + f".tmp{os.getpid()}.npz"
    np.savez(tmp, chunk=S["chunk"].astype(np.int32), slide=S["slide"], gps=S["gps"], gps_L=S["gps_L"], tH=tc, tL=tc, ok=ok, inj=S["inj"], **{k: S[k].astype(np.float32) for k in ("nxe", "s2", "tcen", "fcen", "R", "fracH")},
             **res, nrow=n, phys=cf.PHYS, tcorr=cf.TCORR, margin=cf.MARGIN, sec=time.time() - T0, done=True)
    os.replace(tmp, f); return int(ok.sum())

def complete(f):
    try: return os.path.exists(f) and bool(np.load(f)["done"])
    except Exception: return False

def report(R):
    T, trig, ok, Z = R["T"], R["trig"], R["ctx_ok"], R["Z"]; rec = trig >= 0
    print(f"[inj] chunk {R['idx']:05d}: {R['ninj']} injections ({R['nctx']} in whitened data), {R['nrec']} with a trigger, {R['nrows']} zero-lag rows | {R['sec']:.0f} s (scan {R['sec_scan']:.0f}, draw {R['sec_draw']:.0f})"
          + (f" | feats ok {R['nfeats']}" if R["nfeats"] >= 0 else ""), flush=True)
    return rec

def summary(T, trig, ok, nxe, s2, tag):
    rec = trig >= 0
    for thr_ in (6.0, 9.0):
        print(f"[inj] {tag} recovered fraction (ctx_ok, trigger within +-{MATCH_S} s with NXE >= {thr_}): " + " | ".join(
            f"SNR {s:g}: {int((ok & rec & (T['snr'] == s) & (nxe >= thr_)).sum())}/{int((ok & (T['snr'] == s)).sum())}" for s in SNR_GRID), flush=True)
    for b, name in enumerate(BANK_NAMES):
        m = ok & (T["bank"] == b); print(f"[inj] {tag} {name}: {int((m & rec).sum())}/{int(m.sum())} recovered at NXE >= 6, {int((m & rec & (nxe >= 9)).sum())} at >= 9", flush=True)
    for s in (17.0, 14.0, 12.0):
        m = ok & rec & (T["snr"] == s)
        if m.any():
            a = nxe[m] ** 2 / s ** 2; b2 = s2[m] ** 2 / s ** 2
            print(f"[inj] {tag} sanity SNR {s:g} (n={int(m.sum())}): nxe^2/snr^2 median {np.median(a):.2f} [min {a.min():.2f}, max {a.max():.2f}] | s2^2/snr^2 median {np.median(b2):.2f} [min {b2.min():.2f}, max {b2.max():.2f}]"
                  + "".join(f" | {name} nxe^2/snr^2 {np.median(a[T['bank'][m] == b]):.2f} (n={int((T['bank'][m] == b).sum())})" for b, name in enumerate(BANK_NAMES) if (T["bank"][m] == b).any()), flush=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--run", default="o4a"); ap.add_argument("--task", type=int, default=0); ap.add_argument("--ntask", type=int, default=1)
    ap.add_argument("--only", type=int, nargs="*"); ap.add_argument("--max", type=int, default=0, help="first M chunks of the stride-ordered list (0 = all)"); ap.add_argument("--stride", type=int, default=1, help="take every stride-th chunk of the manifest")
    ap.add_argument("--force", action="store_true"); ap.add_argument("--feats", action="store_true"); ap.add_argument("--merge", action="store_true"); ap.add_argument("--pick-far", action="store_true"); A = ap.parse_args()
    run = A.run; out = f"{M2SC}/cohchan/{run}/inj"; os.makedirs(out, exist_ok=True)
    L = [tuple(c) for c in json.load(open(f"{NT}/lt_{run}/chunks.json"))["chunks"]]; cat = catalogue()
    if A.pick_far:
        d = [(min(abs(cat - c[4]).min(), abs(cat - c[5]).min()) if not ((cat > c[4]) & (cat < c[5])).any() else 0.0, c[0]) for c in L if c[5] - c[4] == 3600.0]
        print("[inj] chunks farthest from catalogue times (h, idx):", [(round(a / 3600, 1), i) for a, i in sorted(d)[::-1][:8]]); sys.exit(0)
    if A.merge:
        F = sorted(glob.glob(f"{out}/chunk_*.npz")); K = None; I = {}; S = {}
        for f in F:
            z = np.load(f); idx = int(z["idx"])
            for k in [k for k in z.files if k.startswith("inj_")]: I.setdefault(k, []).append(z[k])
            I.setdefault("chunk", []).append(np.full(len(z["inj_gps"]), idx))
            s = np.load(f"{out}/seeds_{idx:05d}.npz")
            for k in s.files:
                if s[k].ndim == 1: S.setdefault(k, []).append(s[k])
        I = {k: np.concatenate(v) for k, v in I.items()}; S = {k: np.concatenate(v) for k, v in S.items()}
        np.savez(f"{out}/injections_all.npz", **I, bank_names=BANK_NAMES); np.savez(f"{out}/seeds_all.npz", **S)
        print(f"[inj] merged {len(F)} chunks: {len(I['inj_gps'])} injections, {len(S['gps'])} seeds -> {out}/injections_all.npz, seeds_all.npz", flush=True)
        T = {k[4:]: v for k, v in I.items() if k.startswith("inj_")}; summary(T, I["inj_trig"], I["inj_ctx_ok"], np.nan_to_num(I["inj_nxe"]), np.nan_to_num(I["inj_s2"]), f"{len(F)} chunks"); sys.exit(0)
    sel = L[::A.stride]; sel = sel[:A.max] if A.max else sel
    todo = [c for i, c in enumerate(sel) if (c[0] in A.only if A.only is not None else i % A.ntask == A.task)] if A.only is None else [c for c in L if c[0] in A.only]
    todo = [c for c in todo if A.force or not complete(f"{out}/chunk_{c[0]:05d}.npz")]; thr = sc.load_thr(run)
    print(f"[inj] {run} task {A.task}/{A.ntask}: {len(todo)} chunks to do | seed {BASE_SEED} + idx | SNR grid {SNR_GRID.tolist()} w {W_SNR.tolist()} | banks cbc/um/burst {P_BANK} | norm PSD reference_psd_{ASD_TAG}_<det>.npz of "
          f"{MG}/data/{run}_search_prep, f >= {F_LOW} Hz | out {out}", flush=True)
    T0 = time.time()
    for i, c in enumerate(todo):
        R = do_chunk(run, c, out, thr, cat, feats=A.feats); report(R)
        rec = R["trig"] >= 0; tr = np.where(rec, R["trig"], 0); nz = len(R["Z"]["nxe"])
        nxe = np.where(rec, R["Z"]["nxe"][tr], 0.0) if nz else np.zeros(R["ninj"]); s2 = np.where(rec, R["Z"]["s2"][tr], 0.0) if nz else np.zeros(R["ninj"])
        summary(R["T"], R["trig"], R["ctx_ok"], nxe, s2, f"chunk {c[0]:05d}")
    print(f"[inj] task {A.task} done {len(todo)} chunks in {time.time() - T0:.0f} s", flush=True)
