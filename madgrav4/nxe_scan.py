"""Seed scan over the coincident livetime of a run: the NXE statistic (network excess energy with the 20 % subnet condition, nettrig.pair_stats
"S3") evaluated over the whole coincident livetime of a run at a 0.25 s window stride, zero-lag plus NSLIDE circular time slides inside
1 h chunks.  Same maps as nettrig.py (gwpy median whitening on 64 s contexts, 4 Hann STFT resolutions, per-row median normalisation over
the 4 s window, L1 delay grid +-10 ms, black-pixel thresholds thr_<run>.json), but computed once per chunk and re-paired per slide.
Differences from nettrig.window_stats: contexts are 64 s blocks at a 32 s hop (not centred on each window); the grid is every 0.25 s (the
best-of-5 of a window pair is the max over 5 such positions); only the network map is clustered (no S1).  CPU only.
Reads the strain files listed by strain.segments and <WORK>/nettrig/thr_<run>.json; writes under <WORK>/nettrig/lt_<run>/: the chunk list
chunks.json (entries [index, H1 strain file, segment start, segment end, chunk start, chunk end]; segments shorter than CHUNK_MIN are
skipped, a last piece shorter than CHUNK_MIN is merged into the chunk before it) and one file per chunk.
Output per chunk: lt_<run>/chunks/chunk_<i>.npz with all windows of NXE >= NXE_MIN (slides) / ZL_MIN (zero-lag) and the valid-pair counts."""
import settings as _S
import os, sys, json, time, argparse, numpy as np
os.environ.setdefault("OMP_NUM_THREADS", "1")
from scipy import ndimage
MG = _S.DATA; NT = os.path.join(_S.WORK, "nettrig")
import nettrig as nt
FS = nt.FS; LN2 = nt.LN2; SUBNET = nt.SUBNET; RES = nt.RESOLUTIONS
STRIDE = 0.25; SPS = int(STRIDE * FS)
NSLIDE = 30; SLIDES = [11.0 * j for j in range(1, NSLIDE + 1)]
NXE_MIN, ZL_MIN = 8.0, 6.0
BLOCK, CTX, EDGE = 32.0, 64.0, 2.0
CHUNK, CHUNK_MIN = 3600.0, 600.0
DSH = [int(round(d * 1e-3 * FS)) for d in nt.DELAYS_MS]
S3D = np.zeros((3, 3, 3), int); S3D[:, 1, :] = 1

def load_thr(run):
    """Black-pixel thresholds of a run, {"leg" | "net" | "net_mean": {STFT window length in s: value}}, from thr_<run>.json."""
    return {k: {float(R): v for R, v in d.items()} for k, d in json.load(open(f"{NT}/thr_{run}.json")).items()}

def whiten_chunk(path, gs, ge, t0, t1):
    """Whitened float32 series for [t0, t1) from 64 s contexts at a 32 s hop (clipped to the segment); NaN where not whitened."""
    from gwpy.timeseries import TimeSeries
    _, _, x = nt.strain_mmap(path); n = int(round((t1 - t0) * FS)); y = np.full(n, np.nan, np.float32)
    for b0 in np.arange(t0, t1, BLOCK):
        b1 = min(b0 + BLOCK, t1); c = (b0 + b1) / 2; c0, c1 = max(c - CTX / 2, gs), min(c + CTX / 2, ge)
        if c1 - c0 < 16: continue
        i0 = int(round((c0 - gs) * FS)); w = np.asarray(x[i0:i0 + int(round((c1 - c0) * FS))], np.float64)
        if not np.all(np.isfinite(w)): continue
        w = TimeSeries(w, sample_rate=FS).whiten(fftlength=4, overlap=2, method="median", fduration=4).value
        v0, v1 = max(b0, c0 + EDGE), min(b1, c1 - EDGE)
        if v1 <= v0: continue
        a = int(round((v0 - c0) * FS)); b = int(round((v1 - c0) * FS)); j = int(round((v0 - t0) * FS)); y[j:j + (b - a)] = w[a:b]
    return y

def energy_chunk(r, y):
    """(nf, nt) STFT energy over the whole chunk (frames of r.N, hop r.hop from sample 0); NaN frames where y has NaN."""
    fr = np.lib.stride_tricks.sliding_window_view(y, r.N)[::r.hop]
    bad = np.isnan(fr).any(axis=1); frw = np.nan_to_num(fr) * r.win
    E = np.empty((r.fsel.sum(), len(fr)), np.float32)
    for a in range(0, len(fr), 8192):
        X = np.fft.rfft(frw[a:a + 8192], axis=1)[:, r.fsel]; E[:, a:a + 8192] = (X.real ** 2 + X.imag ** 2).T
    E[:, bad] = np.nan
    return E

class Grid:
    """Window grid of a chunk: centres c_k = t0 + 2 + k*0.25, k = 1..nk-1; per resolution the 4 s / 1 s column windows."""
    def __init__(self, r, nsamp):
        self.r = r; step = SPS // r.hop; assert step * r.hop == SPS, (r.R, SPS, r.hop)
        self.step = step; self.W4 = 16 * step; self.W1 = 4 * step; self.off4 = -1; self.off1 = 6 * step - 1
        nt_ = (nsamp - r.N) // r.hop + 1; self.nk = min((nsamp - 4 * FS) // SPS + 1, (nt_ - self.W4 + 1 + 1) // step)
        self.f = r.f; self.t1 = (np.arange(self.W1) * r.hop) / FS - 0.5 + r.hop / FS / 2
    def med4(self, E):
        v = np.lib.stride_tricks.sliding_window_view(E, self.W4, axis=1)[:, self.step + self.off4::self.step][:, :self.nk - 1]
        return np.median(v, axis=2)
    def cen1(self, E):
        v = np.lib.stride_tricks.sliding_window_view(E, self.W1, axis=1)[:, self.step + self.off1::self.step][:, :self.nk - 1]
        return v
    def normed(self, E):
        m = self.med4(E); m[m <= 0] = np.inf
        return (self.cen1(E) / m[:, :, None] * LN2).astype(np.float32)

def scan_chunk(args):
    run, idx, path, gs, ge, t0, t1, out, thr, ev = args
    T0 = time.time()
    yH = whiten_chunk(path, gs, ge, t0, t1); yL = whiten_chunk(path.replace("_H1.npz", "_L1.npz"), gs, ge, t0, t1)
    tw = time.time() - T0
    nsamp = len(yH); grids = [Grid(r, nsamp) for r in RES]; nk = min(g.nk for g in grids) - 1
    Hn, Lm, valid = [], [], np.ones(nk, bool)
    for r, g in zip(RES, grids):
        EH = energy_chunk(r, yH); hn = g.normed(EH)[:, :nk]; Hn.append(hn)
        lm = None
        for d in DSH:
            ln = g.normed(energy_chunk(r, np.roll(yL, -d)))[:, :nk]; lm = ln if lm is None else np.fmax(lm, ln)
            if d == 0: valid &= np.isfinite(ln).all(axis=(0, 2))
        Lm.append(lm); valid &= np.isfinite(hn).all(axis=(0, 2))
    tm = time.time() - T0 - tw
    rec = {k: [] for k in ("slide", "k", "nxe", "s2", "tcen", "fcen", "R", "fracH", "exH", "exL")}
    npairs = np.zeros(NSLIDE + 1, np.int64); nfire = 0; ncl = 0
    KIDX = [np.ascontiguousarray(np.broadcast_to(np.arange(nk, dtype=np.int32)[None, :, None], h.shape)) for h in Hn]
    for si, s in enumerate([0.0] + SLIDES):
        q = int(round(s / STRIDE))
        if q >= nk: continue
        vpair = valid & np.roll(valid, -q); npairs[si] = int(vpair.sum()); rmin = ZL_MIN if si == 0 else NXE_MIN
        bestk = {}
        for ir, (r, g) in enumerate(zip(RES, grids)):
            thn = thr["net"][r.R]; Lq = np.roll(Lm[ir], -q, axis=1); En = Hn[ir] + Lq
            lab, n = ndimage.label(En > thn, structure=S3D)
            if n == 0: continue
            li = np.arange(1, n + 1); ex = ndimage.sum_labels(En - 2.0, lab, li); eh = ndimage.sum_labels(Hn[ir] - 1.0, lab, li); el = ndimage.sum_labels(Lq - 1.0, lab, li)
            kof = ndimage.minimum(KIDX[ir], lab, li).astype(int); okp = vpair[kof]
            b2 = np.zeros(nk); np.maximum.at(b2, kof[okp], ex[okp])
            sub = okp & (ex > 0) & (np.minimum(eh, el) / np.where(ex > 0, ex, 1) >= SUBNET); b3 = np.zeros(nk); np.maximum.at(b3, kof[sub], ex[sub])
            fired = np.where(b3 >= rmin * rmin)[0]; nfire += len(fired)
            for k in fired:
                e = En[:, k, :]; hk = Hn[ir][:, k, :]; lk = Lq[:, k, :]
                def ex_net(lab2, i, e=e, hk=hk, lk=lk): return ndimage.sum_labels(e - 2, lab2, i), (ndimage.sum_labels(hk - 1, lab2, i), ndimage.sum_labels(lk - 1, lab2, i))
                cl = nt.clusters(e, thn, ex_net, g.t1, g.f); ncl += 1
                if not cl: continue
                bb2 = nt.best(cl); bb3 = nt.best([c for c in cl if c[0] > 0 and min(c[3][0], c[3][1]) / c[0] >= SUBNET])
                if not np.isfinite(bb3[0]) or bb3[0] < rmin * rmin: continue
                cur = bestk.get(k)
                if cur is None or bb3[0] > cur[0]: bestk[k] = (bb3[0], bb2[0] if np.isfinite(bb2[0]) else 0.0, bb3[1], bb3[2], r.R, bb3[3][0], bb3[3][1])
        for k, (e3, e2, tc, fc, R, eh_, el_) in bestk.items():
            rec["slide"].append(si); rec["k"].append(k + 1); rec["nxe"].append(np.sqrt(e3)); rec["s2"].append(np.sqrt(max(e2, 0))); rec["tcen"].append(tc); rec["fcen"].append(fc)
            rec["R"].append(R); rec["fracH"].append(eh_ / e3 if e3 > 0 else np.nan); rec["exH"].append(eh_); rec["exL"].append(el_)
    out_f = f"{out}/chunk_{idx:05d}.npz"
    np.savez(out_f, idx=idx, t0=t0, t1=t1, gs=gs, ge=ge, nk=nk, cen0=t0 + 2.0 + STRIDE, stride=STRIDE, slides=np.array([0.0] + SLIDES), npairs=npairs,
             nvalid=int(valid.sum()), slide=np.array(rec["slide"], np.int16), k=np.array(rec["k"], np.int32), gps=t0 + 2.0 + np.array(rec["k"], float) * STRIDE,
             nxe=np.array(rec["nxe"], np.float32), s2=np.array(rec["s2"], np.float32), tcen=np.array(rec["tcen"], np.float32), fcen=np.array(rec["fcen"], np.float32),
             R=np.array(rec["R"], np.float32), fracH=np.array(rec["fracH"], np.float32), exH=np.array(rec["exH"], np.float32), exL=np.array(rec["exL"], np.float32),
             sec=time.time() - T0, sec_whiten=tw, sec_maps=tm, nfire=nfire, ncluster=ncl)
    return idx, t1 - t0, int(valid.sum()), len(rec["k"]), int((np.array(rec["slide"]) == 0).sum()), time.time() - T0, tw, tm, nfire, ncl

def chunk_list(run):
    """[(idx, path_H1, gs, ge, t0, t1)] over all coincident segments (H1/L1 files are the same segments)."""
    os.environ.setdefault("MADGRAV_ROOT", MG); import strain
    out = []; skipped = 0.0
    for _, p in strain.segments(run, "H1"):
        z = np.load(p); gs, ge = float(z["gps_start"]), float(z["gps_end"])
        if ge - gs < CHUNK_MIN: skipped += ge - gs; continue
        edges = list(np.arange(gs, ge, CHUNK)) + [ge]
        if edges[-1] - edges[-2] < CHUNK_MIN and len(edges) > 2: edges.pop(-2)
        for a, b in zip(edges[:-1], edges[1:]): out.append((len(out), p, gs, ge, float(a), float(b)))
    return out, skipped

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--task", type=int, default=0); ap.add_argument("--ntask", type=int, default=1)
    ap.add_argument("--nproc", type=int, default=4); ap.add_argument("--only", type=int, nargs="*"); ap.add_argument("--manifest", action="store_true"); A = ap.parse_args()
    run = A.run; out = f"{NT}/lt_{run}/chunks"; os.makedirs(out, exist_ok=True); mf = f"{NT}/lt_{run}/chunks.json"
    if A.manifest or not os.path.exists(mf):
        L, sk = chunk_list(run); json.dump(dict(chunks=L, skipped_s=sk, chunk=CHUNK, chunk_min=CHUNK_MIN, slides=[0.0] + SLIDES, nxe_min=NXE_MIN, zl_min=ZL_MIN), open(mf, "w"))
        print(f"[scan] manifest {mf}: {len(L)} chunks, {sum(c[5]-c[4] for c in L)/86400:.2f} d, skipped {sk:.0f} s in short segments", flush=True)
        if A.manifest: sys.exit(0)
    M = json.load(open(mf)); thr = load_thr(run); L = M["chunks"]
    todo = [c for c in L if (A.only is None or c[0] in A.only) and (A.only is not None or c[0] % A.ntask == A.task) and not os.path.exists(f"{out}/chunk_{c[0]:05d}.npz")]
    print(f"[scan] {run} task {A.task}/{A.ntask}: {len(todo)} chunks to do, nproc {A.nproc}, thr net {thr['net']}", flush=True)
    import multiprocessing as mp
    jobs = [(run, c[0], c[1], c[2], c[3], c[4], c[5], out, thr, None) for c in todo]; T0 = time.time()
    with mp.get_context("forkserver").Pool(A.nproc) as P:
        for i, (idx, dur, nv, nrec, nzl, sec, tw, tm, nf, nc) in enumerate(P.imap_unordered(scan_chunk, jobs)):
            print(f"[scan] chunk {idx:05d} {dur:.0f} s valid {nv} rec {nrec} (zl {nzl}) fired {nf} clustered {nc} | {sec:.0f}s (whiten {tw:.0f} maps {tm:.0f}) | {i+1}/{len(jobs)} {time.time()-T0:.0f}s", flush=True)
    print(f"[scan] task {A.task} done {len(jobs)} chunks in {time.time()-T0:.0f}s", flush=True)
