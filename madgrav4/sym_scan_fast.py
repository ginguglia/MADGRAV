#!/usr/bin/env python
"""sym_scan_fast.py -- sym_scan.scan_multi with the same output, row for row and bit for bit, at lower cost.

Clusters are labelled inside a window (nxe_scan.S3D has no connectivity across windows), so the excess of any cluster of window k is
at most W[k] = sum over the pixels of k above the pixel threshold of max(E - 2, 0). A window with W[k] below the record floor squared
cannot fire and is not labelled. The windows that can fire are labelled and summed on the sub-array of those windows: same pixels,
same order inside a cluster, same sums. The per-window clustering (nettrig.clusters) is that of sym_scan.scan_multi.
scan_multi(run, idx, path, gs, ge, t0, t1, thr, slides, variants=V, stats=None): variants = the shares to compute (default all
three; the rows of a share do not depend on the others); stats, if a dict, receives the timings and counters of the call.
No command line: imported by cmx_scan.py (ext with CMX_FAST=1). Reads the chunk files of the data that nxe_scan.whiten_chunk reads. CPU."""
import settings as _S
import os, sys, time, numpy as np
P = os.path.dirname(os.path.abspath(__file__)); import sym_scan as ss
MG = ss.MG; V = ss.V; ROWS = ss.ROWS; CAP = ss.CAP; BLK = 256; MARGIN = 1e-6

def scan_multi(run, idx, path, gs, ge, t0, t1, thr, slides, variants=V, stats=None):
    import nxe_scan as sc
    from scipy import ndimage
    nt = sc.nt; SUB = 0.20; T0 = time.time(); VI = {v: i for i, v in enumerate(V)}
    yH = sc.whiten_chunk(path, gs, ge, t0, t1); yL = sc.whiten_chunk(path.replace("_H1.npz", "_L1.npz"), gs, ge, t0, t1); tw = time.time() - T0
    nsamp = len(yH); grids = [sc.Grid(r, nsamp) for r in sc.RES]; nk = min(g.nk for g in grids) - 1
    Hn, Lm, Ld, valid, dmu = [], [], [], np.ones(nk, bool), []
    for r, g in zip(sc.RES, grids):
        hn = g.normed(sc.energy_chunk(r, yH))[:, :nk]; Hn.append(hn); lm = None; lds = []
        for d in sc.DSH:
            ln = g.normed(sc.energy_chunk(r, np.roll(yL, -d)))[:, :nk]; lds.append(ln); lm = ln if lm is None else np.fmax(lm, ln)
            if d == 0: valid &= np.isfinite(ln).all(axis=(0, 2))
        Lm.append(lm); Ld.append(lds); valid &= np.isfinite(hn).all(axis=(0, 2))
        a = hn[:, ::37, :]; b = lm[:, ::37, :]; a = a[np.isfinite(a) & (a < CAP)]; b = b[np.isfinite(b) & (b < CAP)]; dmu.append(float(b.mean() - a.mean()) if len(a) and len(b) else 0.0)
    tm = time.time() - T0 - tw; NS = len(slides)
    rec = {v: {k: [] for k in ROWS} for v in V}; npairs = np.zeros(NS + 1, np.int64); nfire = 0; ncl = 0; ncand = 0; tW = 0.0; tL = 0.0; tC = 0.0; tS = 0.0; tG = 0.0
    def passes(v, ex, eh, el, e2):
        if v == "base": return (ex > 0) & (np.minimum(eh, el) / np.where(ex > 0, ex, 1) >= SUB)
        den = eh + e2; return (ex > 0) & (den > 0) & (np.minimum(eh, e2) / np.where(den > 0, den, 1) >= SUB)
    ar = np.arange(nk)
    for si, s in enumerate([0.0] + list(slides)):
        q = int(round(s / sc.STRIDE))
        if q >= nk: continue
        vpair = valid & np.roll(valid, -q); npairs[si] = int(vpair.sum()); rmin = sc.ZL_MIN if si == 0 else sc.NXE_MIN; bestk = {v: {} for v in V}; kk = (ar + q) % nk; r2 = rmin * rmin
        for ir, (r, g) in enumerate(zip(sc.RES, grids)):
            ta = time.time(); thn = thr["net"][r.R]; H = Hn[ir]; Lx = Lm[ir]; assert Lx.shape[1] == nk and H.shape[1] == nk; W = np.zeros(nk)
            for b0 in range(0, nk, BLK):
                b1 = min(b0 + BLK, nk); E = H[:, b0:b1, :] + Lx[:, kk[b0:b1], :]; W[b0:b1] = np.where(E > thn, np.maximum(E - 2.0, 0.0), 0.0).sum(axis=(0, 2), dtype=np.float64)
            with np.errstate(invalid="ignore"): cand = np.where(vpair & ~(W < r2 * (1.0 - MARGIN) - 1e-9))[0]
            tW += time.time() - ta; ncand += len(cand)
            if len(cand) == 0: continue
            ta = time.time(); Hs = H[:, cand, :]; Ls = Lx[:, kk[cand], :]; En = Hs + Ls; tG += time.time() - ta; ta = time.time()
            lab, n = ndimage.label(En > thn, structure=sc.S3D); tL += time.time() - ta; ta = time.time()
            if n == 0: continue
            nc_ = len(cand); nb_ = En.shape[2]; lr = lab.ravel(); ix = np.flatnonzero(lr); l = lr[ix]; i0 = ix // (nc_ * nb_); jj = (ix // nb_) % nc_; i2 = ix % nb_; kg = kk[cand][jj]
            def bsum(w): return np.bincount(l, weights=w, minlength=n + 1)[1:]
            ex = bsum(En.ravel()[ix] - 2.0); eh = bsum(Hs.ravel()[ix] - 1.0); el = bsum(Ls.ravel()[ix] - 1.0); npx = np.bincount(l, minlength=n + 1)[1:].astype(float); ec = None
            if "cmax" in variants:
                for ld in Ld[ir]:
                    x = bsum(ld[i0, kg, i2]) - npx; ec = x if ec is None else np.fmax(ec, x)
            E2 = {"base": el, "floor": el - dmu[ir] * npx, "cmax": ec}
            kof = np.empty(n, int); kof[l - 1] = jj; fired = {}
            for v in variants:
                sub = passes(v, ex, eh, el, E2[v]); b3 = np.zeros(len(cand)); np.maximum.at(b3, kof[sub], ex[sub]); fired[v] = set(np.where(b3 >= r2)[0].tolist())
            alll = sorted(set().union(*fired.values())); nfire += len(alll); n1 = Lx.shape[1]; tS += time.time() - ta; ta = time.time()
            for j in alll:
                k = int(cand[j]); e = En[:, j, :]; hk = Hs[:, j, :]; lk = Ls[:, j, :]; kq = (k + q) % n1
                def ex_net(lab2, i, e=e, hk=hk, lk=lk, kq=kq):
                    np2 = np.bincount(lab2.ravel(), minlength=len(i) + 1)[1:].astype(float); el_ = ndimage.sum_labels(lk - 1, lab2, i); c = None
                    for ld in Ld[ir]:
                        x = ndimage.sum_labels(ld[:, kq, :], lab2, i) - np2; c = x if c is None else np.fmax(c, x)
                    return ndimage.sum_labels(e - 2, lab2, i), (ndimage.sum_labels(hk - 1, lab2, i), el_, el_ - dmu[ir] * np2, c)
                cl = nt.clusters(e, thn, ex_net, g.t1, g.f); ncl += 1
                if not cl: continue
                bb2 = nt.best(cl)
                for v in variants:
                    vi = VI[v]
                    if j not in fired[v]: continue
                    if v == "base": ok = [c for c in cl if c[0] > 0 and min(c[3][0], c[3][1]) / c[0] >= SUB]
                    else: ok = [c for c in cl if c[0] > 0 and c[3][0] + c[3][1 + vi] > 0 and min(c[3][0], c[3][1 + vi]) / (c[3][0] + c[3][1 + vi]) >= SUB]
                    bb3 = nt.best(ok)
                    if not np.isfinite(bb3[0]) or bb3[0] < r2: continue
                    cur = bestk[v].get(k)
                    if cur is None or bb3[0] > cur[0]: bestk[v][k] = (bb3[0], bb2[0] if np.isfinite(bb2[0]) else 0.0, bb3[1], bb3[2], r.R, bb3[3][0], bb3[3][1], bb3[3][1 + vi] if vi else bb3[3][1])
            tC += time.time() - ta
        for v in variants:
            for k, (e3, e2, tc, fc, R, eh_, el_, x2) in bestk[v].items():
                d = rec[v]; d["slide"].append(si); d["k"].append(k + 1); d["nxe"].append(np.sqrt(e3)); d["s2"].append(np.sqrt(max(e2, 0))); d["tcen"].append(tc); d["fcen"].append(fc)
                d["R"].append(R); d["fracH"].append(eh_ / e3 if e3 > 0 else np.nan); d["exH"].append(eh_); d["exL"].append(el_); d["exL2"].append(x2)
    out = {}
    for v in variants:
        d = rec[v]
        out[v] = dict(idx=idx, t0=t0, t1=t1, gs=gs, ge=ge, nk=nk, cen0=t0 + 2.0 + sc.STRIDE, stride=sc.STRIDE, slides=np.array([0.0] + list(slides)), npairs=npairs, nvalid=int(valid.sum()),
                      slide=np.array(d["slide"], np.int16), k=np.array(d["k"], np.int32), gps=t0 + 2.0 + np.array(d["k"], float) * sc.STRIDE,
                      **{kk_: np.array(d[kk_], np.float32) for kk_ in ("nxe", "s2", "tcen", "fcen", "R", "fracH", "exH", "exL", "exL2")},
                      sec=time.time() - T0, sec_whiten=tw, sec_maps=tm, nfire=nfire, ncluster=ncl, dmu=np.array(dmu))
    if stats is not None: stats.update(tw=tw, tm=tm, tW=tW, tL=tL, tC=tC, tS=tS, tG=tG, ncand=ncand, nfire=nfire, ncl=ncl, nk=nk, total=time.time() - T0)
    return out
