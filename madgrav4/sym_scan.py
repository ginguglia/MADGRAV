#!/usr/bin/env python
"""sym_scan.py -- symmetric subnet shares at the seed stage, compared at equal seed noise.

The condition of nxe_scan.py ("the chain" in the messages) is min(eH, eL) / (eH + eL) >= 0.20 with eL summed on the pixel-wise maximum
of the L1 map over the five delays. Variants (same clusters, NXE, fraction and thresholds; only eL inside the condition differs):
  base  : the condition of nxe_scan.py (its rows are compared with the stored chunks: identity flag)
  floor : eL' = eL - npix x (mean of the L1 maximum map - mean of the H1 map), means per chunk and resolution on pixels below 20
  cmax  : eL' = max over the delays of the cluster sum of (L1 at that delay - 1)
scan_multi makes one pass per chunk and returns the three row sets (its loop follows nxe_scan.scan_chunk); cmx_scan.py imports it.
The commands run on a sample of chunks (one in 40, index % 40 == 7: subnet_cut.sample). Paths under WORK/cohchan.
usage: sym_scan.py <command> [--run R] [--task T --ntask N] [--nproc 12] [--max M] [--only i ...]
  slides : zero lag + the 30 slides -> zzsym<variant>/<run>/chunk_<i>.npz; base compared with the stored scan (subnet_cut.orig)
  inj    : the injections of coh_inject.do_chunk -> zzsym<variant>/<run>/inj/chunk_<i>.npz; base compared with zzsubnet20/<run>/inj
  read   : per run and for the runs together, the efficiency of each variant at the threshold that gives the slide rows of the chain,
           and a pass rule -> CODE/SYM_SHARE.txt, CODE/sym_share.json; exit 2 if an identity fails
CPU only."""
import settings as _S
import os, sys, json, time, argparse, numpy as np, multiprocessing as mp
os.environ["OMP_NUM_THREADS"] = "1"
MG = _S.DATA; M2 = _S.WORK; P = _S.CODE; RO = os.path.join(_S.WORK, "readout"); os.makedirs(RO, exist_ok=True); YR = 3.15576e7
RUNS = ("o3a", "o3b", "o4a", "o4b"); V = ("base", "floor", "cmax"); REF = (8, 10, 12); CAP = 20.0
from subnet_cut import sample, orig
def outdir(v): return f"{M2}/cohchan/zzsym{v}"
ROWS = ("slide", "k", "nxe", "s2", "tcen", "fcen", "R", "fracH", "exH", "exL", "exL2")

def scan_multi(run, idx, path, gs, ge, t0, t1, thr, slides):
    """the loop of nxe_scan.scan_chunk with the three shares; returns {variant: dict of the chunk file's arrays}."""
    import nxe_scan as sc
    from scipy import ndimage
    nt = sc.nt; SUB = 0.20; T0 = time.time()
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
    rec = {v: {k: [] for k in ROWS} for v in V}; npairs = np.zeros(NS + 1, np.int64); nfire = 0; ncl = 0
    KIDX = [np.ascontiguousarray(np.broadcast_to(np.arange(nk, dtype=np.int32)[None, :, None], h.shape)) for h in Hn]
    def passes(v, ex, eh, el, e2):
        if v == "base": return (ex > 0) & (np.minimum(eh, el) / np.where(ex > 0, ex, 1) >= SUB)
        den = eh + e2; return (ex > 0) & (den > 0) & (np.minimum(eh, e2) / np.where(den > 0, den, 1) >= SUB)
    for si, s in enumerate([0.0] + list(slides)):
        q = int(round(s / sc.STRIDE))
        if q >= nk: continue
        vpair = valid & np.roll(valid, -q); npairs[si] = int(vpair.sum()); rmin = sc.ZL_MIN if si == 0 else sc.NXE_MIN; bestk = {v: {} for v in V}
        for ir, (r, g) in enumerate(zip(sc.RES, grids)):
            thn = thr["net"][r.R]; Lq = np.roll(Lm[ir], -q, axis=1); En = Hn[ir] + Lq
            lab, n = ndimage.label(En > thn, structure=sc.S3D)
            if n == 0: continue
            li = np.arange(1, n + 1); ex = ndimage.sum_labels(En - 2.0, lab, li); eh = ndimage.sum_labels(Hn[ir] - 1.0, lab, li); el = ndimage.sum_labels(Lq - 1.0, lab, li)
            npx = np.bincount(lab.ravel(), minlength=n + 1)[1:].astype(float); labr = np.roll(lab, q, axis=1)
            ec = None
            for ld in Ld[ir]:
                x = ndimage.sum_labels(ld, labr, li) - npx; ec = x if ec is None else np.fmax(ec, x)
            E2 = {"base": el, "floor": el - dmu[ir] * npx, "cmax": ec}
            kof = ndimage.minimum(KIDX[ir], lab, li).astype(int); okp = vpair[kof]; fired = {}
            for v in V:
                sub = okp & passes(v, ex, eh, el, E2[v]); b3 = np.zeros(nk); np.maximum.at(b3, kof[sub], ex[sub]); fired[v] = set(np.where(b3 >= rmin * rmin)[0].tolist())
            allk = sorted(set().union(*fired.values())); nfire += len(allk); n1 = Lm[ir].shape[1]
            for k in allk:
                e = En[:, k, :]; hk = Hn[ir][:, k, :]; lk = Lq[:, k, :]; kq = (k + q) % n1
                def ex_net(lab2, i, e=e, hk=hk, lk=lk, kq=kq):
                    np2 = np.bincount(lab2.ravel(), minlength=len(i) + 1)[1:].astype(float); el_ = ndimage.sum_labels(lk - 1, lab2, i); c = None
                    for ld in Ld[ir]:
                        x = ndimage.sum_labels(ld[:, kq, :], lab2, i) - np2; c = x if c is None else np.fmax(c, x)
                    return ndimage.sum_labels(e - 2, lab2, i), (ndimage.sum_labels(hk - 1, lab2, i), el_, el_ - dmu[ir] * np2, c)
                cl = nt.clusters(e, thn, ex_net, g.t1, g.f); ncl += 1
                if not cl: continue
                bb2 = nt.best(cl)
                for vi, v in enumerate(V):
                    if k not in fired[v]: continue
                    if v == "base": ok = [c for c in cl if c[0] > 0 and min(c[3][0], c[3][1]) / c[0] >= SUB]
                    else: ok = [c for c in cl if c[0] > 0 and c[3][0] + c[3][1 + vi] > 0 and min(c[3][0], c[3][1 + vi]) / (c[3][0] + c[3][1 + vi]) >= SUB]
                    bb3 = nt.best(ok)
                    if not np.isfinite(bb3[0]) or bb3[0] < rmin * rmin: continue
                    cur = bestk[v].get(k)
                    if cur is None or bb3[0] > cur[0]: bestk[v][k] = (bb3[0], bb2[0] if np.isfinite(bb2[0]) else 0.0, bb3[1], bb3[2], r.R, bb3[3][0], bb3[3][1], bb3[3][1 + vi] if vi else bb3[3][1])
        for v in V:
            for k, (e3, e2, tc, fc, R, eh_, el_, x2) in bestk[v].items():
                d = rec[v]; d["slide"].append(si); d["k"].append(k + 1); d["nxe"].append(np.sqrt(e3)); d["s2"].append(np.sqrt(max(e2, 0))); d["tcen"].append(tc); d["fcen"].append(fc)
                d["R"].append(R); d["fracH"].append(eh_ / e3 if e3 > 0 else np.nan); d["exH"].append(eh_); d["exL"].append(el_); d["exL2"].append(x2)
    out = {}
    for v in V:
        d = rec[v]
        out[v] = dict(idx=idx, t0=t0, t1=t1, gs=gs, ge=ge, nk=nk, cen0=t0 + 2.0 + sc.STRIDE, stride=sc.STRIDE, slides=np.array([0.0] + list(slides)), npairs=npairs, nvalid=int(valid.sum()),
                      slide=np.array(d["slide"], np.int16), k=np.array(d["k"], np.int32), gps=t0 + 2.0 + np.array(d["k"], float) * sc.STRIDE,
                      **{kk: np.array(d[kk], np.float32) for kk in ("nxe", "s2", "tcen", "fcen", "R", "fracH", "exH", "exL", "exL2")},
                      sec=time.time() - T0, sec_whiten=tw, sec_maps=tm, nfire=nfire, ncluster=ncl, dmu=np.array(dmu))
    return out

def same(a, b):
    """rows of two chunk dicts equal (slide, k) and NXE to 1e-4."""
    if len(a["nxe"]) != len(b["nxe"]): return False
    oa = np.lexsort((a["k"], a["slide"])); ob = np.lexsort((b["k"], b["slide"]))
    return bool(np.array_equal(a["slide"][oa], b["slide"][ob]) and np.array_equal(a["k"][oa], b["k"][ob]) and np.allclose(a["nxe"][oa], b["nxe"][ob], rtol=1e-4, atol=1e-4))

def one_slides(a):
    run, c = a; import nxe_scan as sc
    F = {v: f"{outdir(v)}/{run}/chunk_{c[0]:05d}.npz" for v in V}
    if all(os.path.exists(f) for f in F.values()): return c[0], None
    R = scan_multi(run, c[0], c[1], c[2], c[3], c[4], c[5], sc.load_thr(run), sc.SLIDES); o = np.load(f"{orig(run)}/chunk_{c[0]:05d}.npz"); idn = same(R["base"], o) and np.array_equal(R["base"]["npairs"], o["npairs"])
    for v in V:
        os.makedirs(os.path.dirname(F[v]), exist_ok=True); tmp = F[v][:-4] + f".tmp{os.getpid()}.npz"; np.savez(tmp, **R[v], identity=idn); os.replace(tmp, F[v])
    print(f"[sym slides] {run} chunk {c[0]:05d}: rows base {len(R['base']['nxe'])} floor {len(R['floor']['nxe'])} cmax {len(R['cmax']['nxe'])} | identity with the chain {'OK' if idn else 'FAILS'} | dmu {np.round(R['base']['dmu'], 3).tolist()} | {R['base']['sec']:.0f} s", flush=True)
    return c[0], idn

def one_inj(a):
    run, c = a; import coh_inject as ci
    c = tuple(c[:6]); F = {v: f"{outdir(v)}/{run}/inj/chunk_{c[0]:05d}.npz" for v in V}
    if all(os.path.exists(f) for f in F.values()): return c[0], None
    cache = {}; cur = {"v": None}; real = ci.sc.scan_chunk
    def fake(args):
        run_, idx, path, gs, ge, t0, t1, out, thr, ev = args
        if "R" not in cache: cache["R"] = scan_multi(run_, idx, path, gs, ge, t0, t1, thr, [])
        Z = {k: x for k, x in cache["R"][cur["v"]].items() if k != "exL2"}; np.savez(f"{out}/chunk_{idx:05d}.npz", **Z)
        return idx, t1 - t0, Z["nvalid"], len(Z["nxe"]), len(Z["nxe"]), Z["sec"], Z["sec_whiten"], Z["sec_maps"], Z["nfire"], Z["ncluster"]
    ci.sc.scan_chunk = fake; thr = ci.sc.load_thr(run); cat = ci.catalogue()
    try:
        for v in V:
            cur["v"] = v; out = os.path.dirname(F[v]); os.makedirs(out, exist_ok=True); ci.do_chunk(run, c, out, thr, cat)
    finally: ci.sc.scan_chunk = real
    b = np.load(F["base"]); o = np.load(f"{M2}/cohchan/zzsubnet20/{run}/inj/chunk_{c[0]:05d}.npz")
    idn = bool(np.array_equal(b["inj_gps"], o["inj_gps"]) and np.array_equal(b["inj_trig"] >= 0, o["inj_trig"] >= 0) and np.allclose(np.nan_to_num(b["inj_nxe"]), np.nan_to_num(o["inj_nxe"]), rtol=1e-4, atol=1e-4))
    print(f"[sym inj] {run} chunk {c[0]:05d}: triggers base {int((b['inj_trig'] >= 0).sum())} floor {int((np.load(F['floor'])['inj_trig'] >= 0).sum())} cmax {int((np.load(F['cmax'])['inj_trig'] >= 0).sum())} of {len(b['inj_gps'])} | identity with zzsubnet20 {'OK' if idn else 'FAILS'}", flush=True)
    return c[0], idn

def read():
    W = []
    def w(s=""): W.append(s); print(s, flush=True)
    GR = (("SNR 8-9", (8, 9)), ("SNR 10-12", (10, 11, 12)), ("SNR 14-17", (14, 17))); K = ("inj_snr", "inj_snr_H", "inj_snr_L", "inj_bank", "inj_ctx_ok", "inj_nxe", "inj_gps", "inj_trig"); BK = ("cbc", "um", "burst")
    w("Symmetric subnet share at the seed against the chain's, at equal seed noise. Sample: one chunk in 40 (index % 40 == 7). Threshold of a variant = NXE at which its slide rows equal the chain's rows at the reference NXE (not below 8; 'floor' = fewer rows than the chain already at 8). Efficiency in %, injections in whitened data with a trigger within 0.5 s at or above the threshold; difference to the chain paired (+- sqrt(discordant) / n). Seed stage only.")
    votes = {v: dict(gain=0, loud=0, bank=0, r10=0, r12=0) for v in V[1:]}; POOL = {}; bad = []
    for run in RUNS:
        S = [c[0] for c in sample(run)]; S = [i for i in S if all(os.path.exists(f"{outdir(v)}/{run}/chunk_{i:05d}.npz") and os.path.exists(f"{outdir(v)}/{run}/inj/chunk_{i:05d}.npz") for v in V)]
        w(f"\n===== {run}: {len(S)} of {len(sample(run))} sampled chunks complete")
        if not S: continue
        SL = {}; T = 0.0; nid = 0
        for v in V:
            x = []
            for i in S:
                z = np.load(f"{outdir(v)}/{run}/chunk_{i:05d}.npz"); x.append(z["nxe"][z["slide"] >= 1])
                if v == "base": T += float(np.sum(z["npairs"][1:])) * 0.25; nid += int(bool(z["identity"]))
            SL[v] = np.sort(np.concatenate(x))[::-1]
        I = {v: {k: np.concatenate([np.load(f"{outdir(v)}/{run}/inj/chunk_{i:05d}.npz")[k] for i in S]) for k in K} for v in V}
        o = {k: np.concatenate([np.load(f"{M2}/cohchan/zzsubnet20/{run}/inj/chunk_{i:05d}.npz")[k] for i in S]) for k in ("inj_gps", "inj_nxe")}
        idi = bool(np.array_equal(o["inj_gps"], I["base"]["inj_gps"]) and np.allclose(np.nan_to_num(o["inj_nxe"]), np.nan_to_num(I["base"]["inj_nxe"]), rtol=1e-4, atol=1e-4))
        w(f"   identity of the chain's rows from this code: slides {nid} of {len(S)} chunks, injections {'hold' if idi else 'FAIL'}; slide time {T / YR:.3f} yr; slide rows at NXE >= 8: " + ", ".join(f"{v} {int((SL[v] >= 8).sum())}" for v in V))
        if nid != len(S) or not idi: bad.append(run); continue
        b = I["base"]; ok = b["inj_ctx_ok"].astype(bool); shH = b["inj_snr_H"].astype(float) ** 2 / (b["inj_snr_H"].astype(float) ** 2 + b["inj_snr_L"].astype(float) ** 2); share = np.minimum(shH, 1 - shH); hweak = shH < 0.5
        for v in V: assert np.array_equal(I[v]["inj_gps"], b["inj_gps"]), (run, v)
        for r in REF:
            n_ref = int((SL["base"] >= r).sum()); det = {}; thr = {}
            for v in V:
                s = SL[v]
                if v == "base": thr[v] = (float(r), "")
                elif len(s) <= n_ref: thr[v] = (8.0, " floor")
                else: thr[v] = (max(8.0, float(np.nextafter(s[n_ref], np.inf))), " floor" if (s >= 8).sum() <= n_ref else "")
                det[v] = ok & (np.nan_to_num(I[v]["inj_nxe"], nan=0.0) >= thr[v][0])
            w(f"\n   -- reference: chain rows at NXE >= {r}: {n_ref} = {n_ref / (T / YR):.0f} /yr; thresholds: " + ", ".join(f"{v} {thr[v][0]:.2f}{thr[v][1]}" for v in V))
            def line(lab, m):
                n = int(m.sum()); out = f"      {lab:<28s} n {n:6d} | chain {100 * det['base'][m].sum() / max(n, 1):5.1f}"; res = {}
                for v in V[1:]:
                    d = 100 * (int((det[v] & ~det["base"] & m).sum()) - int((~det[v] & det["base"] & m).sum())) / max(n, 1); e = 100 * np.sqrt(((det[v] ^ det["base"]) & m).sum()) / max(n, 1)
                    out += f" | {v} {100 * det[v][m].sum() / max(n, 1):5.1f} ({d:+5.1f}+-{e:3.1f})"; res[v] = (d, e)
                w(out); return res
            res = {lab: line(lab, ok & np.isin(b["inj_snr"], g)) for lab, g in GR}; m1012 = ok & np.isin(b["inj_snr"], (10, 11, 12))
            rb = [line(f"SNR 10-12 {nm}", m1012 & (b["inj_bank"] == k)) for k, nm in enumerate(BK)]
            for lab, mm in (("SNR 10-12 H1 weaker, share < 0.3", m1012 & hweak & (share < 0.3)), ("SNR 10-12 L1 weaker, share < 0.3", m1012 & ~hweak & (share < 0.3)), ("SNR 10-12 share >= 0.3", m1012 & (share >= 0.3))): line(lab, mm)
            for v in V[1:]:
                d, e = res["SNR 10-12"][v]
                if r == 8: votes[v]["gain"] += d > 1 and d > 2 * e; votes[v]["loud"] += res["SNR 14-17"][v][0] >= -1; votes[v]["bank"] += all(x[v][0] >= -1 for x in rb)
                else: votes[v]["r10" if r == 10 else "r12"] += d >= -2 * e
            for v in V: POOL.setdefault((r, v), []).append((det[v], ok, b["inj_snr"]))
        w("\n   measured H1 share eH / (eH + eL) of the trigger (the chain's energies) minus the H1 share of SNR^2, SNR 14-17, share above 0.3, median, on the triggers each variant keeps:")
        for v in V:
            fh = []
            for i in S:
                z = np.load(f"{outdir(v)}/{run}/inj/chunk_{i:05d}.npz"); t = z["inj_trig"]; x = np.full(len(t), np.nan); r_ = t >= 0
                if r_.any(): eh = z["exH"][t[r_]].astype(float); el = z["exL"][t[r_]].astype(float); x[r_] = eh / (eh + el)
                fh.append(x)
            fh = np.concatenate(fh); m = ok & np.isin(b["inj_snr"], (14, 17)) & (share >= 0.3) & np.isfinite(fh)
            w(f"      {v:6s} (energies of the chain's definition, on the seeds this variant keeps): {np.median(fh[m] - shH[m]):+.3f} (n {int(m.sum())})")
    if bad:
        w(f"\nidentity fails for {' '.join(bad)}: no rule read."); open(f"{RO}/SYM_SHARE.txt", "w").write("\n".join(W) + "\n"); sys.exit(2)
    w("\n===== four runs together (thresholds per run)")
    best = {}
    for r in REF:
        if len(POOL.get((r, "base"), [])) != len(RUNS): w(f"   reference {r}: incomplete"); continue
        C = {v: [np.concatenate([a[j] for a in POOL[(r, v)]]) for j in range(3)] for v in V}; ok, snr, d0 = C["base"][1], C["base"][2], C["base"][0]
        for lab, g in (("SNR 8-9", (8, 9)), ("SNR 10-12", (10, 11, 12)), ("SNR 14-17", (14, 17))):
            m = ok & np.isin(snr, g); n = int(m.sum()); out = f"   reference NXE >= {r:2d}, {lab:10s} n {n:6d} | chain {100 * d0[m].sum() / n:5.1f}"
            for v in V[1:]:
                dx = C[v][0]; d = 100 * (int((dx & ~d0 & m).sum()) - int((~dx & d0 & m).sum())) / n; e = 100 * np.sqrt(((dx ^ d0) & m).sum()) / n; out += f" | {v} {100 * dx[m].sum() / n:5.1f} ({d:+5.1f}+-{e:3.1f})"
                if r == 8 and lab == "SNR 10-12": best[v] = d
            w(out)
    w("\n===== rule (reference NXE >= 8, at least three runs each: SNR 10-12 gains more than 1 point and 2 errors; SNR 14-17 does not lose more than 1 point; no bank loses more than 1 point at SNR 10-12; at the references 10 and 12 SNR 10-12 does not lose more than 2 errors)")
    passed = []
    for v in V[1:]:
        x = votes[v]; okv = all(x[k] >= 3 for k in ("gain", "loud", "bank", "r10", "r12")); passed += [v] if okv else []
        w(f"   {v:6s}: gain {x['gain']} runs, SNR 14-17 kept {x['loud']}, banks kept {x['bank']}, reference 10 kept {x['r10']}, reference 12 kept {x['r12']} -> {'PASSES' if okv else 'does not pass'}")
    w("   -> " + (f"selected: {max(passed, key=lambda v: best.get(v, -1e9))}" if passed else "none passes: the share stays as it is"))
    open(f"{RO}/SYM_SHARE.txt", "w").write("\n".join(W) + "\n"); json.dump(dict(votes={v: {k: int(x) for k, x in d.items()} for v, d in votes.items()}, pooled_gain_ref8_snr1012=best, passed=passed), open(f"{RO}/sym_share.json", "w"), indent=1)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("step"); ap.add_argument("--run"); ap.add_argument("--task", type=int, default=0); ap.add_argument("--ntask", type=int, default=1)
    ap.add_argument("--nproc", type=int, default=12); ap.add_argument("--max", type=int, default=0); ap.add_argument("--only", type=int, nargs="*"); A = ap.parse_args()
    if A.step == "read": read(); sys.exit(0)
    L = [(A.run, c) for i, c in enumerate(sample(A.run)) if i % A.ntask == A.task]; L = L[:A.max] if A.max else L
    if A.only is not None: L = [(A.run, c) for c in sample(A.run) if c[0] in A.only]
    with mp.get_context("forkserver").Pool(A.nproc) as pool: R = pool.map(one_slides if A.step == "slides" else one_inj, L, chunksize=1)
    print(f"[sym {A.step}] {A.run} task {A.task}/{A.ntask}: {len(R)} chunks, identity fails: {[i for i, x in R if x is False]}", flush=True)
