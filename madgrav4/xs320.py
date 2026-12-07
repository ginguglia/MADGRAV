#!/usr/bin/env python
"""xs320.py -- extension of the background to more time slides, and the thresholds and detections on the extended background.
Slides j = 31..N of the seed scan (cmx_scan.py ext, <run>/<scan>/{chunks,feats}) go through the stored first stage and CNN; the rates of
the statistic are recounted on slides 1..N. Nothing is refitted; the zero-lag rows and their statistic are unchanged.
  sel  --run R : guards (no catalogue exclusion), stored trees and prefilter of XS_TREES -> <R>/sel_<XS_TAG>.npz (survivors of the
                 first stage); refuses an incomplete scan
  link --run R : <R>/<XS_TAG>_d2/inj.npz, inj_maps.npy -> slides.npz, slides_maps.npy (so that gscore.py --field <XS_TAG> scores the
                 slide rows, fold = UTC day)
  read         : per run, slides 1..30 against 1..N: time, slide candidates, thresholds at 1 and 0.1 /yr, catalogue detections (own
                 detections removed by own2 of gread.py, wrapped rows of the extension dropped), efficiency at SNR 10-12.
                 -> XS320<suffix>.txt, xs320<suffix>.json. No zero-lag row is printed (catalogue names only).
                 xs320<suffix>.json[run]["slides 1-320"] holds the values on the extended background whatever the number of slides:
                 "t1" = threshold at 1 /yr, "T" = slide time, "det" = names of the detected catalogue events, "non" = detections not
                 in the catalogue.

inputs under WORK (<R> = cohchan/<run>): nettrig/lt_<run>/chunks.json if present, else <R>/chunks.json; <R>/<scan>/feats/feats_*.npz;
  madgrav4/cohpool/trees_<XS_TREES>.joblib; <R>/sel_<XS_TREES>.npz; <R>/<XS_STAT>_d2/ (as stat_check.load); <R>/<XS_TAG>_d2/slides.npz
  and scores_<XS_STAT>.npz; the inputs of catin.background; the event list of settings.EVENTS.
outputs under WORK: <R>/sel_<XS_TAG>.npz; links in <R>/<XS_TAG>/ and <R>/<XS_TAG>_d2/; readout/XS320<suffix>.txt, readout/xs320<suffix>.json
environment: XS_TAG (xs320) tag of the extension rows; XS_SCAN (xs320) directory of the scan; both may be comma lists of slide sets with
  disjoint slide numbers; XS_NMAX (320) last slide, used in the text only; XS_TREES (cmh) tag of the first stage; XS_STAT (cmhm4)
  statistic; XS_RUNS (o3a,o3b,o4a,o4b) runs; XS_OUT (empty) suffix of the read-outs of another slide set.
  <suffix> = _<runs> if XS_RUNS is not four runs, then _<XS_STAT> if it is not the default, then XS_OUT.
CPU. usage: xs320.py sel --run o3a"""
import settings as _S
import os, sys, json, glob, argparse, numpy as np
P_ = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, P_); import coh_lib as CL
ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--run", default=""); A = ap.parse_args(); X = os.environ.get("XS_TAG", "xs320"); SCAN = os.environ.get("XS_SCAN", "xs320"); NM = os.environ.get("XS_NMAX", "320"); TR = os.environ.get("XS_TREES", "cmh"); STAT = os.environ.get("XS_STAT", "cmhm4"); RUNS = tuple(os.environ.get("XS_RUNS", ",".join(_S.RUNS)).split(",")); XRUNS = RUNS; SUF = ("" if RUNS == ("o3a", "o3b", "o4a", "o4b") else "_" + "_".join(RUNS)) + ("" if STAT == "cmhm4" else "_" + STAT); OUT = f"{CL.M2SC}/madgrav4/cohpool"
def say(s=""): print(s, flush=True)
def manifest(run): m = f"{CL.M2SC}/nettrig/lt_{run}/chunks.json"; return m if os.path.exists(m) else f"{CL.ROOT}/{run}/chunks.json"
if A.cmd == "sel":
    import joblib
    r = A.run; R = f"{CL.ROOT}/{r}"; n = len(json.load(open(manifest(r)))["chunks"]); have = [f for f in glob.glob(f"{R}/{SCAN}/feats/feats_*.npz") if bool(np.load(f)["done"])]; assert len(have) == n, f"{r}: {len(have)} of {n} chunks scanned"
    J = joblib.load(f"{OUT}/trees_{TR}.joblib"); D = CL.load_dir(f"{R}/{SCAN}/feats"); assert D["slide"].min() >= 31, "a row of slides 0..30 in the extension"; g = CL.guards(D, J["lr99"], None); t = CL.tree_score(D, J["models"], g); keep = g & (t > J["pre_thr"])
    np.savez(f"{R}/sel_{X}.npz", chunk=D["file"][keep], frow=D["frow"][keep], slide=D["slide"][keep], gps=D["gps"][keep], gps_L=D["gps_L"][keep], tree=t[keep], lr99=J["lr99"], pre_thr=J["pre_thr"])
    if X != SCAN: os.makedirs(f"{R}/{X}", exist_ok=True); os.path.lexists(f"{R}/{X}/feats") or os.symlink(f"{R}/{SCAN}/feats", f"{R}/{X}/feats")
    S0 = np.load(f"{R}/sel_{TR}.npz"); s0 = S0["slide"] >= 1; ns = len(np.unique(D["slide"])); say(f"[xs320 sel] {r}: {n} chunks, slide rows {len(g)} on {ns} slides, guarded {int(g.sum())}, stage-1 survivors {int(keep.sum())} = {keep.sum() / ns:.0f} per slide ({TR}, slides 1-30: {int(s0.sum())} = {s0.sum() / 30:.0f} per slide); prefilter {J['pre_thr']:.4f}")
elif A.cmd == "link":
    D2 = f"{CL.ROOT}/{A.run}/{X}_d2"
    for a, b in (("slides.npz", "inj.npz"), ("slides_maps.npy", "inj_maps.npy")):
        if not os.path.lexists(f"{D2}/{b}"): os.symlink(f"{D2}/{a}", f"{D2}/{b}")
    say(f"[xs320 link] {A.run}: {len(np.load(f'{D2}/slides.npz')['gps'])} slide rows with maps")
elif A.cmd == "read":
    SUF += os.environ.get("XS_OUT", "")
    READOUT = os.path.join(_S.WORK, "readout"); os.makedirs(READOUT, exist_ok=True)
    _a = sys.argv; sys.argv = [_a[0]]; import stat_check as SC, catin; sys.argv = _a; catin.TAG = os.environ.get("MADGRAV_FIRST_TAG", "cml")
    H = os.path.dirname(os.path.abspath(__file__)); src = open(f"{H}/gread.py").read().split('\nif sys.argv[1] == "0":')[0]; sys.argv = [_a[0], "x"]; exec(compile(src, "gread_head", "exec")); sys.argv = _a; RUNS = XRUNS
    L = []; J = {}
    def out(s=""): L.append(s); print(s, flush=True)
    out(f"Slide extension: the rates of {STAT} on slides 1..30 against slides 1..{NM} ({X}: same scan, same stage 1, same CNN fold models, nothing refitted). Zero-lag candidates and statistic unchanged. o3a / o3b / o4a / o4b. In-sample.")
    for r in RUNS:
        d = SC.load(r, STAT); sS, sZ, sP = SC.st_raw(d); o1 = own2(r, d, sS, sZ, 1.0); slides, Tin, EV, nmt = SC.bg(r); S = d["S"]
        R = f"{CL.ROOT}/{r}"; CH = json.load(open(manifest(r)))["chunks"]; grid = np.concatenate([np.arange(c[4] + 2, c[5] - 2, 30.0) for c in CH]); s_, g_, n_, NP = [], [], [], {}
        for f in sorted(sum((glob.glob(f"{R}/{s0}/feats/feats_*.npz") for s0 in SCAN.split(",")), [])):
            z = np.load(f); s_.append(z["slide"]); g_.append(z["gps"]); n_.append(z["nxe"])
            for j, n in zip(z["gslide"], z["npairs"]): NP[int(j)] = NP.get(int(j), 0) + int(n)
        s_ = np.concatenate(s_); g_ = np.concatenate(g_); m_ = np.concatenate(n_) >= CL.NXE_MIN; Tx = {}
        for j in np.unique(s_):
            j = int(j); t = np.sort(g_[m_ & (s_ == j)]); dead = float(((np.searchsorted(t, grid + CL.DENS_W) - np.searchsorted(t, grid - CL.DENS_W)) > CL.DENS_MAX).mean()); Tx[j] = NP.get(j, 0) * 0.25 * (1 - dead)
        xs = sorted(j for j in Tx if j >= 31 and Tx[j] > 0); Text = sum(Tx[j] for j in xs) / CL.YR
        _E = [np.load(f"{R}/{x0}_d2/slides.npz") for x0 in X.split(",")]; _C = [np.load(f"{R}/{x0}_d2/scores_{STAT}.npz")["C"] for x0 in X.split(",")]; assert all(len(c0) == len(e0["gps"]) for c0, e0 in zip(_C, _E)); E = {k: np.concatenate([e0[k] for e0 in _E]) for k in ("slide", "gps", "gps_L", "mok")}; C = {"C": np.concatenate(_C)}; assert E["slide"].min() >= 31 and len(np.unique(np.concatenate([np.unique(e0["slide"]) for e0 in _E]))) == sum(len(np.unique(e0["slide"])) for e0 in _E)
        wrap = np.abs(E["gps_L"] - E["gps"]) < CL.TEXCL; Eok = E["mok"].astype(bool) & ~wrap
        d2 = dict(d); d2["S"] = dict(slide=np.concatenate([S["slide"], E["slide"].astype(int)]), gps=np.concatenate([S["gps"], E["gps"]]), gps_L=np.concatenate([S["gps_L"], E["gps_L"]]), ok=np.concatenate([S["ok"], Eok]), C=np.concatenate([S["C"], C["C"].astype(float)]))
        old = SC.BG[r]; SC.BG[r] = (np.array(list(slides) + xs), Tin + Text, EV, nmt); sS2 = d2["S"]["C"]; o2 = own2(r, d2, sS2, sZ, 1.0); SC.BG[r] = old
        I = d["I"]; sm = SC.smax_of(d, sP); res = {}
        for nm, o in (("slides 1-30", o1), ("slides 1-320", o2)):
            t1 = SC.thr_at(o["b"], o["T"], 1.0); t01 = SC.thr_at(o["b"], o["T"], 0.1); cls = {"binaries": I["bank"] != 2, "bursts": I["bank"] == 2, "above 400 Msun": (I["bank"] != 2) & (I["mtot"] >= 400)}
            res[nm] = dict(T=o["T"], n1=int((o["b"] >= t1).sum()), t1=t1, t01=t01, det=sorted(o["det"]), non=int(o["non"]), eff={c: pc(sm[I["ctx"] & np.isin(I["snr"], (10, 11, 12)) & m] > t1) for c, m in cls.items()})
        b2 = o2["b"]; bs2 = o2["bs"]; tO = res["slides 1-30"]["t1"]; res["rate_old_thr"] = dict(first=float((b2[bs2 <= 30] >= tO).sum() / max(o1["T"], 1e-9)), ext=float((b2[bs2 > 30] >= tO).sum() / max(o2["T"] - o1["T"], 1e-9)), n_ext=int((b2[bs2 > 30] >= tO).sum()))
        blk = {}
        for lo, hi in ((1, 30), (31, 320), (321, 640), (641, 1280)):
            Tb = (o1["T"] if hi == 30 else sum(Tx[j] for j in xs if lo <= j <= hi) / CL.YR); nb = int((b2[(bs2 >= lo) & (bs2 <= hi)] >= tO).sum())
            if Tb > 0: blk[f"{lo}-{hi}"] = dict(T=Tb, n=nb, rate=nb / Tb, err=float(np.sqrt(max(nb, 1))) / Tb)
        SS = d2["S"]; mm = SS["ok"] & (SS["C"] >= tO) & (SS["slide"] >= 1); gg = SS["gps"][mm]; sl2 = SS["slide"][mm]; oo = np.argsort(gg); gg = gg[oo]; sl2 = sl2[oo]; dup = {}
        for nmx, top in (("1-320", 320), ("all", 10 ** 9)):
            k = sl2 <= top; g3 = gg[k]; s3 = sl2[k]; npair = 0
            for i in range(len(g3)):
                q = i + 1
                while q < len(g3) and g3[q] - g3[i] < 1.0: npair += int(s3[q] != s3[i]); q += 1
            dup[nmx] = dict(rows=int(k.sum()), slides=int(len(np.unique(s3))), pairs=npair)
        res["blocks"] = blk; res["shared_H1"] = dup
        J[r] = res; a, b = res["slides 1-30"], res["slides 1-320"]
        out(f"\n== {r}: slides {len(slides)} -> {len(slides) + len(xs)}; time {a['T']:.2f} -> {b['T']:.2f} yr; slide rows with maps {int(S['ok'].sum())} + {int(E['mok'].sum())}")
        out(f"   threshold of {STAT} at 1 /yr: {a['t1']:.3f} (set by {a['n1']} slide candidates) -> {b['t1']:.3f} (set by {b['n1']}); at 0.1 /yr: {a['t01']:.3f} -> {b['t01']:.3f}")
        out(f"   slide candidates above the 30-slide threshold, per year: slides 1-30 {res['rate_old_thr']['first']:.2f}; slides 31-{NM} {res['rate_old_thr']['ext']:.2f} ({res['rate_old_thr']['n_ext']} candidates)")
        out(f"   catalogue detections at 1 /yr: {len(a['det'])} -> {len(b['det'])} (not in the catalogue: {a['non']} -> {b['non']}); gained: {sorted(set(b['det']) - set(a['det']))}; lost: {sorted(set(a['det']) - set(b['det']))}")
        out(f"   wrapped rows of the extension (legs within {CL.TEXCL:.0f} s) dropped: {int(wrap.sum())} of {len(wrap)}; with maps {int((wrap & E['mok'].astype(bool)).sum())}; of these above the 30-slide threshold {int((wrap & E['mok'].astype(bool) & (C['C'] >= tO)).sum())}; smallest |lag| among the kept rows {float(np.abs(E['gps_L'] - E['gps'])[~wrap].min()):.1f} s")
        out("   above the 30-slide threshold, per year, by slide set: " + "; ".join(f"slides {k}: {v['rate']:.2f} +- {v['err']:.2f} ({v['n']} in {v['T']:.1f} yr)" for k, v in blk.items()))
        out("   rows above the 30-slide threshold of different slides within 1 s in H1 time: " + "; ".join(f"slides {k}: {v['pairs']} pairs among {v['rows']} rows of {v['slides']} slides" for k, v in dup.items()))
        out("   found at SNR 10-12, per cent: " + "; ".join(f"{c} {a['eff'][c]:.1f} -> {b['eff'][c]:.1f}" for c in a["eff"]))
    out(f"\n== total catalogue detections at 1 /yr: {sum(len(J[r]['slides 1-30']['det']) for r in RUNS)} -> {sum(len(J[r]['slides 1-320']['det']) for r in RUNS)}; time {sum(J[r]['slides 1-30']['T'] for r in RUNS):.1f} -> {sum(J[r]['slides 1-320']['T'] for r in RUNS):.1f} yr")
    open(f"{READOUT}/XS320{SUF}.txt", "w").write("\n".join(L) + "\n"); json.dump(J, open(f"{READOUT}/xs320{SUF}.json", "w"), indent=1)
else: sys.exit(f"unknown command {A.cmd}")
