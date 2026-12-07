"""catin.py -- background bookkeeping from the time slides (background), and the false-alarm rates with the catalogue times left in the slides.

background(run) is used by every read-out (through stat_check.bg): the slides with data, the slide time with and without 64 s per
catalogue event, and the catalogue times inside the run. It reads the seed files of the tag TAG; the read-out modules set catin.TAG
before the first call (default p4).

Commands. They give the configuration a search without a catalogue has: models of TAG unchanged; for slides >= 1 the guard's catalogue
exclusion is off and no 64 s per event is taken from the slide time. The rows that come back are the slide rows that the exclusion alone
removes (every other guard kept); they get the tree score of the stored trees by the fold of their H1 day, the stored prefilter, maps and
the CNN fold score of their H1 day. Tag of the returned rows: NEW (default p4c).
  sel   --run R : the returned rows -> <R>/sel_<NEW>.npz. Check: the rows kept by the full guard reproduce sel_<TAG>.npz.
                  then: maps of the selection (coh_maps.py, --dir <NEW>/feats --sel sel_<NEW>.npz --out <NEW>/maps); coh_apply.py collect --tag <NEW>
  score --run R : cnn_<TAG>_fold<K>.pt on CPU -> <R>/<NEW>_d2/cnn_scores.npz. Check: a sample of the stored slide scores of TAG is reproduced.
                  then: coh_apply.py pack --tag <NEW>
  read          : per run, thresholds of C at 1 and 0.5 /yr with the exclusion (must reproduce the stored read) and without it; n and
                  FAR of every catalogue detection of <R>/far/read_<run>_C_<TAG>.json against the slides without exclusion
                  -> CATIN_P4.txt, catin_p4.json. Slide rows and already-read zero-lag values only; no zero-lag file is opened.

inputs under WORK (<R> = cohchan/<run>): nettrig/lt_<run>/chunks.json if present, else <R>/chunks.json; <R>/<TAG>/feats/feats_*.npz;
  nettrig/lt_o4a/triggers_clustered.npz (O4a slide time); madgrav4/cohpool/trees_<TAG>.joblib and cnn_<TAG>_fold<K>.pt; <R>/sel_<TAG>.npz;
  <R>/<TAG>_d2/ and <R>/<NEW>_d2/ (slides, slides_maps, slide_scores, cnn_scores, zl); <R>/far/read_<run>_C_<TAG>.json; the event list
  of settings.EVENTS.
outputs under WORK: <R>/sel_<NEW>.npz; <R>/<NEW>_d2/cnn_scores.npz; readout/CATIN_P4.txt, readout/catin_p4.json
CPU only. usage: catin.py sel --run o3a | catin.py score --run o3a | catin.py read"""
import settings as _S
import os, sys, glob, json, time, argparse, numpy as np
import coh_lib as CL
RUNS = ("o3a", "o3b", "o4a", "o4b"); TAG = "p4"; NEW = "p4c"; OUT = f"{CL.M2SC}/madgrav4/cohpool"; H = os.path.dirname(os.path.abspath(__file__)); T0 = time.time()
ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--run", default="")
def say(s=""): print(s, flush=True)

def background(run):
    """slides with data (j >= 1), slide time in years with (Tex) and without (Tin) 64 s per catalogue event, catalogue times inside the run. Time of a slide = 0.25 s per pair of the scan (O4a: from the clustered triggers), reduced by the dead fraction of the episode veto on that slide."""
    R = f"{CL.ROOT}/{run}"; man = f"{CL.M2SC}/nettrig/lt_{run}/chunks.json" if os.path.exists(f"{CL.M2SC}/nettrig/lt_{run}/chunks.json") else f"{R}/chunks.json"
    CH = json.load(open(man))["chunks"]; grid = np.concatenate([np.arange(c[4] + 2, c[5] - 2, 30.0) for c in CH]); EVall = CL.catalogue(); lo, hi = min(c[4] for c in CH), max(c[5] for c in CH)
    EV = EVall[(EVall > lo) & (EVall < hi)]; EV = EV[[any(c[4] <= t < c[5] for c in CH) for t in EV]]; S, G, N, NP = [], [], [], {}
    for f in sorted(glob.glob(f"{R}/{TAG}/feats/feats_*.npz")):
        z = np.load(f); S.append(z["slide"]); G.append(z["gps"]); N.append(z["nxe"])
        if "npairs" in z.files:
            for j, n in zip(z["gslide"], z["npairs"]): NP[int(j)] = NP.get(int(j), 0) + int(n)
    s = np.concatenate(S); g = np.concatenate(G); m = np.concatenate(N) >= CL.NXE_MIN
    if run == "o4a" and not NP: Tl = np.load(f"{CL.M2SC}/nettrig/lt_{run}/triggers_clustered.npz")["T"]; NP = {j: Tl[j] / 0.25 for j in range(len(Tl))}
    T = {}; dead = {}
    for j in np.unique(s):
        j = int(j); t = np.sort(g[m & (s == j)]); dead[j] = float(((np.searchsorted(t, grid + CL.DENS_W) - np.searchsorted(t, grid - CL.DENS_W)) > CL.DENS_MAX).mean()); T[j] = NP.get(j, 0) * 0.25
    slides = sorted(j for j in T if j >= 1 and T[j] > 0)
    Tex = sum(max(T[j] * (1 - dead[j]) - 64.0 * len(EV), 0.0) for j in slides) / CL.YR; Tin = sum(T[j] * (1 - dead[j]) for j in slides) / CL.YR
    return slides, Tex, Tin, EV

if __name__ == "__main__":
    A = ap.parse_args(); run = A.run; R = f"{CL.ROOT}/{run}"
    if A.cmd == "sel":
        import joblib
        J = joblib.load(f"{OUT}/trees_{TAG}.joblib"); EV = CL.catalogue(); D = CL.load_dir(f"{R}/{TAG}/feats"); g0 = CL.guards(D, J["lr99"]); g1 = CL.guards(D, J["lr99"], EV); back = g0 & ~g1
        say(f"[sel] {run}: rows {len(g0)}; guarded with the exclusion {int(g1.sum())}, without {int(g0.sum())}; removed by the exclusion alone {int(back.sum())} (slides >= 1: {int((back & (D['slide'] >= 1)).sum())}) ({time.time()-T0:.0f} s)")
        t1 = CL.tree_score(D, J["models"], g1); n1 = int((g1 & (t1 > J["pre_thr"])).sum()); old = np.load(f"{R}/sel_{TAG}.npz"); same = n1 == len(old["frow"])
        say(f"[sel] check: rows of the full guard above the prefilter {J['pre_thr']:.4f}: {n1}; sel_{TAG}.npz has {len(old['frow'])}: {'identical count' if same else 'DIFFERENT'}")
        if not same: sys.exit("[sel] the stored selection is not reproduced: stop")
        t = CL.tree_score(D, J["models"], back); keep = back & (t > J["pre_thr"]); nH = CL.near(EV, D["gps"][keep]); nL = CL.near(EV, D["gps_L"][keep])
        np.savez(f"{R}/sel_{NEW}.npz", chunk=D["file"][keep], frow=D["frow"][keep], slide=D["slide"][keep], gps=D["gps"][keep], gps_L=D["gps_L"][keep], tree=t[keep], lr99=J["lr99"], pre_thr=J["pre_thr"])
        say(f"[sel] {run}: returned rows above the prefilter {int(keep.sum())} in {len(np.unique(D['file'][keep]))} chunks on {len(np.unique(D['slide'][keep]))} slides (H1 leg within 16 s of a catalogue time {int(nH.sum())}, L1 leg {int(nL.sum())}, both {int((nH & nL).sum())}); done in {time.time()-T0:.0f} s")

    elif A.cmd == "score":
        import torch
        from coh_cnn import Net, score
        D2 = f"{R}/{NEW}_d2"; S = np.load(f"{D2}/slides.npz"); M = np.load(f"{D2}/slides_maps.npy", mmap_mode="r"); ok = S["mok"].astype(bool); f = CL.fold_of(S["gps"]); c = np.zeros(len(f), np.float32)
        P = f"{R}/{TAG}_d2"; S4 = np.load(f"{P}/slides.npz"); M4 = np.load(f"{P}/slides_maps.npy", mmap_mode="r"); c4 = np.load(f"{P}/cnn_scores.npz")["slides"]; f4 = CL.fold_of(S4["gps"]); ok4 = S4["mok"].astype(bool); dmax = 0.0; nchk = 0
        for k in range(CL.NFOLD):
            m = Net(); m.load_state_dict(torch.load(f"{OUT}/cnn_{TAG}_fold{k}.pt", map_location="cpu")); i = np.where(ok & (f == k))[0]
            if len(i): c[i] = score(m, M, i, "cpu")
            j = np.where(ok4 & (f4 == k))[0][:400]
            if len(j): dmax = max(dmax, float(np.abs(score(m, M4, j, "cpu") - c4[j]).max())); nchk += len(j)
        say(f"[score] check: {nchk} stored slide scores recomputed on CPU, largest difference {dmax:.4f}")
        if dmax > 0.05: sys.exit("[score] the stored scores are not reproduced: stop")
        np.savez(f"{D2}/cnn_scores.npz", slides=c, zl=np.zeros(len(np.load(f"{D2}/zl.npz")["gps"]), np.float32))
        say(f"[score] {run}: {int(ok.sum())} returned rows scored ({len(ok) - int(ok.sum())} without maps); median C {np.median(c[ok]) if ok.any() else np.nan:.2f}, largest {c[ok].max() if ok.any() else np.nan:.2f}; {time.time()-T0:.0f} s")

    elif A.cmd == "read":
        READOUT = os.path.join(_S.WORK, "readout"); os.makedirs(READOUT, exist_ok=True)
        L = []; res = {}; names = json.load(open(CL.EVJSON)); nm = sorted(names.items(), key=lambda kv: kv[1]); EVn = np.array([t for _, t in nm]); EVl = [n for n, _ in nm]; tot = dict(d05=0, k05=0, d1=0, k1=0)
        def w(s=""): L.append(s); say(s)
        def who(t):
            i = int(np.argmin(np.abs(EVn - t))); return EVl[i], float(t - EVn[i])
        w("Catalogue times left in the slides: models unchanged, catalogue exclusion of the guard off for slides >= 1, no 64 s per event taken from the slide time. In-sample.")
        for run in RUNS:
            R = f"{CL.ROOT}/{run}"; slides, Tex, Tin, EV = background(run); J = json.load(open(f"{R}/far/read_{run}_C_{TAG}.json")); S0 = dict(np.load(f"{R}/{TAG}_d2/slide_scores.npz")); S1 = dict(np.load(f"{R}/{NEW}_d2/slide_scores.npz")); K = ("slide", "gps", "gps_L", "C", "ok")
            U = {k: np.concatenate([S0[k], S1[k]]) for k in K}; ret = np.r_[np.zeros(len(S0["C"]), bool), np.ones(len(S1["C"]), bool)]
            def cands(S):
                ok = S["ok"].astype(bool) & np.isin(S["slide"], slides); return CL.cand_idx(S["slide"], S["gps"], S["C"], ok, gps0=0.0)
            c0 = cands(S0); c1 = cands(U); b0 = S0["C"][c0]; b1 = U["C"][c1]; r1 = ret[c1]; thr = lambda b, T, rate: float(b[int(np.floor(rate * T))]) if int(np.floor(rate * T)) < len(b) else -np.inf
            w(f"\n== {run}: {len(slides)} slides; slide time with the exclusion {Tex:.3f} yr (stored read {J['Tbg_yr']:.3f}), without {Tin:.3f} yr; catalogue times inside the run {len(EV)}")
            okid = abs(Tex - J["Tbg_yr"]) < 1e-6; rows = [r for r in J["rows"] if r.get("found")]; n0 = np.array([int((b0 >= r["C"]).sum()) for r in rows]); okid &= bool(np.all(n0 == np.array([r["n"] for r in rows])))
            w(f"   check: slide time and n of the {len(rows)} catalogue candidates of the stored read reproduced with the exclusion on: {'yes' if okid else 'NO'}")
            T = {f"{x:g}": (thr(b0, Tex, x), thr(b1, Tin, x)) for x in (100, 10, 2, 1, 0.5)}
            w(f"   slide candidates: {len(b0)} with the exclusion, {len(b1)} without ({int(r1.sum())} from the {int(S1['ok'].astype(bool).sum())} returned rows with maps)")
            w("   C thresholds, with -> without the exclusion: " + ", ".join(f"{k}/yr > {a:.2f} -> {b:.2f}" for k, (a, b) in T.items()))
            w("   returned candidates above the thresholds of the stored read: " + ", ".join(f"{k}/yr {int((b1[r1] > T[k][0]).sum())} (slide candidates there: {int((b0 > T[k][0]).sum())})" for k in ("100", "10", "1", "0.5")))
            i2 = c1[r1]; d = np.minimum(np.abs(U["gps"][i2][:, None] - EVn[None, :]).min(1), np.abs(U["gps_L"][i2][:, None] - EVn[None, :]).min(1)) if len(i2) else np.zeros(0)
            w(f"   returned candidates with a leg within 2 s of a catalogue time: {int((d <= 2).sum())} of {len(i2)}; above the stored 1/yr threshold: {int(((d <= 2) & (U['C'][i2] > T['1'][0])).sum())} of {int((U['C'][i2] > T['1'][0]).sum())}")
            top = []
            for i in i2[:12]:
                (nh, dh), (nl, dl) = who(U["gps"][i]), who(U["gps_L"][i]); leg = f"H1 {nh} {dh:+.1f} s" if abs(dh) <= abs(dl) else f"L1 {nl} {dl:+.1f} s"; top.append(dict(C=float(U["C"][i]), slide=int(U["slide"][i]), gps=float(U["gps"][i]), gps_L=float(U["gps_L"][i]), leg=leg))
            w("   loudest returned candidates (C, slide, nearest catalogue time and leg): " + ("; ".join(f"{t['C']:.2f} ({t['slide']}, {t['leg']})" for t in top) or "none"))
            ev = []
            for r, a in zip(rows, n0):
                n1 = int((b1 >= r["C"]).sum()); ev.append(dict(name=r["name"], C=r["C"], n=int(a), far=a / Tex, n_in=n1, far_in=n1 / Tin, ul_in=float(CL.ul90(n1)) / Tin))
            d05 = [e for e in ev if e["far"] < 0.5]; k05 = [e for e in d05 if e["far_in"] < 0.5]; d1 = [e for e in ev if e["far"] < 1.0]; k1 = [e for e in d1 if e["far_in"] < 1.0]; ch = [e for e in d1 if e["n_in"] != e["n"]]
            w(f"   catalogue detections below 0.5/yr: {len(d05)} -> {len(k05)} without the exclusion; below 1/yr: {len(d1)} -> {len(k1)}; n changes for {len(ch)} of {len(d1)}")
            for e in sorted(ch, key=lambda e: -e["C"]): w(f"      {e['name']:17s} C {e['C']:6.2f}  n {e['n']:2d} -> {e['n_in']:2d}  FAR {e['far']:.3f} -> {e['far_in']:.3f} /yr (UL90 {e['ul_in']:.3f})" + ("  leaves 0.5/yr" if e["far"] < 0.5 <= e["far_in"] else "") + ("  leaves 1/yr" if e["far_in"] >= 1.0 else ""))
            nc = [dict(gps=x["gps"], C=x["C"], n=x["n"], n_in=int((b1 >= x["C"]).sum()), far_in=int((b1 >= x["C"]).sum()) / Tin) for x in J.get("noncat", [])]
            for x in nc: w(f"   non-catalogue row of the stored read: C {x['C']:.2f}  n {x['n']} -> {x['n_in']}  FAR -> {x['far_in']:.3f} /yr")
            for k, v in (("d05", d05), ("k05", k05), ("d1", d1), ("k1", k1)): tot[k] += len(v)
            res[run] = dict(Tex=Tex, Tin=Tin, identity=bool(okid), n_cand=(len(b0), len(b1)), n_returned=int(r1.sum()), thr=T, top=top, events=ev, noncat=nc)
        w(f"\nfour runs: catalogue detections below 0.5/yr {tot['d05']} -> {tot['k05']} without the exclusion; below 1/yr {tot['d1']} -> {tot['k1']}")
        json.dump(dict(runs=res, total=tot), open(f"{READOUT}/catin_p4.json", "w"), indent=1); open(f"{READOUT}/CATIN_P4.txt", "w").write("\n".join(L) + "\n")
    else: sys.exit(f"unknown command {A.cmd}")
