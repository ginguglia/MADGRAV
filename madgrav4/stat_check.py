"""stat_check.py -- the detection loop on stored scores, and checks of the detection statistic. No fit of trees or CNN, CPU.

Functions used by the read-out modules (imported with sys.argv reduced to the program name, because the arguments are parsed at import):
  load(run, tag)        stored slide, zero-lag and injection rows of a tag with their scores
  bg(run)               slide list, slide time (yr), catalogue times inside the run, event names (cached in BG; from catin.background)
  own(run, d, sS, sZ)   background with the own zero-lag detections removed at RATE = 0.5 /yr: zero-lag candidates in decreasing order
                        (2 s dedupe); a candidate with FAR below the rate is a detection, the slide rows within 16 s of it on either leg
                        are removed and 64 s per slide leave the slide time; detections within 1 s of a catalogue time are named
  thr_at(b, T, r)       threshold at r per year: the statistic of background candidate number floor(r T)
  smax_of, effs, read   efficiency of the injections at a threshold
As a script, three checks:
(1) figure of merit: efficiency averaged over log FAR 0.5-10 /yr (effA) against efficiency at the counted 0.5 /yr threshold; exponential
    tail fit of the threshold; paired bootstrap over slides (threshold) and UTC days (injections).
(2) the statistic: raw logit C against per-fold tail calibration (F), rho x sigmoid (Ra, Rb), a monotone second stage on (C, tree score,
    NXE) (M), and combinations of the four CNN seeds (mean, minimum, mean - sd, mean of F).
(3) where the injections leave the chain: clustered seed -> guards and prefilter -> maps -> above threshold, by SNR, mass, bank, run.
The tags read are those of the list ONE (four CNN seeds on the same rows) and one reference tag.

inputs under WORK: cohchan/<run>/<tag>_d2/{slides,slide_scores,zl,zl_scores,inj,injtab,cnn_scores}.npz; the inputs of catin.background;
  readout/hremove_<tag>.json (script only: stored thresholds and efficiencies for the identity check); the event list of settings.EVENTS.
outputs under WORK (script only): readout/<out>.txt, readout/<out in lower case>.json, readout/STAGES.txt
usage: stat_check.py [--boot 300] [--out STAT_CHECK] [--runs o3a,o3b,o4a,o4b]"""
import settings as _S
import os, sys, json, argparse, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import coh_lib as CL
from catin import background
from scipy.stats import poisson
ap = argparse.ArgumentParser(); ap.add_argument("--boot", type=int, default=300); ap.add_argument("--out", default="STAT_CHECK"); ap.add_argument("--runs", default=",".join(_S.RUNS)); A = ap.parse_args()
RUNS = tuple(A.runs.split(",")); ONE = ["p4n", "p4ns1", "p4ns2", "p4ns3"]; RATE = 0.5; RGRID = np.logspace(np.log10(0.5), np.log10(10.0), 13)
GR = (("SNR 8-9", (8, 9)), ("SNR 10-12", (10, 11, 12)), ("SNR 14", (14,))); GL = [g for g, _ in GR]; L = []
def w(s=""): L.append(s); print(s, flush=True)
sig = lambda x: 1.0 / (1.0 + np.exp(-np.clip(x, -60, 60)))

def load(run, tag):
    D2 = f"{CL.ROOT}/{run}/{tag}_d2"; S = np.load(f"{D2}/slides.npz"); SS = np.load(f"{D2}/slide_scores.npz"); Z = np.load(f"{D2}/zl.npz"); ZS = np.load(f"{D2}/zl_scores.npz")
    c = np.load(f"{D2}/cnn_scores.npz"); d = {}
    if os.path.exists(f"{D2}/inj.npz"): P = np.load(f"{D2}/inj.npz"); I = np.load(f"{D2}/injtab.npz"); cP = c["inj"]
    else:   # a run without an injection pass: empty tables, the efficiencies of the read-outs are then not defined
        e = np.zeros(0); P = dict(row=np.zeros(0, int), mok=e, clus=e, rho=e, nxe=e, tree=e, gps=e); I = dict(snr=np.zeros(0, int), ctx=e, mtot=e, bank=np.zeros(0, int), clus=e, gps=e); cP = e
    assert np.array_equal(S["gps"], SS["gps"]) and np.array_equal(Z["gps"], ZS["gps"]), "rows of the scores and of the features differ"
    d["S"] = dict(slide=SS["slide"].astype(int), gps=SS["gps"], gps_L=SS["gps_L"], ok=SS["ok"].astype(bool), C=SS["C"].astype(float), rho=S["rho"].astype(float), nxe=S["nxe"].astype(float), tree=S["tree"].astype(float), fold=CL.fold_of(S["gps"]))
    d["Z"] = dict(gps=ZS["gps"], gps_L=ZS["gps_L"], ok=ZS["ok"].astype(bool), C=ZS["C"].astype(float), rho=Z["rho"].astype(float), nxe=Z["nxe"].astype(float), tree=Z["tree"].astype(float), fold=CL.fold_of(Z["gps"]))
    d["P"] = dict(row=P["row"], good=P["mok"].astype(bool) & P["clus"].astype(bool), clus=P["clus"].astype(bool), mok=P["mok"].astype(bool), C=cP.astype(float), rho=P["rho"].astype(float), nxe=P["nxe"].astype(float), tree=P["tree"].astype(float), fold=CL.fold_of(P["gps"]))
    d["I"] = dict(snr=I["snr"], ctx=I["ctx"].astype(bool), mtot=I["mtot"], bank=I["bank"], clus=I["clus"].astype(bool), day=np.floor(I["gps"] / 86400).astype(np.int64))
    return d

def st_raw(d): return d["S"]["C"], d["Z"]["C"], d["P"]["C"]
def st_fold(d, q=0.99):
    """per fold: -ln(survival among the fold's own slide rows) up to the 1 % point, exponential tail above it (scale = mean excess)."""
    S = d["S"]; out = [np.full(len(d[k]["C"]), -np.inf) for k in "SZP"]
    for k in range(CL.NFOLD):
        ref = np.sort(S["C"][S["ok"] & (S["slide"] >= 1) & (S["fold"] == k)])
        if len(ref) < 200: continue
        u = float(np.quantile(ref, q)); s = float((ref[ref > u] - u).mean())
        for o, key in zip(out, "SZP"):
            m = d[key]["fold"] == k; x = d[key]["C"][m]; sv = np.maximum(1.0 - np.searchsorted(ref, x, side="left") / len(ref), 1.0 / len(ref))
            o[m] = np.where(x > u, -np.log(1.0 - q) + (x - u) / s, -np.log(sv))
    return tuple(out)
def st_rho(d, c0=0.0): return tuple(d[k]["rho"] * sig(d[k]["C"] - c0) for k in "SZP")
def c0_of(d):
    P = d["P"]; m = P["good"] & (d["I"]["snr"][P["row"]] == 10); return float(np.quantile(P["C"][m], 0.05))
def st_second(DD):
    """monotone second stage on (C, tree score, NXE), increasing in C and in the tree score; the four runs pooled, day folds;
    ties of the piecewise-constant output are ordered by C (0.01 arctan(C / 5))."""
    from sklearn.ensemble import HistGradientBoostingClassifier as HG
    X = lambda t: np.c_[np.clip(t["C"], -50, 50), t["tree"], t["nxe"]]; out = {r: [np.full(len(DD[r][k]["C"]), -np.inf) for k in "SZP"] for r in DD}
    for k in range(CL.NFOLD):
        xs = np.vstack([X(DD[r]["S"])[DD[r]["S"]["ok"] & (DD[r]["S"]["slide"] >= 1) & (DD[r]["S"]["fold"] != k)] for r in DD]); xp = np.vstack([X(DD[r]["P"])[DD[r]["P"]["good"] & (DD[r]["P"]["fold"] != k)] for r in DD])
        m = HG(max_iter=200, learning_rate=0.1, max_leaf_nodes=8, monotonic_cst=[1, 1, 0], class_weight="balanced", random_state=k).fit(np.vstack([xs, xp]), np.r_[np.zeros(len(xs)), np.ones(len(xp))])
        for r in DD:
            for o, key in zip(out[r], "SZP"):
                t = DD[r][key]; mk = t["fold"] == k
                if mk.any(): o[mk] = m.decision_function(X(t)[mk]) + 0.01 * np.arctan(t["C"][mk] / 5.0)
    return {r: tuple(v) for r, v in out.items()}

BG = {}
def bg(run):
    if run not in BG:
        slides, Tex, Tin, EV = background(run); names = json.load(open(CL.EVJSON)); BG[run] = (np.array(slides), Tin, EV, sorted(names.items(), key=lambda kv: kv[1]))
    return BG[run]
def near2(t, E): return np.zeros(len(t), bool) if len(E) == 0 else CL.near(np.sort(np.asarray(E, float)), t, CL.TEXCL)
def own(run, d, sS, sZ):
    slides, Tin, EV, nmt = bg(run); S = d["S"]; Z = d["Z"]; okU = S["ok"] & np.isin(S["slide"], slides)
    zi = CL.cand_idx(np.zeros(len(sZ), int), Z["gps"], sZ, Z["ok"], gps0=0.0); keep = []; kg = []
    for i in zi:
        if any(abs(Z["gps"][i] - g) <= 2.0 for g in kg): continue
        keep.append(i); kg.append(Z["gps"][i])
    zi = np.array(keep, int); zc = sZ[zi]; zg = Z["gps"][zi]; zl = Z["gps_L"][zi]
    ci = CL.cand_idx(S["slide"], S["gps"], sS, okU, gps0=0.0); b = sS[ci]; T = Tin; E = []
    for k in range(len(zi)):
        n = int((b >= zc[k]).sum())
        if n / T >= RATE: break
        E.append(k); out = near2(S["gps"], zg[E]) | near2(S["gps_L"], zl[E]); T = Tin - 64.0 * len(E) * len(slides) / CL.YR
        ci = CL.cand_idx(S["slide"], S["gps"], sS, okU & ~out, gps0=0.0); b = sS[ci]
    det = set(); non = 0
    for k in E:
        j = [nm for nm, t in nmt if abs(zg[k] - t) <= 1.0 and len(EV) and np.abs(EV - t).min() < 1e-3]
        if j: det.add(j[0])
        else: non += 1
    return dict(b=b, bs=S["slide"][ci], T=T, det=det, non=non, ndet=len(E))
def thr_at(b, T, r): i = int(np.floor(r * T)); return float(b[i]) if i < len(b) else -np.inf
def tailfit(b, T):
    """exponential above the 10 /yr row; threshold at 0.5 /yr from the fit; check: rows the fit predicts above the counted 2 /yr threshold."""
    n10 = int(np.floor(10.0 * T)); u = b[n10]; s = float((b[:n10] - u).mean()); thr = u + s * np.log(n10 / (RATE * T)); t2 = thr_at(b, T, 2.0); pred = n10 * np.exp(-(t2 - u) / s); obs = int(np.floor(2.0 * T)); lo, hi = poisson.interval(0.90, pred)
    return float(thr), float(s), bool(lo <= obs <= hi), float(pred), obs
def smax_of(d, sP):
    """per injection of the table: the largest statistic of its seeds with maps (-inf without one)."""
    P = d["P"]; sm = np.full(len(d["I"]["snr"]), -np.inf); np.maximum.at(sm, P["row"][P["good"]], sP[P["good"]]); return sm
def effs(d, sm, thrs, wt=None):
    """efficiency per SNR group at each threshold of thrs (injections in whitened data); wt = bootstrap weight per injection."""
    I = d["I"]; o = {}
    for gl, sn in GR:
        m = I["ctx"] & np.isin(I["snr"], sn); x = sm[m]; ww = np.ones(m.sum()) if wt is None else wt[m]; o[gl] = np.array([float((ww * (x > t)).sum() / ww.sum()) for t in thrs])
    return o
def read(run, d, st, boot=None):
    """threshold, efficiency at the counted threshold, effA; with boot = (slide multiplicities per replica, day weights per replica): effA per replica."""
    sS, sZ, sP = st; o = own(run, d, sS, sZ); b, T = o["b"], o["T"]; sm = smax_of(d, sP); thr = thr_at(b, T, RATE); tg = [thr_at(b, T, r) for r in RGRID]; e0 = effs(d, sm, [thr]); ea = effs(d, sm, tg); tf = tailfit(b, T)
    res = dict(thr=thr, T=T, det=sorted(o["det"]), non=o["non"], eff={g: float(e0[g][0]) for g in GL}, effA={g: float(ea[g].mean()) for g in GL}, thr_fit=tf[0], fit_scale=tf[1], fit_ok=tf[2], fit_pred=tf[3], fit_obs=tf[4], eff_fit={g: float(v[0]) for g, v in effs(d, sm, [tf[0]]).items()})
    if boot is not None:
        MS, WD = boot; B = len(MS); bo = {g: np.zeros(B) for g in GL}; b0 = {g: np.zeros(B) for g in GL}
        for i in range(B):
            cs = np.cumsum(MS[i][o["bs"]]); tb = [float(b[min(np.searchsorted(cs, np.floor(r * T), side="right"), len(b) - 1)]) for r in RGRID]; e = effs(d, sm, tb, WD[i])
            for g in GL: bo[g][i] = e[g].mean(); b0[g][i] = e[g][0]
        res["bootA"] = bo; res["boot0"] = b0
    return res

if __name__ == "__main__":
    READOUT = os.path.join(_S.WORK, "readout"); os.makedirs(READOUT, exist_ok=True)
    w("Checks on stored scores: figure of merit, form of the statistic, stage table. Four CNN seeds on the same rows. Own detections removed from the background. In-sample.")
    DD = {t: {r: load(r, t) for r in RUNS} for t in ONE + ["p4"]}; rng = np.random.default_rng(20261126)
    for r in RUNS:
        for t in ONE[1:]: assert np.array_equal(DD[t][r]["S"]["gps"], DD["p4n"][r]["S"]["gps"]) and np.array_equal(DD[t][r]["P"]["row"], DD["p4n"][r]["P"]["row"]), "seed tags do not share their rows"
    M = {t: st_second(DD[t]) for t in ONE}; w(f"second stage fitted (four seeds x {CL.NFOLD} folds)")
    def comb(r, f):
        raw = [st_raw(DD[t][r]) for t in ONE]; return tuple(f(np.array([x[i] for x in raw])) for i in range(3))
    def combF(r):
        fs = [st_fold(DD[t][r]) for t in ONE]; return tuple(np.mean([x[i] for x in fs], 0) for i in range(3))
    PER = ("C", "F", "Ra", "Rb", "M"); CMB = ("mean4", "meanA", "meanB", "min01", "min23", "min4", "ms4", "Fmean4"); OUT = {}; REF = {t: json.load(open(f"{READOUT}/hremove_{t}.json")) for t in ONE + ["p4nm4"]}
    for r in RUNS:
        slides = bg(r)[0]; d0 = DD["p4n"][r]; days = np.unique(d0["I"]["day"]); di = np.searchsorted(days, d0["I"]["day"]); B = A.boot
        MS = np.zeros((B, int(slides.max()) + 1)); WD = []
        for i in range(B):
            np.add.at(MS[i], rng.choice(slides, len(slides)), 1.0); WD.append(np.bincount(rng.integers(0, len(days), len(days)), minlength=len(days)).astype(float)[di])
        boot = (MS, WD); R = {}
        for si, t in enumerate(ONE):
            d = DD[t][r]; c0 = c0_of(d)
            for name, st in (("C", st_raw(d)), ("F", st_fold(d)), ("Ra", st_rho(d)), ("Rb", st_rho(d, c0)), ("M", M[t][r])): R[(name, si)] = read(r, d, st, boot)
            R[("Rb", si)]["c0"] = c0; x = R[("C", si)]; ref = REF[t]["runs"][r]
            if abs(x["thr"] - ref["thr"]["hr"]) > 1e-4 or any(abs(x["eff"][g] - ref["eff"][g][0]) > 1e-9 for g in GL): sys.exit(f"identity check failed: {r} {t}: threshold {x['thr']:.4f} against {ref['thr']['hr']:.4f} of the stored read-out hremove_{t}.json")
        for name, f in (("mean4", lambda a: a.mean(0)), ("meanA", lambda a: a[:2].mean(0)), ("meanB", lambda a: a[2:].mean(0)), ("min01", lambda a: a[:2].min(0)), ("min23", lambda a: a[2:].min(0)), ("min4", lambda a: a.min(0)), ("ms4", lambda a: a.mean(0) - a.std(0, ddof=1))): R[(name, 0)] = read(r, d0, comb(r, f), boot)
        R[("Fmean4", 0)] = read(r, d0, combF(r), boot); R[("p4", 0)] = read(r, DD["p4"][r], st_raw(DD["p4"][r]))
        if abs(R[("mean4", 0)]["thr"] - REF["p4nm4"]["runs"][r]["thr"]["hr"]) > 1e-3: sys.exit(f"identity check failed: {r} mean of four against the stored read-out")
        ncat = {k: len(v["det"]) for k, v in R.items()}; refdet = {t: {x["name"] for x in REF[t]["runs"][r]["det"] if x["name"]} for t in ONE}
        w(f"\n== {r}: T {R[('C', 0)]['T']:.3f} yr, {len(slides)} slides, row of the 0.5 /yr threshold {int(np.floor(RATE * R[('C', 0)]['T']))}, rows above the 10 /yr threshold {int(np.floor(10 * R[('C', 0)]['T']))}; identity with the stored read-outs (thresholds and efficiencies of the four seeds, threshold of the mean of four): yes")
        w("   catalogue detections named by the candidate time, raw C, four seeds: " + ", ".join(f"{len(R[('C', si)]['det'])} (stored read-out {len(refdet[t])})" for si, t in enumerate(ONE)))
        P100 = lambda x: 100.0 * x; sd = lambda v: float(np.std(v, ddof=1))
        w("   (1) seed sd of the efficiency, raw C, points: at the counted 0.5 /yr threshold | averaged over log FAR 0.5-10 /yr (effA) | at the tail-fit threshold")
        fo = {}
        for g in GL:
            a = [P100(R[("C", s)]["eff"][g]) for s in range(4)]; e = [P100(R[("C", s)]["effA"][g]) for s in range(4)]; f = [P100(R[("C", s)]["eff_fit"][g]) for s in range(4)]; fo[g] = dict(own=(np.mean(a), sd(a)), A=(np.mean(e), sd(e)), fit=(np.mean(f), sd(f)))
            w(f"       {g:9s}: {np.mean(a):5.1f} sd {sd(a):.2f} | {np.mean(e):5.1f} sd {sd(e):.2f} | {np.mean(f):5.1f} sd {sd(f):.2f}")
        tc = [R[("C", s)]["thr"] for s in range(4)]; tf = [R[("C", s)]["thr_fit"] for s in range(4)]; okf = [R[("C", s)]["fit_ok"] for s in range(4)]
        w(f"       threshold at 0.5 /yr, four seeds: counted {', '.join(f'{x:.2f}' for x in tc)} (sd {sd(tc):.2f}); tail fit {', '.join(f'{x:.2f}' for x in tf)} (sd {sd(tf):.2f}); fit check at 2 /yr (predicted / counted rows): " + ", ".join(f"{R[('C', s)]['fit_pred']:.1f} / {R[('C', s)]['fit_obs']} {'ok' if okf[s] else 'FAIL'}" for s in range(4)))
        bsd = {g: float(np.mean([R[("C", s)]["bootA"][g].std() for s in range(4)])) for g in GL}; bs0 = {g: float(np.mean([R[("C", s)]["boot0"][g].std() for s in range(4)])) for g in GL}
        w("       bootstrap sd (slides x days) of one seed, points: at the counted threshold " + ", ".join(f"{g} {P100(bs0[g]):.2f}" for g in GL) + "; effA " + ", ".join(f"{g} {P100(bsd[g]):.2f}" for g in GL))
        def line(lab, key, per):
            if per:
                e = {g: [P100(R[(key, s)]["effA"][g]) for s in range(4)] for g in GL}; o = {g: [P100(R[(key, s)]["eff"][g]) for s in range(4)] for g in GL}; dd = {g: np.array(e[g]) - np.array([P100(R[("C", s)]["effA"][g]) for s in range(4)]) for g in GL}; n = [len(R[(key, s)]["det"]) for s in range(4)]
                w(f"       {lab:8s} effA " + "  ".join(f"{np.mean(e[g]):5.1f} sd {sd(e[g]):.2f} ({dd[g].mean():+.2f} +- {sd(dd[g]) / 2:.2f})" for g in GL) + "   own thr " + " ".join(f"{np.mean(o[g]):5.1f}/{sd(o[g]):.2f}" for g in GL) + f"   cat {'/'.join(map(str, n))}")
                return {g: dict(mean=float(np.mean(e[g])), sd=sd(e[g]), d=float(dd[g].mean()), se=sd(dd[g]) / 2, own=float(np.mean(o[g])), own_sd=sd(o[g])) for g in GL} | dict(cat=n)
            x = R[(key, 0)]; base = {g: np.mean([R[("C", s)]["bootA"][g] for s in range(4)], 0) for g in GL}; ci = {g: np.percentile(P100(x["bootA"][g] - base[g]), [2.5, 97.5]) for g in GL}; dm = {g: P100(x["effA"][g]) - np.mean([P100(R[("C", s)]["effA"][g]) for s in range(4)]) for g in GL}
            w(f"       {lab:8s} effA " + "  ".join(f"{P100(x['effA'][g]):5.1f} ({dm[g]:+.2f}, 95 % [{ci[g][0]:+.2f}, {ci[g][1]:+.2f}])" for g in GL) + "   own thr " + " ".join(f"{P100(x['eff'][g]):5.1f}" for g in GL) + f"   thr {x['thr']:.2f} cat {len(x['det'])}")
            return {g: dict(effA=P100(x["effA"][g]), d=float(dm[g]), lo=float(ci[g][0]), hi=float(ci[g][1]), own=P100(x["eff"][g])) for g in GL} | dict(cat=len(x["det"]), thr=x["thr"])
        w("   (2) statistics, one network per row: mean over the four seeds, sd over seeds, (mean paired difference to raw C +- its standard error); classes " + " | ".join(GL))
        tab = {k: line(k, k, True) for k in PER}
        w("       combinations of the four seeds: effA (difference to the mean of the single seeds, paired bootstrap 95 % interval)")
        for k in CMB: tab[k] = line(k, k, False)
        x = R[("p4", 0)]; w(f"       reference tag (other rows): effA " + "  ".join(f"{P100(x['effA'][g]):5.1f}" for g in GL) + "   own thr " + " ".join(f"{P100(x['eff'][g]):5.1f}" for g in GL) + f"   thr {x['thr']:.2f} cat {len(x['det'])}")
        w(f"       two independent combinations of two seeds, |A - B| of effA at SNR 10-12: mean {abs(tab['meanA']['SNR 10-12']['effA'] - tab['meanB']['SNR 10-12']['effA']):.2f}, minimum {abs(tab['min01']['SNR 10-12']['effA'] - tab['min23']['SNR 10-12']['effA']):.2f}; seed sd of one network {tab['C']['SNR 10-12']['sd']:.2f}; c0 of Rb {', '.join(f'{R[(chr(82) + chr(98), s)][chr(99) + chr(48)]:.2f}' for s in range(4))}")
        OUT[r] = dict(fom=fo, thr=dict(counted=tc, fit=tf, fit_ok=okf), boot_sd=dict(own=bs0, A=bsd), tab=tab)
    w("\n== criteria")
    p1 = {r: OUT[r]["fom"]["SNR 8-9"]["A"][1] for r in RUNS}; P1 = all(v <= 0.5 for v in p1.values())
    w(f"(1a) effA is the figure of merit if its seed sd at SNR 8-9 is at most 0.5 points in the four runs: {'MET' if P1 else 'NOT met'} (" + ", ".join(f"{r} {v:.2f}" for r, v in p1.items()) + "); at the counted threshold: " + ", ".join(f"{r} {OUT[r]['fom']['SNR 8-9']['own'][1]:.2f}" for r in RUNS))
    nf = sum(1 for r in RUNS if np.std(OUT[r]["thr"]["fit"], ddof=1) < np.std(OUT[r]["thr"]["counted"], ddof=1)); allok = all(all(OUT[r]["thr"]["fit_ok"]) for r in RUNS)
    w(f"(1b) tail fit as the threshold estimator if its seed sd is below the counted one in at least three runs ({nf} of {len(RUNS)}) and the check at 2 /yr passes for every run and seed ({'yes' if allok else 'no'}): {'MET' if nf >= 3 and allok else 'NOT met'}")
    KEY = "d"
    for k in CMB:
        g = "SNR 10-12"; n = sum(1 for r in RUNS if OUT[r]["tab"][k][g]["lo"] > 0); m = sum(1 for r in RUNS if OUT[r]["tab"][k][g]["hi"] < 0)
        w(f"(2) {k:7s}: gain over one network at SNR 10-12 (95 % interval above 0) in {n} of {len(RUNS)} runs, loss in {m}: {'GAIN' if n >= 3 else 'no gain'}   [" + ", ".join(f"{r} {OUT[r]['tab'][k][g]['d']:+.2f}" for r in RUNS) + "]")
    for k in PER[1:]:
        g = "SNR 10-12"; n = sum(1 for r in RUNS if OUT[r]["tab"][k][g]["d"] >= 0.5 and OUT[r]["tab"][k][g]["d"] > 2 * OUT[r]["tab"][k][g]["se"]); bad = [f"{r} {gg} {OUT[r]['tab'][k][gg]['d']:+.2f}" for r in RUNS for gg in GL if OUT[r]["tab"][k][gg]["d"] < -1.0]; st = sum(1 for r in RUNS if OUT[r]["tab"][k][g]["sd"] > 1.2 * OUT[r]["tab"]["C"][g]["sd"])
        w(f"(3) {k:7s}: paired gain over raw C at SNR 10-12 of at least 0.5 point and twice its error in {n} of {len(RUNS)} runs; losses above 1 point: {', '.join(bad) or 'none'}; runs with the seed sd more than 20 % larger: {st}: {'RETAINED' if n >= 3 and not bad and st == 0 else 'not retained'}   [" + ", ".join(f"{r} {OUT[r]['tab'][k][g]['d']:+.2f}" for r in RUNS) + "]")
    json.dump(dict(runs=OUT, rules=dict(p1=p1, P1=bool(P1))), open(f"{READOUT}/{A.out.lower()}.json", "w"), indent=1, default=float); open(f"{READOUT}/{A.out}.txt", "w").write("\n".join(L) + "\n")
    L.clear(); w("Stage table, first seed: where the injections in whitened data leave the chain. Columns: n | clustered seed | guards and prefilter | maps | C above the 0.5 /yr threshold of the run (own removal). The guards and the prefilter are not stored separately. In-sample.")
    ST = {k: [] for k in ("run", "snr", "mtot", "bank", "clus", "pre", "mok", "f")}
    for ri, r in enumerate(RUNS):
        d = DD["p4n"][r]; I = d["I"]; P = d["P"]; n = len(I["snr"]); thr = REF["p4n"]["runs"][r]["thr"]["hr"]; pre = np.zeros(n, bool); mk = np.zeros(n, bool); f = np.zeros(n, bool); pre[P["row"][P["clus"]]] = True; mk[P["row"][P["good"]]] = True; f[P["row"][P["good"] & (P["C"] > thr)]] = True; c = I["ctx"]
        for k, v in (("run", np.full(n, ri)), ("snr", I["snr"]), ("mtot", I["mtot"]), ("bank", I["bank"]), ("clus", I["clus"]), ("pre", pre), ("mok", mk), ("f", f)): ST[k].append(v[c])
    ST = {k: np.concatenate(v) for k, v in ST.items()}
    def row(lab, m):
        n = int(m.sum())
        if n == 0: return
        p = [100 * ST[k][m].mean() for k in ("clus", "pre", "mok", "f")]; w(f"   {lab:26s} {n:7d} | {p[0]:5.1f} | {p[1]:5.1f} | {p[2]:5.1f} | {p[3]:5.1f}   lost at: seed {100 - p[0]:4.1f}, guards + prefilter {p[0] - p[1]:4.1f}, maps {p[1] - p[2]:4.1f}, CNN {p[2] - p[3]:4.1f}")
    MB = ((0, 40), (40, 60), (60, 90), (90, 130), (130, 180), (180, 250), (250, 1e9)); BK = {0: "cbc", 1: "um", 2: "burst"}; SG = (("SNR 8-9", (8, 9)), ("SNR 10-12", (10, 11, 12)), ("SNR 14", (14,)), ("SNR 17", (17,)))
    w("\n== by SNR, four runs")
    for s in (7, 8, 9, 10, 11, 12, 14, 17): row(f"SNR {s}", ST["snr"] == s)
    for gl, sn in SG:
        ms = np.isin(ST["snr"], sn); w(f"\n== {gl}")
        for ri, r in enumerate(RUNS): row(r, ms & (ST["run"] == ri))
        for b, nm in BK.items(): row(f"bank {nm}", ms & (ST["bank"] == b))
        for lo, hi in MB: row(f"cbc + um, {lo:.0f}-{hi:.0f} Msun" if hi < 1e8 else f"cbc + um, above {lo:.0f} Msun", ms & (ST["bank"] <= 1) & (ST["mtot"] >= lo) & (ST["mtot"] < hi))
    open(f"{READOUT}/STAGES.txt", "w").write("\n".join(L) + "\n")
