#!/usr/bin/env python
"""xs320_far.py -- false-alarm rate of each catalogue detection at 1 /yr, on slides 1..30 and on slides 1..N. Background and time as
xs320.py read (own detections removed by own2 of gread.py, wrapped rows dropped); FAR = n(background candidates >= the event's statistic) / T,
with the background left after all detections of the run are removed. n = 0 is written as an upper limit 1 / T. Catalogue names only.
With XS_ALLCAND set, also every zero-lag candidate below 10 /yr (2 s dedupe, largest first) with its GPS time, statistic, FAR on the same
background and catalogue name (None if not in the catalogue) -> xs320_cand<suffix>_<run>.json.

inputs under WORK: as xs320.py read.
outputs under WORK/readout: xs320_far<suffix>.json (per run: "ev" = detections with stat, n30, n320, far30, far320, lim30, lim320;
  "near" = catalogue events with a candidate that is not a detection, FAR below 10 /yr), XS320_FAR<suffix>.txt,
  far_xs320_<XS_STAT><XS_OUT>.{png,pdf}, xs320_cand<suffix>_<run>.json (XS_ALLCAND only).
environment: XS_TAG (xs320), XS_SCAN (xs320), XS_NMAX (320), XS_STAT (cmhm4), XS_OUT (empty) as in xs320.py; XS_ALLCAND (unset) writes
  the list of all zero-lag candidates. <suffix> = _<XS_STAT> if it is not the default, then XS_OUT.
CPU. usage: xs320_far.py"""
import settings as _S
import os, sys, json, glob, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
P_ = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, P_); import coh_lib as CL
X = os.environ.get("XS_TAG", "xs320"); SCAN = os.environ.get("XS_SCAN", "xs320"); NM = os.environ.get("XS_NMAX", "320"); STAT = os.environ.get("XS_STAT", "cmhm4"); SUF = ("" if STAT == "cmhm4" else "_" + STAT) + os.environ.get("XS_OUT", ""); RUNS = tuple(os.environ.get("XS_RUNS", ",".join(_S.RUNS)).split(",")); XRUNS = RUNS; SUF = ("" if RUNS == ("o3a", "o3b", "o4a", "o4b") else "_" + "_".join(RUNS)) + SUF
def manifest(run): m = f"{CL.M2SC}/nettrig/lt_{run}/chunks.json"; return m if os.path.exists(m) else f"{CL.ROOT}/{run}/chunks.json"
READOUT = os.path.join(_S.WORK, "readout"); os.makedirs(READOUT, exist_ok=True)
_a = sys.argv; sys.argv = [_a[0]]; import stat_check as SC, catin; sys.argv = _a; catin.TAG = os.environ.get("MADGRAV_FIRST_TAG", "cml")
H = os.path.dirname(os.path.abspath(__file__)); src = open(f"{H}/gread.py").read().split('\nif sys.argv[1] == "0":')[0]; sys.argv = [_a[0], "x"]; exec(compile(src, "gread_head", "exec")); sys.argv = _a; RUNS = XRUNS
J = {}; L = []; RL = dict(o3a="O3a", o3b="O3b", o4a="O4a", o4b="O4b")
def out(s=""): L.append(s); print(s, flush=True)
def zl_named(d, sZ, EV, nmt):
    """the zero-lag candidates as in own2 (largest first, 2 s dedupe) -> {catalogue name: largest statistic}"""
    Z = d["Z"]; zi = CL.cand_idx(np.zeros(len(sZ), int), Z["gps"], sZ, Z["ok"], gps0=0.0); kg = []; o = {}
    for i in zi:
        if any(abs(Z["gps"][i] - g) <= 2.0 for g in kg): continue
        kg.append(Z["gps"][i]); j = [nm for nm, t in nmt if abs(Z["gps"][i] - t) <= 1.0 and len(EV) and np.abs(EV - t).min() < 1e-3]
        if j and j[0] not in o: o[j[0]] = float(sZ[i])
    return o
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
    old = SC.BG[r]; SC.BG[r] = (np.array(list(slides) + xs), Tin + Text, EV, nmt); o2 = own2(r, d2, d2["S"]["C"], sZ, 1.0); SC.BG[r] = old
    zn = zl_named(d, sZ, EV, nmt); assert all(n in zn for n in o1["det"] | o2["det"]); out(f"   {r}: gained with {NM} slides {sorted(o2['det'] - o1['det'])}; lost {sorted(o1['det'] - o2['det'])}")
    ev = {}
    for nm in sorted(o2["det"]):
        c = zn[nm]; n30 = int((o1["b"] >= c).sum()); n320 = int((o2["b"] >= c).sum()); ev[nm] = dict(stat=c, n30=n30, n320=n320, far30=max(n30, 1) / o1["T"], far320=max(n320, 1) / o2["T"], lim30=n30 == 0, lim320=n320 == 0)
    near = {nm: dict(stat=c, far30=int((o1["b"] >= c).sum()) / o1["T"], far320=int((o2["b"] >= c).sum()) / o2["T"]) for nm, c in zn.items() if nm not in o2["det"] and int((o2["b"] >= c).sum()) / o2["T"] < 10.0}
    if os.environ.get("XS_ALLCAND"):
        Z = d["Z"]; zi = CL.cand_idx(np.zeros(len(sZ), int), Z["gps"], sZ, Z["ok"], gps0=0.0); kg = []; al = []
        for i in zi:
            if any(abs(Z["gps"][i] - g) <= 2.0 for g in kg): continue
            kg.append(Z["gps"][i]); c = float(sZ[i]); n = int((o2["b"] >= c).sum()); nm = [q for q, t in nmt if abs(Z["gps"][i] - t) <= 1.0 and len(EV) and np.abs(EV - t).min() < 1e-3]
            if n / o2["T"] < 10.0: al.append(dict(gps=float(Z["gps"][i]), stat=c, n=n, far=max(n, 1) / o2["T"], lim=n == 0, name=nm[0] if nm else None))
        json.dump(al, open(f"{READOUT}/xs320_cand{SUF}_{r}.json", "w"), indent=1); out(f"   {r}: zero-lag candidates below 10 /yr {len(al)}; not in the catalogue {sum(q['name'] is None for q in al)}, of these below 1 /yr {sum(q['name'] is None and q['far'] < 1.0 and not q['lim'] or (q['name'] is None and q['lim']) for q in al)}")
    J[r] = dict(T30=o1["T"], T320=o2["T"], ev=ev, near=near); f = np.array([e["far320"] for e in ev.values()]); lim = np.array([e["lim320"] for e in ev.values()])
    out(f"== {r}: {len(ev)} catalogue detections; slide time {o1['T']:.2f} / {o2['T']:.2f} yr; {NM} slides: no background candidate above {int(lim.sum())} (FAR < {1 / o2['T']:.4f} /yr); 30 slides: {sum(e['lim30'] for e in ev.values())} (FAR < {1 / o1['T']:.3f} /yr)")
    out(f"   measured FARs on {NM} slides ({int((~lim).sum())} events): {f[~lim].min():.4f} to {f[~lim].max():.3f} /yr; of these below 0.1 /yr: {int((~lim & (f < 0.1)).sum())}; 0.1-1 /yr: {int((~lim & (f >= 0.1)).sum())}")
    for nm, e in sorted(ev.items(), key=lambda kv: -kv[1]["far320"])[:8]: out(f"     {nm:18s} C {e['stat']:7.3f}  FAR 30 slides {'<' if e['lim30'] else ' '}{e['far30']:.3f}  {NM} slides {'<' if e['lim320'] else ' '}{e['far320']:.4f} /yr (n {e['n30']} / {e['n320']})")
out(f"\n== catalogue events with a zero-lag candidate that is not a detection, FAR on {NM} slides between 1 and 10 /yr: " + " / ".join(str(len(J[r]["near"])) for r in RUNS) + f" = {sum(len(J[r]['near']) for r in RUNS)}; below 2 /yr: {sum(e['far320'] < 2 for r in RUNS for e in J[r]['near'].values())}; below 5 /yr: {sum(e['far320'] < 5 for r in RUNS for e in J[r]['near'].values())}")
for r in RUNS:
    for nm, e in sorted(J[r]["near"].items(), key=lambda kv: kv[1]["far320"]): out(f"     {r} {nm:18s} C {e['stat']:7.3f}  FAR 30 slides {e['far30']:.2f}  {NM} slides {e['far320']:.2f} /yr")
A = [e for r in RUNS for e in J[r]["ev"].values()]; f = np.array([e["far320"] for e in A]); lim = np.array([e["lim320"] for e in A])
out(f"\n== four runs: {len(A)} catalogue detections; on {NM} slides {int(lim.sum())} are upper limits (no background candidate above them), {int((~lim).sum())} measured from {f[~lim].min():.4f} to {f[~lim].max():.3f} /yr")
for a, b in ((0, 0.0125), (0.0125, 0.03), (0.03, 0.1), (0.1, 0.3), (0.3, 1.0), (1.0, 99)): out(f"   FAR {a:g} - {b:g} /yr: {int(((f >= a) & (f < b)).sum())} (30 slides: {int(sum(a <= e['far30'] < b for e in A))})")
out("FAR per event with the background left after every detection of the run is removed; the detection loop itself tests each event against the background at its step. In-sample.")
open(f"{READOUT}/XS320_FAR{SUF}.txt", "w").write("\n".join(L) + "\n"); json.dump(J, open(f"{READOUT}/xs320_far{SUF}.json", "w"), indent=1)
x = np.logspace(-3, 0.3, 500); fig, ax = plt.subplots(1, 5, figsize=(22, 4.4)); C3, C0 = "#E69F00", "0.45"
def curve(evs, key): v = np.sort([e[key] for e in evs]); return np.searchsorted(v, x, side="right")
def draw(a, evs, title, fl320, fl30):
    a.axvspan(1e-3, fl320, color="0.9", zorder=0); a.text(fl320 * 0.9, 0.03, "below 1 / slide time (320 slides)", rotation=90, ha="right", va="bottom", transform=a.get_xaxis_transform(), fontsize=8, color="0.4")
    a.axvline(fl30, color=C0, lw=0.8, ls="--"); a.plot(x, curve(evs, "far30"), color=C0, lw=1.4, ls="--", label="slides 1-30"); a.plot(x, curve(evs, "far320"), color=C3, lw=2.0, label="slides 1-320")
    for q in (0.1, 1.0): a.axvline(q, color="0.6", lw=0.7, ls=":")
    a.set_xscale("log"); a.set_xlim(1e-3, 2); a.set_ylim(0, None); a.set_xlabel("FAR threshold (1/yr)"); a.set_title(title); a.grid(alpha=0.25)
for i, r in enumerate(RUNS): draw(ax[i], list(J[r]["ev"].values()), f"{RL[r]} (slide time {J[r]['T30']:.1f} / {J[r]['T320']:.1f} yr)", 1 / J[r]["T320"], 1 / J[r]["T30"])
draw(ax[4], A, "O3a + O3b + O4a + O4b", max(1 / J[r]["T320"] for r in RUNS), max(1 / J[r]["T30"] for r in RUNS))
ax[0].set_ylabel("catalogue detections below the threshold"); ax[4].legend(loc="upper left", fontsize=9, frameon=False, title=f"MADGRAV 4 ({STAT}), in-sample")
os.makedirs(READOUT, exist_ok=True); fig.tight_layout(); XO = os.environ.get("XS_OUT", ""); fig.savefig(f"{READOUT}/far_xs320_{STAT}{XO}.pdf"); fig.savefig(f"{READOUT}/far_xs320_{STAT}{XO}.png", dpi=140)
