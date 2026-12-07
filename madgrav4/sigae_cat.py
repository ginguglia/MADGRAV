#!/usr/bin/env python
"""sigae_cat.py -- the catalogue detections against the signal autoencoder.

Reads WORK/readout/sigae_rows_cat<SIGAE_TAG>.npz (written by sigae.py --cat): per row the class, injected SNR, mass, and the knn score of
each seed; and the event table MADGRAV_EVENT_TABLE (required; JSON, per event name: snr_hl, mtot, cwb).
Per catalogue event: reference = found binaries of fold 0 of all masses at the injected SNR nearest to the event's H1+L1 SNR; percentile
of the event's knn in it per seed; flagged = above the reference's 95th percentile with every seed. Chance number = the same count on
the reference rows. The same rule on the boson-star simulations, the burst families and the binaries by mass. Also: the masses of the
training rows. SIGAE_LOUD (any value) adds the injected SNRs 20-40 to the grid.
Writes WORK/readout/SIGAE_CAT<SIGAE_TAG>.txt, WORK/readout/sigae_cat_events<SIGAE_TAG>.json. CPU, seconds.
usage: sigae_cat.py"""
import settings as _S
import os, json, numpy as np
RO = os.path.join(_S.WORK, "readout"); os.makedirs(RO, exist_ok=True); XT = os.environ.get("SIGAE_TAG", ""); z = np.load(f"{RO}/sigae_rows_cat{XT}.npz"); lab = z["lab"]; snr = z["snr"]; mt = z["mtot"]; nam = z["name"]; K = z["knn"]; st = z["st"]; run = z["run"]; L = []
RUNS = ("o3a", "o3b", "o4a", "o4b"); GRID = np.array([8, 9, 10, 11, 12, 14, 17.0] + ([20, 25, 30, 40.0] if os.environ.get("SIGAE_LOUD") else []));  C96 = json.load(open(os.environ["MADGRAV_EVENT_TABLE"]))
def w(s=""): L.append(s); print(s, flush=True)
BIN = np.array([x.startswith("binaries") for x in lab]) | (lab == "ref"); REF = {float(s): np.where(BIN & (snr == s))[0] for s in GRID}
Q95 = {s: np.percentile(K[:, i], 95, axis=1) for s, i in REF.items()}; Q99 = {s: np.percentile(K[:, i], 99, axis=1) for s, i in REF.items()}
def flags(idx, s_of):
    """per row: seeds above the 95th / 99th percentile of the row's reference, mean percentile over the seeds"""
    n95 = np.zeros(len(idx), int); n99 = np.zeros(len(idx), int); pc = np.zeros(len(idx))
    for a, (i, s) in enumerate(zip(idx, s_of)):
        n95[a] = int((K[:, i] > Q95[s]).sum()); n99[a] = int((K[:, i] > Q99[s]).sum()); pc[a] = float(np.mean([(K[k, REF[s]] < K[k, i]).mean() for k in range(K.shape[0])])) * 100
    return n95, n99, pc
tr = lab == "train"; e = [20, 60, 130, 250, 400, 700.01]; h = np.histogram(mt[tr], e)[0]
w(f"Training rows of the autoencoder: {int(tr.sum())} found binary injections (bank of gen_bank.py, IMRPhenomXPHM), detector-frame total mass {np.nanmin(mt[tr]):.0f}-{np.nanmax(mt[tr]):.0f} Msun; "
  + "; ".join(f"{e[k]:.0f}-{e[k+1]:.0f} Msun {100 * h[k] / tr.sum():.1f} %" for k in range(5)) + "; by injected SNR: " + "; ".join(f"{int(s)}: {100 * (snr[tr] == s).mean():.1f} %" for s in np.unique(snr[tr])))
w(f"Reference: found binaries of fold 0 of all masses, per injected SNR: " + "; ".join(f"SNR {int(s)}: {len(i)}" for s, i in REF.items())); w()
w("Rule on the injected classes (each row against the reference of its own injected SNR): share flagged at the 95th percentile with every seed | at the 99th with every seed")
CH = {}
for c in ["reference itself (all binaries of fold 0)"] + sorted(set(lab) - {"train", "catalogue", "slide rows (top 2000)"}):
    m = (BIN if c.startswith("reference itself") else (lab == c)) & np.isin(snr, GRID); i = np.where(m)[0]
    if len(i) == 0: continue
    a = np.zeros(len(i), bool); b = np.zeros(len(i), bool)
    for s in GRID: j = snr[i] == s; a[j] = (K[:, i[j]] > Q95[float(s)][:, None]).all(0); b[j] = (K[:, i[j]] > Q99[float(s)][:, None]).all(0)
    CH[c] = (a.mean(), b.mean()); w(f"   {c:50s} n {len(i):6d}   {100 * a.mean():5.1f} %   {100 * b.mean():5.1f} %")
p95, p99 = CH["reference itself (all binaries of fold 0)"]
ci = np.where(lab == "catalogue")[0]; rows = []
for i in ci:
    n = str(nam[i]); k = n if n in C96 else next((x for x in C96 if x.startswith(n + "_") or n.startswith(x)), None); ev = C96.get(k, {}) if k else {}
    rows.append(dict(name=n, run=RUNS[int(run[i])], snr=ev.get("snr_hl"), mtot=ev.get("mtot"), cwb=ev.get("cwb"), stat=float(st[i]), i=int(i)))
s_of = [float(GRID[np.argmin(np.abs(GRID - (r["snr"] if r["snr"] is not None else 10.0)))]) for r in rows]; n95, n99, pc = flags([r["i"] for r in rows], s_of)
for r, a, b, p, s in zip(rows, n95, n99, pc, s_of): r.update(n95=int(a), n99=int(b), pct=float(p), ref_snr=s)
N = len(rows); f95 = [r for r in rows if r["n95"] == K.shape[0]]; f99 = [r for r in rows if r["n99"] == K.shape[0]]
w(); w(f"Catalogue events with a zero-lag row above the run's 1 /yr threshold: {N} (" + ", ".join(f"{x} {sum(r['run'] == x for r in rows)}" for x in RUNS) + f"); without a table SNR (reference of SNR 10 used): {sum(r['snr'] is None for r in rows)}; louder than SNR 17: {sum((r['snr'] or 0) > 17 for r in rows)}")
w(f"Flagged at the 95th percentile with every seed: {len(f95)} of {N}; expected by chance {p95 * N:.1f} (reference rows: {100 * p95:.1f} %). At the 99th: {len(f99)}; expected {p99 * N:.1f}.")
pcs = np.array([r["pct"] for r in rows]); w(f"Percentile of the events in their reference (50 = as the reference): median {np.median(pcs):.0f}, quartiles {np.percentile(pcs, 25):.0f}-{np.percentile(pcs, 75):.0f}; share above 95: {100 * (pcs > 95).mean():.1f} %")
for nm_, m in (("SNR up to 17", [r for r in rows if (r["snr"] or 0) <= 17]), ("SNR above 17", [r for r in rows if (r["snr"] or 0) > 17])):
    if m: w(f"   {nm_}: {len(m)} events, flagged at the 95th {sum(r['n95'] == K.shape[0] for r in m)}, at the 99th {sum(r['n99'] == K.shape[0] for r in m)}, median percentile {np.median([r['pct'] for r in m]):.0f}")
w(); w("Events flagged at the 95th percentile with every seed, by decreasing percentile (seeds above the 99th in the last column):")
f = lambda v, fm: "    ?" if v is None else format(v, fm)
for r in sorted(f95, key=lambda r: -r["pct"]): w(f"   {r['name']:18s} {r['run']}  SNR {f(r['snr'], '5.1f')}  Mtot(source) {f(r['mtot'], '6.1f')}  cWB {'?' if r['cwb'] is None else int(bool(r['cwb']))}  percentile {r['pct']:5.1f}  seeds above the 99th: {r['n99']}")
w(); w("All events, by decreasing percentile:")
for r in sorted(rows, key=lambda r: -r["pct"]): w(f"   {r['name']:18s} {r['run']}  SNR {f(r['snr'], '5.1f')}  Mtot(source) {f(r['mtot'], '6.1f')}  percentile {r['pct']:5.1f}  seeds above the 95th {r['n95']}, the 99th {r['n99']}")
open(f"{RO}/SIGAE_CAT{XT}.txt", "w").write("\n".join(L) + "\n"); json.dump(dict(events=rows, chance=dict(p95=p95, p99=p99), classes={k: list(v) for k, v in CH.items()}), open(f"{RO}/sigae_cat_events{XT}.json", "w"), indent=1)
