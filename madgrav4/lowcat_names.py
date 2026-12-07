#!/usr/bin/env python
"""lowcat_names.py -- catalogue detections at 1 /yr (30 slides, own detections removed) of two statistics, by name: gained, lost, the statistic and
FAR of the events detected by one statistic only, and the detections of each statistic that are not in the catalogue (GPS times, statistic, FAR).

inputs under WORK: cohchan/<run>/<stat>_d2/ of both statistics (as stat_check.load); the inputs of catin.background; the event list of settings.EVENTS.
outputs under WORK/readout: LOWCAT_<B>.txt; lowcat_<B>.json = {run: {statA: [names], statB: [names]}}, the detected catalogue events.
CPU. usage: lowcat_names.py [statA=cmhm4] [statB=cmlm4]"""
import settings as _S
import os, sys, json, numpy as np
P_ = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, P_); import coh_lib as CL
READOUT = os.path.join(_S.WORK, "readout"); os.makedirs(READOUT, exist_ok=True)
_a = sys.argv; A = _a[1] if len(_a) > 1 else "cmhm4"; B = _a[2] if len(_a) > 2 else "cmlm4"; sys.argv = [_a[0]]; import stat_check as SC, catin; sys.argv = _a; catin.TAG = os.environ.get("MADGRAV_FIRST_TAG", "cml")
H = os.path.dirname(os.path.abspath(__file__)); src = open(f"{H}/gread.py").read().split('\nif sys.argv[1] == "0":')[0]; sys.argv = [_a[0], "x"]; exec(compile(src, "gread_head", "exec")); sys.argv = _a
L = []; A = _a[1] if len(_a) > 1 else "cmhm4"; B = _a[2] if len(_a) > 2 else "cmlm4"
def out(s=""): L.append(s); print(s, flush=True)
def named(d, sZ, EV, nmt):
    Z = d["Z"]; zi = CL.cand_idx(np.zeros(len(sZ), int), Z["gps"], sZ, Z["ok"], gps0=0.0); kg = []; o = {}
    for i in zi:
        if any(abs(Z["gps"][i] - g) <= 2.0 for g in kg): continue
        kg.append(Z["gps"][i]); j = [nm for nm, t in nmt if abs(Z["gps"][i] - t) <= 1.0 and len(EV) and np.abs(EV - t).min() < 1e-3]
        if j and j[0] not in o: o[j[0]] = (float(sZ[i]), float(Z["nxe"][i]) if "nxe" in Z else float("nan"))
    return o
tot = [0, 0]; DETS = {}
for r in _S.RUNS:
    R = {}
    for t in (A, B):
        d = SC.load(r, t); sS, sZ, sP = SC.st_raw(d); o = own2(r, d, sS, sZ, 1.0); slides, Tin, EV, nmt = SC.bg(r); R[t] = (o, named(d, sZ, EV, nmt))
    DETS[r] = {A: sorted(R[A][0]["det"]), B: sorted(R[B][0]["det"])}
    a, b = R[A][0]["det"], R[B][0]["det"]; tot[0] += len(a); tot[1] += len(b); out(f"== {r}: {A} {len(a)}, {B} {len(b)}; gained {sorted(b - a)}; lost {sorted(a - b)}")
    for t in (A, B):
        o, _ = R[t]; d = SC.load(r, t); sS, sZ, sP = SC.st_raw(d); Z = d["Z"]; slides, Tin, EV, nmt = SC.bg(r); zi = CL.cand_idx(np.zeros(len(sZ), int), Z["gps"], sZ, Z["ok"], gps0=0.0); kg = []; nn = 0
        for i in zi:
            if any(abs(Z["gps"][i] - g) <= 2.0 for g in kg): continue
            kg.append(Z["gps"][i]); far = int((o["b"] >= sZ[i]).sum()) / o["T"]
            if far >= 1.0: break
            if not [nm for nm, tt in nmt if abs(Z["gps"][i] - tt) <= 1.0 and len(EV) and np.abs(EV - tt).min() < 1e-3]:
                nn += 1; out(f"     not in the catalogue, {t}: GPS {Z['gps'][i]:.2f} (L1 {Z['gps_L'][i]:.2f}) C {sZ[i]:7.3f} NXE {Z['nxe'][i]:6.2f} FAR {far:.2f} /yr")
        out(f"     {t}: {nn} rows not in the catalogue listed (detection loop: {o['non']})")
    for nm in sorted(b ^ a):
        s = []
        for t in (A, B):
            o, zn = R[t]
            if nm in zn: c, nx = zn[nm]; s.append(f"{t}: C {c:7.3f} NXE {nx:6.2f} FAR {int((o['b'] >= c).sum()) / o['T']:6.2f} /yr")
            else: s.append(f"{t}: no zero-lag candidate")
        out(f"     {nm:18s} " + " | ".join(s))
out(f"total {A} {tot[0]}, {B} {tot[1]}. FAR with the background left after the detections of the run are removed; 30 slides; in-sample.")
open(f"{READOUT}/LOWCAT_{B}.txt", "w").write("\n".join(L) + "\n")
json.dump(DETS, open(f"{READOUT}/lowcat_{B}.json", "w"), indent=1)
