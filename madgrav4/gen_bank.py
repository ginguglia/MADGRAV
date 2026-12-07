"""gen_bank.py -- the binary waveform bank of MADGRAV 4. Requires PyCBC.
One file per call: signals_<k>.npz (H1, L1: (n, 8192) float32 at 4096 Hz) + signals_<k>.csv (the parameters, one row per waveform),
the layout coh_inject.py reads. IMRPhenomXPHM, f_lower 10 Hz, f_ref 16 Hz. Detector-frame total mass by the bin table EDGES / P_BIN,
uniform inside a bin; 1/q uniform in [1/6, 1]; spin magnitudes uniform in [0, 0.99], isotropic directions; isotropic sky,
orientation, polarisation; GPS uniform over 10 sidereal days. H1 and L1 on ONE time axis (Detector.project_wave, method lal): the
H1 peak of |h| at sample 4096, L1 moved onto the H1 sample grid by a phase shift, so the stored pair carries the true delay.
Where the window start cuts the waveform: 0.25 s cosine taper in both detectors. An existing file is not written again.
Environment: BANK_EDGES and BANK_PBIN (comma lists, set together) replace the bin table.
usage: gen_bank.py --out DIR --file K [--n 1024] [--seed S]"""
import os, csv, time, argparse, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--file", type=int, required=True); ap.add_argument("--n", type=int, default=1024); ap.add_argument("--seed", type=int, default=20261202); A = ap.parse_args()
FS = 4096; NS = 2 * FS; PK = FS; F_LOW = 10.0; F_REF = 16.0; APX = "IMRPhenomXPHM"; PAD = 64; NT = FS // 4
EDGES = (20.0, 60.0, 130.0, 250.0, 400.0, 700.0); P_BIN = (0.17, 0.28, 0.30, 0.11, 0.14); GPS0 = 1368000000.0
if os.environ.get("BANK_EDGES"): EDGES = tuple(float(x) for x in os.environ["BANK_EDGES"].split(",")); P_BIN = tuple(float(x) for x in os.environ["BANK_PBIN"].split(","))
base = os.path.join(A.out, f"signals_{A.file:04d}")
if os.path.exists(base + ".npz") and os.path.exists(base + ".csv"): print(f"[bank700] file {A.file} exists"); raise SystemExit(0)
from pycbc.waveform import get_td_waveform
from pycbc.detector import Detector
dH, dL = Detector("H1"), Detector("L1"); rng = np.random.default_rng([A.seed, A.file]); T0 = time.time()
def arr(ts, tg):
    """samples and the time of the first one relative to the geocentre reference tg (s)."""
    st = ts.start_time; x = ts.numpy().astype(np.float64)
    if hasattr(st, "gpsSeconds"): return x, (int(st.gpsSeconds) - int(tg)) + st.gpsNanoSeconds * 1e-9 - (tg - int(tg))
    return x, float(st) - tg
rows = []; HH = []; LL = []; tries = 0
while len(rows) < A.n and tries < 5 * A.n:
    tries += 1
    k = rng.choice(len(P_BIN), p=P_BIN); mt = float(rng.uniform(EDGES[k], EDGES[k + 1])); q = float(1.0 / rng.uniform(1.0 / 6.0, 1.0)); m1 = mt * q / (1 + q); m2 = mt / (1 + q)
    c1, c2 = rng.uniform(0, 0.99, 2); t1, t2 = np.arccos(rng.uniform(-1, 1, 2)); p1, p2 = rng.uniform(0, 2 * np.pi, 2)
    s1 = (c1 * np.sin(t1) * np.cos(p1), c1 * np.sin(t1) * np.sin(p1), c1 * np.cos(t1)); s2 = (c2 * np.sin(t2) * np.cos(p2), c2 * np.sin(t2) * np.sin(p2), c2 * np.cos(t2))
    inc = float(np.arccos(rng.uniform(-1, 1))); phi = float(rng.uniform(0, 2 * np.pi)); ra = float(rng.uniform(0, 2 * np.pi)); dec = float(np.arcsin(rng.uniform(-1, 1))); psi = float(rng.uniform(0, np.pi)); tg = float(GPS0 + rng.uniform(0, 10 * 86164.0905))
    try:
        hp, hc = get_td_waveform(approximant=APX, mass1=m1, mass2=m2, spin1x=s1[0], spin1y=s1[1], spin1z=s1[2], spin2x=s2[0], spin2y=s2[1], spin2z=s2[2], distance=1000.0, inclination=inc, coa_phase=phi, delta_t=1.0 / FS, f_lower=F_LOW, f_ref=F_REF)
        if float(hp.start_time) < -4.0 or float(hp.end_time) > 1.6:
            a0 = max(float(hp.start_time), -4.0); a1 = min(float(hp.end_time), 1.5); hp = hp.time_slice(a0, a1); hc = hc.time_slice(a0, a1)
        hp.start_time += tg; hc.start_time += tg
        xH, tH = arr(dH.project_wave(hp, hc, ra, dec, psi, method="lal", reference_time=tg), tg); xL, tL = arr(dL.project_wave(hp, hc, ra, dec, psi, method="lal", reference_time=tg), tg)
    except Exception as ex:
        print(f"[bank700] skipped a draw (Mtot {mt:.0f} q {q:.2f}): {str(ex)[:80]}", flush=True); continue
    pk = int(np.abs(xH).argmax()); s0 = pk - PK
    wH = np.zeros(NS); lo = max(0, s0); hi = min(len(xH), s0 + NS); wH[lo - s0:hi - s0] = xH[lo:hi]; cut = int(s0 > 0)
    y = np.r_[np.zeros(PAD), xL, np.zeros(PAD)]; d = (tL - PAD / FS - tH) * FS; k0 = int(np.ceil(d - 1e-9)); tau = (k0 - d) / FS; n = len(y)
    y = np.fft.irfft(np.fft.rfft(y) * np.exp(+2j * np.pi * np.fft.rfftfreq(n, 1.0 / FS) * tau), n)
    wL = np.zeros(NS); lo = max(k0, s0); hi = min(k0 + n, s0 + NS)
    if hi > lo: wL[lo - s0:hi - s0] = y[lo - k0:hi - k0]
    if cut: tp = 0.5 * (1 - np.cos(np.pi * np.arange(NT) / NT)); wH[:NT] *= tp; wL[:NT] *= tp
    if not (np.all(np.isfinite(wH)) and np.all(np.isfinite(wL)) and np.abs(wH).max() > 0 and np.abs(wL).max() > 0): continue
    fpH, fcH = dH.antenna_pattern(ra, dec, psi, tg); fpL, fcL = dL.antenna_pattern(ra, dec, psi, tg); dly = float(dL.time_delay_from_detector(dH, ra, dec, tg))
    rows.append(dict(source_id=A.file * A.n + len(rows), projection_mode="projected_true_delay", approximant=APX, mass1=m1, mass2=m2, mass_ratio=q, total_mass=mt, chi1=c1, chi2=c2, tilt1=t1, tilt2=t2,
                     spin1x=s1[0], spin1y=s1[1], spin1z=s1[2], spin2x=s2[0], spin2y=s2[1], spin2z=s2[2], distance_mpc=1000.0, inclination_rad=inc, coa_phase_rad=phi, ra_rad=ra, dec_rad=dec, polarization_rad=psi,
                     reference_time_gps=tg, snr_target=0.0, H1_f_plus=fpH, H1_f_cross=fcH, H1_peak_index=int(np.abs(wH).argmax()), L1_f_plus=fpL, L1_f_cross=fcL, L1_peak_index=int(np.abs(wL).argmax()),
                     L1_minus_H1_delay_s=dly, f_min=F_LOW, f_ref=F_REF, cut_taper=cut, mtot_det_frame=1))
    HH.append(wH.astype(np.float32)); LL.append(wL.astype(np.float32))
if len(rows) < A.n: raise SystemExit(f"[bank700] file {A.file}: only {len(rows)} of {A.n} waveforms in {tries} draws")
os.makedirs(A.out, exist_ok=True); tmp = base + f".tmp{os.getpid()}.npz"; np.savez(tmp, H1=np.stack(HH), L1=np.stack(LL)); os.replace(tmp, base + ".npz")
with open(base + ".csv.tmp", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
os.replace(base + ".csv.tmp", base + ".csv"); m = np.array([r["total_mass"] for r in rows])
print(f"[bank700] file {A.file}: {len(rows)} waveforms in {tries} draws, {time.time() - T0:.0f} s; Mtot {m.min():.0f}-{m.max():.0f}, above 400 Msun {int((m > 400).sum())}", flush=True)
