#!/usr/bin/env python
"""Generate the bank of burst waveforms used as simulated signals of the burst search.

The bank contains no astrophysical waveform model. Three families alternate (one third each):

  sine_gaussian  exp(-t^2 / tau^2) cos(2 pi f0 t + phase), tau = Q / (sqrt(2) pi f0);
                 f0 log-uniform in 30-400 Hz, Q log-uniform in 3-40, phase uniform.
  noise_burst    white Gaussian noise limited to the band f_centre +- bandwidth / 2 (never below 15 Hz), times a
                 Gaussian envelope of width sigma; f_centre log-uniform in 40-350 Hz, bandwidth uniform in
                 10-150 Hz, sigma log-uniform in 0.005-0.1 s.
  downchirp      a rising chirp mirrored in time about its peak. The rising chirp lasts T (log-uniform in
                 0.04-0.95 s) and ends at the peak; its frequency is f_lo + (f_hi - f_lo) u^gamma with u the
                 time in units of T, f_lo uniform in 18-35 Hz, f_hi log-uniform in 45-450 Hz (at least
                 f_lo + 10 Hz), gamma uniform in 1.5-6; amplitude (f / f_hi)^beta with beta uniform in 0.3-1.2 and
                 a smooth turn-on; it is followed by a damped sinusoid at f_hi times a factor uniform in 1-1.3
                 that lasts 0.5 to 3 cycles.

Every waveform is 2 s at 4096 Hz (8192 samples) with its peak near sample 4096 and a peak amplitude of
1.3e-22. Two versions are stored, H1 and L1: the same waveform, the L1 one with a rotated carrier phase and
a random sign, and one of the two (chosen at random) reduced by a factor uniform in 0.3-1.

Output, in files of 1024 waveforms:
    <out>/signals_<k>.npz   H1, L1: float32 arrays (1024, 8192)
    <out>/signals_<k>.csv   one row per waveform: family (kind) and the drawn parameters

The search reads the H1 array only and builds the L1 signal itself (inverted sign, amplitude ratio and delay
drawn at injection time). The csv columns total_mass (16000 / peak frequency in Hz), distance_mpc (random),
projection_mode and approximant are labels kept for the layout of the binary banks; they carry no physics.

Example:
    python make_burst_bank.py --out <WORK>/handbank/bursts
"""
import argparse
import csv
import os

import numpy as np

FS = 4096           # sample rate, Hz
N = 8192            # samples per waveform
PEAK = 4096         # index of the peak
AMPLITUDE = 1.3e-22
PER_FILE = 1024
LEADING_COLUMNS = ("source_id", "kind", "projection_mode", "approximant", "total_mass", "distance_mpc")


def log_uniform(rng, low, high):
    return float(np.exp(rng.uniform(np.log(low), np.log(high))))


def turn_on(n, fraction=0.3):
    """Window that rises smoothly from 0 to 1 over the first fraction of n samples."""
    window = np.ones(n)
    k = max(2, int(fraction * n))
    window[:k] = 0.5 * (1 - np.cos(np.pi * np.arange(k) / k))
    return window


def rising_chirp(rng):
    duration = log_uniform(rng, 0.04, 0.95)
    f_lo = rng.uniform(18, 35)
    f_hi = max(log_uniform(rng, 45, 450), f_lo + 10)
    gamma = rng.uniform(1.5, 6.0)
    beta = rng.uniform(0.3, 1.2)
    n = int(round(duration * FS))
    u = np.arange(n) / n
    frequency = f_lo + (f_hi - f_lo) * u ** gamma
    phase = 2 * np.pi * np.cumsum(frequency) / FS
    x = np.zeros(N)
    x[PEAK - n:PEAK] = (frequency / f_hi) ** beta * turn_on(n) * np.cos(phase - phase[-1])
    f_ring = f_hi * rng.uniform(1.0, 1.3)
    ring_cycles = rng.uniform(0.5, 3.0)
    tau = ring_cycles / f_ring
    m = min(N - PEAK, int(6 * tau * FS))
    t = np.arange(m) / FS
    x[PEAK:PEAK + m] = np.exp(-t / tau) * np.cos(2 * np.pi * f_ring * t)
    return x, dict(duration_s=duration, f_lo=f_lo, f_hi=f_hi, gamma=gamma, beta=beta, f_ring=f_ring,
                   ring_cycles=ring_cycles, f_peak=f_hi)


def sine_gaussian(rng):
    f0 = log_uniform(rng, 30, 400)
    q = log_uniform(rng, 3, 40)
    tau = q / (np.sqrt(2) * np.pi * f0)
    t = (np.arange(N) - PEAK) / FS
    x = np.exp(-t ** 2 / tau ** 2) * np.cos(2 * np.pi * f0 * t + rng.uniform(0, 2 * np.pi))
    return x, dict(kind="sine_gaussian", f0=f0, Q=q, f_peak=f0)


def noise_burst(rng):
    f_centre = log_uniform(rng, 40, 350)
    bandwidth = rng.uniform(10, 150)
    sigma = log_uniform(rng, 0.005, 0.1)
    spectrum = np.fft.rfft(rng.standard_normal(N))
    frequency = np.fft.rfftfreq(N, 1 / FS)
    spectrum[(frequency < max(15.0, f_centre - bandwidth / 2)) | (frequency > f_centre + bandwidth / 2)] = 0
    t = (np.arange(N) - PEAK) / FS
    x = np.fft.irfft(spectrum, N) * np.exp(-t ** 2 / (2 * sigma ** 2))
    return x, dict(kind="noise_burst", f_centre=f_centre, bandwidth=bandwidth, sigma_s=sigma, f_peak=f_centre)


def downchirp(rng):
    x, parameters = rising_chirp(rng)
    mirrored = np.zeros(N)
    mirrored[1:] = x[:0:-1]     # mirror about the peak sample
    return mirrored, dict(parameters, kind="downchirp")


FAMILIES = (sine_gaussian, noise_burst, downchirp)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="output directory")
    parser.add_argument("--n", type=int, default=4096, help="number of waveforms")
    parser.add_argument("--seed", type=int, default=20261114)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    label_rng = np.random.default_rng(args.seed + 999)   # separate stream: the waveforms do not depend on the labels
    os.makedirs(args.out, exist_ok=True)
    h1, l1, rows = [], [], []
    for i in range(args.n):
        x, parameters = FAMILIES[i % len(FAMILIES)](rng)
        x = x / np.abs(x).max() * AMPLITUDE
        ratio = rng.uniform(0.3, 1.0)
        phase = rng.uniform(0, 2 * np.pi)
        sign = rng.choice([-1.0, 1.0])
        # second detector: constant phase rotation of the carrier (same envelope) and a sign
        y = np.fft.irfft(np.fft.rfft(x) * np.exp(1j * phase), N) * sign
        y = y / np.abs(y).max() * AMPLITUDE
        if rng.random() < 0.5:
            h, l = x, ratio * y
        else:
            h, l = ratio * x, y
        h1.append(h.astype(np.float32))
        l1.append(l.astype(np.float32))
        rows.append(dict(source_id=i, projection_mode="projected", approximant="none",
                         total_mass=16000.0 / parameters["f_peak"], distance_mpc=float(label_rng.uniform(100.0, 5000.0)),
                         amp_ratio_weaker=ratio, rel_phase_rad=phase, H1_peak_index=PEAK, L1_peak_index=PEAK,
                         **parameters))
    columns = sorted({key for row in rows for key in row}, key=lambda key: (key not in LEADING_COLUMNS, key))
    for first in range(0, args.n, PER_FILE):
        base = os.path.join(args.out, f"signals_{first // PER_FILE:04d}")
        np.savez(base + ".npz", H1=np.stack(h1[first:first + PER_FILE]), L1=np.stack(l1[first:first + PER_FILE]))
        with open(base + ".csv", "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns, restval="")
            writer.writeheader()
            writer.writerows(rows[first:first + PER_FILE])
    counts = {}
    for row in rows:
        counts[row["kind"]] = counts.get(row["kind"], 0) + 1
    print(f"{args.n} waveforms in {args.out}: {counts}")


if __name__ == "__main__":
    main()
