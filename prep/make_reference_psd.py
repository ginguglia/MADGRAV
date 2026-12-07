#!/usr/bin/env python
"""Estimate the reference power spectral density (PSD) of each detector for a run.

Output: reference_psd_<tag>_<detector>.npz in data/<run>_search_prep under <DATA>, with

    freq  frequencies in Hz, 0 to 2048 Hz in steps of 0.25 Hz (8193 values, float64)
    psd   one-sided PSD in strain^2 / Hz on that grid (float64)

The pipeline reads the tag "fixed2" and uses the PSD to scale simulated signals to a network
signal-to-noise ratio; it does not use it to whiten the data.

Method:
- up to --nfile strain files, evenly spread over the run, are used; from each, --nwin / (number of files)
  windows of 4 s are drawn at random on a 4 s grid (windows with missing samples are dropped);
- one periodogram per window (Hann window over the full 4 s, mean removed);
- the PSD is the median of the periodograms over the windows, divided by ln 2 (the median of an
  exponentially distributed periodogram value is ln 2 times its mean);
- optionally (--drop, off by default) the fraction of windows with the largest root-mean-square strain is
  discarded before the median.

Both detectors are processed in one call (H1 then L1) from one random stream.

Example:
    python make_reference_psd.py --run o4b
"""
import argparse
import glob
import os

import numpy as np
from scipy.signal import welch

import common

WINDOW = 4 * common.SAMPLE_RATE   # samples per periodogram


def detector_psd(files, rng, nwin, nfile, drop):
    """Median PSD of one detector from windows drawn in the given strain files."""
    if nfile and len(files) > nfile:
        files = [files[i] for i in np.linspace(0, len(files) - 1, nfile).round().astype(int)]
    per_file = max(1, nwin // len(files))
    periodograms, rms = [], []
    for path in files:
        _, _, strain = common.open_strain(path)
        n = (len(strain) - WINDOW) // WINDOW
        if n <= 0:
            continue
        for start in rng.choice(n, size=min(per_file, n), replace=False) * WINDOW:
            window = np.asarray(strain[start:start + WINDOW], np.float64)
            if not np.all(np.isfinite(window)):
                continue
            freq, power = welch(window, fs=common.SAMPLE_RATE, nperseg=WINDOW)
            periodograms.append(power)
            rms.append(float(np.sqrt(np.mean(window * window))))
    periodograms, rms = np.asarray(periodograms), np.asarray(rms)
    keep = rms <= np.quantile(rms, 1.0 - drop) if drop > 0 else np.ones(len(rms), bool)
    psd = np.median(periodograms[keep], axis=0) / np.log(2.0)
    print(f"  {len(files)} files, {len(periodograms)} windows, {int(keep.sum())} kept", flush=True)
    return freq.astype(np.float64), psd.astype(np.float64)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True)
    parser.add_argument("--tag", default="fixed2", help="tag in the file name (the pipeline reads fixed2)")
    parser.add_argument("--strain-root", help="directory that holds strain_<run>_full/ (default: from the settings)")
    parser.add_argument("--out", help="output directory (default: data/<run>_search_prep under <DATA>)")
    parser.add_argument("--nwin", type=int, default=4000, help="number of 4 s windows per detector")
    parser.add_argument("--nfile", type=int, default=200, help="number of strain files used (0: all)")
    parser.add_argument("--drop", type=float, default=0.0, help="fraction of the loudest windows discarded")
    parser.add_argument("--seed", type=int, default=20260706)
    args = parser.parse_args()

    out = args.out or common.prep_dir(args.run)
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    for det in common.DETECTORS:
        files = sorted(glob.glob(os.path.join(common.strain_dir(args.run, args.strain_root), f"*_{det}.npz")))
        if not files:
            raise SystemExit(f"no {det} strain files in {common.strain_dir(args.run, args.strain_root)}")
        print(f"{args.run} {det}:", flush=True)
        freq, psd = detector_psd(files, rng, args.nwin, args.nfile, args.drop)
        path = os.path.join(out, f"reference_psd_{args.tag}_{det}.npz")
        np.savez(path, freq=freq, psd=psd)
        print(f"  wrote {path}", flush=True)


if __name__ == "__main__":
    main()
