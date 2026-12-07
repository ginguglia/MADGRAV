#!/usr/bin/env python
"""Calibrate the pixel thresholds of the seed scan for a run.

Output: <WORK>/nettrig/thr_<run>.json, read by nxe_scan.load_thr:

    {"leg":      {"0.015625": x, "0.03125": x, "0.0625": x, "0.125": x},
     "net":      {...},
     "net_mean": {...}}

The second-level keys are the four window lengths of the time-frequency maps in seconds. "leg" and "net" are
the values exceeded by 1 % of the noise pixels of the normalised single-detector map and of the network map
(H1 plus L1 maximised over the delay grid); "net_mean" is the mean of the network map on noise. The scan
uses "net".

Method: --npairs noise window pairs are drawn from the run (segments chosen in proportion to their length,
the H1 window at a random time t, the L1 window at t + s with s uniform in 10 to 100 s inside the same
segment, both at least 16 s away from every known event). The maps of each pair are computed with the
pipeline's own functions (nettrig.calibrate_thr), so the thresholds refer to exactly the maps the scan uses.

Needs the strain files, the event list (make_events.py) and the pipeline settings.

Example:
    python make_scan_thresholds.py --run o4b
"""
import argparse
import json
import os

import numpy as np

import common


def noise_pairs(nettrig, run, n, event_gps, rng):
    """n pairs (t, s): H1 window centred at t, L1 window at t + s, away from the known events."""
    spans = []
    for _, path_h in nettrig.segments(run, "H1"):
        path_l = path_h.replace("_H1.npz", "_L1.npz")
        if not os.path.exists(path_l):
            continue
        start_h, end_h, _ = nettrig.strain_mmap(path_h)
        start_l, end_l, _ = nettrig.strain_mmap(path_l)
        start, end = max(start_h, start_l), min(end_h, end_l)
        if end - start >= 2 * 8 + 10 + 1:
            spans.append((start, end))
    weight = np.array([end - start for start, end in spans])
    weight /= weight.sum()
    pairs = []
    while len(pairs) < n:
        start, end = spans[rng.choice(len(spans), p=weight)]
        length = end - start
        s = float(rng.uniform(10, min(100, length - 16 - 1)))
        half = min(32.0, (length - s) / 2 - 0.5)        # room for the whitening context on both sides
        t = float(rng.uniform(start + half, end - half - s))
        if np.any(np.abs(event_gps - t) < 16) or np.any(np.abs(event_gps - (t + s)) < 16):
            continue
        pairs.append((t, s))
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True)
    parser.add_argument("--npairs", type=int, default=100, help="noise window pairs used")
    parser.add_argument("--seed", type=int, default=20261020)
    parser.add_argument("--out", help="output file (default: <WORK>/nettrig/thr_<run>.json)")
    args = parser.parse_args()

    settings = common.settings()
    import nettrig

    event_gps = np.array(sorted(set(json.load(open(settings.EVENTS)).values())), float)
    rng = np.random.default_rng(args.seed)
    pairs = noise_pairs(nettrig, args.run, args.npairs, event_gps, rng)
    thresholds = nettrig.calibrate_thr([(t, t + s) for t, s in pairs], args.run)
    out = args.out or os.path.join(common.scan_dir(), f"thr_{args.run}.json")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as handle:
        json.dump(thresholds, handle, indent=1)
    for kind, values in thresholds.items():
        print(f"{kind}: " + ", ".join(f"{length:.4f} s = {value:.3f}" for length, value in values.items()))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
