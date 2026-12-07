#!/usr/bin/env python
"""Download the public H1 and L1 strain of a GPS range from GWOSC, one file per coincident segment.

Steps:
1. The science-mode segments of each detector (flags H1_DATA and L1_DATA) are fetched from GWOSC and
   intersected. Coincident segments shorter than --min-length seconds are dropped.
2. For every coincident segment and detector the 4096 Hz strain is fetched in pieces and written to

       <strain root>/strain_<run>_full/<run>_<GPS start>_<detector>.npz

   with the members strain (float32), gps_start, gps_end and fs (4096). The files are written with
   numpy.savez, without compression: the pipeline memory-maps the strain member.

The segment list is also saved as <strain root>/strain_<run>_full/segments.json. Files that exist are
skipped, so the script can be restarted; --shard / --nshard split the segments over several processes.

GPS ranges of the observing runs:
    o3a  1238166018  1253977218
    o3b  1256655618  1269363618
    o4a  1368975618  1389456018
    o4b  1396191618  1422115218

Example:
    python download_strain.py --run o4b --gps-start 1396191618 --gps-end 1422115218
"""
import argparse
import json
import os
import time

import numpy as np

import common

PIECE = 4096.0  # seconds of strain per request


def retry(function, *args, tries=10, **kwargs):
    """Call function(*args, **kwargs), waiting and retrying when the server fails."""
    delay = 15
    for attempt in range(tries):
        try:
            return function(*args, **kwargs)
        except Exception as error:  # network and server errors of any kind
            if attempt == tries - 1:
                raise
            print(f"  retry {attempt + 1}/{tries} in {delay} s: {str(error)[:80]}", flush=True)
            time.sleep(delay)
            delay = min(2 * delay, 300)


def coincident_segments(gps_start, gps_end, min_length):
    """[(start, end)] where both detectors are in science mode, at least min_length seconds long."""
    from gwpy.segments import DataQualityFlag

    active = [retry(DataQualityFlag.fetch_open_data, f"{det}_DATA", gps_start, gps_end).active
              for det in common.DETECTORS]
    both = active[0] & active[1]
    return [(float(seg[0]), float(seg[1])) for seg in both if float(seg[1] - seg[0]) >= min_length]


def fetch_strain(det, start, end):
    """float32 strain of one detector over [start, end) at 4096 Hz."""
    from gwpy.timeseries import TimeSeries

    pieces = []
    t = start
    while t < end:
        t_next = min(t + PIECE, end)
        series = retry(TimeSeries.fetch_open_data, det, t, t_next, sample_rate=common.SAMPLE_RATE, cache=False)
        pieces.append(np.asarray(series.value, np.float32))
        t = t_next
    strain = np.concatenate(pieces)
    expected = int(round((end - start) * common.SAMPLE_RATE))
    if len(strain) != expected:
        raise ValueError(f"{det} [{start:.0f}, {end:.0f}): {len(strain)} samples, expected {expected}")
    return strain


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="label of the run, e.g. o4b (used in directory and file names)")
    parser.add_argument("--gps-start", type=int, required=True)
    parser.add_argument("--gps-end", type=int, required=True)
    parser.add_argument("--strain-root", help="directory that will hold strain_<run>_full/ (default: from the settings)")
    parser.add_argument("--min-length", type=float, default=16.0, help="shortest coincident segment kept, seconds")
    parser.add_argument("--segments-only", action="store_true", help="write segments.json and stop")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--nshard", type=int, default=1)
    args = parser.parse_args()

    out = common.strain_dir(args.run, args.strain_root)
    os.makedirs(out, exist_ok=True)
    segment_file = os.path.join(out, "segments.json")
    if os.path.exists(segment_file):
        segments = [tuple(seg) for seg in json.load(open(segment_file))["segments"]]
    else:
        segments = coincident_segments(args.gps_start, args.gps_end, args.min_length)
        with open(segment_file, "w") as handle:
            json.dump(dict(run=args.run, flags="H1_DATA & L1_DATA", sample_rate=common.SAMPLE_RATE,
                           min_length=args.min_length, gps_start=args.gps_start, gps_end=args.gps_end,
                           segments=segments), handle)
    total = sum(end - start for start, end in segments)
    print(f"{args.run}: {len(segments)} coincident segments, {total / 86400:.2f} days", flush=True)
    if args.segments_only:
        return

    for index, (start, end) in enumerate(segments):
        if index % args.nshard != args.shard:
            continue
        for det in common.DETECTORS:
            path = os.path.join(out, f"{args.run}_{int(start)}_{det}.npz")
            if os.path.exists(path):
                continue
            t0 = time.time()
            strain = fetch_strain(det, start, end)
            temporary = os.path.join(out, f".{args.run}_{int(start)}_{det}.tmp.npz")
            np.savez(temporary, strain=strain, gps_start=start, fs=common.SAMPLE_RATE, gps_end=end)
            os.replace(temporary, path)  # the file appears only when it is complete
            print(f"  {os.path.basename(path)}: {(end - start) / 3600:.2f} h in {time.time() - t0:.0f} s", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
