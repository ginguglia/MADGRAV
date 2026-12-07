#!/usr/bin/env python
"""Write the chunk list of a run: the coincident strain segments cut into chunks of one hour.

Output: <WORK>/nettrig/lt_<run>/chunks.json, a dictionary with

    chunks     list of [index, path of the H1 strain file, segment start, segment end, chunk start, chunk end]
               (GPS seconds; the L1 file is the same path with _H1 replaced by _L1)
    skipped_s  seconds in segments that are too short to be analysed
    chunk, chunk_min, slides, nxe_min, zl_min   the settings of the seed scan, for reference

Rules (the same as `python madgrav4/nxe_scan.py --run <run> --manifest`, which writes the same file):
- segments are taken in order of GPS start, the index runs over all chunks of the run;
- a segment shorter than 600 s is skipped;
- a segment is cut every 3600 s from its start; the last piece ends at the segment end;
- a last piece shorter than 600 s is merged into the chunk before it, so chunks are 600 to 4200 s long;
- time slides are applied inside a chunk, so nothing is shared between chunks.

The paths in the list are absolute: build the list on the machine where the search runs.

Example:
    python make_chunks.py --run o4b
"""
import argparse
import json
import os

import numpy as np

import common

CHUNK = 3600.0      # chunk length, seconds
CHUNK_MIN = 600.0   # shortest chunk and shortest segment used, seconds
SLIDES = [0.0] + [11.0 * j for j in range(1, 31)]   # zero lag and the scan's own time slides, seconds
NXE_MIN, ZL_MIN = 8.0, 6.0                          # floors of the seeds recorded by the scan (slides, zero lag)


def chunk_list(run, root=None):
    """Return (chunks, skipped seconds) for the H1 strain files of a run."""
    chunks = []
    skipped = 0.0
    for _, path in common.strain_files(run, "H1", root):
        with np.load(path) as header:
            start, end = float(header["gps_start"]), float(header["gps_end"])
        if end - start < CHUNK_MIN:
            skipped += end - start
            continue
        edges = list(np.arange(start, end, CHUNK)) + [end]
        if edges[-1] - edges[-2] < CHUNK_MIN and len(edges) > 2:
            edges.pop(-2)
        for t0, t1 in zip(edges[:-1], edges[1:]):
            chunks.append((len(chunks), path, start, end, float(t0), float(t1)))
    return chunks, skipped


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True)
    parser.add_argument("--strain-root", help="directory that holds strain_<run>_full/ (default: from the settings)")
    parser.add_argument("--out", help="output file (default: <WORK>/nettrig/lt_<run>/chunks.json)")
    args = parser.parse_args()

    chunks, skipped = chunk_list(args.run, args.strain_root)
    if not chunks:
        raise SystemExit(f"no usable strain files in {common.strain_dir(args.run, args.strain_root)}")
    missing = [c[1] for c in chunks if not os.path.exists(c[1].replace("_H1.npz", "_L1.npz"))]
    if missing:
        raise SystemExit(f"{len(set(missing))} H1 files have no L1 partner, e.g. {missing[0]}")
    out = args.out or os.path.join(common.scan_dir(), f"lt_{args.run}", "chunks.json")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as handle:
        json.dump(dict(chunks=chunks, skipped_s=skipped, chunk=CHUNK, chunk_min=CHUNK_MIN, slides=SLIDES,
                       nxe_min=NXE_MIN, zl_min=ZL_MIN), handle)
    days = sum(c[5] - c[4] for c in chunks) / 86400
    print(f"{out}: {len(chunks)} chunks, {days:.2f} days, {skipped:.0f} s skipped in short segments")


if __name__ == "__main__":
    main()
