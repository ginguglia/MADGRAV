"""Strain segments of a run.

The strain of a run is stored as one file per coincident H1+L1 segment and detector,
<root>/strain_<run>_full/<run>_<GPS start>_<detector>.npz, with the keys strain (float32, 4096 Hz), gps_start, gps_end and fs,
written without compression. <root> is MADGRAV_STRAIN; when that is not set it is the parent directory of MADGRAV_WORK."""
import os, re, glob
import settings as _S
ROOT = os.environ.get("MADGRAV_STRAIN") or os.path.dirname(_S.WORK.rstrip("/"))
def strain_dirs(run):
    """Directories holding the strain files of a run (for o3a a second directory is read as well when it exists)."""
    return [f"{ROOT}/strain_{run}_full"] + ([f"{ROOT}/strain_{run}_56"] if run == "o3a" else [])
_seg = {}
def segments(run, det):
    """Sorted list of (GPS start read from the file name, path) over the strain files of a run and detector."""
    if (run, det) not in _seg:
        L = []
        for d in strain_dirs(run):
            for p in glob.glob(f"{d}/{run}_*_{det}.npz"):
                m = re.search(rf"{run}_(\d+)_{det}\.npz$", p)
                if m: L.append((float(m.group(1)), p))
        _seg[(run, det)] = sorted(L)
    return _seg[(run, det)]
