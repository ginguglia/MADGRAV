"""Shared helpers of the preparation scripts: locations and access to the strain files.

Locations come from the command line when given, otherwise from the pipeline settings
(madgrav4/settings.py: MADGRAV_DATA, MADGRAV_WORK, MADGRAV_EVENTS, optional MADGRAV_STRAIN).
"""
import glob
import os
import re
import struct
import sys
import zipfile

import numpy as np

SAMPLE_RATE = 4096
DETECTORS = ("H1", "L1")
CODE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "madgrav4")


def settings():
    """Import and return the pipeline settings module (it stops with a message when a location is not set)."""
    if CODE_DIR not in sys.path:
        sys.path.insert(0, CODE_DIR)
    import settings as pipeline_settings
    return pipeline_settings


def strain_root(argument=None):
    """Directory that holds strain_<run>_full/: the argument, MADGRAV_STRAIN, or the parent of MADGRAV_WORK."""
    if argument:
        return argument
    if os.environ.get("MADGRAV_STRAIN"):
        return os.environ["MADGRAV_STRAIN"]
    return os.path.dirname(settings().WORK.rstrip("/"))


def strain_dir(run, root=None):
    return os.path.join(strain_root(root), f"strain_{run}_full")


def prep_dir(run, data=None):
    """data/<run>_search_prep under <DATA>, where the reference PSDs of a run are kept."""
    return os.path.join(data or settings().DATA, "data", f"{run}_search_prep")


def scan_dir(work=None):
    """<WORK>/nettrig, the directory of the seed scan."""
    return os.path.join(work or settings().WORK, "nettrig")


def strain_files(run, det, root=None):
    """Sorted list of (GPS start, path) of the strain files of a run and detector."""
    found = []
    for path in glob.glob(os.path.join(strain_dir(run, root), f"{run}_*_{det}.npz")):
        match = re.search(rf"{run}_(\d+)_{det}\.npz$", path)
        if match:
            found.append((float(match.group(1)), path))
    return sorted(found)


def open_strain(path):
    """Return (gps_start, gps_end, strain) of a strain file; the samples are memory-mapped, not read.

    The file must be an uncompressed .npz (numpy.savez) with the members strain, gps_start, gps_end and fs.
    """
    with np.load(path) as header:
        gps_start, gps_end = float(header["gps_start"]), float(header["gps_end"])
        if int(header["fs"]) != SAMPLE_RATE:
            raise ValueError(f"{path}: sample rate {int(header['fs'])}, expected {SAMPLE_RATE}")
    with zipfile.ZipFile(path) as archive:
        info = archive.getinfo("strain.npy")
        if info.compress_type != 0:
            raise ValueError(f"{path}: the strain member is compressed; write the file with numpy.savez")
        with archive.open(info) as member:
            version = np.lib.format.read_magic(member)
            read_header = getattr(np.lib.format, f"read_array_header_{version[0]}_{version[1]}")
            shape, _, dtype = read_header(member)
            header_length = member.tell()
    with open(path, "rb") as raw:
        raw.seek(info.header_offset)
        name_length, extra_length = struct.unpack("<4s5H3I2H", raw.read(30))[-2:]
    offset = info.header_offset + 30 + name_length + extra_length + header_length
    return gps_start, gps_end, np.memmap(path, dtype=dtype, mode="r", offset=offset, shape=shape)
