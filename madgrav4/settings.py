"""Locations and settings of MADGRAV 4.

Values come from the environment; anything not set there is read from the settings file
(MADGRAV_CONFIG, default <repository>/config/madgrav4.env). Import this module before reading
any setting from os.environ."""
import os

CODE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(CODE)
CONFIG = os.environ.get("MADGRAV_CONFIG", os.path.join(REPO, "config", "madgrav4.env"))


def _load(path):
    if not os.path.exists(path):
        return
    for line in open(path):
        line = line.split("#", 1)[0].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        if value.strip():
            os.environ.setdefault(key.strip(), value.strip())


def _need(key):
    value = os.environ.get(key, "")
    if not value:
        raise SystemExit(f"{key} is not set: edit {CONFIG} or export it")
    return value


_load(CONFIG)
DATA = _need("MADGRAV_DATA")
WORK = _need("MADGRAV_WORK")
EVENTS = _need("MADGRAV_EVENTS")
RUNS = tuple(os.environ.get("MADGRAV_RUNS", "o3a,o3b,o4a,o4b").split(","))
