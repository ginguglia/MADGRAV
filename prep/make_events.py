#!/usr/bin/env python
"""Write the list of known events: a JSON file {event name: GPS time} from the GWOSC event catalogues.

The pipeline uses the list to keep known events out of the simulated-signal placement and out of the
training rows, and to name the detections. An empty file ({}) is valid.

The catalogues are read in the given order; an event listed in several of them keeps the GPS time of the
first one. Events named with --events are added from the GWOSC event list. The file is ordered by
decreasing GPS time.

Example:
    python make_events.py --out events.json
"""
import argparse
import json
import os

import common

CATALOGUES = ("GWTC-5.0", "GWTC-4.1", "GWTC-4.0", "GWTC-3-confident", "GWTC-2.1-confident")
EXTRA_EVENTS = ("GW170817",)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--catalogues", nargs="*", default=list(CATALOGUES), help="GWOSC catalogue names, in order of priority")
    parser.add_argument("--events", nargs="*", default=list(EXTRA_EVENTS), help="single events added by name")
    parser.add_argument("--out", help="output file (default: MADGRAV_EVENTS of the settings)")
    args = parser.parse_args()

    from gwosc import api, datasets

    events = {}
    for catalogue in args.catalogues:
        listed = api.fetch_catalog_json(catalogue)["events"]
        for entry in listed.values():
            events.setdefault(entry["commonName"], float(entry["GPS"]))
        print(f"{catalogue}: {len(listed)} entries, {len(events)} events so far", flush=True)
    for name in args.events:
        events.setdefault(name, float(datasets.event_gps(name)))
    events = dict(sorted(events.items(), key=lambda item: -item[1]))

    out = args.out or common.settings().EVENTS
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as handle:
        json.dump(events, handle, indent=1)
    print(f"wrote {out}: {len(events)} events")


if __name__ == "__main__":
    main()
