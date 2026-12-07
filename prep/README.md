# Preparing the inputs

The scripts in this directory build, from public data, the files the pipeline reads. They are plain
Python (numpy, scipy, gwpy, gwosc) and take their locations from the command line or from the pipeline
settings (`config/madgrav4.env`: `MADGRAV_DATA`, `MADGRAV_WORK`, `MADGRAV_EVENTS`). Below, `<DATA>` and
`<WORK>` are the first two of these and `<STRAIN>` is the strain directory: the environment variable
`MADGRAV_STRAIN` when set, otherwise the parent directory of `<WORK>`.

## Order

| step | script | needs | writes |
|---|---|---|---|
| 1 | `make_events.py` | network | the events file (`MADGRAV_EVENTS`) |
| 2 | `download_strain.py --run R --gps-start A --gps-end B` | network | `<STRAIN>/strain_R_full/R_<GPS>_{H1,L1}.npz`, `segments.json` |
| 3 | `make_chunks.py --run R` | 2 | `<WORK>/nettrig/lt_R/chunks.json` |
| 4 | `make_reference_psd.py --run R` | 2 | `<DATA>`: `data/R_search_prep/reference_psd_fixed2_{H1,L1}.npz` |
| 5 | `make_scan_thresholds.py --run R` | 1, 2 | `<WORK>/nettrig/thr_R.json` |
| 6 | `make_burst_bank.py --out <WORK>/handbank/bursts` | nothing | `signals_<k>.npz`, `signals_<k>.csv` |
| 7 | `madgrav4/gen_bank.py` (through `run/stage.sh`) | PyCBC | the bank of binary waveforms |

Steps 2 to 5 are repeated for every run (o3a, o3b, o4a, o4b; the GPS ranges are listed in
`download_strain.py`). Apart from the download (about 300 GB per run) each step takes minutes on one core.

## Formats

**Strain.** One file per coincident H1+L1 science-mode segment and detector,
`<STRAIN>/strain_<run>_full/<run>_<GPS start>_<detector>.npz`, with the members `strain` (float32,
4096 Hz, the whole segment), `gps_start`, `gps_end` (float) and `fs` (4096). The GPS start in the file
name is an integer and orders the segments. The files must be written with `numpy.savez` (no compression)
because the pipeline memory-maps the `strain` member. Segments are the intersection of the public flags
`H1_DATA` and `L1_DATA`, kept when at least 16 s long. Missing samples are NaN; the scan does not use a
stretch of data whose whitening context contains a NaN.

**Chunk list** `<WORK>/nettrig/lt_<run>/chunks.json`: `{"chunks": [[index, H1 file, segment start, segment
end, chunk start, chunk end], ...], "skipped_s": ..., ...}`. Segments shorter than 600 s are skipped; a
segment is cut every 3600 s from its start; a last piece shorter than 600 s is merged into the chunk before
it (chunks are 600 to 4200 s long). The L1 file is the H1 path with `_H1` replaced by `_L1`. Paths are
absolute. Time slides are circular inside a chunk.

**Reference PSD** `reference_psd_fixed2_<detector>.npz` in `data/<run>_search_prep/` under `<DATA>`:
`freq` (0 to 2048 Hz in steps of 0.25 Hz, 8193 values) and `psd` (one-sided, strain^2/Hz), both float64.
Median over about 4000 periodograms of 4 s (Hann) drawn over 200 strain files of the run, divided by ln 2.
It is used to scale simulated signals to a network signal-to-noise ratio (above 20 Hz), not to whiten.

**Scan thresholds** `<WORK>/nettrig/thr_<run>.json`: `{"leg": {...}, "net": {...}, "net_mean": {...}}`, each
with one value per map resolution, keyed by the window length in seconds (`"0.015625"`, `"0.03125"`,
`"0.0625"`, `"0.125"`). `net` is the value exceeded by 1 % of the noise pixels of the network energy map;
the scan uses it to select pixels.

**Events** `{"<event name>": <GPS time>, ...}`. An empty dictionary is valid.

**Waveform banks.** Files `signals_<k>.npz` with arrays `H1` and `L1` of shape (1024, 8192), float32:
2 s at 4096 Hz, peak near sample 4096, and `signals_<k>.csv` with one row per waveform. Binaries: the csv
has `total_mass` (detector frame) and the source parameters; H1 and L1 are the projected signals with their
true relative delay. Bursts: the csv has `kind` (`sine_gaussian`, `noise_burst`, `downchirp`) and the drawn
parameters; the search uses the H1 array only.

## Exact and approximate

With respect to the inputs used for the published results:

| script | status |
|---|---|
| `make_burst_bank.py` | **Exact.** With the default seed and size it reproduces the bank bit for bit (arrays and csv). |
| `make_chunks.py` | **Exact** given the same strain files (same list as `nxe_scan.py --manifest`). |
| `make_reference_psd.py` | **Exact** given the same strain files: the defaults reproduce the O4b files bit for bit. The other runs were not recomputed. |
| `make_scan_thresholds.py` | **Exact** given the same strain files, events file and library versions: the defaults reproduce the O4b thresholds to the last digit. The other runs were not recomputed. |
| `download_strain.py` | **Same procedure** (flags, minimum length, sample rate, file layout). The result depends on what GWOSC serves: a later data release or a changed segment list changes the files and everything derived from them. Not re-run. |
| `make_events.py` | **Approximate.** The default catalogues and the one added event give the same 391 names as the list used; GPS times are those the event service returns and follow its catalogue versions. Not re-run. |
| binary bank (`gen_bank.py`) | **Same procedure**; the waveforms depend on the version of the waveform library. Not re-run. |

Inputs that differ from the ones used (another strain release, another events file, another seed) give a
search that is not identical to the published one: candidates and false-alarm rates can differ.
