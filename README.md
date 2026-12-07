<p align="center">
  <img src="docs/detections_mass_snr.png" alt="Detections of MADGRAV 4: mass-SNR plane and cumulative count" width="900">
</p>

<p align="center">
  <img src="docs/madgrav.png" alt="MADGRAV" width="300">
</p>

# MADGRAV 4

MADGRAV 4 is a template-free search for compact-binary mergers in the data of the two LIGO detectors
(H1 and L1). It does not filter the data with waveform templates: it looks for excess energy that is
coherent between the detectors and ranks it with classifiers trained on a limited
sample of simulated signals.

It has three parts: a **binary search**, a **burst search** for short signals that do not look like binaries,
and an **anomaly detector** that flags detections whose time-frequency maps are unlike those of simulated
binaries.

**Result on O3a, O3b, O4a and O4b:** 152 events of the gravitational-wave transient catalogue (GWTC) are
detected at a false-alarm rate below 1 per year, together with 2 candidates that are not in the catalogue.
On the same events the weakly modelled search cWB reports 120; 109 are common to both.

The anomaly detector flags 4 of the 152: GW190701_203306, GW191127_050227, GW240530_012417 and
GW250114_082203 (the last one is the loudest event of the list, with a network SNR of 79). A flag says that
the maps of an event are unusual with respect to the simulated binaries; it is not a statement about the
nature of the source.

The search was developed on simulated signals and validated on these four runs, and its classifiers
were trained on them (every stretch of data is scored by models that did not see its UTC day, but the
design choices were also based on these runs). The numbers are therefore in-sample and are not a blind
comparison with cWB. The configuration in this repository is the one fixed before the release of the O4c
data, which is the blind test.

The left plot of the figure above shows the catalogue events observed by both detectors, by source-frame
total mass and H1+L1 network signal-to-noise ratio. All of them were found by the matched-filter searches
(grey dots). Open blue squares are the cWB events and orange stars the MADGRAV 4 detections; red stars are
the MADGRAV 4 detections that cWB does not have, filled blue squares the cWB events that MADGRAV 4 does not
have. Four of the 152 detections have no published mass or are not in the table of the figure and are not
drawn there. The right plot counts the events above a network signal-to-noise ratio, from the loudest
down, for the catalogue (dotted), MADGRAV 4 (red) and cWB (blue); it includes all 152.

## How it works

1. **Seeds.** Whitened H1 and L1 data are turned into time-frequency energy maps. Clusters of excess energy
   shared by the two detectors give seeds (network excess energy of at least 6).
2. **Guards and first classifier.** Data-quality guards remove seeds in disturbed stretches; boosted trees on
   coherent features keep the promising ones.
3. **Coherent maps and network.** Six time-frequency maps per seed (power in each detector and their coherent
   product, at two resolutions) are scored by a convolutional network. The statistic is the mean of four
   networks; every stretch of data is scored by models that did not see its UTC day.
4. **Significance.** The background is measured with 320 time slides of 11 s between the detectors inside
   one-hour chunks. A candidate is a detection when its false-alarm rate is below 1 per year.

Two searches share this chain and differ only in the simulated signals used for training: the **binary
search** (binaries of 10 to 700 solar masses) and the **burst search** (sine-Gaussians, band-limited noise
bursts and down-chirps). Each has its own candidate list and its own false-alarm rate. An **anomaly flag**
(an autoencoder on the maps of found binaries) marks binary candidates whose maps are unlike those of the
simulated binaries; it does not enter the statistic.

## Contents

| path | content |
|---|---|
| `madgrav4/` | the pipeline modules (Python) |
| `config/madgrav4.env` | every setting of the released configuration |
| `models/` | the trained models: boosted trees and 20 networks per search, 4 autoencoders of the anomaly flag |
| `run/` | one script per stage, the two orderings (apply, train), an optional Slurm wrapper; [run/README.md](run/README.md) |
| `prep/` | scripts that build the inputs from public data; [prep/README.md](prep/README.md) |
| `results/` | detections, thresholds and the candidates that are not in the catalogue |
| `MANIFEST_MADGRAV4.json` | size and SHA-256 of every model file |

## Requirements

Python 3.12 with the packages of `requirements.txt` (numpy, scipy, scikit-learn, joblib, PyTorch,
matplotlib; gwpy, gwosc and astropy for `prep/`). The stored trees are scikit-learn objects and need the
scikit-learn version of that file. PyCBC is needed only to generate the waveform banks for training and can
live in a separate environment (`MADGRAV_PYTHON_BANK`).

The seed scan of one observing run costs about 1,500 core-hours for 320 time slides and writes of the order
of 100 GB; the other stages are small. A GPU is optional when the stored models are applied (about
0.1 GPU-hour) and needed for training (1 to 2 GPU-hours per search).

## Running the search with the stored models

1. **Settings.** Edit `config/madgrav4.env`: set `MADGRAV_DATA`, `MADGRAV_WORK`, `MADGRAV_EVENTS`,
   `MADGRAV_PYTHON` and the list of runs `MADGRAV_RUNS`. Everything else holds the released values.
2. **Inputs.** Build the strain files, chunk lists, reference PSDs, scan thresholds and the event file with
   the scripts of `prep/` ([prep/README.md](prep/README.md)).
3. **Stages.** `run/apply.sh --mode print` lists the stage commands in order; `--mode local` runs them one
   after the other, `--mode slurm` submits them as chained jobs. In short:

   | stage | what it does |
   |---|---|
   | `install-models` | copies `models/` to where the code reads them |
   | `scan`, `scan-ext` | seeds of the zero lag and of time slides 1-30, then of slides 31-320 |
   | `select`, `maps`, `collect-rows` | guards and stored trees on the seeds; coherent maps of the survivors |
   | `links`, `score`, `pack` | stored networks on the maps (every row by the fold that holds its UTC day out); mean of the four seeds |
   | `select-ext` ... `score-ext` | the same for slides 31-320 |
   | `thresholds`, `far` | threshold at 1 per year per run, detections, false-alarm rate of every candidate |

   The read-outs are written to `<MADGRAV_WORK>/readout/`. [run/README.md](run/README.md) lists what every
   stage reads and writes and what it costs; [run/SETTINGS_PER_STAGE.md](run/SETTINGS_PER_STAGE.md) lists
   every variable.

### What reproduces what

- On the same inputs, the stored trees select the same seeds and the stored networks give the same scores:
  `madgrav4/apply_models.py sel --check` and `score --check` compare with stored files. On the GPU type used
  for the results (NVIDIA H100) the scores are equal bit for bit; on a CPU they differ by up to about 0.01.
  The detection closest to its threshold is 0.22 above it, so the list of detections does not depend on the
  device; a false-alarm rate can change in its third digit.
- The thresholds, the list in `results/` and the false-alarm rates follow from the scores without any
  further choice (`thresholds`, `far`).
- The inputs built with `prep/` from public strain are equal to the ones used for the results for the chunk
  lists, reference PSDs, scan thresholds and the burst waveforms where this was checked (see
  [prep/README.md](prep/README.md)); the event file is rebuilt from the public catalogue and can differ in
  the events it lists.

## Training from scratch

`run/train.sh --mode print` lists the full ordering: waveform banks, injection passes, the seed scan, the
first trees, the final trees of the search, maps, the 20 network fits (four seeds times five folds), then
the stages above. A new training gives a search of comparable sensitivity, not the same numbers: the
network fits depend on the seed and on the hardware (the four-seed mean exists to damp this), and three
quantities of the fit are taken from earlier fits (a guard value, the rate that sets the prefilter threshold
and the slide time used to convert it); they are listed in [run/README.md](run/README.md).

## Results

- `results/detections_O3_O4.csv`: the 152 detections of the binary search, with run, statistic, false-alarm
  rate (or its upper limit where no background candidate is louder), network SNR, total mass, whether cWB
  reports the event, and the anomaly flag.
- `results/candidates_not_in_catalogue.csv`: the two candidates below 1 per year that are not in the
  catalogue, with GPS time, statistic and false-alarm rate. They are candidates of an in-sample analysis,
  not claimed detections.
- `results/thresholds.json`: threshold of the statistic, background time and counts per run.

False-alarm rates are measured on 320 time slides (370.7 years of background over the four runs); a rate
quoted as an upper limit means that no background candidate is louder than the event.

## Settings

All settings are in `config/madgrav4.env` and can be changed there or overridden in the environment. The
three locations (`MADGRAV_DATA`, `MADGRAV_WORK`, `MADGRAV_EVENTS`) have no default and must be set. The
false-alarm-rate threshold of 1 per year and the percentile of the anomaly flag are written in the code.

## Limits

- The anomaly flag has no stage that applies the stored autoencoders yet: `anomaly-fit` fits them again.
- The fits and several read-outs assume the four runs O3a, O3b, O4a and O4b; the apply stages and the
  read-outs `thresholds` and `far` take the runs from `MADGRAV_RUNS`.
- The code is the research code that produced the results, cleaned of site-specific paths; it is not a
  packaged library.

## Licence

MIT, see [LICENSE](LICENSE).
