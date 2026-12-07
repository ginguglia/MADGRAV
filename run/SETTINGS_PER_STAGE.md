# Settings per stage

Every setting of a MADGRAV 4 module is an environment variable. A variable reaches a module by one of
three routes:

1. **The stage.** `run/stage.sh <stage>` clears every variable it owns and exports the set listed below.
   `run/stage.sh <stage> --dry-run` prints that set and the commands without running them.
2. **The settings file.** `madgrav4/settings.py` copies every non-empty line of `config/madgrav4.env` into
   the environment of every module, unless the variable is already set. `COH_NXE_FLOOR`, `CMX_NXE_REC`,
   `CMX_FAST`, `COH_P_BANK`, `COHPOOL_TRAIN`, `COHPOOL_NOCAT` and `SIGAE_TAG` are therefore present in
   every stage, also where the stage does not export them (they are not read there, see the last column).
3. **The default written in the module.** Several defaults are values of other configurations. They are
   marked **!** below: running a module by hand without the variable gives a different result and no
   message.

`<W>` is `MADGRAV_WORK`, `<D>` is `MADGRAV_DATA`.

## Variables exported by each stage

Values of the released configuration. Where the two searches differ the value is written binary / burst.
Every stage also exports `MADGRAV_ROOT=<D>`, `MADGRAV_RUNS` (the runs of `--run`, otherwise those of the
settings file; read by `seed_mean.py`, `gscore.py`, `xs320.py read`, `xs320_far.py`, `lowcat_names.py`) and
`MADGRAV_FIRST_TAG=cml` (the scan that gives the time of slides 1-30 in the read-outs).

| stage | exported variables |
|---|---|
| `bank --part main` | `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1` (`BANK_EDGES`, `BANK_PBIN` cleared) |
| `bank --part low` | `BANK_EDGES=10,20 BANK_PBIN=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1` |
| `scan` | `COHPOOL_TAG=cml COHPOOL_TRAIN=o3a,o3b,o4a,o4b COHPOOL_NOCAT=1 COHPOOL_INJ=cmh_inj COHPOOL_RATE_FROM=p4n COH_NXE_FLOOR=6 CMX_NXE_REC=6 CMX_EXT_ZL=1 COH_P_BANK=0.70,0,0.30 COH_BANK_CBC=<W>/bank700 CMX_FAST=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1` |
| `scan-ext` | `COH_NXE_FLOOR=6 CMX_NXE_REC=6 CMX_FAST=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1` |
| `inject`, `inject-check` | `CMX_INJ_TAG=cm1 / cmh`, `CMX_INJ_NOIDENT=1 COH_P_BANK=0.70,0,0.30`, `COH_BANK_CBC=<W>/bank710 / <W>/bank700`, `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1` |
| `fit`, `base-injmaps`, `base-collectinj` | as `scan` without `CMX_FAST`; threads: all (`fit`, `base-collectinj`) or 1 (`base-injmaps`) |
| `trees` | `COHPOOL_TRAIN=o3a,o3b,o4a,o4b COHPOOL_NOCAT=1`, `COHPOOL_INJ=cm1_inj / cmh_inj`, `TS_INJ=cm1_inj / cmh_inj`, `COH_P_BANK=0.70,0,0.30`, `COH_BANK_CBC=<W>/bank710 / <W>/bank700`, `COH_NXE_FLOOR=6`, `TS_TAG=cmlf / cmlg`, `TS_BF=0:0.18,1:0,2:0 / 0:0,1:0,2:0.106`, `TS_BM=10:19.999999:0.1373+20:100:0.2588+80:700:0.1300 /` not set, `TS_BASE=cml`, threads: all |
| `maps`, `links`, `pack` | the first seven variables of `trees` (`COHPOOL_TRAIN` ... `COH_NXE_FLOOR`); threads: 1 (`maps`) or all |
| `injmaps`, `collect` | as `maps` plus `COHPOOL_TAG=cmlf / cmlg` |
| `train`, `merge` | as `maps` plus `COHPOOL_TAG=<tag of the seed>` (`cmlf`, `cmlf1`, `cmlf2`, `cmlf3` / `cmlg`, `cmlg1`, `cmlg2`, `cmlg3`), `COHPOOL_SEED=0..3`, `COHPOOL_BANK_FRAC=0:0.18,1:0,2:0 / 0:0,1:0,2:0.106`, `COHPOOL_BANK_MASS=10:19.999999:0.1373+20:100:0.2588+80:700:0.1300 /` not set, `COHPOOL_BIN_SHARE=0`; `train` sets no thread count |
| `select`, `collect-rows` | `COH_NXE_FLOOR=6`, threads: all |
| `score` | `COH_NXE_FLOOR=6 OMP_NUM_THREADS=<threads>` |
| `select-ext` | `XS_SCAN=cl320 XS_NMAX=320 COH_NXE_FLOOR=6`, `XS_TAG=cl320f / cl320g`, `XS_TREES=cmlf / cmlg`, threads: all |
| `maps-ext` | `XS_SCAN=cl320 XS_NMAX=320 COH_NXE_FLOOR=6 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1` |
| `collect-ext` | `XS_SCAN=cl320 XS_NMAX=320 COH_NXE_FLOOR=6`, `XS_TAG=cl320f / cl320g`, threads: all |
| `score-ext` | `XS_SCAN=cl320 XS_NMAX=320 OMP_NUM_THREADS=<threads>` |
| `thresholds`, `far` | `XS_SCAN=cl320 XS_NMAX=320`, `XS_TAG=cl320f / cl320g`, `XS_TREES=cmlf / cmlg`, `XS_STAT=cmlfm4 / cmlgm4`, threads: all; `far --all-candidates` adds `XS_ALLCAND=1` |
| `compare` | threads only |
| `anomaly-fit`, `anomaly-flag` | `SIGAE_STAT=cmlfm4 SIGAE_BASE=cmlf SIGAE_BS=bsf SIGAE_LOUD=ldf SIGAE_TAG=_f6l SIGAE_THR_JSON=<W>/readout/xs320_cmlfm4.json` (binary search only) |

Notes on the list:

- A stage exports the whole set that was in force when the released products were made, including variables
  the module of that stage does not read (for example `COHPOOL_*` in `scan`). The table below says which
  module reads what.
- `CMX_FAST=0` in `scan`: the rows of the zero lag and of slides 1-30 were written by the plain slide loop.
  The settings file has `CMX_FAST=1`; the stage overrides it for this scan only.
- `TS_INJ` for the burst search has the value of the module default.
- The first fit (`scan`, `fit`, `base-*`) is common to the two searches and uses the injection pass and the
  bank of the burst search (`cmh_inj`, `bank700`).

## Every variable

"released value" is written binary / burst where the searches differ. "default" is what the module uses when
the variable is absent. **!** = the default belongs to another configuration.

### Seed scan and injection pass

| variable | released value | exported by | read by | default | |
|---|---|---|---|---|---|
| `COH_NXE_FLOOR` | `6` | scan, scan-ext, fit, base-*, trees, maps, injmaps, collect, links, train, merge, pack, select-ext, maps-ext, collect-ext; settings file | `coh_lib.py` (guard on the network excess energy; used by `pool.py fit`, `pool.py injmaps`, `treesel.py`, `xs320.py sel`) | `8` | **!** |
| `CMX_NXE_REC` | `6` | scan, scan-ext; settings file | `cmx_scan.py ext` (floor of the seeds written and clustered) | `0` = floor 8 of the scan | **!** |
| `CMX_EXT_ZL` | `1` in scan; not set in scan-ext | scan | `cmx_scan.py ext` (keep the zero-lag rows) | `0` = zero lag dropped | **!** |
| `CMX_FAST` | `0` in scan, `1` in scan-ext | scan, scan-ext; settings file (`1`) | `cmx_scan.py ext` | `0` | |
| `CMX_INJ_TAG` | `cm1` / `cmh` | inject, inject-check | `cmx_scan.py inj`, `check` (pass directory `<tag>_inj`) | `cmx` | **!** |
| `CMX_INJ_NOIDENT` | `1` | inject, inject-check | `cmx_scan.py inj`, `check` | `0` = compare with an earlier pass in `<run>/inj` and fail if it differs | **!** |
| `COH_P_BANK` | `0.70,0,0.30` | scan, inject, fit, base-*, trees, maps, injmaps, collect, links, train, merge, pack; settings file | `coh_inject.py` (class shares of the draw; used by `cmx_scan.py inj` and `pool.py injmaps`) | `0.55,0.15,0.30` | **!** |
| `COH_BANK_CBC` | `<W>/bank710` / `<W>/bank700` | same stages as `COH_P_BANK` except the settings file | `coh_inject.py` (binary waveforms; `cmx_scan.py inj`, `pool.py injmaps`) | `data/o1_o3_signal_bank_projected_2s_x10` under `<D>` | **!** |
| `COH_BANK_BURST` | not set | none | `coh_inject.py` (burst waveforms) | `<W>/handbank/bursts` | location; the default is the released one |
| `COH_BANK_UM` | not set | none | `coh_inject.py` (class with share 0) | `data/ultramassive_bank` under `<D>` | not drawn at share 0 |

`pool.py injmaps` draws the injections of a chunk again to cut their maps. It must see the `COH_P_BANK`,
`COH_BANK_CBC` (and `COH_INJ_SEED`, `COH_ASD_TAG`, `COH_SNR_GRID`) of the pass named by `COHPOOL_INJ`;
otherwise the maps are those of other waveforms and nothing reports it.

### Trees, maps, networks

| variable | released value | exported by | read by | default | |
|---|---|---|---|---|---|
| `COHPOOL_TAG` | `cml` (first fit); `cmlf`, `cmlf1`-`cmlf3` / `cmlg`, `cmlg1`-`cmlg3` | scan, fit, base-*, injmaps, collect, train, merge | `pool.py` (all commands) | `p4` | **!** |
| `COHPOOL_INJ` | `cmh_inj` (first fit); `cm1_inj` / `cmh_inj` | scan, fit, base-*, trees, maps, injmaps, collect, links, train, merge, pack | `pool.py fit`, `injmaps`, `collectinj` | `inj` | **!** |
| `COHPOOL_RATE_FROM` | `p4n` | scan, fit, base-* | `pool.py fit` (prefilter rate taken from `trees_p4n.joblib`) | empty = rate recomputed from the O4a rows | **!** |
| `COHPOOL_TRAIN` | `o3a,o3b,o4a,o4b` | scan, fit, base-*, trees ... pack; settings file | `pool.py fit`, `train` | the four runs | |
| `COHPOOL_NOCAT` | `1` | same as `COHPOOL_TRAIN` | `pool.py fit` (no exclusion of known events from the slide rows) | `0` | **!** |
| `COHPOOL_SEED` | `0`, `1`, `2`, `3` | train, merge | `pool.py train` (also `fit`: `0`) | `0` = the network of the first seed again | **!** |
| `COHPOOL_BANK_FRAC` | `0:0.18,1:0,2:0` / `0:0,1:0,2:0.106` | train, merge | `pool.py train` | empty = every injection kept | **!** |
| `COHPOOL_BANK_MASS` | `10:19.999999:0.1373+20:100:0.2588+80:700:0.1300` / not set | train, merge | `pool.py train` | empty = no mass selection | **!** (binary) |
| `COHPOOL_BIN_SHARE` | `0` | train, merge | `pool.py train` | `0` | |
| `TS_TAG` | `cmlf` / `cmlg` | trees | `treesel.py` | none (required) | |
| `TS_BF` | `0:0.18,1:0,2:0` / `0:0,1:0,2:0.106` | trees | `treesel.py` | none (required) | |
| `TS_BM` | `10:19.999999:0.1373+20:100:0.2588+80:700:0.1300` / not set | trees | `treesel.py` | empty = no mass selection | **!** (binary) |
| `TS_BASE` | `cml` | trees | `treesel.py` (rows and prefilter rate of the first fit) | `cmh` | **!** |
| `TS_INJ` | `cm1_inj` / `cmh_inj` | trees ... pack | `treesel.py` | `cmh_inj` | **!** (binary) |

`TS_BF` / `TS_BM` and `COHPOOL_BANK_FRAC` / `COHPOOL_BANK_MASS` must hold the same values: the trees and
the networks of a search are fitted on the same subset of injections.

### Slides 31-320, thresholds, false-alarm rates

| variable | released value | exported by | read by | default | |
|---|---|---|---|---|---|
| `XS_SCAN` | `cl320` | select-ext, maps-ext, collect-ext, score-ext, thresholds, far | `xs320.py`, `xs320_far.py` | `xs320` | **!** |
| `XS_TAG` | `cl320f` / `cl320g` | select-ext, collect-ext, thresholds, far | `xs320.py`, `xs320_far.py` | `xs320` | **!** |
| `XS_TREES` | `cmlf` / `cmlg` | select-ext, thresholds, far | `xs320.py sel` | `cmh` | **!** |
| `XS_STAT` | `cmlfm4` / `cmlgm4` | thresholds, far | `xs320.py read`, `xs320_far.py` | `cmhm4` | **!** |
| `XS_NMAX` | `320` | select-ext ... far | `xs320.py`, `xs320_far.py` (text of the read-out only) | `320` | |
| `XS_ALLCAND` | not set | `far --all-candidates` | `xs320_far.py` (also write every zero-lag candidate below 10 per year, with GPS time) | not set | |

### Anomaly flag

| variable | released value | exported by | read by | default | |
|---|---|---|---|---|---|
| `SIGAE_STAT` | `cmlfm4` | anomaly-fit, anomaly-flag | `sigae.py` | `cmhm4` | **!** |
| `SIGAE_BASE` | `cmlf` | same | `sigae.py` | `cmh` | **!** |
| `SIGAE_BS` | `bsf` | same | `sigae.py` (tag of the boson-star rows) | `bs` | **!** |
| `SIGAE_LOUD` | `ldf` | same | `sigae.py`, `sigae_cat.py` (tag of the loud binaries, reference up to SNR 40) | empty = reference up to SNR 17 | **!** |
| `SIGAE_TAG` | `_f6l` | same; settings file | `sigae.py`, `sigae_cat.py` (suffix of the files) | empty | **!** |
| `SIGAE_THR_JSON` | `<W>/readout/xs320_cmlfm4.json` | same | `sigae.py` (thresholds at 1 per year on slides 1-320) | not set = `SIGAE_RATE1_JSON`, read with the key of another statistic | **!** |
| `MADGRAV_EVENT_TABLE` | a JSON table of the known events (network SNR, total mass) | not exported: set it in the settings file or the environment | `sigae_cat.py` | none (required) | |

### Banks, locations, threads

| variable | released value | exported by | read by | default | |
|---|---|---|---|---|---|
| `BANK_EDGES`, `BANK_PBIN` | not set (main bank); `10,20` and `1` (low-mass files) | bank | `gen_bank.py` | mass table of the main bank, 20-700 Msun | **!** (low-mass files) |
| `MADGRAV_DATA`, `MADGRAV_WORK`, `MADGRAV_EVENTS` | locations | settings file | `settings.py` | none (required) | |
| `MADGRAV_STRAIN` | not set | none | `strain.py` | parent directory of `MADGRAV_WORK` | location |
| `MADGRAV_ROOT` | `<D>` | every stage | set by the modules themselves when absent | `<D>` | |
| `MADGRAV_CONFIG` | path of the settings file | `run/lib.sh` | `settings.py` | `config/madgrav4.env` | |
| `OMP_NUM_THREADS`, `MKL_NUM_THREADS` | `1` in the scans, maps and injection maps (the scans run `--nproc <threads>` processes); `<threads>` elsewhere; not set in `train` | stages | numerical libraries; `gscore.py` (torch threads, default 8) | | no effect on the result |

## Variables that must stay unset

The released configuration sets none of the following. `run/stage.sh` stops when one of them is set in the
shell or in the settings file (`--allow-env` lifts the check).

| variable | read by | effect when set |
|---|---|---|
| `COH_GLITCH`, `COH_INJ_SEED`, `COH_ASD_TAG`, `COH_SNR_GRID` | `coh_inject.py` | another injection draw (kind, seed 20261118 by default, reference PSD, SNR grid) |
| `COH_NXE_MIN`, `COH_PHYS`, `COH_TCORR`, `COH_MARGIN` | `coh_feats.py` | other coherent columns |
| `NT_SUBNET` | `nettrig.py` | another sub-network share |
| `CMX_STRIDE`, `CMX_INJ_STRIDE`, `CMX_LAG` | `cmx_scan.py` | a subset of the chunks, other slide lags |
| `COHPOOL_DRAW` | `pool.py train` | another draw of the kept injections (default 20261203, the draw `treesel.py` makes) |
| `COHPOOL_DROP_KIND`, `COHPOOL_KIND_DIR`, `COHPOOL_DROP_BANK`, `COHPOOL_XNEG`, `COHPOOL_XNEG_W`, `COHPOOL_XPOS`, `COHPOOL_XPOS_DROP` | `pool.py train` | other training rows |
| `XS_RUNS`, `XS_OUT` | `xs320.py`, `xs320_far.py` | other runs or file suffix in the read-out (`xs320_far.py` ignores `XS_RUNS`) |

## Settings used by the run scripts only

No Python module reads these; `run/stage.sh` turns them into the variables above.

| setting | value | becomes |
|---|---|---|
| `MADGRAV_RUNS` | `o3a,o3b,o4a,o4b` | runs looped by `run/apply.sh`, `run/train.sh`; `--runs` of `gscore.py`; `--run` of `cmx_scan.py check` |
| `MADGRAV_NSLIDES` | `320` | `--j1` of `scan-ext`, `XS_NMAX` |
| `MADGRAV_CNN_SEEDS` | `0,1,2,3` | `COHPOOL_SEED`, the tags `<tag>`, `<tag>1`, ... and the statistic `<tag>m4` |
| `BINARY_TAG`, `BURST_TAG` | `cmlf`, `cmlg` | `TS_TAG`, `COHPOOL_TAG`, `XS_TREES`, `SIGAE_BASE` |
| `BINARY_INJ_PASS`, `BURST_INJ_PASS` | `cm1_inj`, `cmh_inj` | `COHPOOL_INJ`, `TS_INJ`, `CMX_INJ_TAG` (without `_inj`) |
| `BINARY_BANK_DIR`, `BURST_BANK_DIR` | `bank710`, `bank700` | `COH_BANK_CBC` |
| `BINARY_BANK_FRAC`, `BURST_BANK_FRAC` | see above | `TS_BF`, `COHPOOL_BANK_FRAC` |
| `BINARY_BANK_MASS` | see above | `TS_BM`, `COHPOOL_BANK_MASS` |
| `MADGRAV_FIRST_TAG` | `cml` (default in `run/stage.sh`) | tag of `scan` and of the first fit, `TS_BASE` |
| `MADGRAV_FIRST_INJ_PASS`, `MADGRAV_FIRST_BANK_DIR` | default: those of the burst search | `COHPOOL_INJ`, `COH_BANK_CBC` of the first fit |
| `MADGRAV_RATE_FROM` | `p4n` (default in `run/stage.sh`) | `COHPOOL_RATE_FROM` |
| `MADGRAV_EXT_TAG` | `cl320` (default in `run/stage.sh`) | `--xtag` of `scan-ext`, `XS_SCAN`; `XS_TAG` = this tag + last letter of the search tag |
| `MADGRAV_SIGAE_BS`, `MADGRAV_SIGAE_LOUD`, `MADGRAV_SIGAE_THR_JSON` | `bsf`, `ldf`, `<W>/readout/xs320_<statistic>.json` (defaults in `run/stage.sh`) | `SIGAE_BS`, `SIGAE_LOUD`, `SIGAE_THR_JSON` |
| `MADGRAV_PYTHON`, `MADGRAV_PYTHON_BANK` | `python`; the second defaults to the first | interpreter of the stages; interpreter with PyCBC for `bank` |
| `MADGRAV_SLURM_ACCOUNT`, `MADGRAV_SLURM_PARTITION_CPU`, `MADGRAV_SLURM_PARTITION_GPU`, `MADGRAV_SLURM_QOS`, `MADGRAV_SLURM_QOS_GPU`, `MADGRAV_LOGDIR` | site values | options of `sbatch` in `run/slurm/submit.sh` |

The false-alarm rate threshold of 1 per year is written in `xs320.py` and `xs320_far.py`, the 95th percentile of
the anomaly flag in `sigae_cat.py`; neither is a setting.
