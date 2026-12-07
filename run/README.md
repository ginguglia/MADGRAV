# Running MADGRAV 4

The search is a sequence of stages. Each stage is one call of

    run/stage.sh <stage> [--run R] [--search binary|burst] [--task T --ntask N] [--seed S] [--threads N]

which runs in the foreground, with no batch system. It reads `config/madgrav4.env` (or the file named by
`MADGRAV_CONFIG`), exports the settings of the stage and runs `$MADGRAV_PYTHON <module>.py ...` from
`madgrav4/`. `--dry-run` prints the exported variables and the commands and runs nothing.
[SETTINGS_PER_STAGE.md](SETTINGS_PER_STAGE.md) lists every variable per stage.

| file | purpose |
|---|---|
| `stage.sh` | one stage, foreground |
| `install_models.sh` | put the shipped models where the code reads them |
| `apply.sh` | ordering (A): apply the stored models to the runs |
| `train.sh` | ordering (B): fit from the waveform banks on, then (A) from the selection on |
| `slurm/submit.sh` | optional: the same stage as a Slurm job or job array |
| `SETTINGS_PER_STAGE.md` | environment variables per stage and per module |

## Before the first stage

1. Set `MADGRAV_DATA`, `MADGRAV_WORK`, `MADGRAV_EVENTS` and `MADGRAV_PYTHON` in `config/madgrav4.env`.
2. Leave the shell free of settings of the modules. `stage.sh` clears the variables it owns and stops when
   it finds one that the released configuration never sets.
3. Array stages take `--task T --ntask N`: task `T` handles the chunks (or bank files) with index
   `% N == T`. Without the two options one call does everything. Finished chunks and maps are skipped, so
   a stage can be started again after an interruption. For `train`, `--task` is the fold (0 to 4).
4. Thread count: `--threads N`, default all cores of the machine. The scans start that many worker
   processes with one thread each.

Paths below are relative to `MADGRAV_WORK`; `<R>` stands for `cohchan/<run>`, `<tag>` for the tag of the
search (`cmlf` binary, `cmlg` burst), `<stat>` for its statistic (`cmlfm4`, `cmlgm4`), `<pass>` for its
injection pass (`cm1_inj`, `cmh_inj`), `<xtag>` for its rows of slides 31-320 (`cl320f`, `cl320g`).

Prepared inputs of every stage: the strain segments of the run, the chunk list
(`nettrig/lt_<run>/chunks.json` or `<R>/chunks.json`), the trigger thresholds `nettrig/thr_<run>.json`,
the reference PSDs in `data/<run>_search_prep/` under `MADGRAV_DATA`, and the event list `MADGRAV_EVENTS`.

## (A) Apply the stored models

    run/apply.sh [--search binary|burst] [--runs o3a,o3b] [--mode print|local|slurm]

`--mode print` (default) lists the stage commands in order, `local` runs them one after the other,
`slurm` submits them chained by job id. `--from STAGE --to STAGE` restrict the range.

| # | stage and command | reads | writes | cost | GPU |
|---|---|---|---|---|---|
| 1 | `install-models`<br>`run/install_models.sh` | `models/{binary,burst,anomaly_flag}/` | `madgrav4/cohpool/trees_<tag>.joblib`, `cnn_<tag>[1-3]_fold<k>.pt`; `madgrav4/sigae/ae_cat_f6l_seed<s>.pt` | seconds | no |
| 2 | `scan --run R`<br>`cmx_scan.py ext --run R --task T --ntask N --nproc P --j0 1 --j1 30 --xtag cml` | strain, chunk list, thresholds | `<R>/cml/chunks/chunk_<i>.npz`, `<R>/cml/feats/feats_<i>.npz` (zero lag and slides 1-30, seed floor 6) | about 3,100 core-hours for the four runs (120 tasks of 6 cores, 64 GB) | no |
| 3 | `scan-ext --run R`<br>`cmx_scan.py ext --run R --task T --ntask N --nproc P --j0 31 --j1 320 --xtag cl320` | as 2 | `<R>/cl320/{chunks,feats}/` (slides 31-320, no zero lag) | about 2,700 core-hours for the four runs (120 tasks of 6 cores, 96 GB) | no |
| 3a | `select --run R --search S`<br>`apply_models.py sel --run R --scan cml --trees <tag>` | `<R>/cml/feats`, `trees_<tag>.joblib` | `<R>/sel_<tag>.npz`, links `<R>/<tag>/{feats,chunks}` | one task, 160 GB, about a minute | no |
| 3b | `maps --run R --search S`<br>`coh_maps.py --run R --kind slides --task T --ntask N --dir <tag>/feats --sel sel_<tag>.npz --out <tag>/maps [--lt <R>]` | `<R>/sel_<tag>.npz`, strain | `<R>/<tag>/maps/maps_<i>.npz` | 40 tasks of 1 core, 12 GB, limit 6 h | no |
| 3c | `collect-rows --run R --search S`<br>`coh_apply.py collect --run R --tag <tag>` | 3a, 3b | `<R>/<tag>_d2/{slides.npz,slides_maps.npy,zl.npz,zl_maps.npy}` | one task, 160 GB | no |
| 3d | `links --search S`<br>`seed_mean.py --out <tag>N --base <tag>`, N = 1, 2, 3 | 3c | links `<R>/<tag>N_d2/`, `<R>/<tag>N` | seconds | no |
| 3e | `score --run R --search S`<br>`apply_models.py score --run R --tag <tag> --models <tag>,<tag>1,<tag>2,<tag>3` | `<R>/<tag>_d2/`, the 20 fold models | `<R>/<tag of the seed>_d2/cnn_scores.npz` (each row scored by the models that did not see its UTC day) | about a minute on a GPU, a few minutes on 32 cores | optional |
| 3f | `pack --search S`<br>`seed_mean.py --out <stat> --of <tag>,<tag>1,<tag>2,<tag>3 --base <tag>`; `coh_apply.py pack --run R --tag t` | 3e | `<R>/<stat>_d2/cnn_scores.npz`; `slide_scores.npz`, `zl_scores.npz` of every tag | minutes | no |
| 4 | `select-ext --run R --search S`<br>`xs320.py sel --run R` | complete `<R>/cl320/feats`, `trees_<tag>.joblib`, `<R>/sel_<tag>.npz` | `<R>/sel_<xtag>.npz`, link `<R>/<xtag>/feats` | 4 to 9 together: about 80 core-hours per search; this stage needs up to 400 GB | no |
| 5 | `maps-ext --run R --search S`<br>`coh_maps.py --run R --kind slides --task T --ntask N --dir cl320/feats --sel sel_<xtag>.npz --out <xtag>/maps [--lt <R>]` | `<R>/sel_<xtag>.npz`, strain | `<R>/<xtag>/maps/maps_<i>.npz` | 160 tasks of 1 core, 12 GB | no |
| 6 | `collect-ext --run R --search S`<br>`coh_apply.py collect --run R --tag <xtag>`; `xs320.py link --run R` | maps and feats of 5 | `<R>/<xtag>_d2/slides.npz`, `slides_maps.npy` (and the links `inj.npz`, `inj_maps.npy` to them) | one task, 160 GB | no |
| 7 | `score-ext --search S`<br>`gscore.py --field <xtag> --models <tag>,<tag>1,<tag>2,<tag>3 --name <stat> --runs R1,R2,...` | `<R>/<xtag>_d2/`, the 20 fold models `cnn_<tag>*_fold<k>.pt` | `<R>/<xtag>_d2/scores_<stat>.npz` (each row scored by the models that did not see its UTC day) | about 0.1 GPU-hour (runs on a CPU as well) | optional |
| 8 | `thresholds --search S`<br>`xs320.py read` | `<R>/<stat>_d2/` (rows and scores of the zero lag and slides 1-30; injection rows when there are any), `<R>/<xtag>_d2/`, `<R>/cml/feats`, `<R>/cl320/feats`, event list | `readout/XS320_<stat>.txt`, `readout/xs320_<stat>.json`: per run the slide time, the threshold at 1 per year and the detections | minutes, 24 GB | no |
| 9 | `far --search S [--all-candidates]`<br>`xs320_far.py` | as 8 | `readout/XS320_FAR_<stat>.txt`, `readout/xs320_far_<stat>.json`, `readout/far_xs320_<stat>.{png,pdf}`; with `--all-candidates` also `readout/xs320_cand_<stat>_<run>.json` (every zero-lag candidate below 10 per year) | minutes | no |
| 10 | `anomaly-fit` (binary search)<br>`sigae.py --cat` | `<R>/cmlf_d2/`, `<R>/cmlfm4_d2/`, `readout/xs320_cmlfm4.json`, the fields `<R>/bsf_d2`, `<R>/bs_inj`, `<R>/ldf_d2`, `madgrav4/weakmodel_cmh/kind_<run>.npy`, `handbank/bosonstar/*.csv` | `madgrav4/sigae/ae_cat_f6l_seed<s>.pt`; in the code directory `sigae_rows_cat_f6l.npz`, `SIGAE_cat_f6l.txt`, `sigae_cat_f6l.json` | about 1 GPU-hour | yes |
| 11 | `anomaly-flag` (binary search)<br>`sigae_cat.py` | `readout/sigae_rows_cat_f6l.npz`, `MADGRAV_EVENT_TABLE` | in `readout/` `SIGAE_CAT_f6l.txt`, `sigae_cat_events_f6l.json`: per detection the percentile in the reference and the flag (above the 95th percentile with every seed) | seconds | no |

Notes on (A):

- **Check against stored products.** `apply_models.py sel --check` and `apply_models.py score --check` write
  nothing and compare the selection and the scores with files already in the work area (exit status 4 when
  they differ). On a CPU the scores differ from those of a GPU by up to about 0.01.
- **Slide time.** `xs320.py read` and `xs320_far.py` count the time of slides 1-30 from the files of `scan`
  (`MADGRAV_FIRST_TAG`, default `cml`) and of the later slides from those of `scan-ext`.
- **Runs.** The apply stages and the read-outs loop over `MADGRAV_RUNS` (or `--run`). A run without an
  injection pass has no efficiency lines in the read-out of `thresholds`.
- **Anomaly flag.** `sigae.py` fits the four autoencoders again; it has no mode that loads the installed
  `ae_cat_f6l_seed<s>.pt`. Stage 10 therefore repeats the fit and overwrites them, and it needs the
  injection fields listed below.

## (B) Train from scratch

    run/train.sh [--search binary|burst] [--runs ...] [--mode print|local|slurm]

Do not run `install-models` first: `trees` refuses to overwrite `trees_<tag>.joblib`.

| # | stage and command | reads | writes | cost | GPU |
|---|---|---|---|---|---|
| 1 | `bank --part main`<br>`gen_bank.py --out bank700 --file K --n 1024 --seed 20261202`, K = 0..99 | PyCBC (`MADGRAV_PYTHON_BANK`) | `bank700/signals_<K>.{npz,csv}`: binaries of 20-700 Msun | 25 tasks of 4 files; limit 3 h each | no |
| 1b | binary search: `bank --part low`<br>`BANK_EDGES=10,20 BANK_PBIN=1 gen_bank.py --out bank710/bank10 --file K --n 1024 --seed 20261206`, K = 0..7; then `bank-link` | PyCBC | `bank710/bank10/`, link `bank710/bank700` | as 1 | no |
| 2 | `inject --run R --search burst` (pass `cmh_inj`; needed by both searches for the first fit)<br>binary search also: `inject --run R --search binary` (pass `cm1_inj`)<br>`cmx_scan.py inj --run R --task T --ntask N --nproc P` | bank, strain, PSDs, chunk list, and the list of chunks of an earlier pass `<R>/inj/chunk_*.npz` | `<R>/<pass>/{chunk,seeds,feats,ident}_<i>` | about 265 core-hours per pass for the four runs (10 tasks of 6 cores) | no |
| 3 | `inject-check --search S`<br>`cmx_scan.py check --run R1,R2,...` | `<R>/<pass>/`, `<R>/cmx/feats` | exit status 1 when a chunk is missing | minutes | no |
| 4 | `scan --run R` | as (A) 2 | as (A) 2 | as (A) 2 | no |
| 5 | `fit`<br>`pool.py fit` (tag `cml`, pass `cmh_inj`) | `<R>/cml/feats`, `<R>/cmh_inj/`, `cohchan/o4a/trees.joblib`, `madgrav4/cohpool/trees_p4n.joblib`, `<R>/far/read_<run>_C.json` | `madgrav4/cohpool/trees_cml.joblib`, `<R>/sel_cml.npz` | one task, 16 cores, 400 GB, limit 10 h | no |
| 5b | burst search: `base-injmaps --run R`, `base-collectinj --run R`<br>`pool.py injmaps --run R --task T --ntask N`; `pool.py collectinj --run R` | `trees_cml.joblib`, `<R>/cmh_inj/`, bank | `<R>/cml/injmaps/`, `<R>/cml_d2/{inj.npz,inj_maps.npy,injtab.npz}` | 40 tasks of 1 core, limit 6 h | no |
| 6 | `trees --search S`<br>`treesel.py` | `trees_cml.joblib`, `cohchan/o4a/trees.joblib`, `<R>/cml/feats`, `<R>/<pass>/`, `<R>/far/read_<run>_C.json`; burst: `<R>/cml_d2/injtab.npz` | `trees_<tag>.joblib`, `<R>/sel_<tag>.npz`, links `<R>/<tag>/{feats,chunks}` | one task, 400 GB, limit 4 h | no |
| 7 | `maps --run R --search S`<br>`coh_maps.py --run R --kind slides --task T --ntask N --dir <tag>/feats --sel sel_<tag>.npz --out <tag>/maps [--lt <R>]` | `<R>/sel_<tag>.npz`, strain | `<R>/<tag>/maps/` | 40 tasks of 1 core, 12 GB, limit 6 h | no |
| 8 | `injmaps --run R --search S`<br>`pool.py injmaps --run R --task T --ntask N` | `trees_<tag>.joblib`, `<R>/<pass>/`, bank, strain | `<R>/<tag>/injmaps/` | as 7 | no |
| 9 | `collect --run R --search S`<br>`coh_apply.py collect --run R --tag <tag>`; `pool.py collectinj --run R` | 7, 8 | `<R>/<tag>_d2/{slides.npz,slides_maps.npy,zl.npz,zl_maps.npy,inj.npz,inj_maps.npy,injtab.npz}` | one task, 160 GB | no |
| 10 | `links --search S`<br>`seed_mean.py --out <tag>N --base <tag>`, N = 1, 2, 3 | 9 | links `<R>/<tag>N_d2/`, `<R>/<tag>N` | seconds | no |
| 11 | `train --seed s --task k --search S`, s = 0..3, k = 0..4<br>`pool.py train --fold k` | `<R>/<tag>_d2/` of every run | `madgrav4/cohpool/cnn_<tag of the seed>_fold<k>.pt`, `<R>/<tag of the seed>_d2/cnn_scores_fold<k>.npz` | 20 fits; about 1 to 2 GPU-hours in all | yes |
| 12 | `merge --seed s --search S`<br>`pool.py merge` | 11 | `<R>/<tag of the seed>_d2/cnn_scores.npz` | seconds | no |
| 13 | `pack --search S`<br>`seed_mean.py --out <stat> --of <tag>,<tag>1,<tag>2,<tag>3 --base <tag>`; `coh_apply.py pack --run R --tag t` for the five tags | 12 | `<R>/<stat>_d2/cnn_scores.npz`; `slide_scores.npz`, `zl_scores.npz` of every tag | minutes | no |
| 14 | (A) from stage 3 on: `scan-ext`, `select-ext`, `maps-ext`, `collect-ext`, `score-ext`, `thresholds`, `far`, and for the binary search `anomaly-fit`, `anomaly-flag` | | | | |

Products that (B) reads and no stage of this directory writes:

- `cohchan/o4a/trees.joblib` (guard value `lr99`; first-stage models of an earlier single-run fit),
  `madgrav4/cohpool/trees_p4n.joblib` (prefilter rate), `<R>/far/read_<run>_C.json` (slide time `Tbg_yr`);
- `<R>/inj/chunk_*.npz` (which chunks carry injections) and, for `inject-check`, `<R>/cmx/feats`;
- for the anomaly flag: the
  boson-star and loud-binary fields, `madgrav4/weakmodel_cmh/kind_<run>.npy`.

The fits pool the four runs `o3a`, `o3b`, `o4a`, `o4b`: `pool.py` and `treesel.py` loop
over these names whatever `MADGRAV_RUNS` or `--runs` says.

## Slurm

    id=$(run/slurm/submit.sh <stage> [stage options] [--ntask N] [--after ID[:ID...]])

submits `run/stage.sh <stage> ...` with `sbatch` and prints the job id. An array stage becomes a job
array of the size listed by `run/stage.sh --resources <stage>` (or `--ntask N`); the array index is passed
as `--task`, the cores of the job as `--threads`. Cores, memory, time limit and CPU or GPU partition come
from the same list and can be overridden with `--cpus`, `--mem`, `--time`. `--print` shows the `sbatch`
command without submitting.

Settings, in `config/madgrav4.env` or the environment:

| setting | meaning |
|---|---|
| `MADGRAV_SLURM_ACCOUNT` | account (optional) |
| `MADGRAV_SLURM_PARTITION_CPU` | partition of the CPU stages |
| `MADGRAV_SLURM_PARTITION_GPU` | partition of the GPU stages (`--gres=gpu:1`) |
| `MADGRAV_SLURM_QOS` | quality of service (optional); `MADGRAV_SLURM_QOS_GPU` for the GPU stages where it differs |
| `MADGRAV_LOGDIR` | directory of the job logs (default `<MADGRAV_WORK>/logs`) |

Example, the binary search of one run from the selection on:

    s=$(run/slurm/submit.sh select-ext  --run o4a)
    m=$(run/slurm/submit.sh maps-ext    --run o4a --after "$s")
    c=$(run/slurm/submit.sh collect-ext --run o4a --after "$m")
    g=$(run/slurm/submit.sh score-ext   --run o4a --after "$c")

`run/apply.sh --mode slurm` and `run/train.sh --mode slurm` submit a whole ordering this way and print
one line `step job-id` per job. A job that fails cancels the jobs waiting for it.
