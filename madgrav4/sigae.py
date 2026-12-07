#!/usr/bin/env python
"""sigae.py -- signal autoencoder on the selected candidates.

An autoencoder is fitted on the six coherent maps (H1 power, L1 power, coherent product, at two resolutions: the CNN's input) of
BINARY injections that the search finds (statistic SIGAE_STAT above the run's 1 /yr threshold, best seed per injection), days of
folds 1-4 of the four runs. Anomaly scores of a map: reconstruction error (mse), error relative to the map's variance (rel), mean
distance to the 10 nearest of 20,000 random training latents (knn).
Read-out: each class of FOUND rows against the found binaries of 60-250 Msun of fold 0 (days in no fit of the autoencoder), per
injected SNR: AUC (0.5 = as the reference) and the fraction above the reference's 95th percentile (5 % = as the reference). Classes:
boson stars (in no fit of any stage) by simulation; binaries of other masses (fold 0); burst families (positive control: shapes the
autoencoder has not seen); the 2,000 highest slide rows per run. Model-free baselines next to it: the statistic itself, the mean of
the two coherent maps, the map variance. One autoencoder per seed, each printed.
Options: --epochs 30, --latent 32, --seeds 0,1,2,3; --smoke (one found row in 20, 100 slide rows per run); --cat (adds, as class
"catalogue", the zero-lag row of each catalogue event above the threshold; without it no zero-lag row is read).
Environment (default): SIGAE_STAT (cmhm4: tag of the statistic), SIGAE_BASE (cmh: tag of the rows and maps), SIGAE_BS (bs: tag of the
boson-star field), SIGAE_LOUD (unset: tag of a field of loud binaries, adds the group SNR 20-40), SIGAE_TAG (suffix of the outputs).
Thresholds: SIGAE_THR_JSON (file with [run]["slides 1-320"]["t1"]) or, if that is not set, SIGAE_RATE1_JSON (file with
["1.0"][run]["thr"]["cmhm4"]); one of the two is required.
Reads  under WORK/cohchan/<run>: <base>_d2/{inj.npz,injtab.npz,inj_maps.npy,slides_maps.npy}, <stat>_d2/{cnn_scores.npz,
       slide_scores.npz}, <bs>_d2/{inj.npz,injtab.npz,inj_maps.npy,scores_<stat>.npz}, bs_inj/{chunk,feats}_<i>.npz, the same four
       files of <loud>_d2, with --cat <stat>_d2/{zl_scores.npz,zl.npz,zl_maps.npy} and the events JSON;
       WORK/madgrav4/weakmodel_cmh/kind_<run>.npy (burst family per injection); WORK/handbank/bosonstar/*.csv (simulation names).
Writes WORK/madgrav4/sigae/ae<suffix>_seed<s>.pt; WORK/readout/sigae_rows<suffix>.npz, WORK/readout/SIGAE<suffix>.txt, WORK/readout/sigae<suffix>.json
       (suffix = [_cat] + SIGAE_TAG + [_smoke]). GPU.
usage: sigae.py [--epochs 30] [--latent 32] [--seeds 0,1,2,3] [--smoke] [--cat]"""
import settings as _S
import os, sys, json, glob, csv, time, argparse, numpy as np, torch, torch.nn as nn
import coh_lib as CL
ap = argparse.ArgumentParser(); ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--latent", type=int, default=32); ap.add_argument("--seeds", default="0,1,2,3"); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--cat", action="store_true"); A = ap.parse_args()
RO = os.path.join(_S.WORK, "readout"); os.makedirs(RO, exist_ok=True); RUNS = ("o3a", "o3b", "o4a", "o4b"); dev = "cuda" if torch.cuda.is_available() else "cpu"; T0 = time.time(); L = []
STAT = os.environ.get("SIGAE_STAT", "cmhm4"); BASE = os.environ.get("SIGAE_BASE", "cmh"); BSF = os.environ.get("SIGAE_BS", "bs"); XT = os.environ.get("SIGAE_TAG", ""); LOUD = os.environ.get("SIGAE_LOUD", "")
THR = {r: float(json.load(open(os.environ["SIGAE_THR_JSON"]))[r]["slides 1-320"]["t1"]) for r in RUNS} if os.environ.get("SIGAE_THR_JSON") else {r: json.load(open(os.environ["SIGAE_RATE1_JSON"]))["1.0"][r]["thr"]["cmhm4"] for r in RUNS}
KD = f"{CL.M2SC}/madgrav4/weakmodel_cmh"; FAM = ("sine-Gaussian", "noise burst", "down-chirp"); SN = (("SNR 8-9", (8, 9)), ("SNR 10-12", (10, 11, 12)), ("SNR 14-17", (14, 17))) + ((("SNR 20-40", (20, 25, 30, 40)),) if LOUD else ())
def w(s=""): L.append(s); print(s, flush=True)
def best(row, good, sc, n):
    """index of the best good seed per injection (-1 = none) and its score"""
    i = np.where(good)[0]; o = i[np.argsort(sc[i])]; b = np.full(n, -1, np.int64); b[row[o]] = o; s = np.full(n, -np.inf); s[b >= 0] = sc[b[b >= 0]]; return b, s
BANK = f"{CL.M2SC}/handbank/bosonstar"; SIMN = {os.path.basename(f)[:-4] + ".npz": np.array([r["sim_name"] for r in csv.DictReader(open(f, newline=""))]) for f in glob.glob(f"{BANK}/*.csv")}
def sims(run):
    out = []; R = f"{CL.ROOT}/{run}/bs_inj"
    for g in sorted(glob.glob(f"{R}/chunk_*.npz")):
        c = int(os.path.basename(g)[6:11])
        if not os.path.exists(f"{R}/feats_{c:05d}.npz"): continue
        z = np.load(g, allow_pickle=True); out.append(np.array([SIMN[os.path.basename(str(a))][int(b)] for a, b in zip(z["inj_file"], z["inj_frow"])]))
    return np.concatenate(out)
X = []; lab = []; snr = []; st = []; rn = []; mtt = []; nam = []; CX = []; CM = []
for ri, r in enumerate(RUNS):
    D2 = f"{CL.ROOT}/{r}/{BASE}_d2"; P = np.load(f"{D2}/inj.npz"); I = np.load(f"{D2}/injtab.npz"); M = np.load(f"{D2}/inj_maps.npy", mmap_mode="r"); c = np.load(f"{CL.ROOT}/{r}/{STAT}_d2/cnn_scores.npz")["inj"].astype(float)
    assert len(c) == len(P["row"]); b, s = best(P["row"], P["mok"].astype(bool) & P["clus"].astype(bool), c, len(I["gps"])); kind = np.load(f"{KD}/kind_{r}.npy"); assert len(kind) == len(I["gps"])
    f = CL.fold_of(I["gps"]); found = I["ctx"].astype(bool) & (s > THR[r]); bn = I["bank"] != 2; mt = I["mtot"]
    lb = np.full(len(s), "", dtype="U48"); lb[bn & (f != 0)] = "train"; lb[bn & (f == 0) & (mt >= 60) & (mt < 250)] = "ref"; lb[bn & (f == 0) & (mt < 60)] = "binaries 0-60 Msun"; lb[bn & (f == 0) & (mt >= 250) & (mt < 400)] = "binaries 250-400 Msun"; lb[bn & (f == 0) & (mt >= 400)] = "binaries above 400 Msun"
    for k, fn in enumerate(FAM): lb[kind == k] = fn
    i = np.where(found & (lb != ""))[0]
    if A.smoke: i = i[::20]
    X.append(np.asarray(M[np.sort(b[i])])); o = np.argsort(b[i]); i = i[o]; lab.append(lb[i]); snr.append(I["snr"][i]); st.append(s[i]); rn.append(np.full(len(i), ri)); mtt.append(np.asarray(mt[i], float)); nam.append(np.full(len(i), "", dtype="U48"))
    if LOUD:
        D2 = f"{CL.ROOT}/{r}/{LOUD}_d2"; P = np.load(f"{D2}/inj.npz"); I = np.load(f"{D2}/injtab.npz"); M = np.load(f"{D2}/inj_maps.npy", mmap_mode="r"); c = np.load(f"{D2}/scores_{STAT}.npz")["C"].astype(float); assert len(c) == len(P["row"]) and (I["bank"] == 0).all()
        b, s = best(P["row"], P["mok"].astype(bool) & P["clus"].astype(bool), c, len(I["gps"])); f = CL.fold_of(I["gps"]); mt = I["mtot"]; lb = np.full(len(s), "train", dtype="U48"); lb[(f == 0) & (mt >= 60) & (mt < 250)] = "ref"; lb[(f == 0) & (mt < 60)] = "binaries 0-60 Msun"; lb[(f == 0) & (mt >= 250) & (mt < 400)] = "binaries 250-400 Msun"; lb[(f == 0) & (mt >= 400)] = "binaries above 400 Msun"
        i = np.where(I["ctx"].astype(bool) & (s > THR[r]))[0]
        if A.smoke: i = i[::20]
        o = np.argsort(b[i]); i = i[o]; X.append(np.asarray(M[b[i]])); lab.append(lb[i]); snr.append(I["snr"][i]); st.append(s[i]); rn.append(np.full(len(i), ri)); mtt.append(np.asarray(mt[i], float)); nam.append(np.full(len(i), "", dtype="U48"))
        print(f"[sigae] {r}: loud binaries found {len(i)}, of which training rows {int((lb[i] == 'train').sum())}", flush=True)
    D2 = f"{CL.ROOT}/{r}/{BSF}_d2"; P = np.load(f"{D2}/inj.npz"); I = np.load(f"{D2}/injtab.npz"); M = np.load(f"{D2}/inj_maps.npy", mmap_mode="r"); c = np.load(f"{D2}/scores_{STAT}.npz")["C"].astype(float); sm = sims(r); assert len(sm) == len(I["gps"])
    b, s = best(P["row"], P["mok"].astype(bool) & P["clus"].astype(bool), c, len(I["gps"])); i = np.where(I["ctx"].astype(bool) & (s > THR[r]))[0]; o = np.argsort(b[i]); i = i[o]
    X.append(np.asarray(M[b[i]])); lab.append(np.array(["boson star " + x for x in sm[i]], dtype="U48")); snr.append(I["snr"][i]); st.append(s[i]); rn.append(np.full(len(i), ri)); mtt.append(np.full(len(i), np.nan)); nam.append(np.full(len(i), "", dtype="U48"))
    S = np.load(f"{CL.ROOT}/{r}/{STAT}_d2/slide_scores.npz"); M = np.load(f"{CL.ROOT}/{r}/{BASE}_d2/slides_maps.npy", mmap_mode="r"); i = np.where(S["ok"] & (S["slide"] >= 1))[0]; i = np.sort(i[np.argsort(S["C"][i])[-(100 if A.smoke else 2000):]])
    X.append(np.asarray(M[i])); lab.append(np.full(len(i), "slide rows (top 2000)", dtype="U48")); snr.append(np.zeros(len(i))); st.append(S["C"][i].astype(float)); rn.append(np.full(len(i), ri)); mtt.append(np.full(len(i), np.nan)); nam.append(np.full(len(i), "", dtype="U48"))
    if A.cat:
        D2 = f"{CL.ROOT}/{r}/{STAT}_d2"; Z = np.load(f"{D2}/zl_scores.npz"); ZF = np.load(f"{D2}/zl.npz"); M = np.load(f"{D2}/zl_maps.npy", mmap_mode="r"); assert np.array_equal(Z["gps"], ZF["gps"]) and len(M) == len(Z["gps"])
        ok = Z["ok"].astype(bool) & ZF["mok"].astype(bool) & (Z["C"] > THR[r]); ii = []; evn = []
        for nm_, t in sorted(json.load(open(CL.EVJSON)).items(), key=lambda kv: kv[1]):
            j = np.where(ok & (np.abs(Z["gps"] - t) <= 1.0))[0]
            if len(j): ii.append(int(j[np.argmax(Z["C"][j])])); evn.append(nm_)
        ii = np.array(ii, int); CX.append(np.asarray(M[ii]) if len(ii) else np.zeros((0, 6, 48, 64), M.dtype)); CM.append((np.full(len(ii), "catalogue", dtype="U48"), np.zeros(len(ii)), Z["C"][ii].astype(float), np.full(len(ii), ri), np.full(len(ii), np.nan), np.array(evn, dtype="U48")))
        print(f"[sigae] {r}: catalogue events with a zero-lag row above the threshold: {len(ii)}", flush=True)
    print(f"[sigae] {r} loaded ({time.time() - T0:.0f} s)", flush=True)
X += CX
for a, b_, c_, d_, e_, f_ in CM: lab.append(a); snr.append(b_); st.append(c_); rn.append(d_); mtt.append(e_); nam.append(f_)
X = np.concatenate(X); lab = np.concatenate(lab); snr = np.concatenate(snr); st = np.concatenate(st); rn = np.concatenate(rn); mtt = np.concatenate(mtt); nam = np.concatenate(nam); tr = np.where(lab == "train")[0]; assert len(X) == len(lab) == len(mtt) == len(nam)
w(f"Signal autoencoder on the six coherent maps; fitted on found binary injections (statistic {STAT} above the run's 1 /yr threshold), days of folds 1-4, four runs: {len(tr)} maps. latent {A.latent}, {A.epochs} epochs, seeds {A.seeds}. Every row below is a FOUND row (same selection). Reference = found binaries of 60-250 Msun of fold 0 (no fit of the autoencoder has their days).")
w("rows per class: " + "; ".join(f"{c} {int((lab == c).sum())}" for c in sorted(set(lab)))); w()
class AE(nn.Module):
    def __init__(s, z):
        super().__init__(); cv = lambda i, o, st: [nn.Conv2d(i, o, 3, stride=st, padding=1), nn.BatchNorm2d(o), nn.ReLU()]
        s.e = nn.Sequential(*cv(6, 32, 1), *cv(32, 32, 2), *cv(32, 64, 2), *cv(64, 128, 2), nn.Flatten(), nn.Linear(128 * 6 * 8, z))
        up = lambda i, o: [nn.ConvTranspose2d(i, o, 4, stride=2, padding=1), nn.BatchNorm2d(o), nn.ReLU()]
        s.d = nn.Sequential(nn.Linear(z, 128 * 6 * 8), nn.ReLU(), nn.Unflatten(1, (128, 6, 8)), *up(128, 64), *up(64, 32), *up(32, 32), nn.Conv2d(32, 6, 3, padding=1))
    def forward(s, x): z = s.e(x); return s.d(z), z
def auc(a, b):
    """P(a > b) + P(a = b) / 2"""
    if len(a) == 0 or len(b) == 0: return float("nan")
    x = np.concatenate([a, b]); r = np.empty(len(x)); o = np.argsort(x, kind="stable"); r[o] = np.arange(1, len(x) + 1); xs = x[o]; _, inv, cnt = np.unique(xs, return_inverse=True, return_counts=True); cs = np.cumsum(cnt); rk = (cs - (cnt - 1) / 2.0)[inv]; r[o] = rk
    return float((r[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b)))
def evaluate(sc_):
    """per class and SNR group: (n, AUC against the reference of the same SNR group, per cent above the reference's 95th percentile)"""
    out = {}
    for c in sorted(set(lab)):
        if c in ("train", "ref"): continue
        for gl, sn in SN + (("all SNR", None),):
            mr = (lab == "ref") & (np.isin(snr, sn) if sn else True); mc = (lab == c) & ((np.isin(snr, sn) if sn else True) if not c.startswith(("slide", "catalogue")) else True)
            if c.startswith(("slide", "catalogue")) and sn: continue
            a = sc_[mc]; b = sc_[mr]; out[f"{c}|{gl}"] = (int(mc.sum()), auc(a, b), 100 * float((a > np.percentile(b, 95)).mean()) if len(a) and len(b) else float("nan"))
        bs = np.array([x.startswith("boson star") for x in lab])
    for gl, sn in SN + (("all SNR", None),):
        mr = (lab == "ref") & (np.isin(snr, sn) if sn else True); mc = bs & (np.isin(snr, sn) if sn else True); a = sc_[mc]; b = sc_[mr]; out[f"boson stars, all|{gl}"] = (int(mc.sum()), auc(a, b), 100 * float((a > np.percentile(b, 95)).mean()) if len(a) and len(b) else float("nan"))
    return out
RES = {}; KNN = []; MSE = []; SUF = ("_cat" if A.cat else "") + XT + ("_smoke" if A.smoke else ""); MD = f"{CL.M2SC}/madgrav4/sigae"; os.makedirs(MD, exist_ok=True)
RES["baseline: - statistic"] = [evaluate(-st)]; RES["baseline: - mean coherent maps"] = [evaluate(-X[:, [2, 5]].astype(np.float32).mean((1, 2, 3)))]; RES["baseline: map variance"] = [evaluate(X.astype(np.float32).var((1, 2, 3)))]
Xg = torch.from_numpy(X).to(dev); xv = X.astype(np.float32).var((1, 2, 3))
for seed in [int(x) for x in A.seeds.split(",")]:
    torch.manual_seed(seed); rg = np.random.default_rng(seed); m = AE(A.latent).to(dev); bs_ = 512; n = len(tr); steps = A.epochs * (n // bs_); opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps); trg = torch.from_numpy(tr).to(dev)
    for ep in range(A.epochs):
        m.train(); perm = torch.from_numpy(rg.permutation(n)).to(dev); tot = 0.0
        for i in range(n // bs_):
            x = Xg[trg[perm[i * bs_:(i + 1) * bs_]]].float()
            if rg.random() < 0.5: x = x[:, [1, 0, 2, 4, 3, 5]]
            opt.zero_grad(); y, _ = m(x); loss = ((y - x) ** 2).mean(); loss.backward(); opt.step(); sch.step(); tot += float(loss)
        if ep % 5 == 4 or ep == A.epochs - 1: print(f"[sigae] seed {seed} epoch {ep} loss {tot / (n // bs_):.5f} ({time.time() - T0:.0f} s)", flush=True)
    m.eval(); mse = np.zeros(len(X), np.float32); Z = np.zeros((len(X), A.latent), np.float32)
    with torch.no_grad():
        for a in range(0, len(X), 4096):
            x = Xg[a:a + 4096].float(); y, z = m(x); mse[a:a + 4096] = ((y - x) ** 2).mean((1, 2, 3)).cpu().numpy(); Z[a:a + 4096] = z.cpu().numpy()
        ref = torch.from_numpy(Z[rg.choice(tr, min(20000, len(tr)), replace=False)]).to(dev); knn = np.zeros(len(X), np.float32)
        for a in range(0, len(X), 4096): knn[a:a + 4096] = torch.cdist(torch.from_numpy(Z[a:a + 4096]).to(dev), ref).topk(11, largest=False).values[:, 1:].mean(1).cpu().numpy()
    KNN.append(knn); MSE.append(mse); torch.save({"state": m.state_dict(), "ref_latents": ref.cpu(), "latent": A.latent, "epochs": A.epochs}, f"{MD}/ae{SUF}_seed{seed}.pt")
    for nm, s_ in (("mse", mse), ("rel", mse / np.maximum(xv, 1e-9)), ("knn", knn)): RES.setdefault(f"autoencoder: {nm}", []).append(evaluate(s_))
    w(f"seed {seed}: mean reconstruction error training rows {mse[tr].mean():.5f}, reference {mse[lab == 'ref'].mean():.5f}, map variance of the reference {xv[lab == 'ref'].mean():.4f}")
keys = list(RES["baseline: - statistic"][0].keys()); cls = []; [cls.append(k.split("|")[0]) for k in keys if k.split("|")[0] not in cls]
for gl in [g for g, _ in SN] + ["all SNR"]:
    w(); w(f"== {gl}: AUC against the reference binaries (0.5 = as the reference; above = more anomalous) | per cent above the reference's 95th percentile (5 = as the reference). Autoencoder scores: mean over the seeds [smallest, largest].")
    for c in cls:
        k = f"{c}|{gl}"
        if k not in keys: continue
        row = f"   {c:44s} n {RES['baseline: - statistic'][0][k][0]:6d}"
        for nm, v in RES.items():
            a = np.array([x[k][1] for x in v]); p = np.array([x[k][2] for x in v]); row += f" | {nm.split(': ')[1]}: {np.nanmean(a):.3f}" + (f" [{np.nanmin(a):.3f}, {np.nanmax(a):.3f}]" if len(v) > 1 else "") + f", {np.nanmean(p):.1f} %"
        w(row)
np.savez(f"{RO}/sigae_rows{SUF}.npz", lab=lab, snr=snr, st=st, run=rn, mtot=mtt, name=nam, knn=np.array(KNN), mse=np.array(MSE), var=xv)
open(f"{RO}/SIGAE{SUF}.txt", "w").write("\n".join(L) + "\n"); json.dump({nm: v for nm, v in RES.items()}, open(f"{RO}/sigae{SUF}.json", "w"))
print(f"[sigae] done in {time.time() - T0:.0f} s", flush=True)
