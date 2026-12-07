"""pool.py -- the learned stages of the coherent branch, each fitted once on the runs together.

A tag (COHPOOL_TAG) names one fit. Under WORK/cohchan/<run> the tag owns <tag>/feats (columns of the scan rows), <tag>/injmaps,
sel_<tag>.npz and <tag>_d2; the models go to WORK/madgrav4/cohpool. The guards (NXE >= 8, fcen >= 24 Hz, episode veto,
|lratio| <= lr99) are those of coh_lib.guards, with lr99 read from WORK/cohchan/o4a/trees.joblib.

usage: pool.py <command> [--run R] [--task T] [--ntask N] [--fold K] [--epochs E]
  fit                       : stage-1 trees (gradient-boosted trees on the columns of coh_lib.X17) on the slide rows and injection seeds
                              of the runs in COHPOOL_TRAIN, five folds by UTC day. Prefilter threshold = the score exceeded by the pooled
                              slide rows at a fixed rate (rows per year of slide time): the rate of the O4a slide rows that pass the trees
                              of o4a/trees.joblib at coh_lib.PRE_THR, or the rate stored in trees_<COHPOOL_RATE_FROM>.joblib.
                              Reads <run>/<tag>/feats, <run>/<COHPOOL_INJ>/{feats,chunk}_<i>.npz, <run>/far/read_<run>_C.json (slide
                              time), o4a/trees.joblib. Writes trees_<tag>.joblib and <run>/sel_<tag>.npz. Slide quantities only.
  injmaps --run R --task T --ntask N : maps of the injection seeds of R that pass the guards and the prefilter of trees_<tag>.joblib
                              -> <R>/<tag>/injmaps/maps_<i>.npz. Chunk list: WORK/nettrig/lt_<R>/chunks.json if present, else
                              <R>/chunks.json; the data are read through coh_feats.py / coh_inject.py.
  collectinj --run R        : <R>/<tag>/injmaps + columns -> <R>/<tag>_d2/inj.npz, inj_maps.npy, injtab.npz
  train --fold K            : the CNN of coh_cnn.py (--epochs, default 10) on the slide rows and injection seeds of the runs in
                              COHPOOL_TRAIN, rows of day-fold K left out; scores the fold-K rows of every run (slides, injections,
                              zero lag). Reads <R>/<tag>_d2/{slides,inj,zl}.npz, {slides,inj,zl}_maps.npy, injtab.npz.
                              Writes cnn_<tag>_fold<K>.pt and <R>/<tag>_d2/cnn_scores_fold<K>.npz
  merge                     : folds summed -> <R>/<tag>_d2/cnn_scores.npz
Environment (default): COHPOOL_TAG (p4); COHPOOL_TRAIN (the four runs); COHPOOL_SEED (0); COHPOOL_INJ (inj: directory of the injection
pass under <run>); COHPOOL_RATE_FROM (unset); COHPOOL_NOCAT=1: no catalogue exclusion of the slide rows in fit. For train only:
COHPOOL_DROP_BANK (bank indices left out); COHPOOL_BANK_FRAC ("bank:fraction,...": random subset of the injections per bank) and
COHPOOL_BANK_MASS ("lo:hi:fraction+...": fraction of bank 0 by total mass), drawn with COHPOOL_DRAW; COHPOOL_DROP_KIND (burst family
left out, read from COHPOOL_KIND_DIR/kind_<run>.npy); COHPOOL_XNEG / COHPOOL_XPOS (tags whose <tag>_d2 injection rows are added as
negatives, with total weight COHPOOL_XNEG_W times the slide rows, or as positives); COHPOOL_XPOS_DROP (classes of the extra positives
left out, column kind of WORK/madgrav4/glitchfit/cols_<run>_<tag>_inj.npz); COHPOOL_BIN_SHARE (share of the positive weight given to
the binaries).
No zero-lag row is printed by any command."""
import settings as _S
import os, sys, glob, json, time, argparse, numpy as np
import coh_lib as CL
RUNS = ("o3a", "o3b", "o4a", "o4b"); TAG = os.environ.get("COHPOOL_TAG", "p4"); TRAIN = tuple(os.environ.get("COHPOOL_TRAIN", ",".join(RUNS)).split(",")); SEED = int(os.environ.get("COHPOOL_SEED", "0")); INJ = os.environ.get("COHPOOL_INJ", "inj"); RATE_FROM = os.environ.get("COHPOOL_RATE_FROM", "")
OUT = f"{CL.M2SC}/madgrav4/cohpool"; os.makedirs(OUT, exist_ok=True); T0 = time.time()
DROPK = int(os.environ.get("COHPOOL_DROP_KIND", "-1")); KDIR = os.environ.get("COHPOOL_KIND_DIR", f"{CL.M2SC}/madgrav4/weakmodel")
DROP = [int(x) for x in os.environ.get("COHPOOL_DROP_BANK", "").split(",") if x]
XNEG = os.environ.get("COHPOOL_XNEG", ""); XPOS = os.environ.get("COHPOOL_XPOS", ""); XNW = float(os.environ.get("COHPOOL_XNEG_W", "1"))
DRAW = int(os.environ.get("COHPOOL_DRAW", "20261203"))
BFRAC = {int(a.split(":")[0]): float(a.split(":")[1]) for a in os.environ.get("COHPOOL_BANK_FRAC", "").split(",") if a}; XDROP = [x for x in os.environ.get("COHPOOL_XPOS_DROP", "").split(",") if x]; GFC = f"{CL.M2SC}/madgrav4/glitchfit"; BSH = float(os.environ.get("COHPOOL_BIN_SHARE", "0"))
BMASS = [tuple(float(x) for x in a.split(":")) for a in os.environ.get("COHPOOL_BANK_MASS", "").split("+") if a]
def pkeep(bank, mtot):
    p = np.array([BFRAC.get(int(b), 1.0) for b in bank])
    if BMASS: p = np.where(np.asarray(bank) == 0, np.minimum(sum(f * ((mtot >= lo) & (mtot <= hi)) for lo, hi, f in BMASS), 1.0), p)
    return p
ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--run", default=""); ap.add_argument("--task", type=int, default=0); ap.add_argument("--ntask", type=int, default=1); ap.add_argument("--fold", type=int, default=0); ap.add_argument("--epochs", type=int, default=10)
def say(s): print(s, flush=True)
def Tbg(run): return float(json.load(open(f"{CL.ROOT}/{run}/far/read_{run}_C.json"))["Tbg_yr"])
def load_inj(run):
    """columns of the injection seeds of a run with the clustering flag of their injection."""
    R = f"{CL.ROOT}/{run}/{INJ}"; out = {k: [] for k in CL.COL + ("inj", "file", "frow", "clus")}
    for f in sorted(glob.glob(f"{R}/feats_*.npz")):
        z = np.load(f, allow_pickle=True)
        if "rho" not in z.files or len(z["rho"]) == 0: continue
        c = int(os.path.basename(f).split("_")[1][:5]); n = len(z["rho"]); cl = np.asarray(np.load(f"{R}/chunk_{c:05d}.npz", allow_pickle=True)["inj_trig_clustered"]).astype(bool)
        for k in CL.COL + ("inj",): out[k].append(np.asarray(z[k]))
        out["file"].append(np.full(n, c)); out["frow"].append(np.arange(n)); out["clus"].append(cl[np.asarray(z["inj"]).astype(int)])
    return {k: np.concatenate(v) for k, v in out.items()}

if __name__ == "__main__":
    A = ap.parse_args()
    if A.cmd == "fit":
        import joblib
        from sklearn.ensemble import HistGradientBoostingClassifier
        J4 = joblib.load(f"{CL.ROOT}/o4a/trees.joblib"); lr99 = J4["lr99"]; NOCAT = os.environ.get("COHPOOL_NOCAT", "0") == "1"; EV = None if NOCAT else CL.catalogue(); S = {}; P = {}
        say(f"[fit] catalogue exclusion of the slide rows: {'OFF (COHPOOL_NOCAT=1)' if NOCAT else 'on'}")
        for r in RUNS:
            D = CL.load_dir(f"{CL.ROOT}/{r}/{TAG}/feats"); g = CL.guards(D, lr99, EV); S[r] = (D, g); Pi = load_inj(r); gp = CL.guards(Pi, lr99, inj=True) & Pi["clus"]; P[r] = (Pi, gp)
            sl = D["slide"] >= 1; say(f"[fit] {r}: slide rows {int(sl.sum())} on {len(np.unique(D['slide'][sl]))} slides, guarded {int((g & sl).sum())}; injection seeds {len(gp)}, guarded and clustered {int(gp.sum())} ({time.time()-T0:.0f} s)")
        D, g = S["o4a"]; sl = D["slide"] >= 1; t4 = CL.tree_score(D, J4["models"], g); n4 = int((g & sl & (t4 > CL.PRE_THR)).sum()); rate = n4 / Tbg("o4a")
        if RATE_FROM: rate = float(joblib.load(f"{OUT}/trees_{RATE_FROM}.joblib")["rate"]); say(f"[fit] prefilter rate taken from trees_{RATE_FROM}.joblib (COHPOOL_RATE_FROM): {rate:.0f} rows per year of slide time; this tag's O4a rows under the O4a trees would give {n4 / Tbg('o4a'):.0f}")
        say(f"[fit] check: O4a slide rows passing the O4a trees at {CL.PRE_THR}: {n4}; rate {rate:.0f} rows per year of slide time")
        say(f"[fit] tag {TAG}: trees fitted on {TRAIN}, COHPOOL_SEED={SEED}"); XS = np.concatenate([CL.X17(S[r][0])[S[r][1] & (S[r][0]["slide"] >= 1)] for r in TRAIN]); fS = np.concatenate([CL.fold_of(S[r][0]["gps"])[S[r][1] & (S[r][0]["slide"] >= 1)] for r in TRAIN])
        XP = np.concatenate([CL.X17(P[r][0])[P[r][1]] for r in TRAIN]); fP = np.concatenate([CL.fold_of(P[r][0]["gps"])[P[r][1]] for r in TRAIN]); rg = np.random.default_rng(SEED); models = []
        for k in range(CL.NFOLD):
            a = np.where(fS != k)[0]; a = rg.choice(a, min(400000 * len(TRAIN), len(a)), replace=False); b = np.where(fP != k)[0]
            m = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.06, max_leaf_nodes=31, min_samples_leaf=50, l2_regularization=1.0, early_stopping=True, validation_fraction=0.15, class_weight="balanced", random_state=k + 1000 * SEED)
            m.fit(np.vstack([XS[a], XP[b]]), np.concatenate([np.zeros(len(a)), np.ones(len(b))])); models.append(m); say(f"[fit] trees fold {k}: train {len(a)} slide rows + {len(b)} injection seeds, {m.n_iter_} iterations ({time.time()-T0:.0f} s)")
        del XS, XP; t = {}; allsl = []
        for r in RUNS:
            D, g = S[r]; t[r] = CL.tree_score(D, models, g)
            if r in TRAIN: allsl.append(t[r][g & (D["slide"] >= 1)])
        allsl = np.sort(np.concatenate(allsl))[::-1]; Tp = sum(Tbg(r) for r in TRAIN); K = int(round(rate * Tp)); thr = float(allsl[K]); say(f"[fit] pooled slide time {Tp:.2f} yr; prefilter = score exceeded by {K} pooled slide rows: {thr:.4f}")
        joblib.dump(dict(models=models, feat=CL.FEAT, lr99=lr99, pre_thr=thr, rate=rate), f"{OUT}/trees_{TAG}.joblib")
        for r in RUNS:
            D, g = S[r]; keep = g & (t[r] > thr); sl = D["slide"] >= 1; told = CL.tree_score(D, J4["models"], g); old = g & (told > CL.PRE_THR)
            np.savez(f"{CL.ROOT}/{r}/sel_{TAG}.npz", chunk=D["file"][keep], frow=D["frow"][keep], slide=D["slide"][keep], gps=D["gps"][keep], gps_L=D["gps_L"][keep], tree=t[r][keep], lr99=lr99, pre_thr=thr)
            Pi, gp = P[r]; tp = CL.tree_score(Pi, models, gp); tpo = CL.tree_score(Pi, J4["models"], gp)
            say(f"[fit] {r}: slide survivors {int((keep & sl).sum())} ({(keep & sl).sum()/Tbg(r):.0f} per yr; under the O4a trees {int((old & sl).sum())}, common {int((keep & old & sl).sum())}); injection seeds passing {int((gp & (tp > thr)).sum())} of {int(gp.sum())} ({100*(tp[gp] > thr).mean():.1f} %; O4a trees {100*(tpo[gp] > CL.PRE_THR).mean():.1f} %)")
        say(f"[fit] done in {time.time()-T0:.0f} s")

    elif A.cmd == "injmaps":
        import joblib, coh_maps as cm, coh_feats as cf, coh_inject as ci
        run = A.run; RR = f"{CL.ROOT}/{run}"; NT = f"{CL.M2SC}/nettrig/lt_{run}" if os.path.exists(f"{CL.M2SC}/nettrig/lt_{run}/chunks.json") else RR
        L = [tuple(c) for c in json.load(open(f"{NT}/chunks.json"))["chunks"]]; J = joblib.load(f"{OUT}/trees_{TAG}.joblib"); cat = ci.catalogue(); out = f"{RR}/{TAG}/injmaps"; os.makedirs(out, exist_ok=True); nrow = nch = 0
        for c in L:
            idx = c[0]; f = f"{out}/maps_{idx:05d}.npz"; ff = f"{RR}/{INJ}/feats_{idx:05d}.npz"
            if idx % A.ntask != A.task or cm.done(f) or not os.path.exists(ff): continue
            z = np.load(ff, allow_pickle=True); D = {k: np.asarray(z[k]) for k in CL.COL}
            if len(D["rho"]) == 0: continue
            g = CL.guards(D, J["lr99"], inj=True); t = CL.tree_score(D, J["models"], g); frow = np.where(g & (t > J["pre_thr"]))[0]
            if len(frow) == 0: continue
            T, start, W = ci.draw(run, c, cat)
            with ci.patched(c, start, W): yH, yL = cf.whitened(c)
            XA, XB, ok = cm.cuts_for(cf, yH, yL, z["tH"][frow], z["tL"][frow], c[4]); del yH, yL
            maps, cols = cm.compute(XA[ok], XB[ok]); cm.save(f, frow, ok, maps, cols, dict(inj=np.asarray(z["inj"])[frow], gps=D["gps"][frow], tree=t[frow])); nrow += len(frow); nch += 1
            if nch % 20 == 0: say(f"[injmaps] {nch} chunks {nrow} rows {time.time()-T0:.0f} s")
        say(f"[injmaps] {run} task {A.task}/{A.ntask} done: {nch} chunks, {nrow} rows, {time.time()-T0:.0f} s")

    elif A.cmd == "collectinj":
        from coh_maps import SCOLS
        run = A.run; R = f"{CL.ROOT}/{run}"; D2 = f"{R}/{TAG}_d2"; os.makedirs(D2, exist_ok=True); S = {k: [] for k in CL.COL + SCOLS + ("inj", "tree", "fidx", "frow", "mok")}; M = []
        for f in sorted(glob.glob(f"{R}/{TAG}/injmaps/maps_*.npz")):
            z = np.load(f, allow_pickle=True); idx = int(os.path.basename(f).split("_")[1][:5]); fr = z["frow"]; ft = np.load(f"{R}/{INJ}/feats_{idx:05d}.npz", allow_pickle=True)
            for k in CL.COL: S[k].append(np.asarray(ft[k])[fr])
            for k in SCOLS + ("inj", "tree"): S[k].append(np.asarray(z[k]))
            S["fidx"].append(np.full(len(fr), idx)); S["frow"].append(fr); S["mok"].append(z["mok"]); M.append(z["maps"])
        P = {k: np.concatenate(v) for k, v in S.items()}; M = np.concatenate(M); I = {k: [] for k in ("gps", "bank", "mtot", "snr", "ctx", "chunk", "idx", "clus")}
        for f in sorted(glob.glob(f"{R}/{INJ}/chunk_*.npz")):
            c = int(os.path.basename(f)[6:11])
            if not os.path.exists(f"{R}/{INJ}/feats_{c:05d}.npz"): continue
            z = np.load(f, allow_pickle=True); n = len(z["inj_gps"])
            for k, kk in (("gps", "inj_gps"), ("bank", "inj_bank"), ("mtot", "inj_mtot"), ("snr", "inj_snr"), ("ctx", "inj_ctx_ok"), ("clus", "inj_trig_clustered")): I[k].append(np.asarray(z[kk]))
            I["chunk"].append(np.full(n, c)); I["idx"].append(np.arange(n))
        I = {k: np.concatenate(v) for k, v in I.items()}; key = {(int(c), int(i)): n for n, (c, i) in enumerate(zip(I["chunk"], I["idx"]))}
        P["row"] = np.array([key[(int(c), int(i))] for c, i in zip(P["fidx"], P["inj"])]); P["clus"] = I["clus"][P["row"]]
        np.savez(f"{D2}/inj.npz", **P); np.save(f"{D2}/inj_maps.npy", M); np.savez(f"{D2}/injtab.npz", **I)
        say(f"[collectinj] {run}: {len(I['gps'])} injections in {len(np.unique(I['chunk']))} chunks; seeds with maps {len(P['row'])} ({int(P['mok'].sum())} ok, clustered {int(P['clus'].sum())}); maps {M.shape} {M.dtype}")

    elif A.cmd == "train":
        import torch, torch.nn as nn
        from coh_cnn import Net, score
        dev = "cuda" if torch.cuda.is_available() else "cpu"; k = A.fold; neg = []; pos = []; msg = []; H = {}; xneg = []; pbin = []
        for r in RUNS:
            D2 = f"{CL.ROOT}/{r}/{TAG}_d2"; S = np.load(f"{D2}/slides.npz"); P = np.load(f"{D2}/inj.npz"); Z = np.load(f"{D2}/zl.npz")
            MS = np.load(f"{D2}/slides_maps.npy", mmap_mode="r"); MP = np.load(f"{D2}/inj_maps.npy", mmap_mode="r"); MZ = np.load(f"{D2}/zl_maps.npy", mmap_mode="r")
            gS = S["mok"].astype(bool); gP = P["mok"].astype(bool) & P["clus"].astype(bool); fS = CL.fold_of(S["gps"]); fP = CL.fold_of(P["gps"]); fZ = CL.fold_of(Z["gps"]); H[r] = (D2, gS, gP, fS, fP, fZ, MS, MP, MZ)
            if r not in TRAIN: continue
            a = np.where(gS & (fS != k))[0]; b = np.where(gP & (fP != k))[0]
            if DROP: bk = np.load(f"{D2}/injtab.npz")["bank"][P["row"]]; nb = len(b); b = b[~np.isin(bk[b], DROP)]; msg.append(f"[{r}: {nb - len(b)} seeds of bank {DROP} left out of the fit]")
            if BFRAC: IT = np.load(f"{D2}/injtab.npz"); u = np.random.default_rng([DRAW, RUNS.index(r)]).random(len(IT["gps"]))[P["row"]]; bk = IT["bank"][P["row"]]; nb = len(b); b = b[u[b] < pkeep(bk[b], IT["mtot"][P["row"]][b])]; msg.append(f"[{r}: COHPOOL_BANK_FRAC {BFRAC} mass {BMASS} draw {DRAW}: {len(b)} of {nb} seeds kept, by bank " + ", ".join(f"{q}: {int((bk[b] == q).sum())}" for q in np.unique(bk)) + "]")
            if DROPK >= 0: assert len(np.load(f"{KDIR}/kind_{r}.npy")) == len(np.load(f"{D2}/injtab.npz")["gps"]), "kind_<run>.npy of COHPOOL_KIND_DIR does not match the injection table of this tag"
            if DROPK >= 0: kd = np.load(f"{KDIR}/kind_{r}.npy")[P["row"]]; nb = len(b); b = b[kd[b] != DROPK]; msg.append(f"[{r}: {nb - len(b)} seeds of burst family {DROPK} left out of the fit]")
            neg.append(np.asarray(MS[a])); pos.append(np.asarray(MP[b])); msg.append(f"{r} {len(a)} + {len(b)}")
            if BSH: pbin.append(np.load(f"{D2}/injtab.npz")["bank"][P["row"]][b] != 2)
            for xt, dst, nm in ((XNEG, xneg, "extra negatives"), (XPOS, pos, "extra positives")):
                if not xt: continue
                Q = np.load(f"{CL.ROOT}/{r}/{xt}_d2/inj.npz"); MQ = np.load(f"{CL.ROOT}/{r}/{xt}_d2/inj_maps.npy", mmap_mode="r"); q = np.where(Q["mok"].astype(bool) & Q["clus"].astype(bool) & (CL.fold_of(Q["gps"]) != k))[0]
                if XDROP and dst is pos: kq = np.load(f"{GFC}/cols_{r}_{xt}_inj.npz")["kind"]; assert len(kq) == len(np.load(f"{CL.ROOT}/{r}/{xt}_d2/injtab.npz")["gps"]); nq = len(q); q = q[~np.isin(kq[Q["row"]][q], XDROP)]; msg.append(f"[{r}: {nq - len(q)} rows of the classes {XDROP} left out]")
                dst.append(np.asarray(MQ[q])); msg.append(f"[{r}: {len(q)} {nm} from {xt}]")
                if BSH and dst is pos: pbin.append(np.zeros(len(q), bool))
        nx = sum(len(x) for x in xneg); nn_, np_ = sum(len(x) for x in neg), sum(len(x) for x in pos); say(f"[train] fold {k} device {dev} | slide rows + injection seeds: " + "; ".join(msg) + f" | total {nn_} + {np_}")
        torch.manual_seed(k + 1000 * SEED); rg = np.random.default_rng(k + 1000 * SEED)
        Xtr = torch.cat([torch.from_numpy(x) for x in neg + xneg + pos]).to(dev); del neg, pos, xneg; ytr = torch.cat([torch.zeros(nn_ + nx), torch.ones(np_)]).to(dev); n = len(ytr); pw = torch.tensor(nn_ / max(np_, 1), device=dev)
        if nx: wtr = torch.cat([torch.ones(nn_), torch.full((nx,), XNW * nn_ / nx), torch.full((np_,), nn_ / max(np_, 1))]).to(dev); lossx = nn.BCEWithLogitsLoss(reduction="none"); say(f"[train] fold {k}: {nx} extra negatives, weight {XNW * nn_ / nx:.4f} each (together {XNW:g} x the {nn_} slide rows); positive weight {nn_ / max(np_, 1):.4f} as without them")
        if BSH:
            assert not nx; pb = np.concatenate(pbin); assert len(pb) == np_ and 0 < pb.sum() < np_; nb_ = int(pb.sum()); wp = np.where(pb, BSH * nn_ / nb_, (1 - BSH) * nn_ / (np_ - nb_)); wtr = torch.cat([torch.ones(nn_), torch.from_numpy(wp).float()]).to(dev); lossx = nn.BCEWithLogitsLoss(reduction="none")
            say(f"[train] fold {k}: COHPOOL_BIN_SHARE {BSH:g}: {nb_} binaries of {np_} positives ({100 * nb_ / np_:.1f} %), weight {BSH * nn_ / nb_:.4f} each; other positives {(1 - BSH) * nn_ / (np_ - nb_):.4f} each (uniform would be {nn_ / np_:.4f})")
        m = Net().to(dev); bs = 512; steps = max(2, A.epochs * (n // bs)); opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=1e-2); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps); lossf = nn.BCEWithLogitsLoss(pos_weight=pw)
        for ep in range(A.epochs):
            m.train(); perm = torch.from_numpy(rg.permutation(n)).to(dev); tot = 0.0
            for i in range(n // bs):
                j = perm[i * bs:(i + 1) * bs]; x = Xtr[j].float(); y = ytr[j]
                if rg.random() < 0.5: x = x[:, [1, 0, 2, 4, 3, 5]]
                opt.zero_grad(); loss = (lossx(m(x), y) * wtr[j]).mean() if (nx or BSH) else lossf(m(x), y); loss.backward(); opt.step(); sch.step(); tot += float(loss)
            say(f"[train] fold {k} epoch {ep} loss {tot / (n // bs):.4f} ({time.time()-T0:.0f} s)")
        torch.save(m.state_dict(), f"{OUT}/cnn_{TAG}_fold{k}.pt"); del Xtr
        for r in RUNS:
            D2, gS, gP, fS, fP, fZ, MS, MP, MZ = H[r]; cS = np.zeros(len(gS), np.float32); cP = np.zeros(len(gP), np.float32); cZ = np.zeros(len(fZ), np.float32)
            for g, f, M, c in ((gS, fS, MS, cS), (gP, fP, MP, cP), (np.ones(len(fZ), bool), fZ, MZ, cZ)):
                i = np.where(g & (f == k))[0]
                if len(i): c[i] = score(m, M, i, dev)
            np.savez(f"{D2}/cnn_scores_fold{k}.npz", slides=cS, inj=cP, zl=cZ)
            a = gS & (fS == k); b = gP & (fP == k); say(f"[train] fold {k} {r}: held-out median score slides {np.median(cS[a]) if a.any() else np.nan:.2f} (n {int(a.sum())}), injections {np.median(cP[b]) if b.any() else np.nan:.2f} (n {int(b.sum())})")
        say(f"[train] fold {k} done in {time.time()-T0:.0f} s")

    elif A.cmd == "merge":
        for r in RUNS:
            D2 = f"{CL.ROOT}/{r}/{TAG}_d2"; z = [np.load(f"{D2}/cnn_scores_fold{k}.npz") for k in range(CL.NFOLD)]; np.savez(f"{D2}/cnn_scores.npz", **{n: sum(x[n] for x in z) for n in ("slides", "inj", "zl")}); say(f"[merge] {r}: 5 folds merged")
    else: sys.exit(f"unknown command {A.cmd}")
