"""Convolutional classifier on the 6 coherent time-frequency maps of a row (stage 2 of the coherent channel), in 5 folds by UTC day.

Negatives: slide rows (slides >= 1) that passed stage 1; positives: injection seeds that passed stage 1 and the clustering. A row is
scored by the model that did not see its day, as the mean over the exchange of the H1 and L1 channels; slide 0 is scored by the same rule
and written, not printed. Uses a GPU when one is available.

Usage: coh_cnn.py [--run o4a] [--epochs 12] [--fold K] [--rescore] | --merge | --score-only DIR
  (default)         train the 5 folds and score: reads <WORK>/cohchan/<run>/d2/{slides,inj,zl}.npz and {slides,inj,zl}_maps.npy,
                    writes d2/cnn_fold<k>.pt and d2/cnn_scores.npz (arrays slides, inj, zl)
  --fold K          fold K only; the scores go to d2/cnn_scores_fold<K>.npz
  --rescore         load the saved fold models instead of training
  --merge           add the per-fold score files into d2/cnn_scores.npz
  --score-only DIR  score DIR/slides.npz and DIR/zl.npz (with DIR/<name>_maps.npy) with the models of <WORK>/cohchan/o4a/d2;
                    writes DIR/cnn_scores.npz"""
import os, sys, time, argparse, numpy as np, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import coh_lib as CL

class Net(nn.Module):
    def __init__(s, c=(32, 48, 64, 96)):
        super().__init__(); L = []; i = 6
        for o in c: L += [nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2)]; i = o
        s.f = nn.Sequential(*L); s.h = nn.Sequential(nn.Linear(2 * i, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 1))
    def forward(s, x):
        y = s.f(x); return s.h(torch.cat([y.mean((2, 3)), y.amax((2, 3))], 1)).squeeze(1)

def score(model, M, idx, dev, bs=2048):
    model.eval(); out = np.zeros(len(idx), np.float32)
    with torch.no_grad():
        for a in range(0, len(idx), bs):
            j = idx[a:a + bs]; x = torch.from_numpy(M[j].astype(np.float32)).to(dev)
            y = 0.5 * (model(x) + model(x[:, [1, 0, 2, 4, 3, 5]])); out[a:a + len(j)] = y.float().cpu().numpy()
    return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--run", default="o4a"); ap.add_argument("--epochs", type=int, default=12); ap.add_argument("--score-only", default=""); ap.add_argument("--fold", type=int, default=-1); ap.add_argument("--merge", action="store_true"); ap.add_argument("--rescore", action="store_true", help="load the saved fold model instead of training"); A = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"; D2 = f"{CL.ROOT}/{A.run}/d2"; MD = f"{CL.ROOT}/o4a/d2"; T0 = time.time(); print(f"[cnn] device {dev}", flush=True)
    if A.score_only:
        d = A.score_only; out = {}
        for nm in ("slides", "zl"):
            if not os.path.exists(f"{d}/{nm}.npz"): continue
            z = np.load(f"{d}/{nm}.npz")
            if len(z["gps"]) == 0: out[nm] = np.zeros(0, np.float32); continue
            M = np.load(f"{d}/{nm}_maps.npy", mmap_mode="r"); f = CL.fold_of(z["gps"]); s = np.zeros(len(f), np.float32)
            for k in range(CL.NFOLD):
                m = Net().to(dev); m.load_state_dict(torch.load(f"{MD}/cnn_fold{k}.pt", map_location=dev)); i = np.where(f == k)[0]
                if len(i): s[i] = score(m, M, i, dev)
            out[nm] = s
        np.savez(f"{d}/cnn_scores.npz", **out); print(f"[cnn] scored {[(k, len(v)) for k, v in out.items()]} in {time.time()-T0:.0f} s", flush=True); sys.exit(0)
    if A.merge:
        z = [np.load(f"{D2}/cnn_scores_fold{k}.npz") for k in range(CL.NFOLD)]; np.savez(f"{D2}/cnn_scores.npz", **{n: sum(x[n] for x in z) for n in ("slides", "inj", "zl")}); print("[cnn] merged 5 folds", flush=True); sys.exit(0)
    S = np.load(f"{D2}/slides.npz"); P = np.load(f"{D2}/inj.npz"); Z = np.load(f"{D2}/zl.npz")
    MS = np.load(f"{D2}/slides_maps.npy"); MP = np.load(f"{D2}/inj_maps.npy"); MZ = np.load(f"{D2}/zl_maps.npy", mmap_mode="r")
    gS = S["mok"].astype(bool); gP = P["mok"].astype(bool) & P["clus"].astype(bool); fS = CL.fold_of(S["gps"]); fP = CL.fold_of(P["gps"]); fZ = CL.fold_of(Z["gps"])
    cS = np.zeros(len(gS), np.float32); cP = np.zeros(len(gP), np.float32); cZ = np.zeros(len(fZ), np.float32)
    for k in (range(CL.NFOLD) if A.fold < 0 else [A.fold]):
        torch.manual_seed(k); rg = np.random.default_rng(k); a = np.where(gS & (fS != k))[0]; b = np.where(gP & (fP != k))[0]
        Xtr = torch.from_numpy(np.concatenate([MS[a][:1], MP[b][:1]]) if A.rescore else np.concatenate([MS[a], MP[b]])).to(dev); ytr = torch.cat([torch.zeros(len(a)), torch.ones(len(b))]).to(dev); n = len(ytr); pw = torch.tensor(len(a) / max(len(b), 1), device=dev)
        m = Net().to(dev); bs = 512; steps = max(2, A.epochs * (n // bs)); opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=1e-2); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
        lossf = nn.BCEWithLogitsLoss(pos_weight=pw); it = 0
        if A.rescore: m.load_state_dict(torch.load(f"{D2}/cnn_fold{k}.pt", map_location=dev))
        for ep in range(0 if A.rescore else A.epochs):
            m.train(); perm = torch.from_numpy(rg.permutation(n)).to(dev); tot = 0.0
            for i in range(n // bs):
                j = perm[i * bs:(i + 1) * bs]; x = Xtr[j].float(); y = ytr[j]
                if rg.random() < 0.5: x = x[:, [1, 0, 2, 4, 3, 5]]
                opt.zero_grad(); loss = lossf(m(x), y); loss.backward(); opt.step(); sch.step(); tot += float(loss)
            print(f"[cnn] fold {k} epoch {ep} loss {tot / (n // bs):.4f} ({time.time()-T0:.0f} s)", flush=True)
        if not A.rescore: torch.save(m.state_dict(), f"{D2}/cnn_fold{k}.pt")
        del Xtr
        for g, f, M, c in ((gS, fS, MS, cS), (gP, fP, MP, cP), (np.ones(len(fZ), bool), fZ, MZ, cZ)):
            i = np.where(g & (f == k))[0]
            if len(i): c[i] = score(m, M, i, dev)
        print(f"[cnn] fold {k}: train {len(a)} slide rows + {len(b)} injection seeds; held-out median score slides {np.median(cS[gS & (fS == k)]):.2f}, injections {np.median(cP[gP & (fP == k)]):.2f}", flush=True)
    np.savez(f"{D2}/cnn_scores.npz" if A.fold < 0 else f"{D2}/cnn_scores_fold{A.fold}.npz", slides=cS, inj=cP, zl=cZ); print(f"[cnn] done in {time.time()-T0:.0f} s", flush=True)
