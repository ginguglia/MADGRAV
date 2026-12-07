#!/usr/bin/env python
"""subnet_cut.py -- seed rate of the NXE scan as a function of the subnet fraction set in the scan itself.

The scan keeps the best cluster among those that pass the subnet condition, so the fraction has to be set before that choice: a cut
applied to the rows of a scan without the condition does not reproduce it. Also provides manifest(run), orig(run) and sample(run)
(chunk list, directory of the stored scan, sampled chunks) to sym_scan.py and cmx_scan.py.
usage: subnet_cut.py scan --run R [--task T --ntask N] [--subnet 0.10] [--nproc 12] | subnet_cut.py read [--subnet 0.10]
  scan : nxe_scan.scan_chunk with the subnet fraction --subnet (above 0, below 0.5, not 0.20) on a sample of chunks (one in 40,
         index % 40 == 7), zero lag + the 30 slides -> WORK/cohchan/zzsubnet<NN>/<run>/chunk_<i>.npz (NN = 100 x fraction)
  read : slide rows per year of slide time against the stored scan (fraction 0.20) -> CODE/SUBNET_CUT<NN>.txt
Reads  WORK/cohchan/<run>/chunks.json, else WORK/nettrig/lt_<run>/chunks.json; the stored scan in WORK/cohchan/<run>/scan/chunks, else
       WORK/nettrig/lt_<run>/chunks; for read, if present, WORK/cohchan/zzsubnet00/<run> (a scan without the condition).
CPU only."""
import settings as _S
import os, sys, json, argparse, numpy as np, multiprocessing as mp
os.environ["OMP_NUM_THREADS"] = "1"
MG = _S.DATA; M2 = _S.WORK; P = _S.CODE; RO = os.path.join(_S.WORK, "readout"); os.makedirs(RO, exist_ok=True); YR = 3.15576e7
RUNS = ("o3a", "o3b", "o4a", "o4b"); THR = (8, 10, 12, 15, 20)
def outdir(x): return f"{M2}/cohchan/zzsubnet{int(round(100 * x)):02d}"
def manifest(run): return f"{M2}/cohchan/{run}/chunks.json" if os.path.exists(f"{M2}/cohchan/{run}/chunks.json") else f"{M2}/nettrig/lt_{run}/chunks.json"
def orig(run): return f"{M2}/cohchan/{run}/scan/chunks" if os.path.isdir(f"{M2}/cohchan/{run}/scan/chunks") else f"{M2}/nettrig/lt_{run}/chunks"
def sample(run): return [c for c in json.load(open(manifest(run)))["chunks"] if c[0] % 40 == 7]
def one(a):
    run, c, x = a
    import nxe_scan as sc, nettrig as nt
    sc.SUBNET = x; nt.SUBNET = x; out = f"{outdir(x)}/{run}"; os.makedirs(out, exist_ok=True)
    if not os.path.exists(f"{out}/chunk_{c[0]:05d}.npz"): sc.scan_chunk((run, c[0], c[1], c[2], c[3], c[4], c[5], out, sc.load_thr(run), None))
    print(f"[subnet {x:.2f}] {run} chunk {c[0]:05d} done", flush=True); return c[0]
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("step"); ap.add_argument("--run"); ap.add_argument("--task", type=int, default=0); ap.add_argument("--ntask", type=int, default=1)
    ap.add_argument("--subnet", type=float, default=0.10); ap.add_argument("--nproc", type=int, default=12); A = ap.parse_args(); X = A.subnet
    assert 0.0 < X < 0.5 and outdir(X) not in (outdir(0.0), outdir(0.20))
    if A.step == "scan":
        L = [(A.run, c, X) for i, c in enumerate(sample(A.run)) if i % A.ntask == A.task]
        with mp.get_context("forkserver").Pool(A.nproc) as pool: pool.map(one, L, chunksize=1)
    else:
        W = []
        def w(s=""): W.append(s); print(s, flush=True)
        w(f"rows on the 30 slides per year of slide time, sampled chunks present in both scans: the chain (subnet 0.20) against the scan with subnet {X:.2f}; last column = the cut at {X:.2f} applied after the scan without the condition (zzsubnet00, if present), for the size of its undercount")
        tot = {t: [0, 0] for t in THR}; Ttot = 0.0
        for run in RUNS:
            T = 0.0; nch = 0; sec0 = sec1 = 0.0; n0 = {t: 0 for t in THR}; n1 = {t: 0 for t in THR}; np0 = {t: 0 for t in THR}; T0 = 0.0; zl0 = zl1 = 0
            for c in sample(run):
                f = f"{outdir(X)}/{run}/chunk_{c[0]:05d}.npz"
                if not os.path.exists(f): continue
                z = np.load(f); o = np.load(f"{orig(run)}/chunk_{c[0]:05d}.npz"); nch += 1; t = float(np.sum(z["npairs"][1:])) * 0.25; T += t; sec0 += float(o["sec"]); sec1 += float(z["sec"])
                assert np.array_equal(z["npairs"], o["npairs"]), (run, c[0])
                so = o["slide"] >= 1; sz = z["slide"] >= 1; zl0 += int(((o["slide"] == 0) & (o["nxe"] >= 8)).sum()); zl1 += int(((z["slide"] == 0) & (z["nxe"] >= 8)).sum())
                f0 = f"{outdir(0.0)}/{run}/chunk_{c[0]:05d}.npz"; q = np.load(f0) if os.path.exists(f0) else None
                if q is not None: T0 += t; sq = q["slide"] >= 1; mq = np.minimum(q["fracH"], 1 - q["fracH"])
                for k in THR:
                    n0[k] += int((so & (o["nxe"] >= k)).sum()); n1[k] += int((sz & (z["nxe"] >= k)).sum())
                    if q is not None: np0[k] += int((sq & (q["nxe"] >= k) & (mq >= X)).sum())
            if nch == 0: w(f"\n== {run}: no chunk yet"); continue
            Ty = T / YR; Ttot += Ty
            w(f"\n== {run}: {nch} of {len(sample(run))} sampled chunks, slide time {Ty:.3f} yr; scan time per chunk {sec0/nch:.0f} s chain, {sec1/nch:.0f} s at {X:.2f}; zero-lag rows of NXE >= 8: {zl0} chain, {zl1} at {X:.2f}")
            for k in THR:
                tot[k][0] += n0[k]; tot[k][1] += n1[k]
                w(f"   NXE >= {k:2d}: chain {n0[k]:7d} = {n0[k]/Ty:9.0f} /yr | subnet {X:.2f}: {n1[k]:7d} = {n1[k]/Ty:9.0f} /yr = {n1[k]/max(n0[k],1):5.2f} x" + (f" | cut afterwards: {np0[k]/max(T0/YR,1e-9):9.0f} /yr" if T0 > 0 else ""))
        if Ttot > 0:
            w(f"\n== all runs, slide time {Ttot:.3f} yr")
            for k in THR: w(f"   NXE >= {k:2d}: chain {tot[k][0]:7d} | subnet {X:.2f}: {tot[k][1]:7d} = {tot[k][1]/max(tot[k][0],1):5.2f} x")
        open(f"{RO}/SUBNET_CUT{int(round(100 * X)):02d}.txt", "w").write("\n".join(W) + "\n")
