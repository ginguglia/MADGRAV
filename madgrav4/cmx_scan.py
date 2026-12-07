#!/usr/bin/env python
"""cmx_scan.py -- the coherent scan with the symmetric subnet share 'cmax', for all chunks of a run.

Share: min(eH, eL') / (eH + eL') >= 0.20 with eL' = maximum over the five delays of the cluster sum of (L1 at that delay - 1).
Clusters, NXE, record thresholds and guards are those of nxe_scan.py. The scan loop is sym_scan.scan_multi (sym_scan_fast.scan_multi
for ext with CMX_FAST=1). In the messages "the chain's share" is the share of nxe_scan.py (eL summed on the pixel-wise maximum of the
L1 map over the delays): its rows are computed in the same pass, not written, and compared with the stored scan of the run (the
identity flags). Paths are under WORK/cohchan/<R>; chunk list = subnet_cut.manifest, stored scan = subnet_cut.orig.
usage: cmx_scan.py <command> --run R [--task T --ntask N] [--nproc 12] [--only i ...]
  slides : zero lag + the 30 slides -> cmx/chunks/chunk_<i>.npz (format of the scan + exL2 = eL' + identity) and
           cmx/feats/feats_<i>.npz (coh_ext.feats_chunk: NXE >= 8, clustered per slide)
           --checkbase: also the columns of the chain's share, compared with the stored column file of the chunk
           (<R>/scan/feats, for o4a <R>/feats)
  ext [--j0 31] [--j1 230] [--xtag xs320] : further slides, lag 11 j s for j = j0..j1 (or the lags of CMX_LAG), rows of 'cmax' only
           -> <xtag>/chunks/chunk_<i>.npz, <xtag>/feats/feats_<i>.npz with slide = j
  inj    : for the chunks present in <R>/inj, the injections of coh_inject.do_chunk (same draw) through the same seed stage
           -> <CMX_INJ_TAG>_inj/{chunk,seeds,feats}_<i>.npz; the chain's share is run next to it without columns and compared
           with <R>/inj (ident_<i>.txt: 1, 0 or skip)
  check [--run R1,R2,...] : completeness and the identity flags of slides and inj; exit 1 if a chunk is missing or an identity fails
slides, ext and inj exit 3 if an identity fails. No zero-lag row is printed. CPU only.
Environment (default): CMX_INJ_TAG (cmx); CMX_INJ_NOIDENT=1: inj without the comparison; CMX_INJ_STRIDE (1: every n-th injection
chunk); for ext: CMX_STRIDE (1: every n-th chunk), CMX_NXE_REC (0: if set, the record floor of NXE), CMX_EXT_ZL (0: zero-lag switch
of coh_ext.feats_chunk), CMX_LAG ("a:b:c": lag = a (j - b) + c seconds), CMX_FAST=1."""
import settings as _S
import os, sys, json, glob, time, shutil, argparse, numpy as np, multiprocessing as mp
os.environ["OMP_NUM_THREADS"] = "1"
MG = _S.DATA; M2 = _S.WORK; P = _S.CODE; TAG = "cmx"; V = "cmax"
from subnet_cut import manifest, orig
def chunks(run): return [tuple(c[:6]) for c in json.load(open(manifest(run)))["chunks"]]
def D(run): return f"{M2}/cohchan/{run}/{TAG}"
ITAG = os.environ.get("CMX_INJ_TAG", TAG); NOID = os.environ.get("CMX_INJ_NOIDENT", "0") == "1"
REC = float(os.environ.get("CMX_NXE_REC", "0")); STRIDE = int(os.environ.get("CMX_STRIDE", "1")); EXT_ZL = int(os.environ.get("CMX_EXT_ZL", "0"))
def DI(run): return f"{M2}/cohchan/{run}/{ITAG}_inj"
def chain_feats(run): return f"{M2}/cohchan/{run}/feats" if run == "o4a" else f"{M2}/cohchan/{run}/scan/feats"
def done(f):
    try: return os.path.exists(f) and bool(np.load(f, allow_pickle=True)["done"])
    except Exception: return False
def inj_chunks(run):
    have = set(int(os.path.basename(f)[6:11]) for f in glob.glob(f"{M2}/cohchan/{run}/inj/chunk_*.npz")); return [c for c in chunks(run) if c[0] in have][::int(os.environ.get("CMX_INJ_STRIDE", "1"))]

def one_slides(a):
    run, c, checkbase = a; import sym_scan as ss, coh_ext as ce
    sc = ce.sc; idx = c[0]; d = D(run); zf = f"{d}/chunks/chunk_{idx:05d}.npz"; ff = f"{d}/feats/feats_{idx:05d}.npz"; T0 = time.time()
    if done(ff) and not checkbase: return idx, None, 0
    R = ss.scan_multi(run, idx, c[1], c[2], c[3], c[4], c[5], sc.load_thr(run), sc.SLIDES); o = np.load(f"{orig(run)}/chunk_{idx:05d}.npz")
    idn = bool(ss.same(R["base"], o) and np.array_equal(R["base"]["npairs"], o["npairs"])); ts = time.time() - T0
    tmp = zf[:-4] + f".tmp{os.getpid()}.npz"; np.savez(tmp, **R[V], identity=idn); os.replace(tmp, zf)
    n, nok = ce.feats_chunk(c, zf, ff, 1, 1); msg = ""
    if checkbase:
        tb = f"{d}/chunks/base_{os.getpid()}_{idx:05d}.npz"; tf = f"{d}/feats/base_{os.getpid()}_{idx:05d}.npz"; np.savez(tb, **{k: v for k, v in R["base"].items() if k != "exL2"})
        ce.feats_chunk(c, tb, tf, 1, 1); x = np.load(tf); y = np.load(f"{chain_feats(run)}/feats_{idx:05d}.npz"); ox = np.lexsort((x["gps"], x["slide"])); oy = np.lexsort((y["gps"], y["slide"]))
        rows = len(ox) == len(oy) and np.array_equal(x["slide"][ox], y["slide"][oy]) and np.allclose(x["gps"][ox], y["gps"][oy], atol=1e-6)
        cols = rows and all(np.allclose(x[k][ox], y[k][oy], rtol=1e-4, atol=1e-4, equal_nan=True) for k in ("nxe", "tH", "tL", "rho", "cc", "lratio", "fracH")) and np.array_equal(x["ok"][ox], y["ok"][oy])
        msg = f" | columns of the chain's share against the chain's file: rows {len(ox)} / {len(oy)} {'same' if rows else 'DIFFER'}, columns {'same' if cols else 'DIFFER'}"; os.remove(tb); os.remove(tf)
    print(f"[cmx slides] {run} chunk {idx:05d}: scan rows chain's share {len(R['base']['nxe'])} cmax {len(R[V]['nxe'])} | column rows {n} ok {nok} | identity of the chain's share {'OK' if idn else 'FAILS'} | scan {ts:.0f} s feats {time.time() - T0 - ts:.0f} s{msg}", flush=True)
    return idx, idn, n

def one_ext(a):
    """slides s_j = 11 j s, j = J0..J1 (or the lags of CMX_LAG), into <run>/<xtag>/{chunks,feats}; rows of 'cmax' only. The scan recomputes the zero lag: it stays in
    the chunk file as slide 0 and enters the feats file only if CMX_EXT_ZL is set. feats: slide = global j (coh_ext.feats_chunk with j0 = J0, zl = CMX_EXT_ZL)."""
    run, c, j0, j1, xtag = a; import sym_scan as ss, coh_ext as ce
    sc = ce.sc; idx = c[0]; d = f"{M2}/cohchan/{run}/{xtag}"; zf = f"{d}/chunks/chunk_{idx:05d}.npz"; ff = f"{d}/feats/feats_{idx:05d}.npz"; T0 = time.time()
    if done(ff): return idx, None, 0
    sl = [11.0 * j for j in range(j0, j1 + 1)]
    if os.environ.get("CMX_LAG"):
        st_, jb_, of_ = (float(x) for x in os.environ["CMX_LAG"].split(":")); sl = [st_ * (j - jb_) + of_ for j in range(j0, j1 + 1)]; assert min(sl) > 0 and max(sl) < 3600 and all(abs(x / 0.25 - round(x / 0.25)) < 1e-9 for x in sl) and len(set(sl)) == len(sl), "CMX_LAG gives a lag outside the chunk or off the stride"
    sc.SLIDES = sl; sc.NSLIDE = len(sl)
    if REC: sc.NXE_MIN = REC; ce.CL.NXE_MIN = REC
    if os.environ.get("CMX_FAST", "0") == "1":
        import sym_scan_fast as sf; R = sf.scan_multi(run, idx, c[1], c[2], c[3], c[4], c[5], sc.load_thr(run), sl, variants=(V,))
    else: R = ss.scan_multi(run, idx, c[1], c[2], c[3], c[4], c[5], sc.load_thr(run), sl)
    ts = time.time() - T0
    tmp = zf[:-4] + f".tmp{os.getpid()}.npz"; np.savez(tmp, **R[V], identity=True, j0=j0, j1=j1, lags=np.array(sl)); os.replace(tmp, zf)
    n, nok = ce.feats_chunk(c, zf, ff, j0, EXT_ZL)
    print(f"[cmx ext] {run} {xtag} chunk {idx:05d}: slides j {j0}..{j1}, scan rows cmax {len(R[V]['nxe'])} | column rows {n} ok {nok} | scan {ts:.0f} s feats {time.time() - T0 - ts:.0f} s", flush=True)
    return idx, None, n

def one_inj(a):
    run, c = a; import sym_scan as ss, coh_inject as ci
    idx = c[0]; out = DI(run); os.makedirs(out, exist_ok=True); ff = f"{out}/feats_{idx:05d}.npz"; fi = f"{out}/ident_{idx:05d}.txt"; T0 = time.time()
    if done(ff) and done(f"{out}/chunk_{idx:05d}.npz") and os.path.exists(fi): return idx, None
    cache = {}; cur = {"v": None}; real = ci.sc.scan_chunk
    def fake(args):
        run_, i_, path, gs, ge, t0, t1, o_, thr_, ev = args
        if "R" not in cache: cache["R"] = ss.scan_multi(run_, i_, path, gs, ge, t0, t1, thr_, [])
        Z = {k: x for k, x in cache["R"][cur["v"]].items() if k != "exL2"}; np.savez(f"{o_}/chunk_{i_:05d}.npz", **Z)
        return i_, t1 - t0, Z["nvalid"], len(Z["nxe"]), len(Z["nxe"]), Z["sec"], Z["sec_whiten"], Z["sec_maps"], Z["nfire"], Z["ncluster"]
    ci.sc.scan_chunk = fake; thr = ci.sc.load_thr(run); cat = ci.catalogue(); tb = f"{out}/base_{os.getpid()}_{idx:05d}"; os.makedirs(tb, exist_ok=True)
    try:
        if NOID: idn = None; nb = -1
        else:
            cur["v"] = "base"; ci.do_chunk(run, c, tb, thr, cat, feats=False); b = np.load(f"{tb}/chunk_{idx:05d}.npz", allow_pickle=True); o = np.load(f"{M2}/cohchan/{run}/inj/chunk_{idx:05d}.npz", allow_pickle=True)
            idn = bool(np.array_equal(b["inj_gps"], o["inj_gps"]) and np.array_equal(b["inj_trig"] >= 0, o["inj_trig"] >= 0) and np.allclose(np.nan_to_num(b["inj_nxe"]), np.nan_to_num(o["inj_nxe"]), rtol=1e-4, atol=1e-4) and np.array_equal(b["inj_trig_clustered"], o["inj_trig_clustered"]))
            nb = int((b["inj_trig"] >= 0).sum())
        cur["v"] = V; r = ci.do_chunk(run, c, out, thr, cat, feats=True)
    finally:
        ci.sc.scan_chunk = real; shutil.rmtree(tb, ignore_errors=True)
    open(fi, "w").write("skip\n" if idn is None else "1\n" if idn else "0\n")
    print(f"[cmx inj] {run} chunk {idx:05d}: {r['ninj']} injections ({r['nctx']} in whitened data), with a trigger: chain's share {nb}, cmax {r['nrec']}, columns ok {r['nfeats']} | identity of the chain's share with {run}/inj {'not compared' if idn is None else 'OK' if idn else 'FAILS'} | {time.time() - T0:.0f} s", flush=True)
    return idx, idn

def check(run):
    L = chunks(run); LI = inj_chunks(run); ms = [c[0] for c in L if not done(f"{D(run)}/feats/feats_{c[0]:05d}.npz")]; mi = [c[0] for c in LI if not (done(f"{DI(run)}/feats_{c[0]:05d}.npz") and os.path.exists(f"{DI(run)}/ident_{c[0]:05d}.txt"))]
    bs = [c[0] for c in L if c[0] not in ms and not bool(np.load(f"{D(run)}/chunks/chunk_{c[0]:05d}.npz")["identity"])]; bi = [c[0] for c in LI if c[0] not in mi and open(f"{DI(run)}/ident_{c[0]:05d}.txt").read().strip() != ("skip" if NOID else "1")]
    print(f"[cmx check] {run}: slides {len(L) - len(ms)} of {len(L)} chunks, identity of the chain's share fails in {len(bs)} {bs[:20]}; injections {len(LI) - len(mi)} of {len(LI)} chunks, identity fails in {len(bi)} {bi[:20]}; missing slides {ms[:20]}, injections {mi[:20]}", flush=True)
    return not (ms or mi or bs or bi)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("step"); ap.add_argument("--run", default=""); ap.add_argument("--task", type=int, default=0); ap.add_argument("--ntask", type=int, default=1)
    ap.add_argument("--nproc", type=int, default=12); ap.add_argument("--only", type=int, nargs="*"); ap.add_argument("--checkbase", action="store_true"); ap.add_argument("--j0", type=int, default=31); ap.add_argument("--j1", type=int, default=230); ap.add_argument("--xtag", default="xs320"); A = ap.parse_args()
    if A.step == "check":
        ok = [check(r) for r in (A.run.split(",") if A.run else ("o3a", "o3b", "o4a", "o4b"))]; sys.exit(0 if all(ok) else 1)
    run = A.run; src = chunks(run) if A.step in ("slides", "ext") else inj_chunks(run); mine = (lambda i, c: c[0] in A.only) if A.only is not None else (lambda i, c: i % A.ntask == A.task)
    if A.step == "ext": src = src[::STRIDE]
    L = [c for i, c in enumerate(src) if mine(i, c)]; T0 = time.time(); bad = []; nd = 0
    if A.step == "slides": os.makedirs(f"{D(run)}/chunks", exist_ok=True); os.makedirs(f"{D(run)}/feats", exist_ok=True); L = [(run, c, A.checkbase) for c in L if A.checkbase or not done(f"{D(run)}/feats/feats_{c[0]:05d}.npz")]
    elif A.step == "ext": XD = f"{M2}/cohchan/{run}/{A.xtag}"; assert not any(os.path.islink(x) for x in (XD, f"{XD}/feats", f"{XD}/chunks")), f"{XD} is a link (the tag of another chain): the extension needs a directory of its own"; os.makedirs(f"{XD}/chunks", exist_ok=True); os.makedirs(f"{XD}/feats", exist_ok=True); L = [(run, c, A.j0, A.j1, A.xtag) for c in L if not done(f"{XD}/feats/feats_{c[0]:05d}.npz")]
    else: L = [(run, c) for c in L]
    print(f"[cmx {A.step}] {run} task {A.task}/{A.ntask}: {len(L)} chunks, {A.nproc} processes", flush=True)
    with mp.get_context("forkserver").Pool(A.nproc) as pool:
        for r in pool.imap_unordered(one_slides if A.step == "slides" else one_ext if A.step == "ext" else one_inj, L, chunksize=1):
            nd += 1; bad += [r[0]] if r[1] is False else []
    print(f"[cmx {A.step}] {run} task {A.task}/{A.ntask} done: {nd} chunks in {time.time() - T0:.0f} s, identity fails: {bad}", flush=True); sys.exit(3 if bad else 0)
