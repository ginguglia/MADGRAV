"""gread.py -- detection loop with a given false-alarm rate (own2) and read-outs of the parametric-glitch injection fields. Stored scores only, CPU.

The part of this file above the command dispatch (own2 and the helper functions) is executed by xs320.py, xs320_far.py and lowcat_names.py,
which read this source file from their own directory. own2(run, d, sS, sZ, rate) removes the zero-lag detections of a statistic from its
slide background and returns the background candidates, the slide time and the names of the detected catalogue events.

usage:
  gread.py 0 : no fit. The two glitch fields under the reference statistic (mean of four CNN seeds): gcoh (coherent copies) found at the
               1 /yr threshold by class and SNR, with the stages where they are lost; ginc (incoherent pairs) above the 10 /yr and 1 /yr
               thresholds, next to the slide candidates.  -> GLITCH0.txt, glitch0.json
  gread.py 1 : CNN fits with glitch rows added to the rows of the reference fit, seed 0 (defaults: cmhgn = + ginc as negatives,
               cmhgp = + gcoh as positives, cmhgb = both) against the reference fit: effA with the paired bootstrap (slides x days) by
               SNR, bank, burst family and mass, efficiency at the 1 /yr threshold, catalogue count, slide candidates below 40 Hz, overlap
               of the 100 highest slide candidates, and the two glitch fields held out by day under each fit.  -> <GF_OUT>.txt, <gf_out>.json
Each statistic has its own thresholds on its own slide scores with its own zero-lag detections removed (the loop of stat_check.own).
No zero-lag row is printed.

inputs under WORK: cohchan/<run>/<tag>_d2/ (slides, slide_scores, zl, zl_scores, inj, injtab, cnn_scores .npz; scores_<tag>.npz of the
  glitch fields gcoh_d2, ginc_d2); cohchan/<run>/<pass>/chunk_*.npz and feats_*.npz; glitchbank/*.csv and handbank/bursts/*.csv (class of
  each waveform); readout/cmh_rate1.json (command 0: stored thresholds for comparison); the event list of settings.EVENTS.
outputs under WORK: readout/GLITCH0.txt, readout/glitch0.json, readout/<GF_OUT>.txt, readout/<gf_out>.json;
  cache madgrav4/glitchfit/cols_<run>_<pass>.npz (class and seed flag per injection).
environment: GF_BOOT (100) bootstrap replicas; GF_FITS (unset) tag:label,... of the fits compared with the reference in command 1;
  GF_OUT (GLITCH1) name of the read-out of command 1."""
import settings as _S
import os, sys, json, glob, csv, time, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); READOUT = os.path.join(_S.WORK, "readout"); os.makedirs(READOUT, exist_ok=True)
_argv = sys.argv; sys.argv = [_argv[0]]; import stat_check as SC, catin; sys.argv = _argv
import coh_lib as CL
catin.TAG = os.environ.get("MADGRAV_FIRST_TAG", "cml"); RUNS = _S.RUNS; B = int(os.environ.get("GF_BOOT", 100)); FITS = ("cmhgn", "cmhgp", "cmhgb"); LAB = {"cmh": "C0", "cmhgn": "N", "cmhgp": "P", "cmhgb": "B"}; T0 = time.time(); OUTN = os.environ.get("GF_OUT", "GLITCH1")
if os.environ.get("GF_FITS"): FITS = tuple(a.split(":")[0] for a in os.environ["GF_FITS"].split(",")); LAB = {"cmh": "C0", **{a.split(":")[0]: a.split(":")[1] for a in os.environ["GF_FITS"].split(",")}}
CACHE = f"{CL.M2SC}/madgrav4/glitchfit"; os.makedirs(CACHE, exist_ok=True); SG = (("SNR 8-9", (8, 9)), ("SNR 10-12", (10, 11, 12)), ("SNR 14-17", (14, 17))); L = []
def w(s=""): L.append(s); print(s, flush=True)
def bank_kinds(bdir): return {os.path.basename(f)[:-4] + ".npz": np.array([r["kind"] for r in csv.DictReader(open(f, newline=""))]) for f in glob.glob(f"{bdir}/*.csv")}
def inj_cols(run, inj, bdir):
    """per injection of <run>/<inj> in the order of injtab (collectinj): class of the burst-slot waveform ('' for the other banks), and whether it left a seed. Cached."""
    f = f"{CACHE}/cols_{run}_{inj}.npz"
    if os.path.exists(f): z = np.load(f); return z["kind"], z["seed"]
    K = bank_kinds(bdir); kind = []; seed = []; R = f"{CL.ROOT}/{run}/{inj}"
    for g in sorted(glob.glob(f"{R}/chunk_*.npz")):
        c = int(os.path.basename(g)[6:11])
        if not os.path.exists(f"{R}/feats_{c:05d}.npz"): continue
        z = np.load(g, allow_pickle=True); bk = np.asarray(z["inj_bank"]); fl = np.asarray(z["inj_file"]); fr = np.asarray(z["inj_frow"]); kind.append(np.array([K[str(a)][int(b)] if q == 2 else "" for a, b, q in zip(fl, fr, bk)], dtype="U24")); seed.append(np.asarray(z["inj_trig"]) >= 0)
    kind = np.concatenate(kind); seed = np.concatenate(seed); np.savez(f, kind=kind, seed=seed); return kind, seed
def own2(run, d, sS, sZ, rate):
    """stat_check.own with the rate as an argument and the candidate rows returned (ci, sorted by decreasing statistic)."""
    slides, Tin, EV, nmt = SC.bg(run); S = d["S"]; Z = d["Z"]; okU = S["ok"] & np.isin(S["slide"], slides)
    zi = CL.cand_idx(np.zeros(len(sZ), int), Z["gps"], sZ, Z["ok"], gps0=0.0); keep = []; kg = []
    for i in zi:
        if any(abs(Z["gps"][i] - g) <= 2.0 for g in kg): continue
        keep.append(i); kg.append(Z["gps"][i])
    zi = np.array(keep, int); zc = sZ[zi]; zg = Z["gps"][zi]; zl = Z["gps_L"][zi]
    ci = CL.cand_idx(S["slide"], S["gps"], sS, okU, gps0=0.0); b = sS[ci]; T = Tin; E = []
    for k in range(len(zi)):
        n = int((b >= zc[k]).sum())
        if n / T >= rate: break
        E.append(k); out = SC.near2(S["gps"], zg[E]) | SC.near2(S["gps_L"], zl[E]); T = Tin - 64.0 * len(E) * len(slides) / CL.YR
        ci = CL.cand_idx(S["slide"], S["gps"], sS, okU & ~out, gps0=0.0); b = sS[ci]
    det = set(); non = 0
    for k in E:
        j = [nm for nm, t in nmt if abs(zg[k] - t) <= 1.0 and len(EV) and np.abs(EV - t).min() < 1e-3]
        if j: det.add(j[0])
        else: non += 1
    return dict(b=b, bs=S["slide"][ci], ci=ci, T=T, det=det, non=non)
def field(run, fld):
    D2 = f"{CL.ROOT}/{run}/{fld}_d2"; I = np.load(f"{D2}/injtab.npz"); P = np.load(f"{D2}/inj.npz"); kind, seed = inj_cols(run, f"{fld}_inj", f"{CL.M2SC}/glitchbank"); assert len(kind) == len(I["gps"]), (run, fld, len(kind), len(I["gps"]))
    good = P["mok"].astype(bool) & P["clus"].astype(bool); hm = np.zeros(len(kind), bool); hm[P["row"][good]] = True
    return dict(D2=D2, snr=I["snr"], ctx=I["ctx"].astype(bool), clus=I["clus"].astype(bool), day=np.floor(I["gps"] / 86400).astype(np.int64), kind=kind, seed=seed, row=P["row"], good=good, hasmap=hm, n=len(kind))
def fmax(F, name):
    s = np.load(f"{F['D2']}/scores_{name}.npz")["C"].astype(float); sm = np.full(F["n"], -np.inf); np.maximum.at(sm, F["row"][F["good"]], s[F["good"]]); return sm
def pc(m): return 100.0 * float(np.mean(m)) if len(m) else float("nan")
KINDS = ("Blip_P", "Tomte_P", "Koi_Fish_P", "Extremely_Loud_P", "Low_Frequency_Burst_P", "Scattered_Light_P", "Paired_Doves_P", "Repeating_Blips_P", "Whistle_LF", "Pulsed_Line")

if sys.argv[1] == "0":
    w("Glitch fields, no fit: the two fields of parametric glitches under the reference statistic (fold that holds the day out, mean of four seeds). Thresholds: the reference statistic on its own slides, own detections removed at 1 /yr. Per cent of the injections in whitened data. O3a / O3b / O4a / O4b. In-sample.")
    ref = json.load(open(f"{READOUT}/cmh_rate1.json"))["1.0"]; OUT = {}; FC = {}; FI = {}; TH = {}
    for r in RUNS:
        d = SC.load(r, "cmhm4"); o = own2(r, d, d["S"]["C"], d["Z"]["C"], 1.0); t1 = SC.thr_at(o["b"], o["T"], 1.0); t10 = SC.thr_at(o["b"], o["T"], 10.0); TH[r] = (t1, t10)
        w(f"== {r}: threshold at 1 /yr {t1:.3f} (stored value {ref[r]['thr']['cmhm4']:.3f}: {'same' if abs(t1 - ref[r]['thr']['cmhm4']) < 1e-3 else 'DIFFERS'}), at 10 /yr {t10:.3f}; slide time {o['T']:.2f} yr; slide candidates above 10 /yr {int(np.floor(10 * o['T']))}, above 1 /yr {int(np.floor(o['T']))}, with C > 0 {int((o['b'] > 0).sum())}, all {len(o['b'])}")
        sm = SC.smax_of(d, d["P"]["C"]); I = d["I"]; m = I["ctx"] & np.isin(I["snr"], (10, 11, 12)); OUT[r] = dict(t1=t1, t10=t10, T=o["T"], own_bin=pc(sm[m & (I["bank"] != 2)] > t1), own_burst=pc(sm[m & (I["bank"] == 2)] > t1))
        FC[r] = field(r, "gcoh"); FC[r]["sm"] = fmax(FC[r], "cmhm4"); FI[r] = field(r, "ginc"); FI[r]["sm"] = fmax(FI[r], "cmhm4"); print(f"[gread] {r} loaded {time.time() - T0:.0f} s", flush=True)
    w("\n== reference, the injection field of the fit (cross-fitted by day), SNR 10-12, found at 1 /yr: binaries " + " / ".join(f"{OUT[r]['own_bin']:.1f}" for r in RUNS) + "; bursts " + " / ".join(f"{OUT[r]['own_burst']:.1f}" for r in RUNS))
    w("\n== (a) gcoh, coherent copies (L1 = scaled, delayed copy of H1): ten classes never in any fit. Found at the 1 /yr threshold")
    for gl, sn in SG:
        w(f"   {gl}: all classes " + " / ".join(f"{pc(FC[r]['sm'][FC[r]['ctx'] & np.isin(FC[r]['snr'], sn)] > TH[r][0]):.1f}" for r in RUNS) + "   (n " + " / ".join(str(int((FC[r]['ctx'] & np.isin(FC[r]['snr'], sn)).sum())) for r in RUNS) + ")")
        for k in KINDS: w(f"      {k:24s} " + " / ".join(f"{pc(FC[r]['sm'][FC[r]['ctx'] & np.isin(FC[r]['snr'], sn) & (FC[r]['kind'] == k)] > TH[r][0]):5.1f}" for r in RUNS))
    w("   stage strip, SNR 10-12, four runs pooled: seed | clustered | guards, prefilter, map | C above 10 /yr | C above 1 /yr")
    def strip(FF, k=None):
        a = [np.concatenate([f(F, r)[F["ctx"] & np.isin(F["snr"], (10, 11, 12)) & ((F["kind"] == k) if k else True)] for r, F in FF.items()]) for f in (lambda F, r: F["seed"], lambda F, r: F["clus"], lambda F, r: F["hasmap"], lambda F, r: F["sm"] > TH[r][1], lambda F, r: F["sm"] > TH[r][0])]
        return f"{len(a[0]):7d} | " + " | ".join(f"{pc(x):5.1f}" for x in a)
    w(f"      {'all':24s} " + strip(FC))
    for k in KINDS: w(f"      {k:24s} " + strip(FC, k))
    w("\n== (b) ginc, incoherent pairs (L1 = another row of the bank on the H1 peak, same delays and SNR law as gcoh)")
    tot = dict(n=0, map=0, c0=0, a10=0, a1=0)
    for r in RUNS:
        F = FI[r]; c = F["ctx"]; n = int(c.sum()); a10 = int((F["sm"][c] > TH[r][1]).sum()); a1 = int((F["sm"][c] > TH[r][0]).sum()); c0 = int((F["sm"][c] > 0).sum()); nm = int(F["hasmap"][c].sum())
        w(f"   {r}: pairs in whitened data {n}; with a seed {pc(F['seed'][c]):.1f} %, with a map (guards and prefilter of the reference fit) {nm} = {100 * nm / n:.1f} %; C > 0: {c0}; above the 10 /yr threshold {a10} ({1000 * a10 / n:.2f} per 1000 pairs; slide candidates above it {int(np.floor(10 * OUT[r]['T']))}); above the 1 /yr threshold {a1} ({1000 * a1 / n:.2f} per 1000; slides {int(np.floor(OUT[r]['T']))})")
        OUT[r]["ginc"] = dict(n=n, map=nm, c0=c0, a10=a10, a1=a1); tot = {k: tot[k] + v for k, v in OUT[r]["ginc"].items()}
    w(f"   four runs: {tot['n']} pairs, {tot['map']} with a map, C > 0 {tot['c0']}, above 10 /yr {tot['a10']}, above 1 /yr {tot['a1']}; slide candidates above 10 /yr {sum(int(np.floor(10 * OUT[r]['T'])) for r in RUNS)}, above 1 /yr {sum(int(np.floor(OUT[r]['T'])) for r in RUNS)}")
    w("   by class of the H1 leg, four runs: pairs | with a map % | above 10 /yr | above 1 /yr | the same by network SNR")
    def cnt(m): return [sum(int(m(FI[r], r).sum()) for r in RUNS)]
    for k in KINDS:
        n = sum(int((FI[r]["ctx"] & (FI[r]["kind"] == k)).sum()) for r in RUNS); mp = sum(int((FI[r]["ctx"] & (FI[r]["kind"] == k) & FI[r]["hasmap"]).sum()) for r in RUNS); a = [sum(int((FI[r]["ctx"] & (FI[r]["kind"] == k) & (FI[r]["sm"] > TH[r][j])).sum()) for r in RUNS) for j in (1, 0)]
        w(f"      {k:24s} {n:7d} | {100 * mp / max(n, 1):5.1f} | {a[0]:5d} | {a[1]:4d}")
    for s in (7, 8, 9, 10, 11, 12, 14, 17):
        n = sum(int((FI[r]["ctx"] & (FI[r]["snr"] == s)).sum()) for r in RUNS); mp = sum(int((FI[r]["ctx"] & (FI[r]["snr"] == s) & FI[r]["hasmap"]).sum()) for r in RUNS); a = [sum(int((FI[r]["ctx"] & (FI[r]["snr"] == s) & (FI[r]["sm"] > TH[r][j])).sum()) for r in RUNS) for j in (1, 0)]
        w(f"      SNR {s:<20d} {n:7d} | {100 * mp / max(n, 1):5.1f} | {a[0]:5d} | {a[1]:4d}")
    nsl = sum(int(np.floor(10 * OUT[r]["T"])) for r in RUNS)
    w(f"\n== comparison with the slides: ginc rows above the 10 /yr level {tot['a10']} against {nsl} slide candidates: the simulated pairs {'populate' if tot['a10'] >= nsl else 'do NOT populate'} the tail as the slides do")
    json.dump(OUT, open(f"{READOUT}/glitch0.json", "w"), indent=1, default=float); open(f"{READOUT}/GLITCH0.txt", "w").write("\n".join(L) + "\n")

elif sys.argv[1] == "1":
    w((f"Glitch fields in the fit: three CNN fits on the rows, trees and prefilter of the reference fit, seed 0: N = + ginc rows as negatives, P = + gcoh rows as positives, B = both; against C0 = the reference fit, seed 0." if OUTN == "GLITCH1" else f"Glitch fields in the fit, glitch positives: CNN fits on the rows, trees and prefilter of the reference fit, seed 0, with positives made mostly of coherent glitch copies ({', '.join(f'{LAB[t]} = {t}' for t in FITS)}); against C0 = the reference fit, seed 0. Rows left out of a fit are scored by the fold that holds their day out, as every row.") + f" One network each. effA = efficiency averaged over 13 thresholds from 0.5 to 10 /yr, per cent, difference to C0 with the 5-95 % interval of {B} paired replicas (slides x days). O3a / O3b / O4a / O4b. In-sample.")
    KB = bank_kinds(f"{CL.M2SC}/handbank/bursts"); BK = ("sine_gaussian", "noise_burst", "downchirp"); OUT = {}; rng = np.random.default_rng(20261203); TAGS = ("cmh",) + FITS
    for r in RUNS:
        DD = {t: SC.load(r, t) for t in TAGS + ("cmhs1",)}; d0 = DD["cmh"]
        for t in DD: assert np.array_equal(DD[t]["S"]["gps"], d0["S"]["gps"]) and np.array_equal(DD[t]["P"]["row"], d0["P"]["row"]), "tags do not share their rows"
        I = d0["I"]; ctx = I["ctx"]; kind, _ = inj_cols(r, "cmh_inj", f"{CL.M2SC}/handbank/bursts"); assert len(kind) == len(ctx); fc = np.load(f"{CL.ROOT}/{r}/cmh_d2/slide_scores.npz")["fcen"]
        cls = [(f"{gl} all", ctx & np.isin(I["snr"], sn)) for gl, sn in SG] + [(f"{gl} binaries", ctx & np.isin(I["snr"], sn) & (I["bank"] != 2)) for gl, sn in SG] + [(f"{gl} bursts", ctx & np.isin(I["snr"], sn) & (I["bank"] == 2)) for gl, sn in SG]
        s1012 = ctx & np.isin(I["snr"], (10, 11, 12)); cls += [(f"SNR 10-12 {k}", s1012 & (kind == k)) for k in BK] + [(f"SNR 10-12 {int(a)}-{'inf' if c > 1e8 else int(c)} Msun", s1012 & (I["bank"] != 2) & (I["mtot"] >= a) & (I["mtot"] < c)) for a, c in ((0, 60), (60, 130), (130, 250), (60, 250), (250, 400), (400, 1e9))]
        slides = SC.bg(r)[0]; days = np.unique(I["day"]); di = np.searchsorted(days, I["day"]); MS = np.zeros((B, int(slides.max()) + 1)); WD = []
        for i in range(B): np.add.at(MS[i], rng.choice(slides, len(slides)), 1.0); WD.append(np.bincount(rng.integers(0, len(days), len(days)), minlength=len(days)).astype(float)[di])
        FC = field(r, "gcoh"); FI = field(r, "ginc"); gd = np.unique(FC["day"]); gdi = np.searchsorted(gd, FC["day"]); GW = [np.bincount(rng.integers(0, len(gd), len(gd)), minlength=len(gd)).astype(float)[gdi] for i in range(B)]; OUT[r] = {}
        for t in DD:
            d = DD[t]; sS, sZ, sP = SC.st_raw(d); o1 = own2(r, d, sS, sZ, 1.0); t1 = SC.thr_at(o1["b"], o1["T"], 1.0); t10 = SC.thr_at(o1["b"], o1["T"], 10.0); n1 = int(np.floor(o1["T"])); n10 = int(np.floor(10 * o1["T"])); res = dict(t1=t1, t10=t10, top=o1["ci"][:100].tolist(), low1=int((fc[o1["ci"][:n1]] < 40).sum()), low10=int((fc[o1["ci"][:n10]] < 40).sum()), det1=sorted(o1["det"]), non1=int(o1["non"]))
            if t != "cmhs1":
                o = own2(r, d, sS, sZ, 0.5); b, T = o["b"], o["T"]; sm = SC.smax_of(d, sP); tg = [SC.thr_at(b, T, x) for x in SC.RGRID]; res["effA"] = {l: 100 * float(np.mean([(sm[m] > x).mean() for x in tg])) for l, m in cls}; res["e1"] = {l: pc(sm[m] > t1) for l, m in cls}; res["n"] = {l: int(m.sum()) for l, m in cls}; bo = {l: np.zeros(B) for l, _ in cls}
                for i in range(B):
                    cs = np.cumsum(MS[i][o["bs"]]); tb = [float(b[min(np.searchsorted(cs, np.floor(x * T), side="right"), len(b) - 1)]) for x in SC.RGRID]
                    for l, m in cls: ww = WD[i][m]; bo[l][i] = 100 * float(np.mean([(ww * (sm[m] > x)).sum() / ww.sum() for x in tb]))
                res["boot"] = {l: v.tolist() for l, v in bo.items()}; sc_ = "cmh" if t == "cmh" else t; gm = fmax(FC, sc_); im = fmax(FI, sc_); c = FI["ctx"]; g1012 = FC["ctx"] & np.isin(FC["snr"], (10, 11, 12))
                res["ginc"] = dict(n=int(c.sum()), a10=int((im[c] > t10).sum()), a1=int((im[c] > t1).sum()), c0=int((im[c] > 0).sum())); res["gcoh"] = {"all": pc(gm[g1012] > t1), **{k: pc(gm[g1012 & (FC["kind"] == k)] > t1) for k in KINDS}}; res["gcoh_boot"] = [100 * float((GW[i][g1012] * (gm[g1012] > t1)).sum() / GW[i][g1012].sum()) for i in range(B)]
            OUT[r][t] = res
        print(f"[gread] {r} read, {time.time() - T0:.0f} s", flush=True)
    json.dump(OUT, open(f"{READOUT}/{OUTN.lower()}.json", "w"), indent=1, default=float)
    def dl(r, t, l): dd = np.array(OUT[r][t]["boot"][l]) - np.array(OUT[r]["cmh"]["boot"][l]); lo, hi = np.percentile(dd, [5, 95]); return OUT[r][t]["effA"][l] - OUT[r]["cmh"]["effA"][l], lo, hi
    CL_ = list(OUT["o3a"]["cmh"]["effA"])
    w("\n== effA by class: C0, then the difference of each fit [5-95 %]")
    for l in CL_:
        w(f"   {l:26s} C0 " + " / ".join(f"{OUT[r]['cmh']['effA'][l]:5.1f}" for r in RUNS) + "   (n " + " / ".join(str(OUT[r]["cmh"]["n"][l]) for r in RUNS) + ")")
        for t in FITS: w(f"      {LAB[t]:2s} - C0: " + " / ".join("{:+.2f} [{:+.2f}, {:+.2f}]".format(*dl(r, t, l)) for r in RUNS))
    w("\n== efficiency at the 1 /yr threshold by class: C0, then the difference of each fit")
    for l in CL_: w(f"   {l:26s} C0 " + "/".join(f"{OUT[r]['cmh']['e1'][l]:.1f}" for r in RUNS) + " | " + " | ".join(f"{LAB[t]} " + "/".join(f"{OUT[r][t]['e1'][l] - OUT[r]['cmh']['e1'][l]:+.1f}" for r in RUNS) for t in FITS))
    w("\n== thresholds at 1 /yr and 10 /yr; slide candidates below 40 Hz above the 1 /yr | 10 /yr threshold")
    for t in TAGS + ("cmhs1",): w(f"   {LAB.get(t, 'C1 (seed 1)'):16s} thr 1 /yr " + " / ".join(f"{OUT[r][t]['t1']:.2f}" for r in RUNS) + "; 10 /yr " + " / ".join(f"{OUT[r][t]['t10']:.2f}" for r in RUNS) + "; below 40 Hz " + " / ".join(f"{OUT[r][t]['low1']} | {OUT[r][t]['low10']}" for r in RUNS))
    w("\n== control: of the 100 highest slide candidates of C0, how many are among the 100 highest of each statistic (C1 = the reference fit with seed 1 gives the seed-to-seed value)")
    for t in ("cmhs1",) + FITS: w(f"   {LAB.get(t, 'C1'):3s} " + " / ".join(str(len(set(OUT[r]['cmh']['top']) & set(OUT[r][t]['top']))) for r in RUNS))
    w("\n== ginc (incoherent pairs) held out by day under each statistic, at its own thresholds: above 10 /yr | above 1 /yr | C > 0, of the pairs in whitened data")
    for t in TAGS: w(f"   {LAB[t]:3s} " + " / ".join(f"{OUT[r][t]['ginc']['a10']} | {OUT[r][t]['ginc']['a1']} | {OUT[r][t]['ginc']['c0']}" for r in RUNS) + "   (pairs " + " / ".join(str(OUT[r][t]["ginc"]["n"]) for r in RUNS) + ")")
    w("\n== gcoh (coherent copies) held out by day, SNR 10-12, found at the 1 /yr threshold of each statistic; under C0 and N the ten classes are in no fit")
    for k in ("all",) + KINDS: w(f"   {k:24s} " + " | ".join(f"{LAB[t]} " + "/".join(f"{OUT[r][t]['gcoh'][k]:.1f}" for r in RUNS) for t in TAGS))
    def gd_(r, t): dd = np.array(OUT[r][t]["gcoh_boot"]) - np.array(OUT[r]["cmh"]["gcoh_boot"]); return OUT[r][t]["gcoh"]["all"] - OUT[r]["cmh"]["gcoh"]["all"], *np.percentile(dd, [5, 95])
    for t in FITS: w(f"   {LAB[t]} - C0, all classes [5-95 %, days]: " + " / ".join("{:+.1f} [{:+.1f}, {:+.1f}]".format(*gd_(r, t)) for r in RUNS))
    w("\n== check: catalogue detections at 1 /yr (rows not in the catalogue)")
    for t in TAGS:
        a = set().union(*[set(OUT[r][t]["det1"]) for r in RUNS]); c = set().union(*[set(OUT[r]["cmh"]["det1"]) for r in RUNS])
        w(f"   {LAB[t]:3s} " + " / ".join(str(len(OUT[r][t]["det1"])) for r in RUNS) + f" = {len(a)} ({sum(OUT[r][t]['non1'] for r in RUNS)}); gained {sorted(a - c)}; lost {sorted(c - a)}")
    if OUTN != "GLITCH1":
        w("\n== criteria: found at the 1 /yr threshold, SNR 10-12, per cent")
        for l in ("SNR 10-12 binaries", "SNR 10-12 60-250 Msun", "SNR 10-12 bursts", "SNR 10-12 sine_gaussian", "SNR 10-12 noise_burst", "SNR 10-12 downchirp"):
            w(f"   {l:24s} C0 " + "/".join(f"{OUT[r]['cmh']['e1'][l]:.1f}" for r in RUNS) + " | " + " | ".join(f"{LAB[t]} " + "/".join(f"{OUT[r][t]['e1'][l]:.1f}" for r in RUNS) for t in FITS))
        for t in FITS:
            b = [OUT[r][t]["e1"]["SNR 10-12 binaries"] for r in RUNS]; c = [OUT[r]["cmh"]["e1"]["SNR 10-12 binaries"] for r in RUNS]; u = [OUT[r][t]["e1"]["SNR 10-12 bursts"] for r in RUNS]; bad = [f"{r} {dl(r, t, 'SNR 10-12 60-250 Msun')[0]:+.2f}" for r in RUNS if dl(r, t, "SNR 10-12 60-250 Msun")[2] < -1]
            w(f"   {LAB[t]:4s}: binaries within 10 points of C0 in {sum(1 for x, y in zip(b, c) if x >= y - 10)} of 4 runs, below half of C0 in {sum(1 for x, y in zip(b, c) if x < y / 2)}; effA at 60-250 Msun with the interval wholly below -1: {', '.join(bad) or 'none'}; bursts at or above 35 % in {sum(1 for x in u if x >= 35)} of 4 runs")
        open(f"{READOUT}/{OUTN}.txt", "w").write("\n".join(L) + "\n"); sys.exit(0)
    w("\n== criteria")
    MC = [l for l in CL_ if "Msun" in l or any(k in l for k in BK)]; g = "SNR 10-12 all"
    def lead_n(t):
        up = sum(1 for r in RUNS if dl(r, t, g)[1] > 0); bad = [f"{r} {l} {dl(r, t, l)[0]:+.2f}" for r in RUNS for l in MC if dl(r, t, l)[2] < -1]; return up, bad
    ov = {t: [len(set(OUT[r]["cmh"]["top"]) & set(OUT[r][t]["top"])) for r in RUNS] for t in ("cmhs1",) + FITS}
    for t in ("cmhgn", "cmhgb"):
        up, bad = lead_n(t); a0 = sum(OUT[r]["cmh"]["ginc"]["a10"] for r in RUNS); a1 = sum(OUT[r][t]["ginc"]["a10"] for r in RUNS); same = sum(1 for i in range(4) if ov[t][i] >= ov["cmhs1"][i] - 5); void = (a0 > 10 * max(a1, 1) or (a1 == 0 and a0 >= 10)) and same >= 3
        w(f"   {LAB[t]} negatives: effA at SNR 10-12 with the interval above 0 in {up} of 4 runs; classes with the interval wholly below -1: {', '.join(bad) or 'none'}: {'CRITERION MET' if up >= 3 and not bad else 'criterion not met'}")
        w(f"      control: held-out ginc rows above 10 /yr {a0} under C0 -> {a1}; overlap of the top 100 {ov[t]} against seed-to-seed {ov['cmhs1']} (within 5 in {same} runs): {'VOID: the simulated pairs are removed but the slide candidates are unchanged' if void else 'control does not fire'}")
    for t in ("cmhgp", "cmhgb"):
        up = sum(1 for r in RUNS if gd_(r, t)[1] > 0); bad = [f"{r} {l} {dl(r, t, l)[0]:+.2f}" for r in RUNS for l in CL_ if "Msun" in l and l.split()[2] in ("60-130", "130-250", "60-250") and dl(r, t, l)[2] < -1]; rise = sum(1 for r in RUNS if OUT[r][t]["low1"] > OUT[r]["cmh"]["low1"])
        w(f"   {LAB[t]} positives: gcoh in the fit above gcoh held out with the interval above 0 in {up} of 4 runs; binaries at 60-250 Msun with the interval wholly below -1: {', '.join(bad) or 'none'}; runs where slide candidates below 40 Hz above 1 /yr rise: {rise}: {'CRITERION MET' if up >= 3 and not bad and rise <= 1 else 'criterion not met'}")
    open(f"{READOUT}/{OUTN}.txt", "w").write("\n".join(L) + "\n")
