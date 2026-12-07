"""Common functions of the coherent channel: loading of the per-chunk column files with all slides, the guards, the day folds, the
stage-1 tree score, the candidate definition and the 90 % Poisson upper limit. Products live under ROOT = <WORK>/cohchan; the catalogue
times are read from the events JSON. Imported by the other coh_* modules (no command line). Nothing here prints zero-lag rows."""
import settings as _S
import os, glob, json, numpy as np
M2SC = _S.WORK; ROOT = f"{M2SC}/cohchan"; YR = 3.15576e7
COL = ("chunk", "slide", "gps", "gps_L", "ok", "nxe", "s2", "fcen", "R", "fracH", "rho", "cc", "enpix", "lratio", "csign", "alag", "ires", "rho_off", "cc_off", "rho_r0", "rho_r1", "rho_r2", "rho_r3")
FEAT = ("rho", "cc", "enpix", "lratio", "csign", "alag", "ires", "rho_off", "cc_off", "rho_r0", "rho_r1", "rho_r2", "rho_r3", "nxe", "s2", "fcen", "R", "fracH")
EVJSON = _S.EVENTS
PRE_THR = -0.69; NXE_MIN = 8.0; NXE_FLOOR = float(os.environ.get("COH_NXE_FLOOR", NXE_MIN)); FMIN = 24.0; DENS_MAX = 15; DENS_W = 120.0; TEXCL = 16.0; NFOLD = 5

def catalogue(): return np.array(sorted(json.load(open(EVJSON)).values()), float)
def near(EV, t, d=TEXCL):
    j = np.searchsorted(EV, t); lo = np.clip(j - 1, 0, len(EV) - 1); hi = np.clip(j, 0, len(EV) - 1); return (np.abs(EV[lo] - t) <= d) | (np.abs(EV[hi] - t) <= d)
def fold_of(gps): return (np.floor(np.asarray(gps) / 86400).astype(np.int64)) % NFOLD
def finite(D): return np.all([np.isfinite(D[k]) for k in FEAT], 0)

def load_dir(d, pat="feats_*.npz", extra=()):
    """all rows (every slide, 0 included) of the column files of a directory, with the file index and the row in the file."""
    out = {k: [] for k in COL + tuple(extra) + ("file", "frow")}
    for f in sorted(glob.glob(f"{d}/{pat}")):
        z = np.load(f, allow_pickle=True)
        if "rho" not in z.files or len(z["rho"]) == 0: continue
        n = len(z["rho"])
        for k in COL + tuple(extra): out[k].append(np.asarray(z[k]))
        out["file"].append(np.full(n, int(os.path.basename(f).split("_")[1][:5]))); out["frow"].append(np.arange(n))
    return {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in out.items()}

def density(D):
    """number of same-slide rows at NXE >= 8 within +-120 s of the row's H1 time (the episode count; slide 0 is its own slide)."""
    dens = np.zeros(len(D["gps"]), int); base = D["nxe"] >= NXE_MIN
    for s in np.unique(D["slide"]):
        m = np.where((D["slide"] == s) & base)[0]; t = np.sort(D["gps"][m]); a = np.where(D["slide"] == s)[0]
        dens[a] = np.searchsorted(t, D["gps"][a] + DENS_W) - np.searchsorted(t, D["gps"][a] - DENS_W)
    return dens

def guards(D, lr99, EV=None, inj=False):
    """the guards of a row: valid and finite columns, NXE >= NXE_FLOOR (COH_NXE_FLOOR; default NXE_MIN = 8), fcen >= FMIN, |lratio| <= lr99, episode count
    (on the rows at NXE >= NXE_MIN) <= DENS_MAX. Slides >= 1: catalogue exclusion on either leg. Slide 0: no exclusion. Injection seeds: no episode veto, no exclusion."""
    g = D["ok"].astype(bool) & finite(D) & (D["nxe"] >= NXE_FLOOR) & (D["fcen"] >= FMIN) & (np.abs(D["lratio"]) <= lr99)
    if inj: return g
    g &= density(D) <= DENS_MAX
    if EV is not None: g &= ~((D["slide"] >= 1) & (near(EV, D["gps"]) | near(EV, D["gps_L"])))
    return g

def X17(D): return np.column_stack([D[k] for k in FEAT]).astype(np.float32)

def tree_score(D, models, mask, gps=None):
    """stage-1 score: each row by the model that did not see its UTC day."""
    f = fold_of(D["gps"] if gps is None else gps); X = X17(D); out = np.full(len(X), -np.inf)
    for k in range(NFOLD):
        m = mask & (f == k)
        if m.any(): out[m] = models[k].decision_function(X[m])
    return out

def cand_idx(slide, gps, stat, mask, gps0=None):
    """indices of the candidates: the largest statistic per slide and 4 s bin (the candidate definition), sorted by decreasing statistic."""
    i = np.where(mask)[0]
    if len(i) == 0: return i
    g0 = gps[i].min() if gps0 is None else gps0
    b = slide[i].astype(np.int64) * 10 ** 9 + np.floor((gps[i] - g0) / 4.0).astype(np.int64); o = np.lexsort((stat[i], b)); bb = b[o]; last = np.r_[bb[1:] != bb[:-1], True]
    c = i[o][last]; return c[np.argsort(-stat[c])]

def ul90(n):
    from scipy.stats import chi2
    return 0.5 * chi2.ppf(0.90, 2 * (np.asarray(n, float) + 1))
