"""Pixel-restricted two-detector coherent statistics, implemented from the published formulas of the constrained likelihood for two
co-aligned detectors. feats(A, B) takes aligned 1 s series A (H1), B (L1), [m, 4096] at 4096 Hz, and returns a dict of [m] arrays
(NAMES, EXTRA and rho per resolution). No files are read or written; run as a script it prints the statistics of a self-check
(a common wavelet in noise against noise only)."""
import numpy as np
FS = 4096; LAG = 45; RES = (128, 256, 512, 1024); FLO, FHI = 20.0, 500.0; BPP = 0.01
NAMES = ("rho", "cc", "enpix", "lratio", "csign", "alag", "ires")
OFF = np.concatenate([np.arange(-105, -59), np.arange(60, 106)])
EXTRA = ("rho_off", "cc_off")
def _stft(x, n):
    hop = n // 4; nt = (x.shape[1] - n) // hop + 1; idx = np.arange(n)[None, :] + hop * np.arange(nt)[:, None]
    F = np.fft.rfft(x[:, idx] * np.hanning(n).astype(np.float32), axis=2); f = np.fft.rfftfreq(n, 1.0 / FS); k = (f >= FLO) & (f <= FHI)
    return np.transpose(F[:, :, k], (0, 2, 1)).astype(np.complex64), f[k]
def _one_res(A, B, n):
    H, f = _stft(A, n); L, _ = _stft(B, n); m = len(A)
    pH = np.abs(H) ** 2; pL = np.abs(L) ** 2
    H = H / np.sqrt(np.median(pH.reshape(m, -1), 1) / np.log(2.0) + 1e-30)[:, None, None]; L = L / np.sqrt(np.median(pL.reshape(m, -1), 1) / np.log(2.0) + 1e-30)[:, None, None]
    pH = np.abs(H) ** 2; pL = np.abs(L) ** 2; P = (pH + pL).reshape(m, -1); npx = P.shape[1]; k = max(4, int(round(BPP * npx)))
    thr = np.partition(P, npx - k, axis=1)[:, npx - k]; sel = (P >= thr[:, None]).reshape(pH.shape)
    Ea = (pH * sel).sum((1, 2)); Eb = (pL * sel).sum((1, 2)); G = (H * np.conj(L) * sel).sum(2)
    lags = np.arange(-LAG, LAG + 1); ph = np.exp(2j * np.pi * np.outer(f, lags) / FS).astype(np.complex64)
    C = (G @ ph).real; j = np.abs(C).argmax(1); Cb = C[np.arange(m), j]
    rt = np.sqrt(((Ea - Eb) / 2.0) ** 2 + Cb ** 2); Lk = (Ea + Eb) / 2.0 + rt; En = Ea + Eb - Lk; Ec = Cb ** 2 / (rt + 1e-30)
    cc = Ec / (Ec + En + 1e-30)
    Co = np.abs((G @ np.exp(2j * np.pi * np.outer(f, OFF) / FS).astype(np.complex64)).real).max(1); rto = np.sqrt(((Ea - Eb) / 2.0) ** 2 + Co ** 2)
    Eco = Co ** 2 / (rto + 1e-30); cco = Eco / (Eco + (Ea + Eb) / 2.0 - rto + 1e-30)
    return dict(rho_off=np.sqrt(Eco * cco), cc_off=cco, rho=np.sqrt(Ec * cc), cc=cc, enpix=En / sel.sum((1, 2)), lratio=0.5 * np.log((Ea + 1e-30) / (Eb + 1e-30)), csign=np.sign(Cb), alag=np.abs(lags[j]).astype(float))
def feats(A, B, batch=1024):
    A = np.asarray(A, np.float32); B = np.asarray(B, np.float32); out = {k: [] for k in NAMES + EXTRA}; out.update({f"rho_r{i}": [] for i in range(len(RES))})
    for c0 in range(0, len(A), batch):
        a = A[c0:c0 + batch]; b = B[c0:c0 + batch]; R = [_one_res(a, b, n) for n in RES]; rr = np.stack([r["rho"] for r in R]); ib = rr.argmax(0); ar = np.arange(len(a))
        for k in NAMES[:-1] + EXTRA: out[k].append(np.stack([r[k] for r in R])[ib, ar])
        out["ires"].append(ib.astype(float))
        for i in range(len(RES)): out[f"rho_r{i}"].append(rr[i])
    return {k: (np.concatenate(v).astype(np.float64) if v else np.empty(0)) for k, v in out.items()}
if __name__ == "__main__":
    rg = np.random.default_rng(0); t = np.arange(4096) / FS; w = np.exp(-((t - 0.5) / 0.03) ** 2) * np.sin(2 * np.pi * 80 * t) * 8
    a = rg.normal(size=(8, 4096)); b = rg.normal(size=(8, 4096)); a[:4] += w; b[:4] -= np.roll(w, 20)
    F = feats(a, b); print({k: np.round(v, 2) for k, v in F.items() if k in NAMES + EXTRA})
