#!/usr/bin/env python3
"""Reproducible filtering experiment for the Ruscheweyh-sigmoid HR and CR kernels.

    pip install numpy pandas opencv-python-headless scikit-image matplotlib
    python chest_xray_experiment.py --data /path/to/chest_xray --out results
    python chest_xray_experiment.py --data /path/to/chest_xray --out quick --limit 50   # quick test
    python chest_xray_experiment.py --data /path/to/chest_xray --out results_test --split test
    python chest_xray_experiment.py --data ... --image-list metrics_by_method.csv       # fixed subset

Outputs (in --out)
    settings.json                 every parameter, library version, kernel and image count
    per_image_fixed.csv           metrics per image, configurations of Table 3
    per_image_sweep.csv           metrics per image, strength sweep
    per_image_matched.csv         metrics per image, all kernels at the same PSNR
    summary_fixed.csv             mean and SD, with the published Table 3 values beside them
    summary_sweep.csv, summary_matched.csv
    paired_vs_gaussian.csv        paired differences at equal PSNR, patient-level bootstrap 95% CI
    summary_by_class.csv          the same metrics by class
    tables.tex                    LaTeX tables made from these results
    fig_tradeoff.png              SSIM against Laplacian-variance ratio over the sweep
    fig_cases.png, fig_diff.png   one case per class: full image, crop, difference maps
"""
import argparse
import hashlib
import json
import pickle
import platform
import re
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import skimage
from skimage.exposure import equalize_adapthist

# ------------------------------------------------------------------ settings
# Settings marked (your code) are those of hr_cr_xray_study.ipynb, the source of Table 3.
BORDER = cv2.BORDER_REFLECT           # (your code) edge pixel repeated
CLAHE_CLIP = 0.015                    # (your code) skimage equalize_adapthist, nbins=256, default tiles
SSIM_WIN = 7                          # (your code) skimage default: uniform 7x7, sample covariance
CR_ANCHOR = (2, 2)                    # (your code) scipy origin of a 4x4 kernel, (x, y)
GAUSS_RADIUS = 4                      # Gaussian kernels truncated at 4 sigma
STRENGTHS = (0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.5)
TARGET_PSNR = 42.0                    # dB, common operating point
N_RANDOM = 5                          # random control kernels
SEED = 2026
N_BOOT = 5000

# Reference [20]. Eq. (29) holds coefficient bounds, eq. (30) determinant bounds.
REF20 = {"29": (3 / 4, 1 / 2, 3 / 8), "30": (3 / 10, 2 / 15, 133 / 320)}

PAPER_TABLE3 = {  # SSIM, PSNR, SNR, entropy, Laplacian variance, clipped fraction
    "Original": (1.0, np.nan, 23.55, 7.2746, 0.0022, 0.0468),
    "HR_centered_sharp_0p6": (0.9849, 45.20, 21.48, 7.2831, 0.0041, 0.0476),
    "CR_centered_sharp_0p6": (0.9811, 43.79, 21.21, 7.2854, 0.0039, 0.0479),
    "Unsharp_Gaussian_sigma1_amount1": (0.9723, 42.23, 20.73, 7.2880, 0.0049, 0.0480),
    "HR_centered_sharp_1p2": (0.9493, 39.47, 19.80, 7.2946, 0.0067, 0.0482),
    "CR_centered_sharp_1p2": (0.9371, 37.98, 19.39, 7.2999, 0.0062, 0.0487),
    "HR_direct_smoothing": (0.9262, 35.52, 27.32, 7.2688, 0.0005, 0.0436),
    "CR_direct_smoothing": (0.8854, 33.55, 29.74, 7.2640, 0.0002, 0.0427),
    # Table 3 labels these filter_29_HR and filter_30_CR.
    "ref20_filter29_as_coded": (0.9408, 38.72, 19.61, 7.2973, 0.0083, 0.0478),
    "ref20_filter30_as_coded": (0.9783, 43.50, 21.27, 7.2853, 0.0048, 0.0476),
    "CLAHE": (0.7274, 17.86, 18.56, 7.6285, 0.0083, 0.0001),
}
METRICS = ["SSIM", "PSNR", "SNR", "Entropy", "LapVar", "Clipped"]


# ------------------------------------------------------------------ kernels
def rising(a, k):
    """Pochhammer symbol (a)_k."""
    out = 1.0
    for i in range(k):
        out *= a + i
    return out


def hr_matrix(n0=0):
    """h_ij = B_j(n0 + i - 1). n0 = 0 is the kernel of the paper."""
    return np.array([[1 / rising(n + 1, 2), 1 / rising(n + 1, 2) ** 2,
                      9 / rising(n + 1, 3) ** 2] for n in range(n0, n0 + 3)])


def cr_matrix(n0=0):
    """Coefficient bounds k!/(2 (n+1)_k), k = 1..4. n0 = 0 is the kernel of the paper."""
    fact = [1, 2, 6, 24]
    return np.array([[fact[k - 1] / (2 * rising(n + 1, k)) for k in range(1, 5)]
                     for n in range(n0, n0 + 4)])


def unit(k):
    return k / k.sum()


def center(k):
    """Average with the 180-degree rotation; even sizes are then convolved with a 2x2 box."""
    s = unit(k)
    s = (s + s[::-1, ::-1]) / 2
    if s.shape[0] % 2 == 0:
        out = np.zeros((s.shape[0] + 1, s.shape[1] + 1))
        for dy in (0, 1):
            for dx in (0, 1):
                out[dy:dy + s.shape[0], dx:dx + s.shape[1]] += s / 4
        s = out
    return s


def gaussian_kernel(sigma=1.0):
    n = int(np.ceil(GAUSS_RADIUS * sigma))
    r = np.arange(-n, n + 1)
    g = np.exp(-r ** 2 / (2 * sigma ** 2))
    return unit(np.outer(g, g))


CROSS4 = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]]) / 4


def ref20_published(w):
    """Mean of the four line masks of Figure 3 in [20] (vertical, horizontal, two diagonals).

    The order of the three weights along each line is assumed to be as listed in eqs (29), (30).
    The sum is not 1, so the published filters change brightness.
    """
    a, b, c = w
    k = np.zeros((3, 3))
    k[0, 1] += a; k[1, 1] += b; k[2, 1] += c
    k[1, 0] += a; k[1, 1] += b; k[1, 2] += c
    k[0, 2] += a; k[1, 1] += b; k[2, 0] += c
    k[0, 0] += a; k[1, 1] += b; k[2, 2] += c
    return k / 4


def width(k):
    """Sigma of a Gaussian with the same mean spatial variance as the centered kernel k."""
    c = k.shape[0] // 2
    y, x = np.indices(k.shape) - c
    return float(np.sqrt((k * (x * x + y * y)).sum() / 2))


def sharpening_kernels():
    rng = np.random.default_rng(SEED)
    b = np.array([1.0, 2.0, 1.0])
    ks = {"HR": center(hr_matrix()), "CR": center(cr_matrix()),
          "Gaussian": gaussian_kernel(),
          "Box3": np.full((3, 3), 1 / 9), "Binomial3": unit(np.outer(b, b)),
          "Cross4": CROSS4,   # kernel of both [20] filters in your code, at strengths 1.625 and 0.849
          "HR_n1-3": center(hr_matrix(1)), "HR_n2-4": center(hr_matrix(2)),
          "CR_n1-4": center(cr_matrix(1)), "CR_n2-5": center(cr_matrix(2))}
    # Gaussians as wide as HR and CR: these separate kernel width from kernel origin.
    ks["Gaussian_HRwidth"] = gaussian_kernel(width(ks["HR"]))
    ks["Gaussian_CRwidth"] = gaussian_kernel(width(ks["CR"]))
    for i in range(N_RANDOM):
        ks[f"Random{i + 1}"] = center(rng.random((3, 3)))
    return ks


KERNELS = sharpening_kernels()
MAIN = ["HR", "CR", "Gaussian", "Box3", "Binomial3", "Cross4"]


# ------------------------------------------------------------------ filtering
def conv(img, k, anchor=(-1, -1)):
    """True convolution. OpenCV correlates, so the kernel and its anchor are flipped."""
    k = np.asarray(k, np.float64)
    if anchor != (-1, -1):
        anchor = (k.shape[1] - 1 - anchor[0], k.shape[0] - 1 - anchor[1])
    return cv2.filter2D(img, cv2.CV_32F, k[::-1, ::-1].copy(), anchor=anchor, borderType=BORDER)


def clip01(x):
    return np.clip(x, 0.0, 1.0)


# ------------------------------------------------------------------ metrics
def psnr(a, b):
    mse = float(np.mean((a - b) ** 2, dtype=np.float64))
    return np.inf if mse == 0 else -10 * np.log10(mse)


class SSIM:
    """Same result as skimage.metrics.structural_similarity(data_range=1, win_size=7)."""

    NORM = SSIM_WIN ** 2 / (SSIM_WIN ** 2 - 1)

    def __init__(self, ref):
        self.x = ref.astype(np.float64)
        self.mx = self.blur(self.x)
        self.vx = self.NORM * (self.blur(self.x * self.x) - self.mx ** 2)

    @staticmethod
    def blur(a):
        return cv2.blur(a, (SSIM_WIN, SSIM_WIN), borderType=cv2.BORDER_REFLECT)

    def __call__(self, y):
        y = y.astype(np.float64)
        my = self.blur(y)
        vy = self.NORM * (self.blur(y * y) - my ** 2)
        cxy = self.NORM * (self.blur(self.x * y) - self.mx * my)
        c1, c2 = 0.01 ** 2, 0.03 ** 2
        s = ((2 * self.mx * my + c1) * (2 * cxy + c2)
             / ((self.mx ** 2 + my ** 2 + c1) * (self.vx + vy + c2)))
        p = SSIM_WIN // 2
        return float(s[p:-p, p:-p].mean())


def measure(y, ref, ssim):
    y = y.astype(np.float32)
    resid = y - cv2.GaussianBlur(y, (0, 0), 1.5, borderType=BORDER)
    h = np.bincount(np.rint(y * 255).astype(np.uint8).ravel(), minlength=256) / y.size
    h = h[h > 0]
    return {"SSIM": ssim(y), "PSNR": psnr(y, ref),
            "SNR": 20 * np.log10(max(float(y.std()), 1e-12) / max(float(resid.std()), 1e-12)),
            "Entropy": float(-(h * np.log2(h)).sum()),
            "LapVar": float(cv2.Laplacian(y, cv2.CV_32F, ksize=1, borderType=BORDER).var()),
            "Clipped": float(np.mean((y <= 1e-6) | (y >= 1 - 1e-6)))}


def match_strength(img, detail, target):
    """Strength whose clipped output has the target PSNR (within 0.005 dB)."""
    lam = 0.6
    for _ in range(25):
        p = psnr(clip01(img + lam * detail), img)
        if abs(p - target) < 0.005:
            return lam
        if not np.isfinite(p) or lam > 1e3:
            break
        lam *= 10 ** ((p - target) / 20)
    return np.nan


# ------------------------------------------------------------------ data
def describe(path, root):
    """Class and patient from the file name. Known patterns:
    person12_bacteria_47.jpeg, NORMAL2-IM-0123-0001.jpeg, BACTERIA-1008087-0001.jpeg."""
    name = path.name
    normal = path.parent.name.upper() == "NORMAL"
    if normal:
        cls = "normal"
        m = re.match(r"((?:NORMAL2-)?IM-\d+|NORMAL-\d+)", name, re.I)
    else:
        low = name.lower()
        cls = "bacterial" if "bacteria" in low else "viral" if "virus" in low else "pneumonia"
        m = re.match(r"(person\d+|(?:BACTERIA|VIRUS)-\d+)", name, re.I)
    return {"image": path.relative_to(root).as_posix(), "class": cls, "split": path.parent.parent.name,
            "patient": (m.group(1) if m else path.stem).lower(), "patient_known": bool(m)}


def find_images(root):
    """All images once. The Kaggle zip holds a second nested copy and __MACOSX files."""
    seen, out = set(), []
    paths = [p for p in root.rglob("*") if p.suffix.lower() in (".jpeg", ".jpg", ".png")
             and p.parent.name.upper() in ("NORMAL", "PNEUMONIA")
             and "__MACOSX" not in p.parts and not p.name.startswith("._")]
    for p in sorted(paths, key=lambda p: (len(p.parts), str(p))):
        key = (p.parent.parent.name, p.parent.name, p.name)
        if key not in seen:
            seen.add(key)
            out.append(p)
    return out


def load(path):
    g = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    return None if g is None or min(g.shape) < 32 else g


def fixed_outputs(g8, img):
    blur = {k: conv(img, KERNELS[k]) for k in ("HR", "CR", "Gaussian")}
    out = {"Original": img}
    for lam, tag in ((0.6, "0p6"), (1.2, "1p2")):
        for k in ("HR", "CR"):
            out[f"{k}_centered_sharp_{tag}"] = clip01(img + lam * (img - blur[k]))
    out["Unsharp_Gaussian_sigma1_amount1"] = clip01(2 * img - blur["Gaussian"])
    out["HR_direct_smoothing"] = clip01(conv(img, unit(hr_matrix()), (1, 1)))
    out["CR_direct_smoothing"] = clip01(conv(img, unit(cr_matrix()), CR_ANCHOR))
    out["HR_centered_smoothing"] = clip01(blur["HR"])
    out["CR_centered_smoothing"] = clip01(blur["CR"])
    out["CLAHE"] = equalize_adapthist(g8 / 255.0, clip_limit=CLAHE_CLIP, nbins=256).astype(np.float32)
    for eq, w in REF20.items():
        # Your code averages four 90-degree rotations of a signed kernel. The average is exactly
        # I + sum(w) * (I - mean of the 4 neighbours), an ordinary Laplacian sharpening.
        out[f"ref20_filter{eq}_as_coded"] = clip01(img + sum(w) * (img - conv(img, CROSS4)))
        out[f"ref20_filter{eq}_published"] = clip01(conv(img, ref20_published(w)))
    return out


def process_image(args):
    path, root = args
    cv2.setNumThreads(1)
    g8 = load(path)
    if g8 is None:
        return None
    img = g8.astype(np.float32) / 255
    info = describe(path, root)
    ssim = SSIM(img)
    base = float(cv2.Laplacian(img, cv2.CV_32F, ksize=1, borderType=BORDER).var())
    row = lambda y, **kw: {**info, **kw, **measure(y, img, ssim)}
    fixed = [row(y, method=m) for m, y in fixed_outputs(g8, img).items()]
    sweep, matched = [], []
    for name, k in KERNELS.items():
        detail = img - conv(img, k)
        if name in MAIN:
            for s in STRENGTHS:
                sweep.append(row(clip01(img + s * detail), method=name, strength=s))
        s = match_strength(img, detail, TARGET_PSNR)
        if np.isfinite(s):
            matched.append(row(clip01(img + s * detail), method=name, strength=s))
    for r in fixed + sweep + matched:
        r["LapRatio"] = r["LapVar"] / base if base > 0 else np.nan
        r["ClippedIncrease"] = r["Clipped"] - fixed[0]["Clipped"]
    return fixed, sweep, matched


# ------------------------------------------------------------------ statistics
def paired(df, ref="Gaussian"):
    """Mean paired difference (method - ref); patients, not images, are resampled."""
    rng = np.random.default_rng(SEED)
    rows = []
    for metric in ("SSIM", "SNR", "LapRatio", "Entropy", "ClippedIncrease"):
        wide = df.pivot(index="image", columns="method", values=metric)
        pat = df.drop_duplicates("image").set_index("image")["patient"].reindex(wide.index)
        for m in wide.columns:
            if m == ref:
                continue
            d = (wide[m] - wide[ref]).dropna()
            g = d.groupby(pat.reindex(d.index)).agg(["sum", "count"]).to_numpy(float)
            w = rng.multinomial(len(g), np.full(len(g), 1 / len(g)), size=N_BOOT)
            b = (w @ g[:, 0]) / (w @ g[:, 1])
            lo, hi = np.percentile(b, [2.5, 97.5])
            rows.append({"metric": metric, "method": m, "reference": ref, "images": len(d),
                         "patients": len(g), "mean_difference": d.mean(), "ci_low": lo,
                         "ci_high": hi, "share_of_images_higher": float((d > 0).mean())})
    return pd.DataFrame(rows)


def summary(df, by):
    s = df.replace(np.inf, np.nan).groupby(by, sort=False)[
        METRICS + ["LapRatio", "ClippedIncrease"] + (["strength"] if "strength" in df and "strength" not in by else [])
    ].agg(["mean", "std"])
    s.columns = ["_".join(c) for c in s.columns]
    return s.reset_index()


# ------------------------------------------------------------------ figures
def figures(sweep, matched, root, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    col = {"HR": "#0072B2", "CR": "#D55E00", "Gaussian": "#222222", "Box3": "#009E73",
           "Binomial3": "#CC79A7", "Cross4": "#7A5C00"}
    mk = {"HR": "o", "CR": "s", "Gaussian": "^", "Box3": "D", "Binomial3": "v", "Cross4": "P"}
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    t = sweep.groupby(["method", "strength"])[["SSIM", "LapRatio"]].mean()
    for m in MAIN:
        ax.plot(t.loc[m, "LapRatio"], t.loc[m, "SSIM"], color=col[m], marker=mk[m], ms=5,
                label={"Box3": r"Box $3\times3$", "Binomial3": r"Binomial $3\times3$",
                       "Cross4": "Four-neighbor mean"}.get(m, m))
    ax.set(xlabel="Laplacian variance relative to original", ylabel="SSIM to original")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "fig_tradeoff.png", dpi=300)
    plt.close(fig)

    # Stated selection rule: the image with the median matched-PSNR SSIM (HR) in each class.
    hr = matched[matched.method == "HR"].sort_values(["SSIM", "image"])
    cases = [(c, g.iloc[(len(g) - 1) // 2]["image"]) for c, g in hr.groupby("class")]
    order = {"normal": 0, "bacterial": 1, "viral": 2}
    cases.sort(key=lambda c: order.get(c[0], 9))
    show = ["Original", "HR_centered_sharp_0p6", "CR_centered_sharp_0p6",
            "Unsharp_Gaussian_sigma1_amount1", "CLAHE"]
    short = ["Original", "HR 0.6", "CR 0.6", "Gaussian 1.0", "CLAHE"]
    n = len(cases)
    f1, a1 = plt.subplots(2 * n, 5, figsize=(10, 4 * n), squeeze=False)
    # Difference maps: same crop, all three kernels at the same PSNR (TARGET_PSNR).
    f2, a2 = plt.subplots(n, 3, figsize=(7.4, 2.15 * n), squeeze=False, layout="constrained")
    strength = matched.set_index(["image", "method"])["strength"]
    hnd = None
    for i, (cls, name) in enumerate(cases):
        g8 = load(root / name)
        img = g8.astype(np.float32) / 255
        res = fixed_outputs(g8, img)
        h, w = img.shape
        s = min(h, w) // 4                         # crop shown at about 4x
        y0, x0 = int(0.40 * h), int(0.17 * w)      # same relative region in every case
        for j, (m, lab) in enumerate(zip(show, short)):
            a, b = a1[2 * i, j], a1[2 * i + 1, j]
            a.imshow(res[m], cmap="gray", vmin=0, vmax=1)
            a.add_patch(plt.Rectangle((x0, y0), s, s, fill=False, ec="#ffd400", lw=1.2))
            b.imshow(res[m][y0:y0 + s, x0:x0 + s], cmap="gray", vmin=0, vmax=1,
                     interpolation="nearest")
            if i == 0:
                a.set_title(lab, fontsize=10)
        a1[2 * i, 0].set_ylabel(cls, fontsize=10)
        a1[2 * i + 1, 0].set_ylabel("crop", fontsize=10)
        for j, m in enumerate(("HR", "CR", "Gaussian")):
            y = clip01(img + strength[(name, m)] * (img - conv(img, KERNELS[m])))
            hnd = a2[i, j].imshow((y - img)[y0:y0 + s, x0:x0 + s], cmap="RdBu_r", vmin=-0.02,
                                  vmax=0.02, interpolation="nearest")
            if i == 0:
                a2[i, j].set_title(m, fontsize=10)
        a2[i, 0].set_ylabel(cls, fontsize=10)
    for a in list(a1.flat) + list(a2.flat):
        a.set_xticks([])
        a.set_yticks([])
    f1.tight_layout(pad=0.4)
    f1.savefig(out / "fig_cases.png", dpi=300)
    f2.colorbar(hnd, ax=a2, shrink=0.7, extend="both", label="intensity change (output - original)")
    f2.savefig(out / "fig_diff.png", dpi=300)
    plt.close("all")
    return dict(cases)


# ------------------------------------------------------------------ LaTeX tables
LABEL = {"HR_centered_sharp_0p6": r"HR sharpening, $\lambda=0.6$",
         "HR_centered_sharp_1p2": r"HR sharpening, $\lambda=1.2$",
         "CR_centered_sharp_0p6": r"CR sharpening, $\lambda=0.6$",
         "CR_centered_sharp_1p2": r"CR sharpening, $\lambda=1.2$",
         "Unsharp_Gaussian_sigma1_amount1": r"Gaussian unsharp ($\sigma=1$, amount 1)",
         "HR_direct_smoothing": "HR smoothing, uncentered", "CR_direct_smoothing": "CR smoothing, uncentered",
         "HR_centered_smoothing": "HR smoothing, centered", "CR_centered_smoothing": "CR smoothing, centered",
         "ref20_filter29_as_coded": "Filter (29) of [20], sharpening adaptation",
         "ref20_filter30_as_coded": "Filter (30) of [20], sharpening adaptation",
         "ref20_filter29_published": "Filter (29) of [20], averaging masks",
         "ref20_filter30_published": "Filter (30) of [20], averaging masks",
         "Gaussian": r"Gaussian, $\sigma=1$", "Gaussian_HRwidth": "Gaussian, width of HR",
         "Gaussian_CRwidth": "Gaussian, width of CR", "Box3": r"Box $3\times3$",
         "Binomial3": r"Binomial $3\times3$", "Cross4": "Four-neighbor mean",
         "HR_n1-3": "HR, rows $n=1$ to $3$", "HR_n2-4": "HR, rows $n=2$ to $4$",
         "CR_n1-4": "CR, rows $n=1$ to $4$", "CR_n2-5": "CR, rows $n=2$ to $5$",
         **{f"Random{i + 1}": f"Random kernel {i + 1}" for i in range(N_RANDOM)}}


def latex_tables(fixed, matched, pr, out):
    lab = lambda m: LABEL.get(m, m.replace("_", r"\_"))
    pm = lambda x, n: "--" if x.isna().all() else f"${x.mean():.{n}f}\\pm{x.std():.{n}f}$"

    def table(caption, cols, head, rows):
        wide = len(cols) > 4 and len(rows) > 6
        return "\n".join([r"\begin{table}[ht]\centering\footnotesize", r"\caption{" + caption + "}",
                          r"\resizebox{\textwidth}{!}{%" if wide else "{%", r"\begin{tabular}{" + cols + "}", r"\toprule",
                          head + r" \\", r"\midrule", *[x + r" \\" for x in rows],
                          r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""])
    one = fixed.drop_duplicates("image")
    n = len(one)
    classes = [c for c in ("normal", "bacterial", "viral", "pneumonia") if (one["class"] == c).any()]
    count = pd.crosstab(one["split"], one["class"])
    t2 = [" & ".join([str(i)] + [f"{count.loc[i, c]:,}" for c in classes] + [f"{count.loc[i].sum():,}"])
          for i in count.index]
    t2.append(" & ".join(["Total"] + [f"{count[c].sum():,}" for c in classes] + [f"{n:,}"]))
    x = fixed.replace([np.inf, -np.inf], np.nan)
    order = list(dict.fromkeys(x["method"]))
    digits = [4, 2, 2, 4, 4, 4]
    t3 = [" & ".join([lab(m)] + [pm(x.loc[x.method == m, k], d) for k, d in zip(METRICS, digits)])
          for m in order]
    ci = lambda k, m, ref, d: "--" if m == ref else "${:.{d}f}$ (${:.{d}f}$, ${:.{d}f}$)".format(
        *pr[(pr.metric == k) & (pr.method == m) & (pr.reference == ref)][
            ["mean_difference", "ci_low", "ci_high"]].iloc[0], d=d)
    t4 = [" & ".join([lab(m), f"{matched.loc[matched.method == m, 'strength'].mean():.2f}",
                      f"{matched.loc[matched.method == m, 'SSIM'].mean():.4f}",
                      ci("SSIM", m, "Gaussian", 5), ci("LapRatio", m, "Gaussian", 3)])
          for m in dict.fromkeys(matched["method"])]
    t4w = [" & ".join([f"{k} minus Gaussian of the same width", ci("SSIM", k, f"Gaussian_{k}width", 5),
                       ci("LapRatio", k, f"Gaussian_{k}width", 3)]) for k in ("HR", "CR")]
    t5 = [" & ".join([lab(m)] + [pm(x.loc[(x.method == m) & (x["class"] == c), "SSIM"], 4) for c in classes])
          for m in order if m != "Original"]
    c = "c" * len(classes)
    (out / "tables.tex").write_text("% Written by chest_xray_experiment.py. Needs booktabs and graphicx.\n" + "\n".join([
        table("Images evaluated in this study.", "l" + c + "c", " & ".join(["Folder", *map(str.capitalize, classes), "Total"]), t2),
        table(f"Descriptive image-processing metrics for the {n:,} evaluated chest X-ray images (mean $\\pm$ standard deviation).",
              "lcccccc", "Method & SSIM & PSNR (dB) & SNR (dB) & Entropy (bits) & Laplacian var. & Clipped frac.", t3),
        table(f"Sharpening kernels compared at the same PSNR ({TARGET_PSNR:g} dB). Differences are paired (kernel minus Gaussian, $\\sigma=1$) with "
              "patient-level bootstrap 95\\% confidence intervals. Laplacian variance is relative to the original image.",
              "lcccc", "Kernel & Mean strength & Mean SSIM & SSIM difference (95\\% CI) & Laplacian variance difference (95\\% CI)", t4),
        table(f"HR and CR compared with Gaussian kernels of the same spatial width at {TARGET_PSNR:g} dB PSNR.",
              "lcc", "Comparison & SSIM difference (95\\% CI) & Laplacian variance difference (95\\% CI)", t4w),
        table("SSIM by class (mean $\\pm$ standard deviation).", "l" + c,
              " & ".join(["Method"] + [f"{k.capitalize()} ($n={(one['class'] == k).sum()}$)" for k in classes]), t5)]),
        encoding="utf-8")
    s = summary(fixed, ["class", "method"])
    s.to_csv(out / "summary_by_class.csv", index=False)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--limit", type=int, default=0, help="random subset size, 0 = all images")
    ap.add_argument("--image-list", type=Path, help="CSV with an 'image' column such as "
                    "train/NORMAL/IM-0546-0001.jpeg; only these images are used")
    ap.add_argument("--split", choices=["train", "val", "test"],
                    help="use only this folder of the dataset, e.g. test")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--figures-only", action="store_true",
                    help="redraw the figures from the CSV files already in --out")
    a = ap.parse_args()
    if a.figures_only:
        sweep, matched = (pd.read_csv(a.out / f"per_image_{k}.csv") for k in ("sweep", "matched"))
        print(f"Figures redrawn from {matched['image'].nunique()} images:",
              figures(sweep, matched, a.data, a.out))
        return
    a.out.mkdir(parents=True, exist_ok=True)
    paths = find_images(a.data)
    if not paths:
        raise SystemExit("No images found in NORMAL / PNEUMONIA folders under " + str(a.data))
    found = len(paths)
    if a.split:
        paths = [p for p in paths if p.parent.parent.name.lower() == a.split]
        if not paths:
            raise SystemExit(f"No images found in a '{a.split}' folder under {a.data}")
    if a.image_list:
        wanted = set(pd.read_csv(a.image_list, usecols=["image"])["image"])
        # Class and file name only: Kaggle's val images are in train in the original release.
        wanted = {tuple(w.replace("\\", "/").split("/")[-2:]) for w in wanted}
        paths = [p for p in paths if p.parts[-2:] in wanted]
        if len(paths) != len(wanted):
            raise SystemExit(f"{len(wanted)} images listed but only {len(paths)} found under {a.data}")
    if a.limit and a.limit < len(paths):
        pick = np.random.default_rng(SEED).choice(len(paths), a.limit, replace=False)
        paths = [paths[i] for i in sorted(pick)]
    print(f"{found} images found, {len(paths)} to process")

    # Finished images are kept in _cache, so an interrupted run continues where it stopped.
    # The cache is tied to this script and to the library versions.
    tag = hashlib.md5(Path(__file__).read_bytes() + cv2.__version__.encode()
                      + skimage.__version__.encode()).hexdigest()[:10]
    cache = a.out / "_cache"
    cache.mkdir(exist_ok=True)
    results = {}
    for f in sorted(cache.glob(f"{tag}_*.pkl")):
        results.update(pickle.loads(f.read_bytes()))
    key = lambda p: p.relative_to(a.data).as_posix()
    todo = [p for p in paths if key(p) not in results]
    print(f"{len(paths) - len(todo)} already finished, {len(todo)} to compute", flush=True)
    step, start = 100, time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        for i in range(0, len(todo), step):
            block = todo[i:i + step]
            new = dict(zip(map(key, block), ex.map(process_image, [(p, a.data) for p in block], chunksize=2)))
            tmp = cache / "writing.tmp"
            tmp.write_bytes(pickle.dumps(new))
            tmp.rename(cache / f"{tag}_{time.time_ns()}.pkl")
            results.update(new)
            n = i + len(block)
            left = (time.time() - start) / n * (len(todo) - n) / 60
            print(f"  {n}/{len(todo)} images, about {left:.0f} min left", flush=True)
    parts, skipped = ([], [], []), []
    for p in paths:
        if results[key(p)] is None:
            skipped.append(key(p))
        else:
            for store, rows in zip(parts, results[key(p)]):
                store.extend(rows)
    fixed, sweep, matched = (pd.DataFrame(x) for x in parts)
    for name, df in (("fixed", fixed), ("sweep", sweep), ("matched", matched)):
        df.to_csv(a.out / f"per_image_{name}.csv", index=False)

    sf = summary(fixed, ["method"])
    for j, m in enumerate(METRICS):
        sf[m + "_paper"] = [PAPER_TABLE3.get(x, (np.nan,) * 6)[j] for x in sf["method"]]
    sf.to_csv(a.out / "summary_fixed.csv", index=False)
    summary(sweep, ["method", "strength"]).to_csv(a.out / "summary_sweep.csv", index=False)
    sm = summary(matched, ["method"])
    sm.to_csv(a.out / "summary_matched.csv", index=False)
    pr = pd.concat([paired(matched)] + [
        paired(matched[matched.method.isin([k, f"Gaussian_{k}width"])], f"Gaussian_{k}width")
        for k in ("HR", "CR")], ignore_index=True)
    pr.to_csv(a.out / "paired_vs_gaussian.csv", index=False)
    latex_tables(fixed, matched, pr, a.out)
    cases = figures(sweep, matched, a.data, a.out)

    one = fixed.drop_duplicates("image")
    (a.out / "settings.json").write_text(json.dumps({
        "images_found": found, "split": a.split or "all", "image_list": a.image_list.name if a.image_list else None, "images_processed": len(one), "images_skipped": skipped,
        "patients": int(one["patient"].nunique()),
        "images_without_patient_id": int((~one["patient_known"]).sum()),
        "images_per_class": one["class"].value_counts().to_dict(),
        "resizing": "none", "input": "8-bit grayscale divided by 255; outputs kept as float32",
        "border": "reflect (edge pixel repeated)", "clahe": {"function": "skimage equalize_adapthist", "clip_limit": CLAHE_CLIP, "nbins": 256, "tiles": "default (1/8 of height and width)"},
        "ssim": {"window": "uniform 7x7, sample covariance", "K1": 0.01, "K2": 0.03, "data_range": 1},
        "laplacian": "3x3, 4-neighbour", "snr_gaussian_sigma": 1.5, "ref20_weights": REF20, "cr_anchor_xy": CR_ANCHOR,
        "strengths": STRENGTHS, "target_psnr_db": TARGET_PSNR, "seed": SEED,
        "bootstrap_resamples": N_BOOT, "figure_cases_median_ssim": cases,
        "gaussian_widths": {k: round(width(KERNELS[k]), 4) for k in ("HR", "CR")},
        "kernels": {k: np.round(v, 6).tolist() for k, v in KERNELS.items()},
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "opencv": cv2.__version__, "scikit-image": skimage.__version__, "pandas": pd.__version__}}, indent=2), encoding="utf-8")

    pd.set_option("display.width", 200, "display.max_columns", 30)
    print("\nFixed configurations (Table 3)\n", sf[["method"] + [f"{m}_mean" for m in METRICS]].round(4).to_string(index=False))
    print(f"\nAll kernels at {TARGET_PSNR} dB PSNR\n", sm[["method", "strength_mean", "SSIM_mean", "SNR_mean", "LapRatio_mean"]].round(4).to_string(index=False))
    print("\nPaired SSIM difference at equal PSNR, 95% CI\n", pr[pr.metric == "SSIM"].round(5).to_string(index=False))


if __name__ == "__main__":
    main()
