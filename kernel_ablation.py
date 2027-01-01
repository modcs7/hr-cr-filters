#!/usr/bin/env python3
"""Kernel ablation for the HR and CR filters, and final summaries of the main experiment.

Question: do the arrangement and the values of the HR and CR constants matter, once support,
second moments and strength are matched?

    python kernel_ablation.py --data chest_xray --images image_list.csv --main all_equal_strength --out ablation

For each target T (HR, 3x3; CR, 4x4 before and 5x5 after centering) these kernels are compared at equal PSNR:
    T                       the proposed kernel
    T_permM_##              permutations of the constants of T whose second-moment matrix is closest to that of T
    T_randM_##              independent uniform(0,1) weights with the support of T, centered in the same way and then
                            tilted exponentially: unit sum and exactly the second moments of T
    T_gaussM                flat kernel after the same tilting: truncated Gaussian with the second moments of T
    HR_improved_bound       HR with the upper bound of |H_31| in the third column instead of the attained value
All kernels are nonnegative, have unit sum and are centered (zero first moments).
"""
import argparse
import hashlib
import itertools
import json
import pickle
import re
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import fsolve

import chest_xray_experiment as ex

SEED = 2027
N_KERNELS = 10            # kernels per family
CR_POOL = 200_000         # random permutations of the 16 CR constants searched for matched moments
N_BOOT = 5000
TARGET, TOL, LAM_START, MAX_ITER, LAM_MAX = ex.TARGET_PSNR, 0.005, 0.6, 25, 1e3


# ------------------------------------------------------------------ kernels
def grid(k):
    c = k.shape[0] // 2
    return np.indices(k.shape) - c


def moments(k):
    """Second moments (yy, xx, xy) of a centered unit-sum kernel."""
    y, x = grid(k)
    return np.array([(k * y * y).sum(), (k * x * x).sum(), (k * x * y).sum()])


def tilt(k, target):
    """k * exp(a + b y^2 + c x^2 + d x y), normalized, with second moments equal to target."""
    y, x = grid(k)
    basis = np.stack([y * y, x * x, x * y]).astype(float)

    def shape(p):
        e = np.tensordot(p, basis, 1)
        w = k * np.exp(e - e.max())
        return w / w.sum()
    p, _, ok, _ = fsolve(lambda p: moments(shape(p)) - target, np.zeros(3), full_output=True)
    w = shape(p)
    if ok != 1 or np.abs(moments(w) - target).max() > 1e-8:
        return None
    return w


def unique(kernels, n, known=()):
    out = []
    for k in kernels:
        if all(np.abs(k - o).max() > 1e-9 for o in [*known, *out]):
            out.append(k)
        if len(out) == n:
            break
    return out


def hr_with_bound():
    """HR matrix whose third column holds the improved upper bound of |H_31| instead of the attained value."""
    h = ex.hr_matrix()
    for n in range(3):
        l2, l3, l4 = (ex.rising(n + 1, j) for j in (2, 3, 4))
        terms = np.array([1 / l2 ** 3, 9 / l3 ** 2, 12 / (l4 * l2)])
        h[n, 2] = np.sqrt(145) / 12 * np.sqrt((terms ** 2).sum())
    return h


def build_kernels():
    rng = np.random.default_rng(SEED)
    out = {}
    for t, raw in (("HR", ex.hr_matrix()), ("CR", ex.cr_matrix())):
        base = ex.center(raw)
        target = moments(base)
        out[t] = base
        v = raw.ravel()
        # permutations with the closest second moments: all 9! for HR, a random pool for CR
        if t == "HR":
            idx = np.array(list(itertools.permutations(range(9))))
        else:
            idx = np.argsort(rng.random((CR_POOL, 16)), axis=1)
        eye = np.eye(v.size).reshape(v.size, *raw.shape)
        lin = np.array([moments(ex.center(e)) for e in eye])          # moments are linear in the weights
        dist = np.abs(v[idx] @ lin / v.sum() - target).max(axis=1)
        best = (ex.center(v[idx[j]].reshape(raw.shape)) for j in np.argsort(dist, kind="stable"))
        four = [base, base.T, base[:, ::-1], base[:, ::-1].T]
        for i, k in enumerate(unique(best, N_KERNELS, four), 1):
            out[f"{t}_permM_{i:02d}"] = k
        n = 0
        while n < N_KERNELS:
            m = tilt(ex.center(rng.random(raw.shape)), target)
            if m is None:
                continue
            n += 1
            out[f"{t}_randM_{n:02d}"] = m
        out[f"{t}_gaussM"] = tilt(np.full(base.shape, 1 / base.size), target)
    out["HR_improved_bound"] = ex.center(hr_with_bound())
    return out


KERNELS = build_kernels()


def family(name):
    return re.sub(r"_\d+$", "", name)


# ------------------------------------------------------------------ one image
class FastSSIM:
    """Same definition as chest_xray_experiment.SSIM."""

    def __init__(self, x):
        self.x = x.astype(np.float64)
        b = ex.SSIM.blur
        self.mx = b(self.x)
        self.mx2 = self.mx ** 2
        self.vx = ex.SSIM.NORM * (b(self.x * self.x) - self.mx ** 2)

    def __call__(self, y):
        y = y.astype(np.float64)
        b = ex.SSIM.blur
        c1, c2, f = 0.01 ** 2, 0.03 ** 2, ex.SSIM.NORM
        my, yy, xy = b(y), b(cv2.multiply(y, y)), b(cv2.multiply(self.x, y))
        mxy, my2 = cv2.multiply(self.mx, my), cv2.multiply(my, my)
        vy, cxy = cv2.subtract(yy, my2), cv2.subtract(xy, mxy)
        top = cv2.multiply(cv2.addWeighted(mxy, 2, mxy, 0, c1), cv2.addWeighted(cxy, 2 * f, cxy, 0, c2))
        low = cv2.multiply(cv2.addWeighted(self.mx2, 1, my2, 1, c1), cv2.addWeighted(self.vx, 1, vy, f, c2))
        s = cv2.divide(top, low)
        p = ex.SSIM_WIN // 2
        return float(s[p:-p, p:-p].mean())


def process(args):
    path, name = args
    cv2.setNumThreads(1)
    g = ex.load(path)
    if g is None:
        return None
    img = g.astype(np.float32) / 255
    ssim = FastSSIM(img)
    lap0 = float(cv2.Laplacian(img, cv2.CV_32F, ksize=1, borderType=ex.BORDER).var())
    rows = []
    for k, kernel in KERNELS.items():
        detail = img - ex.conv(img, kernel)
        lam, ok, y = LAM_START, False, np.empty_like(img)
        for it in range(1, MAX_ITER + 1):
            cv2.scaleAdd(detail, lam, img, y)
            np.clip(y, 0, 1, out=y)
            sq = cv2.norm(y, img, cv2.NORM_L2SQR)
            p = np.inf if sq == 0 else -10 * np.log10(sq / img.size)
            if abs(p - TARGET) < TOL:
                ok = True
                break
            if not np.isfinite(p) or lam > LAM_MAX:
                break
            lam = float(lam * 10 ** ((p - TARGET) / 20))
        rows.append((name, k, lam if ok else np.nan, p if ok else np.nan, ssim(y) if ok else np.nan,
                     float(cv2.Laplacian(y, cv2.CV_32F, ksize=1, borderType=ex.BORDER).var()) / lap0
                     if ok and lap0 > 0 else np.nan, it))
    return rows


# ------------------------------------------------------------------ statistics
def bootstrap(values, ids):
    """Mean and 95% CI of each column; patients are resampled."""
    code, u = pd.factorize(ids)
    n = np.bincount(code).astype(float)
    v = np.stack([np.bincount(code, weights=c) for c in values.T], axis=1)
    rng, q = np.random.default_rng(SEED), []
    for _ in range(N_BOOT // 250):
        w = rng.multinomial(len(u), np.full(len(u), 1 / len(u)), size=250).astype(float)
        q.append((w @ v) / (w @ n)[:, None])
    q = np.concatenate(q)
    return values.mean(axis=0), np.percentile(q, 2.5, axis=0), np.percentile(q, 97.5, axis=0)


def ablation_tables(df, info, out):
    wide = df.pivot(index="image", columns="kernel", values="SSIM")
    lap = df.pivot(index="image", columns="kernel", values="LapRatio")
    complete = wide.notna().all(axis=1)
    wide, lap = wide[complete], lap[complete]
    ids = info.loc[wide.index, "patient"].to_numpy()
    mean = wide.mean()
    per_kernel = pd.DataFrame({"family": pd.Series({k: family(k) for k in mean.index}), "SSIM_mean": mean,
                               "LapRatio_mean": lap.mean(), "strength_mean": df.groupby("kernel")["strength"].mean(),
                               "width": pd.Series({k: ex.width(KERNELS[k]) for k in mean.index})})
    for j, m in enumerate(("yy", "xx", "xy")):
        per_kernel[f"moment_{m}"] = [moments(KERNELS[k])[j] for k in per_kernel.index]
    per_kernel.rename_axis("kernel").to_csv(out / "ablation_per_kernel.csv")
    rows = []
    for t in ("HR", "CR"):
        fams = [f"{t}_{s}" for s in ("permM", "randM", "gaussM")]
        if t == "HR":
            fams.append("HR_improved_bound")
        cols = [[k for k in wide if family(k) == f] for f in fams]
        d = np.stack([wide[t].to_numpy() - wide[c].mean(axis=1).to_numpy() for c in cols], axis=1)
        m, lo, hi = bootstrap(d, ids)
        for i, (f, c) in enumerate(zip(fams, cols)):
            v = mean[c]
            mm = np.array([np.abs(moments(KERNELS[k]) - moments(KERNELS[t])).max() for k in c])
            rows.append({"target": t, "family": f, "kernels": len(c), "target_SSIM": mean[t], "family_SSIM_mean": v.mean(),
                         "family_SSIM_min": v.min(), "family_SSIM_max": v.max(), "difference": m[i], "ci_low": lo[i],
                         "ci_high": hi[i], "family_kernels_above_target": int((v > mean[t]).sum()),
                         "largest_moment_mismatch": mm.max(), "images": len(wide)})
    res = pd.DataFrame(rows)
    res.to_csv(out / "ablation_summary.csv", index=False)
    return per_kernel, res, int((~complete).sum())


def figure(per_kernel, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = [("permM", "Permutations"), ("randM", "Random weights"), ("gaussM", "Gaussian weights")]
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 2.5), sharey=True)
    for ax, t, c in zip(axes, ("HR", "CR"), ("#0072B2", "#D55E00")):
        for i, (f, _) in enumerate(names):
            v = per_kernel.loc[per_kernel.family == f"{t}_{f}", "SSIM_mean"].to_numpy()
            off = np.linspace(-0.25, 0.25, len(v)) if len(v) > 1 else [0]
            ax.plot(v, i + np.asarray(off), "o", ms=4, color="#777777", alpha=0.8, mec="none")
        ax.axvline(per_kernel.loc[t, "SSIM_mean"], color=c, lw=1.8)
        ax.set_title(f"{t} (line) and control kernels (dots)", fontsize=10)
        ax.set_xlabel("Mean SSIM at 42 dB PSNR")
        ax.set_yticks(range(len(names)), [n for _, n in names])
        ax.ticklabel_format(axis="x", useOffset=False)
        ax.xaxis.set_major_locator(plt.MaxNLocator(5))
        ax.grid(axis="x", alpha=0.25)
    axes[0].invert_yaxis()
    fig.tight_layout()
    fig.savefig(out / "fig_ablation.png", dpi=300)
    plt.close(fig)


def main_summaries(main_dir, info, out):
    """Tables of the main experiment that the editor asked for."""
    fixed, sweep, matched = (pd.read_csv(main_dir / f"per_image_{k}.csv") for k in ("fixed", "sweep", "matched"))
    fixed, sweep, matched = (d[d["image"].isin(info.index)] for d in (fixed, sweep, matched))
    g = sweep[(sweep.method == "Gaussian") & (sweep.strength == 0.6)].assign(method="Gaussian_0p6")
    both = pd.concat([fixed, g], ignore_index=True)
    ex.summary(both, ["method"]).to_csv(out / "table_fixed.csv", index=False)
    ex.summary(both, ["class", "method"]).to_csv(out / "table_by_class.csv", index=False)
    ids = {"id": info["patient"], "folder_id": info["split"] + "/" + info["patient"],
           "folder_type_id": info["split"] + "/" + info["class"] + "/" + info["patient"]}
    pairs = [("HR", "Gaussian"), ("CR", "Gaussian"), ("HR", "Gaussian_HRwidth"), ("CR", "Gaussian_CRwidth")]
    rows = []
    for metric in ("SSIM", "LapRatio"):
        w = matched.pivot(index="image", columns="method", values=metric)
        d = np.stack([(w[a] - w[b]).to_numpy() for a, b in pairs], axis=1)
        for key, series in ids.items():
            m, lo, hi = bootstrap(d, series.loc[w.index].to_numpy())
            for i, (a, b) in enumerate(pairs):
                rows.append({"metric": metric, "kernel": a, "reference": b, "patient_key": key,
                             "patients": series.loc[w.index].nunique(), "difference": m[i], "ci_low": lo[i],
                             "ci_high": hi[i], "share_of_images_higher": float((d[:, i] > 0).mean())})
    pd.DataFrame(rows).to_csv(out / "patient_id_sensitivity.csv", index=False)
    counts = matched.groupby("method")["image"].nunique()
    err = (matched["PSNR"] - ex.TARGET_PSNR).abs()
    return {"images": int(matched["image"].nunique()), "kernel_image_pairs": int(len(matched)),
            "pairs_without_match": int(matched["image"].nunique() * len(counts) - len(matched)),
            "largest_psnr_error_db": float(err.max()), "strength_min": float(matched["strength"].min()),
            "strength_max": float(matched["strength"].max())}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--images", type=Path, required=True, help="image_list.csv")
    ap.add_argument("--main", type=Path, required=True, help="folder with per_image_*.csv")
    ap.add_argument("--out", type=Path, default=Path("ablation"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="first images only, for a quick test")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    info = pd.read_csv(a.images).set_index("image")
    if a.limit:
        info = info.sample(min(a.limit, len(info)), random_state=SEED).sort_index()
    missing = [i for i in info.index if not (a.data / i).is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} listed images not found, for example {missing[0]}")

    (a.out / "kernels.json").write_text(json.dumps({k: v.tolist() for k, v in KERNELS.items()}, indent=1), encoding="utf-8")
    tag = hashlib.md5(Path(__file__).read_bytes() + Path(ex.__file__).read_bytes()).hexdigest()[:10]
    cache = a.out / "_cache"
    cache.mkdir(exist_ok=True)
    done = {}
    for f in sorted(cache.glob(f"{tag}_*.pkl")):
        done.update(pickle.loads(f.read_bytes()))
    todo = [i for i in info.index if i not in done]
    print(f"{len(KERNELS)} kernels | {len(info) - len(todo)} images finished, {len(todo)} to compute", flush=True)
    start = time.time()
    with ProcessPoolExecutor(a.workers) as pool:
        for s in range(0, len(todo), 100):
            block = todo[s:s + 100]
            new = dict(zip(block, pool.map(process, [(a.data / i, i) for i in block], chunksize=2)))
            tmp = cache / "writing.tmp"
            tmp.write_bytes(pickle.dumps(new))
            tmp.rename(cache / f"{tag}_{time.time_ns()}.pkl")
            done.update(new)
            n = s + len(block)
            print(f"  {n}/{len(todo)} images, about {(time.time() - start) / n * (len(todo) - n) / 60:.0f} min left", flush=True)
    df = pd.DataFrame([r for i in info.index if done[i] for r in done[i]],
                      columns=["image", "kernel", "strength", "PSNR", "SSIM", "LapRatio", "iterations"])
    df.to_csv(a.out / "ablation_per_image.csv.gz", index=False, float_format="%.7g")
    per_kernel, res, dropped = ablation_tables(df, info, a.out)
    figure(per_kernel, a.out)
    report = {"seed": SEED, "kernels_per_family": N_KERNELS, "images": int(df["image"].nunique()),
              "images_dropped_incomplete": dropped, "unmatched_pairs": int(df["SSIM"].isna().sum()),
              "search": {"target_psnr_db": TARGET, "tolerance_db": TOL, "start_strength": LAM_START,
                         "max_iterations": MAX_ITER, "max_strength": LAM_MAX,
                         "largest_error_db": float((df["PSNR"] - TARGET).abs().max()),
                         "median_iterations": float(df["iterations"].median()), "largest_iterations": int(df["iterations"].max())},
              "main_experiment": main_summaries(a.main, info, a.out)}
    p = info["patient"]
    report["patient_ids"] = {
        "id": int(p.nunique()), "folder_id": int((info["split"] + p).nunique()),
        "folder_type_id": int((info["split"] + info["class"] + p).nunique()),
        "ids_in_both_folders": int((info.groupby("patient")["split"].nunique() > 1).sum()),
        "ids_with_two_types": int((info.groupby("patient")["class"].nunique() > 1).sum()),
        "largest_number_of_images_per_id": int(info.groupby("patient").size().max())}
    (a.out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    pd.set_option("display.width", 220, "display.max_columns", 20)
    print(res.drop(columns=["images"]).round(5).to_string(index=False))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
