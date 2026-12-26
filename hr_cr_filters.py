"""HR and CR image filters built from Ruscheweyh-sigmoid estimates.

The filter weights come from coefficient bounds (CR) and Hankel determinant
estimates (HR) of a class of analytic functions. Each kernel can be used for
direct smoothing or, after centering, for unsharp masking:

    I_smooth = K * I
    I_sharp  = clip(I + strength * (I - K_centered * I), 0, 1)

Command line:
    python hr_cr_filters.py input.png output_folder
    python hr_cr_filters.py input_folder output_folder --filter HR --mode sharpen --strength 0.6
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import convolve
from scipy.signal import convolve2d

IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


# ---------------------------------------------------------------- kernels
def pochhammer(a, k):
    """Rising factorial (a)_k = a (a + 1) ... (a + k - 1)."""
    result = 1.0
    for i in range(k):
        result *= a + i
    return result


def hr_matrix():
    """3x3 matrix h_ij = B_j(i - 1) with
    B_1(n) = 1/(n+1)_2,  B_2(n) = 1/((n+1)_2)^2,  B_3(n) = 9/((n+1)_3)^2."""
    return np.array([[1 / pochhammer(n + 1, 2),
                      1 / pochhammer(n + 1, 2) ** 2,
                      9 / pochhammer(n + 1, 3) ** 2] for n in range(3)])


def cr_matrix():
    """4x4 matrix of coefficient bounds k! / (2 (n+1)_k), n = 0..3, k = 1..4."""
    factorial = {1: 1, 2: 2, 3: 6, 4: 24}
    return np.array([[factorial[k] / (2 * pochhammer(n + 1, k)) for k in range(1, 5)]
                     for n in range(4)])


def normalize(kernel):
    """Scale a nonnegative kernel to unit sum."""
    return kernel / kernel.sum()


def center(kernel):
    """Average with the 180-degree rotation. An even-sized kernel is also
    convolved with a 2x2 box, which gives an odd size and a central pixel."""
    k = normalize(kernel)
    k = (k + k[::-1, ::-1]) / 2
    if k.shape[0] % 2 == 0:
        k = convolve2d(k, np.full((2, 2), 0.25), mode="full")
    return normalize(k)


HR, CR = normalize(hr_matrix()), normalize(cr_matrix())
HR_CENTERED, CR_CENTERED = center(hr_matrix()), center(cr_matrix())
KERNELS = {"HR": (HR, HR_CENTERED), "CR": (CR, CR_CENTERED)}


# ---------------------------------------------------------------- filters
def smooth(image, name="HR", centered=False):
    """Direct smoothing of a 2D image in [0, 1].

    The original matrices (centered=False) are not centered, so they also
    shift the image slightly. Use centered=True to avoid the shift."""
    kernel = KERNELS[name][1 if centered else 0]
    return convolve(np.asarray(image, dtype=np.float64), kernel, mode="reflect")


def sharpen(image, name="HR", strength=0.6):
    """Unsharp masking of a 2D image in [0, 1] with the centered kernel."""
    image = np.asarray(image, dtype=np.float64)
    blurred = convolve(image, KERNELS[name][1], mode="reflect")
    return np.clip(image + strength * (image - blurred), 0.0, 1.0)


# ---------------------------------------------------------------- files
def read_gray(path):
    """Read an 8-bit or 16-bit image as grayscale in [0, 1]."""
    with Image.open(path) as im:
        if im.mode.startswith("I;16"):
            return np.asarray(im, dtype=np.float64) / 65535.0
        if im.mode in ("I", "F"):
            raise ValueError(f"Unsupported image mode {im.mode}: {path}")
        return np.asarray(im.convert("L"), dtype=np.float64) / 255.0


def save_png(path, image):
    """Save as 8-bit PNG (lossless, so no new compression artifacts)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.rint(np.clip(image, 0, 1) * 255).astype(np.uint8)).save(path)


def main():
    parser = argparse.ArgumentParser(description="Apply the HR and CR filters to images.")
    parser.add_argument("input", type=Path, help="image file or folder")
    parser.add_argument("output", type=Path, help="output folder")
    parser.add_argument("--filter", choices=["HR", "CR", "both"], default="both")
    parser.add_argument("--mode", choices=["sharpen", "smooth", "smooth-centered"], default="sharpen")
    parser.add_argument("--strength", type=float, default=0.6, help="sharpening strength (default 0.6)")
    args = parser.parse_args()

    if args.input.is_file():
        root, files = args.input.parent, [args.input]
    elif args.input.is_dir():
        root = args.input
        files = sorted(p for p in root.rglob("*")
                       if p.suffix.lower() in IMAGE_TYPES and not p.name.startswith("._"))
    else:
        parser.error(f"not found: {args.input}")
    if not files:
        parser.error(f"no images in {args.input}")

    names = ["HR", "CR"] if args.filter == "both" else [args.filter]
    for path in files:
        image = read_gray(path)
        for name in names:
            if args.mode == "sharpen":
                result, label = sharpen(image, name, args.strength), f"{name}_sharpen_{args.strength:g}"
            else:
                result, label = smooth(image, name, args.mode == "smooth-centered"), f"{name}_{args.mode}"
            save_png(args.output / label / path.relative_to(root).with_suffix(".png"), result)
    print(f"{len(files)} image(s) processed. Results in {args.output}")


if __name__ == "__main__":
    main()
