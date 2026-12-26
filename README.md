# HR and CR image filters

Python code for the two image filters in the paper:

> A. S. Tayyah, S. H. Hadi, M. H. Alsalihi, "A New Class of Analytic Functions via Ruscheweyh Derivative and Sigmoid Function with Applications in Medical Image Enhancement."

The filter weights come from mathematical estimates for a class of analytic functions:

- **HR** (3x3): Hankel determinant estimates
- **CR** (4x4, or 5x5 after centering): coefficient bounds

The step from these estimates to filter weights is heuristic.

## Install

```
pip install -r requirements.txt
```

## Use

Apply both filters to one image or to a folder:

```
python hr_cr_filters.py input.png results
python hr_cr_filters.py my_images results --filter HR --mode sharpen --strength 0.6
```

| Option | Values | Default |
|---|---|---|
| `--filter` | `HR`, `CR`, `both` | `both` |
| `--mode` | `sharpen`, `smooth`, `smooth-centered` | `sharpen` |
| `--strength` | sharpening strength (the paper uses 0.6 and 1.2) | `0.6` |

Use it in Python:

```python
from hr_cr_filters import read_gray, sharpen, smooth

image = read_gray("input.png")                 # grayscale, 0 to 1
sharp = sharpen(image, "HR", strength=0.6)
soft = smooth(image, "CR")
```

Images are converted to grayscale and saved as 8-bit PNG files.

## Method

Each matrix is divided by its sum. For sharpening, the kernel is centered (averaged with its 180-degree rotation; the 4x4 kernel is also convolved with a 2x2 box) and used in

```
I_sharp = clip(I + strength * (I - K * I), 0, 1)
```

Borders are handled by reflection.

## Data

The paper uses the chest X-ray images of Kermany et al., available at https://doi.org/10.17632/rscbjbr9sj.2. No images are included here.

## Note

This is research code for exploratory image processing. It is not a medical device and has not been tested for diagnosis.
