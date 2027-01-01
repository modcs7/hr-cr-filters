# HR and CR image filters: code and experiment (v1.0.0)

Code, settings and results for the image experiment of the paper
"A New Class of Analytic Functions via Ruscheweyh Derivative and Sigmoid Function, with an Exploratory Spatial Filtering Application".

| File | Content |
|---|---|
| `hr_cr_filters.py` | The HR and CR filters, for use on any image |
| `chest_xray_experiment.py` | Main experiment: fixed settings, strength sweep, comparison at equal PSNR |
| `kernel_ablation.py` | Ablation: permutations and random weights with matched support, moments and strength |
| `requirements.txt` | Exact versions of the libraries |
| `data/image_list.csv` | The 5,856 image identifiers with folder, class and patient identifier |
| `results/main/` | Settings (with random seed and exact centered kernels), summaries, per-image metrics |
| `results/ablation/` | Report, exact kernels, summaries, per-image metrics |

## Run

Download the images from https://doi.org/10.17632/rscbjbr9sj.2, then:

```
pip install -r requirements.txt
python chest_xray_experiment.py --data chest_xray --image-list data/image_list.csv --out all_equal_strength --workers 4
python kernel_ablation.py --data chest_xray --images data/image_list.csv --main all_equal_strength --out ablation --workers 4
```

`chest_xray` is the folder that contains `train` and `test`. If it also has a `val` folder with images that are repeated in `train`, remove `val` first.

## Definitions

- **Centering:** the kernel is averaged with its 180-degree rotation; a 4x4 kernel is then convolved with a 2x2 box and becomes 5x5.
- **Equal PSNR:** output = clip(I + s (I - K*I), 0, 1). Starting from s = 0.6, s is multiplied by 10^((PSNR - 42)/20) until the PSNR of the clipped output is within 0.005 dB of 42 dB (at most 25 steps). If the target is not reached, the image is excluded for that kernel; `report.json` gives the number of such cases.
- **Kernel width:** sigma = sqrt((m_xx + m_yy)/2), with the second moments of the centered unit-sum kernel.
- **Random kernels of the main experiment:** five 3x3 kernels with independent uniform(0,1) weights, centered as above (seed 2026).
- **Ablation kernels (seed 2027):** 10 permutations and 10 random kernels for each of HR and CR, with the same support as the target. The permutations are those with the closest second moments (all 9! orders for HR, 200,000 random orders for CR). The random uniform(0,1) weights are centered and multiplied by exp(a + b y^2 + c x^2 + d x y), so that unit sum and all second moments equal those of the target. `kernels.json` holds the exact values.
- **Patient identifiers** are parsed from the file names: `person<number>`, `IM-<number>`, `NORMAL2-IM-<number>`. The same number can occur in both folders or with both pneumonia types, and may then denote different patients. The main analysis merges them; `patient_id_sensitivity.csv` repeats the analysis with folder and type added to the identifier.

No images are included. This is research code and not a medical device.
