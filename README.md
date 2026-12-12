# fluor-bench

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ShahStudioz/fluor-bench/blob/main/notebooks/benchmark.ipynb)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)

Benchmarking classical and deep learning cell segmentation pipelines on synthetic fluorescence microscopy physics and real Hoechst-stained nuclei (BBBC039).

## Motivation

Evaluating fluorescence segmentation only on manual annotations has two practical limits: hand-drawn masks do not tell you the true underlying photon counts (so intensity error cannot be measured directly), and public datasets rarely cover the low-photon regime needed to keep phototoxicity down in live-cell imaging. On top of that, raw cell count error (`|Pred - True|`) often looks fine even when segmentation is failing, because false positives and false negatives cancel out. `fluor-bench` pairs a deterministic optical forward model with 1-to-1 instance matching (`IoU >= 0.50` and `IoU >= 0.75`), photometric error tracking, and validation on real BBBC039 U2OS nuclei.

![Synthetic Fluorescence Comparison Across SNR](results/synthetic_visual_comparison.png)

## Optical Forward Model (`src/generator.py`)

Each `256x256` synthetic frame is generated deterministically (`np.random.default_rng`) in five steps:

1. **Cells & touching placement:** Elliptical cells with low-order Fourier contour perturbations (`radius = 6-14 px`), varied peak brightness (~3x dim-to-bright range), and smooth dome profiles `(1 - rho^2)^gamma`. Roughly 30% of cells are placed as kissing pairs or triples with Voronoi (`min-rho`) ownership at contact seams so cells do not swallow each other.
2. **Diffraction blur (PSF):** 2D Gaussian convolution (`psf_sigma = 1.3 px`).
3. **Uneven background:** Off-center low-frequency 2D vignetting and slight linear tilt scaled around `bg_level = 25.0` photons.
4. **Poisson-Gaussian noise:** Expected photons (`blurred_signal * photon_budget + background`) passed through Poisson shot noise plus Gaussian readout noise (`read_noise = 4.0`), clipped at `0`.
5. **Empirical SNR:** Computed per frame as `(mean_cell - mean_bg) / std_bg` using the ground-truth instance mask.

## Quantitative Results

### 1. Synthetic SNR Sweep (5 seeds x 30 cells per level)

Three pipelines were tested across 8 photon budgets (`350` down to `6`, covering `SNR = 17.3` to `0.47`, 40 frames / 120 runs total) on a Colab T4 GPU:
- `Classical (Otsu)`: rolling-ball background subtraction (`r = 30`), global Otsu threshold, and smoothed distance-transform watershed.
- `Classical (Rolling Ball + Li)`: same pipeline using Li minimum cross-entropy thresholding for sparse, mixed-brightness fluorescence.
- `Cellpose (DL)`: pretrained Cellpose 4.x (`CellposeModel`, default `diameter=None`), with intensities measured on the same rolling-ball subtracted image.

![Synthetic SNR Comparison](results/fig1_synthetic_snr_comparison.png)

Summary across five SNR levels from [results/synthetic_benchmark.csv](results/synthetic_benchmark.csv) (5-seed means):

| Budget | Mean SNR | Method | F1 @ 0.50 | F1 @ 0.75 | Mean IoU | FP / frame | \|Count Err\| | FP + FN | Rel Area Err | Rel Int Err | Pearson *r* |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 350 | 17.32 | Classical (Otsu) | 0.816 | 0.435 | 0.745 | 5.4 | 0.2 | 11.0 | 25.0% | 16.8% | 0.991 |
| 350 | 17.32 | Classical (RB + Li) | 0.983 | **0.956** | **0.891** | 0.2 | 0.6 | 1.0 | **11.5%** | **5.6%** | 0.994 |
| 350 | 17.32 | Cellpose (DL) | **1.000** | 0.453 | 0.736 | **0.0** | **0.0** | **0.0** | 26.2% | 16.8% | **1.000** |
| 55 | 3.49 | Classical (Otsu) | 0.752 | 0.346 | 0.727 | 6.8 | 1.0 | 14.6 | 26.4% | 14.7% | 0.984 |
| 55 | 3.49 | Classical (RB + Li) | 0.987 | **0.745** | **0.825** | 0.2 | 0.4 | 0.8 | **16.3%** | **8.0%** | 0.991 |
| 55 | 3.49 | Cellpose (DL) | **0.993** | 0.260 | 0.714 | **0.2** | **0.0** | **0.4** | 28.5% | 15.5% | **0.998** |
| 18 | 1.21 | Classical (Otsu) | 0.685 | 0.234 | 0.699 | 9.2 | 1.2 | 18.8 | 27.4% | **9.7%** | 0.974 |
| 18 | 1.21 | Classical (RB + Li) | 0.786 | **0.383** | **0.734** | 12.4 | 9.2 | 15.6 | **17.1%** | 19.7% | 0.970 |
| 18 | 1.21 | Cellpose (DL) | **0.901** | 0.188 | 0.680 | **2.6** | **0.6** | **5.8** | 31.3% | 11.4% | **0.980** |
| 10 | 0.72 | Classical (Otsu) | 0.260 | 0.025 | 0.646 | 101.0 | 90.4 | 111.6 | **18.2%** | 60.8% | 0.929 |
| 10 | 0.72 | Classical (RB + Li) | 0.182 | 0.005 | 0.620 | 130.4 | 116.4 | 144.4 | 26.1% | 83.9% | 0.883 |
| 10 | 0.72 | Cellpose (DL) | **0.686** | **0.146** | **0.659** | **6.6** | **4.0** | **17.2** | 32.4% | **16.4%** | **0.941** |
| 6 | 0.47 | Classical (Otsu) | **0.124** | 0.002 | 0.594 | 149.0 | 130.8 | 167.2 | 19.6% | 115.6% | 0.926 |
| 6 | 0.47 | Classical (RB + Li) | 0.083 | 0.004 | **0.603** | 139.2 | 116.6 | 161.8 | **19.6%** | 132.2% | 0.866 |
| 6 | 0.47 | Cellpose (DL) | 0.123\* | **0.015** | 0.131\* | **1.2** | **25.6** | **28.0** | 28.0%\* | **39.7%\*** | **0.930\*** |

\*At `SNR = 0.47`, Cellpose returns `0` masks (`0` FP) on 4 of 5 seeds. `Mean IoU` averages `0.0` on those empty frames, while area, intensity, and Pearson *r* come from the one seed with matched true positives (`F1 = 0.615`).

### 2. Real Microscopy Validation on BBBC039 (20 Hoechst U2OS Nuclei Images)

All three methods were evaluated on 20 evenly spaced `520x696` images from Broad BBBC039 (`bg_radius = 35`, `min_distance = 10`, `min_area_px = 40`).

![BBBC039 Quantitative Comparison](results/fig2_bbbc039_comparison.png)

Summary from [results/bbbc039_benchmark.csv](results/bbbc039_benchmark.csv) (mean ± SD across 20 images):

| Method | F1 @ 0.50 | F1 @ 0.75 | Mean IoU | \|Count Err\| | FP + FN | Rel Area Err | Pearson *r* | Runtime (s/img) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Classical (Otsu) | 0.870 ± 0.070 | 0.786 ± 0.120 | 0.884 ± 0.037 | 15.75 ± 8.32 | 24.45 ± 12.59 | 11.3% ± 4.9% | 0.924 ± 0.051 | **3.89 ± 0.32** |
| Classical (RB + Li) | 0.851 ± 0.118 | 0.737 ± 0.181 | 0.819 ± 0.039 | 15.55 ± 9.41 | 26.15 ± 14.25 | 22.5% ± 7.0% | 0.957 ± 0.029 | 3.99 ± 0.32 |
| **Cellpose (DL)** | **0.957 ± 0.039** | **0.927 ± 0.057** | **0.924 ± 0.023** | **5.15 ± 3.69** | **7.55 ± 4.33** | **5.9% ± 2.3%** | **0.977 ± 0.020** | 7.74 ± 0.31 |

![BBBC039 Visual Comparison](results/bbbc039_visual_comparison.png)

## Failure Analysis

- **Low-SNR failure modes differ sharply:** Below `SNR ~ 1.0`, thresholding breaks down into noise speckles. Otsu and Rolling Ball + Li jump from `<13` to `101-149` false positives per frame (`F1 = 0.08-0.26`) and integrated intensity error climbs to `84-132%`. Cellpose fails conservatively instead: at `SNR = 0.72` it still reaches `F1 = 0.686` with `6.6` FP/frame, and at `SNR = 0.47` it abstains (`0` FP on 4/5 seeds).
- **Raw counts hide offsetting errors:** At `SNR = 17.3`, Classical (Otsu) has a raw count error of only `|Pred - True| = 0.2` cells/frame, yet makes `11.0` total detection errors (`5.4` FP + `5.6` FN, `F1 = 0.816`). Bright cells push the global Otsu threshold up, shrinking dim cells below `IoU = 0.50` so each eroded cell counts as both an FP and an FN.
- **Synthetic-to-real domain shift:** On synthetic images with soft `(1 - rho^2)^gamma` PSF edges, Rolling Ball + Li beats both Otsu and Cellpose on strict boundary overlap (`F1@0.75 = 0.956` vs. `0.453`; area error `11.5%` vs. `26.2%`) because pretrained Cellpose favors crisper nuclear boundaries. On crowded real BBBC039 nuclei, the order reverses: Li's lower threshold bleeds across neighboring nuclei (`Rel Area Err = 22.5%`, `F1 = 0.851`), falling behind both Otsu (`F1 = 0.870`) and Cellpose (`F1 = 0.957`, `F1@0.75 = 0.927`, `Rel Area Err = 5.9%`).
- **Relative brightness holds up under mask shrinkage:** Even with 15-28% area or absolute intensity underestimation (Cellpose on synthetic frames, or Otsu at moderate SNR), relative brightness ordering across cells stays high (`Pearson r = 0.97-1.00` down to `SNR = 1.2`).

## Repo Layout & Quickstart

```text
fluor-bench/
├── notebooks/
│   └── benchmark.ipynb                      # Colab T4 GPU benchmark notebook
├── results/
│   ├── synthetic_benchmark.csv              # 120-row 3-way synthetic sweep
│   ├── bbbc039_benchmark.csv                # 60-row 3-way BBBC039 results
│   ├── fig1_synthetic_snr_comparison.png    # 2x2 SNR curves (300 DPI)
│   ├── fig2_bbbc039_comparison.png          # 1x3 BBBC039 bar chart (300 DPI)
│   ├── synthetic_visual_comparison.png      # 4x5 synthetic comparison grid
│   └── bbbc039_visual_comparison.png        # 3x4 BBBC039 nuclei grid
├── src/
│   ├── generator.py                         # Synthetic fluorescence forward model
│   ├── classical.py                         # Rolling-ball + Li/Otsu + watershed
│   ├── dl_baseline.py                       # Cellpose 4.x wrapper
│   ├── bbbc039.py                           # BBBC039 loader & mask decoder
│   ├── metrics.py                           # Vectorized IoU, matching & photometry
│   └── plots.py                             # Figure generation from CSVs
└── requirements.txt
```

### Local CPU Run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python -m src.generator   # synthetic physics preview
python -m src.classical   # classical pipeline across 4 SNR tiers
python -m src.metrics     # classical multi-seed SNR sweep
python -m src.plots       # regenerate figures from saved CSVs
```

### GPU Benchmark (Colab)

Open [notebooks/benchmark.ipynb](notebooks/benchmark.ipynb) on a **T4 GPU** runtime (or use the Colab badge above) to install `cellpose`, run the full 120-frame synthetic sweep and 20-image BBBC039 validation, and download the zipped results.

## Next Steps

- Multi-frame time-lapse stacks with Brownian/directed motion to benchmark sub-pixel 2D Gaussian spot localization and Hungarian tracking under photobleaching.
- Self-supervised denoising (Noise2Void / Noise2Self) ahead of segmentation to measure how far the `SNR ~ 1.0` cliff shifts without increasing illumination dose.
- Fine-tuning a lightweight U-Net or StarDist model on PSF-matched synthetic pairs to close the high-SNR boundary gap (`F1@0.75 = 0.45 -> >0.90`) while keeping low-SNR stability.
