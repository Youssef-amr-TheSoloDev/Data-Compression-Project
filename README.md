# Quadtree Image Compression

Lossy Quadtree compression for grayscale images — University Data Compression coursework (Team 1, Problem 2).

Adaptively splits image blocks into quadtrees based on local pixel variance: **larger blocks in smooth areas, smaller blocks in detailed areas.** Implemented strictly to the SRS, using only NumPy, OpenCV, and matplotlib — no ready-made compression libraries.

<div align="center">

![Python](https://img.shields.io/badge/python-3.8%2B-blue?logo=python)
![NumPy](https://img.shields.io/badge/numpy-1.x-013243?logo=numpy)
![OpenCV](https://img.shields.io/badge/opencv-4.x-5C3EE8?logo=opencv)
![matplotlib](https://img.shields.io/badge/matplotlib-3.x-11557c?logo=matplotlib)
![Status](https://img.shields.io/badge/status-complete-brightgreen)
![License](https://img.shields.io/badge/license-MIT-blue)

</div>

## Table of Contents

<details>
<summary>Click to expand</summary>

- [Quadtree Image Compression](#quadtree-image-compression)
  - [Table of Contents](#table-of-contents)
  - [Features](#features)
  - [Preview](#preview)
  - [Getting Started](#getting-started)
    - [Prerequisites](#prerequisites)
    - [Installation](#installation)
    - [Quick Start](#quick-start)
  - [Configuration](#configuration)
  - [Project Structure](#project-structure)
  - [How It Works](#how-it-works)
    - [1. Bit I/O](#1-bit-io)
    - [2. Preprocessing — `pad_image`](#2-preprocessing--pad_image)
    - [3. Quadtree core — `encode_block` / `decode_block`](#3-quadtree-core--encode_block--decode_block)
    - [4. Image wrappers — `encode_image` / `decode_image`](#4-image-wrappers--encode_image--decode_image)
    - [5. Evaluation \& baseline](#5-evaluation--baseline)
  - [Results](#results)
    - [Reading the curve](#reading-the-curve)
  - [Compression Comparison](#compression-comparison)
  - [Libraries](#libraries)
  - [Contributing](#contributing)
  - [License](#license)
  - [Acknowledgments](#acknowledgments)

</details>

---

## Features

| Feature | Description |
|---|---|
| **Adaptive Quadtree** | Depth-first splitting (TL → TR → BL → BR); a block becomes a leaf when it's `1×1` or `max − min ≤ threshold`. |
| **Bit-level I/O** | `write_bits` / `read_bits` pack/unpack `'0'/'1'` strings to/from raw bytes — no compression libraries. |
| **Self-contained bitstream** | A 64-bit header (original height + width, 32 bits each) is embedded, so `decode_image(path)` needs no out-of-band metadata. |
| **Tile padding** | `pad_image` replicates edge pixels to 64×64 tile multiples; padding is cropped away on decode. |
| **Evaluation harness** | Compression Ratio (CR) and RMSE across all `SETTINGS`, plus a uniform-quantizer baseline for comparison. |
| **Visualizations** | Rate–distortion curve (Quadtree vs. baseline) and quadtree block-outline figures. |
| **SRS-compliant** | Only NumPy, OpenCV (`cv2`), and matplotlib; no `zlib`, `pickle`, `cv2.imencode`, or `np.save`. |

---

## Preview

The previews below are **auto-generated** when you run the script (they live under `output/`, which is gitignored).

<table align="center">
  <tr>
    <td align="center">
      <img src="output/plots/rate_distortion.png" alt="Rate–Distortion Curve" width="700"/>
      <br/><br/>
      Compression ratio (CR) vs. RMSE — Quadtree (red) versus the uniform-quantizer baseline (blue). Moving right = more compression, more distortion.
    </td>
  </tr>
  <tr>
    <td align="center">
      <strong>Red rectangles = quadtree leaf blocks.</strong> Fine outlines at low thresholds; coarse outlines at high thresholds.
    </td>
  </tr>
</table>

- `aaron-burden-..._T8.png` / `..._T32.png`
- `baqeer-gashua-..._T8.png` / `..._T32.png`
- `clay-banks-..._T8.png` / `..._T32.png`

> Tip: Run `python quadtree_compression.py` to regenerate all previews and reconstructions.

---

## Getting Started

### Prerequisites

- Python 3.8+
- `pip`

### Installation

```bash
# Clone the repo
git clone <your-repo-url>
cd Data-Compression-Project

# Install dependencies
pip install numpy opencv-python matplotlib
```

### Quick Start

```bash
# Place grayscale images under dataset/photos/
# (22 Unsplash photos are already included.)

# Run the full evaluation
python quadtree_compression.py
```

The script encodes and decodes every image at each `SETTING`, writes metrics, and saves:
- `output/encoded/*_s{T}.bin` — compressed bitstreams
- `output/reconstructed/*_s{T}.png` — decoded images
- `output/plots/rate_distortion.png` — rate–distortion curve
- `output/outlines/*_T{8,32}.png` — block-outline figures

---

## Configuration

Edit the top of `quadtree_compression.py`:

```python
TEAM = 1              # [Insert Team Number]
PROBLEM = 2
DATA = "photos"       # "photos" or "videos"
SETTINGS = [0, 8, 16, 32, 64]   # quadtree threshold values
TILE = 64             # quadtree tile side (power of 2)
RESIZE_MAX_DIM = 1024 # downsize large images for practical processing
```

| Constant | Meaning |
|---|---|
| `TEAM` / `PROBLEM` | Coursework identifiers (Team 1, Problem 2). |
| `DATA` | Dataset mode — `"photos"` (grayscale images). |
| `SETTINGS` | Quadtree threshold values to evaluate. |
| `TILE` | Tile side length (64×64 blocks). |
| `RESIZE_MAX_DIM` | Images wider/taller than this are downscaled proportionally. |

---

## Project Structure

```
Data-Compression-Project/
├── quadtree_compression.py   # Main implementation (executable)
├── report.md                 # Full technical report
├── README.md                 # This file
├── dataset/
│   └── photos/               # Input grayscale images (22 Unsplash photos)
└── output/                   # Generated at runtime (gitignored)
    ├── encoded/              # Compressed bitstreams (*.bin)
    ├── reconstructed/        # Decoded images (*.png)
    ├── plots/                # Rate-distortion plot
    └── outlines/             # Block-outline figures
```

<details>
<summary>View key source files</summary>

| File | Role |
|---|---|
| `quadtree_compression.py` | Bit I/O, padding, quadtree core, image wrappers, evaluation, baseline, visualizations, and `main()`. |
| `report.md` | Technical report: method, rate–distortion analysis, per-file metrics, and answers to report questions. |

</details>

---

## How It Works

### 1. Bit I/O
`write_bits` packs a `'0'/'1'` string into bytes (padding the last byte with zeros) and returns total bits on disk. `read_bits` reverses the process. All sizes are computed from bits actually written — no hidden metadata.

### 2. Preprocessing — `pad_image`
Edge pixels are replicated (`np.pad(..., mode="edge")`) so height and width are exact multiples of the 64×64 tile. Padding is cropped away after decoding.

### 3. Quadtree core — `encode_block` / `decode_block`
- **Leaf condition:** block is `1×1` **or** `max − min ≤ threshold`.
- **Leaf output:** `0` + 8-bit `floor(mean + 0.5)`.
- **Split output:** `1` then recurse Top-Left → Top-Right → Bottom-Left → Bottom-Right (depth-first order).
- `decode_block` mirrors the encoder and stitches quadrants with `np.hstack`/`np.vstack`.

### 4. Image wrappers — `encode_image` / `decode_image`
Each image is padded, tiled in reading order, and encoded tile-by-tile. A 64-bit header (original height + width) is prepended, making the bitstream fully self-contained. `decode_image` reads the header, decodes all tiles, stitches them, and crops the padding.

### 5. Evaluation & baseline
For every `SETTING`, the full dataset is encoded and decoded:
- `CR = (8 × total_pixels) / total_file_bits`
- `RMSE = sqrt( mean((original − reconstructed)²) )`

A uniform-scalar-quantizer baseline (levels 256 → 2) is computed for comparison on the rate–distortion curve.

---

## Results

Evaluated on **22 Unsplash photos** (15,185,920 total pixels after resizing to max dimension 1024).

| Threshold T | CR (×) | RMSE (0–255) |
|---:|---:|---:|
| 0 | 0.9222 | 0.0000 |
| 8 | 2.3085 | 1.3613 |
| 16 | 3.3100 | 2.5646 |
| 32 | 5.4029 | 4.9149 |
| 64 | 11.6739 | 9.2830 |

### Reading the curve
- **Low threshold (T = 0–8):** blocks split often → many `1` (split) bits, files approach raw size, CR ≈ 1, near-lossless (RMSE ≈ 0).
- **High threshold (T = 32–64):** blocks terminate early as few large leaves → `0` (leaf) bits dominate, files shrink (CR up to ≈ 11.7×), RMSE rises, and output looks blockier on detailed regions.

The quadtree exploits spatial structure (smooth regions collapse to single leaves) and is competitive with — often superior to — the uniform quantizer at moderate rates on structured imagery.

---

## Compression Comparison

See how the same image changes across thresholds — **original image → layers of compression**. As `T` rises, blocks merge into fewer, larger leaves, so file size drops (CR rises) while detail is lost (RMSE rises).

| Original (T = 0) | T = 8 | T = 32 | T = 64 |
|:---:|:---:|:---:|:---:|
| ![T=0](output/reconstructed/aaron-burden-b9drVB7xIOI-unsplash.jpg_s0.png) | ![T=8](output/reconstructed/aaron-burden-b9drVB7xIOI-unsplash.jpg_s8.png) | ![T=32](output/reconstructed/aaron-burden-b9drVB7xIOI-unsplash.jpg_s32.png) | ![T=64](output/reconstructed/aaron-burden-b9drVB7xIOI-unsplash.jpg_s64.png) |
| near-lossless, CR ≈ 1 | CR ≈ 2.3 | CR ≈ 5.4 | CR ≈ 11.7 |

Example shown: `aaron-burden-b9drVB7xIOI-unsplash.jpg`. These reconstructions live under `output/reconstructed/` and are regenerated every run by `python quadtree_compression.py` (the `output/` folder is gitignored, so run the script first to see the images locally).


## Libraries

| Library | Use |
|---|---|
| **NumPy** | Array operations, padding, stacking, metrics. |
| **OpenCV (`cv2`)** | Grayscale image reading and proportional resizing (`INTER_AREA`). |
| **matplotlib** | Rate–distortion plot and block-outline figures (`Agg` backend). |

No compression libraries (`zlib`, `pickle`, `cv2.imencode`, `np.save`) are used — every bit is written by hand.

---

## Contributing

University coursework project — contributions are welcome via pull request or issue.

1. Fork the repo and create your branch (`git checkout -b feature/your-feature`).
2. Make your changes and run `python quadtree_compression.py` to verify.
3. Commit and push (`git push origin feature/your-feature`).
4. Open a pull request describing your change.

Please keep to the SRS-compliant library set (NumPy, OpenCV, matplotlib only).

---

## License

MIT License

Copyright (c) 2026 Youssef-amr-TheSoloDev

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

---

## Acknowledgments

- **Dataset:** 22 grayscale photographs sourced from [Unsplash](https://unsplash.com) (photographers credited in `dataset/photos/` filenames).
- **Course:** University Data Compression Project — Team 1, Problem 2.

<p align="center">
  <b>Quadtree Image Compression</b> • Built for Data Compression coursework
</p>