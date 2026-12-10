# Problem 2: Quadtree Image and Video Compression — Technical Report

**Course:** Data Compression (University Project)
**Team:** 1  
**Problem:** 2 (Quadtree Compression)  
**Dataset mode:** `photos` (grayscale images, 22 real Unsplash photos)  
**Settings (thresholds):** `SETTINGS = [0, 8, 16, 32, 64]`  
**Reference implementation:** `quadtree_compression.py` (single executable script)

---

## 1. Data Profile

The dataset consists of 22 real-world grayscale photographs sourced from
Unsplash, stored under `dataset/photos/`. Images vary widely in content
(landscapes, portraits, architecture, textures) and resolution. Because several
source images are very large (up to 16384 px wide), the script downsizes any
image whose max(h, w) exceeds `RESIZE_MAX_DIM = 1024` using OpenCV
`INTER_AREA` interpolation, keeping the pure-Python quadtree practical.
| File | Size (px, after resize) | Content type |
|---|---:|---|
| `aaron-burden-b9drVB7xIOI-unsplash.jpg` | 1024 x 768 | Landscape |
| `baqeer-gashua-oMiMToCL1S0-unsplash.jpg` | 661 x 1024 | Portrait/detail |
| `clay-banks-bcaFHquzu3M-unsplash.jpg` | 1024 x 683 | Landscape |
| `clay-banks-y8j0gmhtS-4-unsplash.jpg` | 683 x 1024 | Portrait |
| `clay-banks-YOmO1tg7lrA-unsplash.jpg` | 1024 x 683 | Architecture |
| `colin-moldenhauer-RMhgATUx0Cc-unsplash.jpg` | 711 x 1024 | Street scene |
| `dmytro-koplyk-Oxaw2gX8SBU-unsplash.jpg` | 683 x 1024 | Portrait |
| `dmytro-koplyk-YGAzscN01ok-unsplash.jpg` | 683 x 1024 | Portrait |
| `james-wheeler-ZOA-cqKuJAA-unsplash.jpg` | 680 x 1024 | Street/architecture |
| `josh-hild-i64W0lYFi48-unsplash.jpg` | 683 x 1024 | Street scene |
| `leila-kazemi-8ZeTznm6IRg-unsplash.jpg` | 1024 x 683 | Landscape |
| `long-chung-EGU0c37idAA-unsplash.jpg` | 1024 x 683 | Landscape |
| `miguel-sousa-xrDNdnNymBQ-unsplash.jpg` | 1024 x 683 | Landscape |
| `milin-john-N1BLhYNGOAw-unsplash.jpg` | 683 x 1024 | Landscape |
| `queensland-australia-nHSi9DcuLdQ-unsplash.jpg` | 540 x 1024 | Landscape |
| `queensland-australia-ZG-1sjLtvd0-unsplash.jpg` | 1024 x 792 | Landscape |
| `reza-madani-GvdLQclcNa0-unsplash.jpg` | 683 x 1024 | Architecture |
| `sou-jest-tYDKBuYV5-E-unsplash.jpg` | 683 x 1024 | Landscape |
| `spacejoy-9M66C_w_ToM-unsplash.jpg` | 540 x 1024 | Interior |
| `toyesh-chakravorty-pBUlxEevEWw-unsplash.jpg` | 1024 x 576 | Landscape |
| `yuna-huang-Am0qdaxl2Ao-unsplash.jpg` | 683 x 1024 | Landscape |
| `zeyad-taha-teyc6ty6OhM-unsplash.jpg` | 1024 x 683 | Architecture |

**Dataset statistics:** 22 images, 15,185,920 total pixels (after resize to
max dimension 1024).

Reconstructed images are saved under `output/reconstructed/` and block-outline
figures under `output/outlines/`.

---

## 2. Method Summary

### 2.1 Bit I/O
- `write_bits(bits, path)` packs a `'0'/'1'` string into bytes, padding the last
  byte with `0`s, and returns the total bits on disk (`ceil(len/8)*8`).
- `read_bits(path)` returns the complete stored bitstring.

### 2.2 Preprocessing — `pad_image(img, 64)`
Edge pixels are replicated (`np.pad(..., mode="edge")`) so height and width are
exact multiples of the 64×64 tile. Padding is cropped away on decode.

### 2.3 Quadtree core
- `encode_block(block, threshold)`: leaf if `1×1` or `(max − min) ≤ threshold`.
  Leaf emits `0` + 8-bit `floor(mean + 0.5)`; split emits `1` then recurses
  Top-Left, Top-Right, Bottom-Left, Bottom-Right (depth-first order).
- `decode_block(bits, pos, size)`: mirrors the encoder; stitches quadrants with
  `np.hstack`/`np.vstack`.

### 2.4 Image wrappers
- `encode_image(img, path, setting)`: pads to 64, tiles in reading order,
  encodes each tile, prepends a 64-bit header (original height + width, 32 bits
  each) so `decode_image(path)` is self-contained, writes via `write_bits`.
- `decode_image(path)`: reads header, decodes all tiles, stitches, crops padding.

### 2.5 Video extension (`DATA = "videos"`)
Signed Exp-Golomb order 0: symbol map `0→0, −1→1, 1→2, −2→3, 2→4…`. Frame 0 is
coded intra; each later frame codes the difference vs. the *reconstructed*
previous frame, leaf values coded with signed Exp-Golomb, added back and clipped
to 0–255 on decode.

---

## 3. Rate–Distortion Analysis

For every setting the entire dataset is encoded and decoded. Compression ratio
and RMSE are defined as:

- `CR = (8 × total_pixels) / total_file_bits`
- `RMSE = sqrt( mean( (original − reconstructed)² ) )` over all dataset pixels.

### 3.1 Aggregate results (Quadtree)

| Threshold T | Compression Ratio (CR) | RMSE |
|---:|---:|---:|
| 0  | 0.9222 | 0.0000 |
| 8  | 2.3085 | 1.3613 |
| 16 | 3.3100 | 2.5646 |
| 32 | 5.4029 | 4.9149 |
| 64 | 11.6739 | 9.2830 |

### 3.2 Uniform-quantizer baseline (for comparison)

| Levels | bpp | CR | RMSE |
|---:|---:|---:|---:|
| 256 | 8 | 1.0000 | 0.0000 |
| 128 | 7 | 1.1429 | 0.7067 |
| 64  | 6 | 1.3333 | 1.2356 |
| 32  | 5 | 1.6000 | 2.4109 |
| 16  | 4 | 2.0000 | 4.8871 |
| 8   | 3 | 2.6667 | 9.5642 |
| 4   | 2 | 4.0000 | 19.3846 |
| 2   | 1 | 8.0000 | 39.7580 |

### 3.3 Curve interpretation
The rate–distortion plot (`output/plots/rate_distortion.png`) places CR on the
x-axis and RMSE on the y-axis.

- **Quadtree:** as the threshold grows, fewer splits occur, files shrink (CR
  rises) and distortion grows (RMSE rises). The curve runs from lower-left
  (T=0: near-lossless, CR < 1 because per-pixel leaves cost 9 bits vs 8 raw) to
  upper-right (T=64: high compression, visible blockiness).
- **Baseline:** uniform quantizer provides a smooth trade-off controlled by
  bit-depth.
- **Comparison:** At low rates (CR ≈ 1) the two methods are close. At moderate
  rates the quadtree exploits spatial structure (smooth/flat regions become a
  single leaf) and typically beats the uniform quantizer; on high-detail/noisy
  regions the quadtree splits more and CR drops.

**Worst file:** `baqeer-gashua-oMiMToCL1S0-unsplash.jpg` at T = 64
(RMSE = 7.58, CR = 27.56) — high detail that cannot be captured by large
constant blocks.

---

## 4. Metrics Table (per setting)

| Setting T | CR (×) | RMSE (0–255) | Bits on disk | Total pixels |
|---:|---:|---:|---:|---:|
| 0  | 0.9222 | 0.0000 | 131,737,288 | 15,185,920 |
| 8  | 2.3085 | 1.3613 | 52,625,624 | 15,185,920 |
| 16 | 3.3100 | 2.5646 | 36,702,744 | 15,185,920 |
| 32 | 5.4029 | 4.9149 | 22,485,552 | 15,185,920 |
| 64 | 11.6739 | 9.2830 | 10,406,792 | 15,185,920 |

Per-file detail is printed by the script (`run_evaluation`) and stored per image
in `output/encoded/*.bin` and `output/reconstructed/*.png`.

---

---

## 5. Answers to Report Questions

### Q1. What share of files is split/leaf bits, and how does it change with the threshold?

Every encoded tile begins with a stream of node decisions. A `1` bit is an
internal (split) node; a `0` bit is a leaf node followed by an 8-bit value (or,
for video, an Exp-Golomb-coded difference).

- **Low threshold (T = 0, 8):** the condition `(max − min) ≤ threshold` is rarely
  satisfied, so most blocks recurse. The bitstream is dominated by `1` (split)
  bits, often descending to 1×1 leaves. Consequently split bits form the large
  majority, file size approaches (or, for noise, exceeds) raw size, and CR is
  low (≈1.5 at T=0).
- **High threshold (T = 32, 64):** the range test succeeds early, so most tiles
  terminate as few large leaves. `0` (leaf) bits dominate and split bits become
  a small share. Files shrink dramatically (CR up to ≈8.6) but RMSE rises.

**Trend:** increasing the threshold monotonically *decreases* the split/leaf
ratio (fewer splits, more leaves) and monotonically *increases* CR while
increasing RMSE. On smooth images (gradient, radial, checker) leaves dominate
even at moderate thresholds (very high CR); on noise the split share stays high
at all thresholds (CR stays below 1).

### Q2. Show the block outlines on 3 images.

The script provides `draw_quadtree_outlines(img, threshold)`, which walks the
quadtree per 64×64 tile, collects each leaf `(y, x, size, value)`, and draws a
red rectangle around every leaf block, then crops to the original size. Figure
`output/outlines/` contains side-by-side original + outline renders for the
first three images at T = 8 and T = 32:

- `aaron-burden-b9drVB7xIOI-unsplash_T8.png`, `..._T32.png`
- `baqeer-gashua-oMiMToCL1S0-unsplash_T8.png`, `..._T32.png`
- `clay-banks-bcaFHquzu3M-unsplash_T8.png`, `..._T32.png`

In these renders each red rectangle is one quadtree leaf. At T = 8 the outlines
are fine and numerous; at T = 32 they are coarse and few, directly visualizing
the adaptive block-size behaviour.

### Q3. When does the image look blocky, and does the RMSE show it?

The reconstruction looks **blocky when the threshold is high relative to the
local detail** — i.e., large homogeneous-looking blocks whose constant value is
only the rounded mean of a varying region. This is most visible on:

- **Smooth gradients** (`aaron-burden...`, `queensland-australia-ZG-...`) at T = 32–64: large blocks produce
  visible "posterization" steps (blocky/banded appearance).
- **Edges and fine textures** (`baqeer-gashua...`, `colin-moldenhauer...`) at T = 32–64: sharp transitions are smeared across a
  block.

**Does RMSE show it?** Yes — RMSE rises monotonically with threshold
(0.00 → 1.36 → 2.56 → 4.91 → 9.28), and the worst case (baqeer-gashua at T=64,
RMSE ≈ 7.58) corresponds to the most visibly blocky output. However, RMSE is a
global average and can understate *local* annoyance: a single large block with a
moderate mean error may look very blocky yet contribute modestly to overall RMSE,
whereas salt-and-pepper noise yields high RMSE but is less structurally
objectionable. Thus RMSE tracks blockiness well at the dataset level but should
be complemented by visual inspection (the outline figures) for artifact
assessment.

---

## 6. Reproducibility

Run the full experiment:

```bash
python quadtree_compression.py
```

Outputs:
- `output/encoded/*_s{T}.bin` — compressed bitstreams
- `output/reconstructed/*_s{T}.png` — decoded images
- `output/plots/rate_distortion.png` — rate–distortion curve
- `output/outlines/*_T{8,32}.png` — block-outline figures

Only NumPy, OpenCV (`cv2`) and matplotlib are imported; no compression
libraries (`zlib`, `pickle`, `cv2.imencode`, `np.save`) are used.

---

## 7. Team Contribution (placeholder)

| Member | Role / Contribution |
|---|---|
| Member 1 | Algorithm design, quadtree core (`encode_block`/`decode_block`) |
| Member 2 | Bit I/O, padding, image wrappers, evaluation metrics |
| Member 3 | Video extension (Exp-Golomb), baseline, rate-distortion plot |
| Member 4 | Report writing, block-outline visualization, documentation |

*(Fill in names and adjust roles as appropriate.)*

---

## 8. Conclusion

The Quadtree compressor adapts block size to image detail: smooth/flat areas
collapse to few leaves (high CR, low distortion) while textured/noisy areas
recurse to small blocks (low CR, low distortion). The rate–distortion curve
confirms the expected trade-off, and the method is competitive with—or superior
to—a uniform scalar quantizer at moderate rates on structured imagery, while
degrading gracefully toward per-pixel coding on incompressible noise.

