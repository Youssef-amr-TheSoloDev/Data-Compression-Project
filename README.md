# Problem 2: Quadtree Image and Video Compression

University Data Compression Project Coursework — Team 1, Problem 2.

## Overview

Lossy Quadtree compression for grayscale images (with an optional video
extension), implemented strictly according to the provided SRS. Adaptively
splits image blocks into quadtrees based on local pixel variance, using larger
blocks in smooth areas and smaller blocks in detailed areas.

## Features

- **Bit I/O**: `write_bits` / `read_bits` — pack/unpack `'0'/'1'` strings to/from bytes
- **Preprocessing**: `pad_image` — edge replication to multiples of 64×64 tiles
- **Quadtree core**: `encode_block` / `decode_block` — depth-first (TL,TR,BL,BR)
- **Image wrappers**: `encode_image` / `decode_image` — self-contained bitstream with embedded header
- **Video extension**: `encode_video` / `decode_video` — signed Exp-Golomb order 0, inter-frame prediction from reconstructed previous frame
- **Evaluation**: CR and RMSE across all `SETTINGS`, uniform-quantizer baseline
- **Visualization**: rate–distortion plot + quadtree block-outline figures

## Libraries Used (SRS-compliant only)

- **NumPy** — array operations
- **OpenCV (cv2)** — image reading/resizing
- **matplotlib** — plotting

No compression libraries (`zlib`, `pickle`, `cv2.imencode`, `np.save`) are used.

## Quick Start

```bash
# Clone the repo
git clone <your-repo-url>
cd Data-Compression-Project

# Place your grayscale images under dataset/photos/ (or use the included 22 Unsplash photos)

# Run the full evaluation
python quadtree_compression.py
```

## Configuration

Edit the top of `quadtree_compression.py`:

```python
TEAM = 1              # [Insert Team Number]
PROBLEM = 2
DATA = "photos"       # "photos" or "videos"
SETTINGS = [0, 8, 16, 32, 64]   # quadtree threshold values
TILE = 64             # quadtree tile side
RESIZE_MAX_DIM = 1024 # downsize large images for practical processing
```

## Outputs

| Path | Description |
|---|---|
| `output/encoded/*_s{T}.bin` | Compressed bitstreams per image per setting |
| `output/reconstructed/*_s{T}.png` | Decoded/reconstructed images |
| `output/plots/rate_distortion.png` | Rate–distortion curve (Quadtree vs baseline) |
| `output/outlines/*_T{8,32}.png` | Quadtree block-outline visualizations |
| `report.md` | Full technical report |

## Metrics Summary (22 photos, RESIZE_MAX_DIM=1024)

| Threshold T | CR (×) | RMSE (0–255) |
|---:|---:|---:|
| 0  | 0.9222 | 0.0000 |
| 8  | 2.3085 | 1.3613 |
| 16 | 3.3100 | 2.5646 |
| 32 | 5.4029 | 4.9149 |
| 64 | 11.6739 | 9.2830 |

## Project Structure

```
Data-Compression-Project/
├── quadtree_compression.py   # Main implementation (executable)
├── report.md                 # Technical report
├── README.md                 # This file
├── dataset/
│   └── photos/               # Input grayscale images (22 Unsplash photos)
└── output/
    ├── encoded/              # Compressed bitstreams (*.bin)
    ├── reconstructed/        # Decoded images (*.png)
    ├── plots/                # Rate-distortion plot
    └── outlines/             # Block-outline figures
```

## Requirements

- Python 3.8+
- numpy
- opencv-python (cv2)
- matplotlib

Install dependencies:

```bash
pip install numpy opencv-python matplotlib
```

## License

University coursework project.