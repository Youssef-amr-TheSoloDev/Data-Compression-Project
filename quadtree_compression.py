"""
Problem 2: Quadtree Image Compression
======================================
University Data Compression Project Coursework.

Lossy Quadtree compression for grayscale images, implemented strictly
according to the provided SRS.

Permitted libraries only: NumPy, OpenCV (cv2) / imageio / Pillow (read/resize),
matplotlib.  No ready-made compression libraries (cv2.imencode, zlib, pickle,
np.save) are used.
"""

import os
import math

import numpy as np
import cv2

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ===========================================================================
# 2. GLOBAL CONFIGURATION  (exact names/values required by the SRS)
# ===========================================================================
TEAM = 1              # [Insert Team Number]
PROBLEM = 2
DATA = "photos"       # "photos" or "videos"
SETTINGS = [0, 8, 16, 32, 64]   # quadtree threshold values

TILE = 64             # quadtree tile side (must be a power of 2)
RESIZE_MAX_DIM = 1024  # resize images whose max(h, w) exceeds this (keeps
                       # pure-Python quadtree practical on large real photos)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset", DATA)
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
ENCODED_DIR = os.path.join(OUTPUT_DIR, "encoded")
RECON_DIR = os.path.join(OUTPUT_DIR, "reconstructed")
PLOT_DIR = os.path.join(OUTPUT_DIR, "plots")
OUTLINE_DIR = os.path.join(OUTPUT_DIR, "outlines")

for _d in (OUTPUT_DIR, ENCODED_DIR, RECON_DIR, PLOT_DIR, OUTLINE_DIR):
    os.makedirs(_d, exist_ok=True)


# ===========================================================================
# 3. BIT I/O & PREPROCESSING
# ===========================================================================
def write_bits(bits, path):
    """Pack a string of '0'/'1' into bytes (pad last byte with 0s) and write.

    Returns the total number of bits on disk (bytes written * 8), which
    includes any final padding bits.  This is ``total_file_bits`` for CR.
    """
    n = len(bits)
    padding = (8 - n % 8) % 8
    padded = bits + "0" * padding
    data = bytearray()
    for i in range(0, len(padded), 8):
        data.append(int(padded[i:i + 8], 2))
    with open(path, "wb") as f:
        f.write(data)
    return len(padded)


def read_bits(path):
    """Read a binary file and return all bits as one continuous '0'/'1' string."""
    with open(path, "rb") as f:
        raw = f.read()
    return "".join(format(b, "08b") for b in raw)


def pad_image(img, tile):
    """Pad a 2D uint8 image by repeating edge pixels so height/width are exact
    multiples of ``tile``.  Returns the padded uint8 image."""
    img = np.asarray(img, dtype=np.uint8)
    h, w = img.shape
    new_h = ((h + tile - 1) // tile) * tile
    new_w = ((w + tile - 1) // tile) * tile
    pad_h = new_h - h
    pad_w = new_w - w
    if pad_h == 0 and pad_w == 0:
        return img.copy()
    padded = np.pad(img, ((0, pad_h), (0, pad_w)), mode="edge")
    return padded.astype(np.uint8)


# ===========================================================================
# 4. QUADTREE CORE ALGORITHM
# ===========================================================================
def round_half_up(x):
    """Round to nearest integer, halves rounded up: floor(x + 0.5)."""
    return int(np.floor(x + 0.5))


def encode_block(block, threshold):
    """Recursively quadtree-encode a square block whose side is a power of 2.

    Leaf condition: block is 1x1 OR (max_pixel - min_pixel) <= threshold.
      Leaf output : '0' + 8-bit binary of floor(mean + 0.5)
    Split output  : '1' + TL + TR + BL + BR  (depth-first, exact order).

    Returns the complete bitstring for the block.
    """
    h, w = block.shape
    mn = int(block.min())
    mx = int(block.max())
    if h == 1 or (mx - mn) <= threshold:
        val = round_half_up(block.mean())
        return "0" + format(val, "08b")
    half = h // 2
    tl = block[:half, :half]
    tr = block[:half, half:]
    bl = block[half:, :half]
    br = block[half:, half:]
    return ("1"
            + encode_block(tl, threshold)
            + encode_block(tr, threshold)
            + encode_block(bl, threshold)
            + encode_block(br, threshold))


def decode_block(bits, pos, size):
    """Decode a block of side ``size`` starting at bit index ``pos``.

    '0' => leaf (read 8 bits, fill size x size).
    '1' => split (recursively decode TL, TR, BL, BR at size/2 and stitch).

    Returns (block_array, next_position).
    """
    flag = bits[pos]
    pos += 1
    if flag == "0":
        val = int(bits[pos:pos + 8], 2)
        pos += 8
        block = np.full((size, size), val, dtype=np.uint8)
        return block, pos
    half = size // 2
    tl, pos = decode_block(bits, pos, half)
    tr, pos = decode_block(bits, pos, half)
    bl, pos = decode_block(bits, pos, half)
    br, pos = decode_block(bits, pos, half)
    top = np.hstack((tl, tr))
    bottom = np.hstack((bl, br))
    block = np.vstack((top, bottom))
    return block, pos


# ===========================================================================
# 4.3 IMAGE WRAPPER FUNCTIONS
# ===========================================================================
def _tile_bits_image(padded, setting):
    """Concatenate encode_block bitstrings for every 64x64 tile in reading
    order (row by row, left to right, top to bottom).  No header."""
    parts = []
    ph, pw = padded.shape
    for i in range(0, ph, TILE):
        for j in range(0, pw, TILE):
            tile = padded[i:i + TILE, j:j + TILE]
            parts.append(encode_block(tile, setting))
    return "".join(parts)


def encode_image(img, path, setting):
    """Encode a grayscale image (2D uint8) to ``path`` using quadtree tiles.

    A 64-bit header (original height + width, 32 bits each) is prepended so
    that decode_image(path) can recover the original dimensions without any
    out-of-band information.

    Returns the total number of bits written to disk.
    """
    img = np.asarray(img, dtype=np.uint8)
    h, w = img.shape
    padded = pad_image(img, TILE)
    bits = format(h, "032b") + format(w, "032b")
    bits += _tile_bits_image(padded, setting)
    return write_bits(bits, path)


def decode_image(path):
    """Decode a quadtree-encoded image from ``path``.

    Reads the header (original H/W), reconstructs every 64x64 tile with
    decode_block, stitches them with np.hstack/np.vstack, and crops the
    padding to return the original 2D uint8 image dimensions.
    """
    bits = read_bits(path)
    pos = 0
    h = int(bits[pos:pos + 32], 2); pos += 32
    w = int(bits[pos:pos + 32], 2); pos += 32
    ph = ((h + TILE - 1) // TILE) * TILE
    pw = ((w + TILE - 1) // TILE) * TILE
    nth = ph // TILE
    ntw = pw // TILE

    rows = []
    for i in range(nth):
        row_tiles = []
        for j in range(ntw):
            tile, pos = decode_block(bits, pos, TILE)
            row_tiles.append(tile)
        rows.append(np.hstack(row_tiles))
    padded = np.vstack(rows).astype(np.uint8)
    recon = padded[:h, :w].astype(np.uint8)
    return recon

# ===========================================================================
# 5. DATASET (self-contained synthetic grayscale "photos")
# ===========================================================================
def build_dataset():
    """Return the sorted list of image files already present in DATASET_DIR.

    With real photos placed under dataset/photos/, no synthetic images are
    generated.  Returns the filename list (used only for display in main()).
    """
    os.makedirs(DATASET_DIR, exist_ok=True)
    existing = [f for f in os.listdir(DATASET_DIR)
                if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp",
                                       ".tif", ".tiff"))]
    return sorted(existing)


def load_dataset():
    """Load all images from DATASET_DIR as grayscale (name, uint8 array).

    Images whose max(h, w) exceed RESIZE_MAX_DIM are downscaled proportionally
    (OpenCV INTER_AREA) so the pure-Python quadtree runs in reasonable time on
    large real-world photos.
    """
    images = []
    names = sorted(f for f in os.listdir(DATASET_DIR)
                   if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp",
                                          ".tif", ".tiff")))
    for name in names:
        img = cv2.imread(os.path.join(DATASET_DIR, name),
                         cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        h, w = img.shape
        if max(h, w) > RESIZE_MAX_DIM:
            scale = RESIZE_MAX_DIM / float(max(h, w))
            new_w = max(1, int(round(w * scale)))
            new_h = max(1, int(round(h * scale)))
            img = cv2.resize(img, (new_w, new_h),
                             interpolation=cv2.INTER_AREA)
        images.append((name, img))
    return images



# ===========================================================================
# 6. METRICS, EVALUATION & UNIFORM-QUANTIZER BASELINE
# ===========================================================================
def compute_rmse(original, recon):
    """Root Mean Square Error over all pixels."""
    diff = original.astype(np.float64) - recon.astype(np.float64)
    return float(np.sqrt(np.mean(diff ** 2)))


def uniform_quantize(img, levels):
    """Uniform scalar quantizer baseline.

    Quantizes [0, 255] into ``levels`` reconstruction levels; each pixel is
    stored with ceil(log2(levels)) bits.  Returns (recon_uint8, bpp).
    """
    levels = int(levels)
    step = 256.0 / levels
    q = np.floor(img.astype(np.float64) / step).astype(np.int32)
    q = np.clip(q, 0, levels - 1)
    recon = (q * step + step / 2.0)
    recon = np.clip(recon, 0, 255).astype(np.uint8)
    bpp = max(1, int(math.ceil(math.log2(levels))))
    return recon, bpp


def run_evaluation(images):
    """For every SETTING, encode/decode the whole dataset and collect CR/RMSE.

    Returns a list of per-setting result dicts and the single worst file
    (highest RMSE) observed across all settings.
    """
    results = []
    worst_file = None  # dict with name, setting, rmse, cr
    for setting in SETTINGS:
        total_pixels = 0
        total_bits = 0
        total_sse = 0.0
        per_file = []
        for name, img in images:
            h, w = img.shape
            total_pixels += h * w
            enc_path = os.path.join(ENCODED_DIR,
                                    "{}_s{}.bin".format(name, setting))
            bits_on_disk = encode_image(img, enc_path, setting)
            total_bits += bits_on_disk
            recon = decode_image(enc_path)
            # also store reconstruction for possible reuse
            rec_path = os.path.join(RECON_DIR,
                                    "{}_s{}.png".format(name, setting))
            cv2.imwrite(rec_path, recon)
            rmse = compute_rmse(img, recon)
            total_sse += (rmse ** 2) * (h * w)
            cr = (8.0 * h * w) / bits_on_disk
            per_file.append({
                "name": name,
                "pixels": h * w,
                "bits": bits_on_disk,
                "rmse": rmse,
                "cr": cr,
            })
            if worst_file is None or rmse > worst_file["rmse"]:
                worst_file = {
                    "name": name,
                    "setting": setting,
                    "rmse": rmse,
                    "cr": cr,
                    "pixels": h * w,
                    "bits": bits_on_disk,
                }
        overall_rmse = math.sqrt(total_sse / total_pixels)
        cr = (8.0 * total_pixels) / total_bits
        results.append({
            "setting": setting,
            "cr": cr,
            "rmse": overall_rmse,
            "total_bits": total_bits,
            "total_pixels": total_pixels,
            "per_file": per_file,
        })
    return results, worst_file


def run_baseline(images):
    """Uniform-quantizer baseline across a range of rates.

    Returns list of (bpp, cr, rmse) points for the whole dataset.
    """
    levels_list = [256, 128, 64, 32, 16, 8, 4, 2]
    points = []
    for levels in levels_list:
        total_pixels = 0
        total_sse = 0.0
        for name, img in images:
            recon, bpp = uniform_quantize(img, levels)
            total_pixels += img.shape[0] * img.shape[1]
            diff = img.astype(np.float64) - recon.astype(np.float64)
            total_sse += float(np.sum(diff ** 2))
        bpp = max(1, int(math.ceil(math.log2(levels))))
        total_bits = total_pixels * bpp
        cr = (8.0 * total_pixels) / total_bits
        rmse = math.sqrt(total_sse / total_pixels)
        points.append({"levels": levels, "bpp": bpp, "cr": cr, "rmse": rmse})
    return points



# ===========================================================================
# 7. VISUALIZATION (rate-distortion plot + quadtree block outlines)
# ===========================================================================
def get_leaf_blocks(block, threshold, y=0, x=0):
    """Recursively collect quadtree leaf blocks as (y, x, size, value)."""
    leaves = []
    h, w = block.shape
    mn = int(block.min())
    mx = int(block.max())
    if h == 1 or (mx - mn) <= threshold:
        leaves.append((y, x, h, round_half_up(block.mean())))
    else:
        half = h // 2
        leaves += get_leaf_blocks(block[:half, :half], threshold, y, x)
        leaves += get_leaf_blocks(block[:half, half:], threshold, y, x + half)
        leaves += get_leaf_blocks(block[half:, :half], threshold, y + half, x)
        leaves += get_leaf_blocks(block[half:, half:], threshold, y + half,
                                  x + half)
    return leaves


def draw_quadtree_outlines(img, threshold):
    """Return an RGB image of ``img`` with red rectangles around every
    quadtree leaf block (tile-aware, then cropped to original size)."""
    padded = pad_image(img, TILE)
    ph, pw = padded.shape
    vis = np.stack([padded] * 3, axis=-1).astype(np.uint8)
    for i in range(0, ph, TILE):
        for j in range(0, pw, TILE):
            tile = padded[i:i + TILE, j:j + TILE]
            for (y, x, size, val) in get_leaf_blocks(tile, threshold):
                oy, ox = i + y, j + x
                # draw rectangle border
                vis[oy, ox:ox + size] = [255, 0, 0]
                vis[oy + size - 1, ox:ox + size] = [255, 0, 0]
                vis[oy:oy + size, ox] = [255, 0, 0]
                vis[oy:oy + size, ox + size - 1] = [255, 0, 0]
    return vis[:img.shape[0], :img.shape[1]]


def plot_rate_distortion(results, baseline_points, out_path):
    """Rate-Distortion curve: Quadtree (per setting) vs Uniform baseline."""
    plt.figure(figsize=(8, 5))
    qt_cr = [r["cr"] for r in results]
    qt_rmse = [r["rmse"] for r in results]
    qt_set = [r["setting"] for r in results]
    plt.plot(qt_cr, qt_rmse, "o-", label="Quadtree (threshold=setting)",
             color="tab:red")
    for cr, rmse, st in zip(qt_cr, qt_rmse, qt_set):
        plt.annotate("T={}".format(st), (cr, rmse),
                     textcoords="offset points", xytext=(6, 6), fontsize=8)
    if baseline_points:
        b_cr = [p["cr"] for p in baseline_points]
        b_rmse = [p["rmse"] for p in baseline_points]
        plt.plot(b_cr, b_rmse, "s--", label="Uniform Quantizer baseline",
                 color="tab:blue")
    plt.xlabel("Compression Ratio (CR = 8*pixels / file_bits)")
    plt.ylabel("RMSE (grayscale, 0-255)")
    plt.title("Problem 2 - Rate-Distortion Curve (dataset: {})".format(DATA))
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_outlines(images, thresholds, out_dir):
    """Save block-outline figures for a few images at given thresholds."""
    chosen = images[:3] if len(images) >= 3 else images
    for name, img in chosen:
        for th in thresholds:
            vis = draw_quadtree_outlines(img, th)
            fig, axes = plt.subplots(1, 2, figsize=(9, 4))
            axes[0].imshow(img, cmap="gray", vmin=0, vmax=255)
            axes[0].set_title("Original: {}".format(name))
            axes[0].axis("off")
            axes[1].imshow(vis)
            axes[1].set_title("Quadtree leaves (T={})".format(th))
            axes[1].axis("off")
            fig.suptitle("Problem 2 - Block Outlines: {} (T={})".format(name, th))
            fig.tight_layout(rect=[0, 0.03, 1, 0.92])
            safe = name.rsplit(".", 1)[0]
            fig.savefig(os.path.join(out_dir, "{}_T{}.png".format(safe, th)),
                        dpi=150)
            plt.close(fig)


# ===========================================================================
# 8. MAIN
# ===========================================================================
def main():
    print("=" * 64)
    print("Problem 2: Quadtree Compression  |  TEAM = {}".format(TEAM))
    print("DATA = {}  |  SETTINGS = {}".format(DATA, SETTINGS))
    print("=" * 64)

    names = build_dataset()
    images = load_dataset()
    if not images:
        print("ERROR: no images found in", DATASET_DIR)
        return
    print("Loaded {} image(s) from {} (RESIZE_MAX_DIM={})".format(
        len(images), DATA, RESIZE_MAX_DIM))
    for name, img in images:
        print("   {:<45} {}".format(name, img.shape))

    results, worst_file = run_evaluation(images)
    baseline_points = run_baseline(images)

    # ---- metrics table ----
    print("\n{:<8} {:>10} {:>10} {:>12} {:>10}".format(
        "T(setting)", "CR", "RMSE", "total_bits", "total_pixels"))
    for r in results:
        print("{:<8} {:>10.4f} {:>10.4f} {:>12} {:>10}".format(
            r["setting"], r["cr"], r["rmse"], r["total_bits"],
            r["total_pixels"]))

    print("\nPer-setting per-file RMSE/CR:")
    for r in results:
        print(" T={}:".format(r["setting"]))
        for pf in r["per_file"]:
            print("    {:<22} CR={:>7.4f} RMSE={:>8.4f} bits={} px={}".format(
                pf["name"], pf["cr"], pf["rmse"], pf["bits"], pf["pixels"]))

    print("\nWorst file (highest RMSE):")
    print("  {}  (setting T={})  RMSE={:.4f}  CR={:.4f}  bits={} px={}".format(
        worst_file["name"], worst_file["setting"], worst_file["rmse"],
        worst_file["cr"], worst_file["bits"], worst_file["pixels"]))

    # ---- visualizations ----
    plot_rate_distortion(results, baseline_points,
                         os.path.join(PLOT_DIR, "rate_distortion.png"))
    plot_outlines(images, [8, 32], OUTLINE_DIR)

    print("\nSaved rate-distortion plot to:", PLOT_DIR)
    print("Saved block-outline figures to:", OUTLINE_DIR)
    print("Saved reconstructions to:", RECON_DIR)
    print("Saved encoded bitstreams to:", ENCODED_DIR)
    print("\nDone.")


if __name__ == "__main__":
    main()

