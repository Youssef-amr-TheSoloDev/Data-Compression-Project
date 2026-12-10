"""
Problem 2: Quadtree Image and Video Compression
================================================
University Data Compression Project Coursework.

Lossy Quadtree compression for grayscale images (with an optional video
extension), implemented strictly according to the provided SRS.

Permitted libraries only: NumPy, OpenCV (cv2) / imageio / Pillow (read/resize),
matplotlib.  No ready-made compression libraries (cv2.imencode, zlib, pickle,
np.save) are used.

Design notes (required to make decode_image(path) work standalone):
  * The SRS requires decode_image(path) to return the *original* dimensions,
    but its signature carries no shape information.  A tiny header (original
    height + width, 32 bits each) is therefore prepended to every encoded
    image bitstream; decode_image reads it, reconstructs the tiles, stitches
    them, and crops back to the original size.
  * For video, a frame count (32 bits) is prepended so decode_video knows how
    many frames to decode and can ignore final byte padding.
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
# 5. VIDEO EXTENSION (Signed Exp-Golomb Order 0)
# ===========================================================================
def signed_to_ugolomb(d):
    """Map a signed integer to its unsigned Exp-Golomb symbol:
    0->0, -1->1, 1->2, -2->3, 2->4 ..."""
    if d == 0:
        return 0
    if d > 0:
        return 2 * d
    return 2 * (-d) - 1


def ugolomb_to_signed(u):
    """Inverse of signed_to_ugolomb."""
    if u == 0:
        return 0
    if u % 2 == 0:
        return u // 2
    return -(u + 1) // 2


def encode_eg0(u):
    """Exp-Golomb order 0 code for a non-negative integer u.

    Code = unary prefix of k zeros + '1', then k bits of
    (u + 1 - 2**k), where k = floor(log2(u + 1)).
    """
    n = u + 1
    k = n.bit_length() - 1          # floor(log2(n))
    b = n - (1 << k)
    code = "0" * k + "1"
    if k > 0:
        code += format(b, "0{}b".format(k))
    return code


def decode_eg0(bits, pos):
    """Decode one Exp-Golomb order 0 symbol starting at ``pos``.

    Returns (u, next_position).
    """
    k = 0
    while bits[pos] == "0":
        k += 1
        pos += 1
    pos += 1                        # consume the terminating '1'
    b = int(bits[pos:pos + k], 2) if k > 0 else 0
    pos += k
    u = (1 << k) - 1 + b
    return u, pos


def encode_block_video(block, threshold):
    """Quadtree-encode a difference-map block.  Internal nodes are identical
    to the image case; a leaf emits '0' + Exp-Golomb(order 0) code of the
    signed (rounded) average difference."""
    h, w = block.shape
    mn = int(block.min())
    mx = int(block.max())
    if h == 1 or (mx - mn) <= threshold:
        val = round_half_up(block.mean())   # signed average difference
        u = signed_to_ugolomb(val)
        return "0" + encode_eg0(u)
    half = h // 2
    tl = block[:half, :half]
    tr = block[:half, half:]
    bl = block[half:, :half]
    br = block[half:, half:]
    return ("1"
            + encode_block_video(tl, threshold)
            + encode_block_video(tr, threshold)
            + encode_block_video(bl, threshold)
            + encode_block_video(br, threshold))


def decode_block_video(bits, pos, size):
    """Decode a difference-map block.  Leaf values are Exp-Golomb decoded and
    mapped back to signed integers.  Returns (int16 block, next_position)."""
    flag = bits[pos]
    pos += 1
    if flag == "0":
        u, pos = decode_eg0(bits, pos)
        val = ugolomb_to_signed(u)
        block = np.full((size, size), val, dtype=np.int16)
        return block, pos
    half = size // 2
    tl, pos = decode_block_video(bits, pos, half)
    tr, pos = decode_block_video(bits, pos, half)
    bl, pos = decode_block_video(bits, pos, half)
    br, pos = decode_block_video(bits, pos, half)
    top = np.hstack((tl, tr))
    bottom = np.hstack((bl, br))
    return np.vstack((top, bottom)), pos


def _tile_bits_video(padded, setting):
    """Concatenate encode_block_video bitstrings for every tile (no header)."""
    parts = []
    ph, pw = padded.shape
    for i in range(0, ph, TILE):
        for j in range(0, pw, TILE):
            parts.append(encode_block_video(padded[i:i + TILE, j:j + TILE],
                                            setting))
    return "".join(parts)





def _decode_frame_at(bits, pos, intra):
    """Decode one frame starting at bit index ``pos`` (positioned at the
    frame's height field).

    Returns (h, w, decoded_array, next_position).  Intra frames yield a
    uint8 reconstructed frame; inter frames yield an int16 reconstructed
    difference map (to be added to the previous reconstructed frame).
    """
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
            if intra:
                tile, pos = decode_block(bits, pos, TILE)
            else:
                tile, pos = decode_block_video(bits, pos, TILE)
            row_tiles.append(tile)
        rows.append(np.hstack(row_tiles))
    padded = np.vstack(rows)
    return h, w, padded, pos


def encode_video(frames, path, setting):
    """Encode a list of grayscale frames (2D uint8 arrays).

    Frame 0 is coded intra (image style).  Every later frame codes the
    difference vs. the *reconstructed* previous frame with the quadtree and
    signed Exp-Golomb leaf values.  All bits are written to ``path``.
    """
    frames = [np.asarray(f, dtype=np.uint8) for f in frames]
    nframes = len(frames)
    bits = format(nframes, "032b")
    pos = 32
    prev_recon = None
    for idx, f in enumerate(frames):
        h, w = f.shape
        bits += format(h, "032b") + format(w, "032b")
        # ``pos`` still marks the start of this frame's header in ``bits``;
        # _decode_frame_at reads the header itself and returns the cursor
        # positioned just past this frame's tile data.
        intra = (idx == 0)
        if intra:
            padded = pad_image(f, TILE)
            bits += _tile_bits_image(padded, setting)
        else:
            ph = ((h + TILE - 1) // TILE) * TILE
            pw = ((w + TILE - 1) // TILE) * TILE
            diff = f.astype(np.int16) - prev_recon.astype(np.int16)
            padded_diff = np.pad(diff, ((0, ph - h), (0, pw - w)), mode="edge")
            bits += _tile_bits_video(padded_diff, setting)
        # Reconstruct this frame from the bits just appended so the next
        # inter frame is predicted from the *reconstructed* reference.
        _, _, decoded, pos = _decode_frame_at(bits, pos, intra)
        if intra:
            prev_recon = decoded[:h, :w].astype(np.uint8)
        else:
            prev_recon = np.clip(
                prev_recon.astype(np.int16) + decoded[:h, :w].astype(np.int16),
                0, 255).astype(np.uint8)
    write_bits(bits, path)


def decode_video(path):
    """Decode a quadtree/video bitstream into a list of reconstructed frames.

    Frame 0 is decoded as an image.  Subsequent frames decode the quadtree
    structure, Exp-Golomb leaf values, rebuild the difference map, add it to
    the reconstructed previous frame, clip to 0-255.
    """
    bits = read_bits(path)
    pos = 0
    nframes = int(bits[pos:pos + 32], 2); pos += 32
    frames = []
    prev_recon = None
    for idx in range(nframes):
        intra = (idx == 0)
        h, w, decoded, pos = _decode_frame_at(bits, pos, intra)
        if intra:
            recon = decoded[:h, :w].astype(np.uint8)
        else:
            recon = np.clip(
                prev_recon.astype(np.int16) + decoded[:h, :w].astype(np.int16),
                0, 255).astype(np.uint8)
        frames.append(recon)
        prev_recon = recon
    return frames



# ===========================================================================
# 6. DATASET (self-contained synthetic grayscale "photos")
# ===========================================================================
def _make_synthetic(h, w, kind, rng):
    """Generate one deterministic synthetic grayscale image (uint8)."""
    if kind == "gradient":
        g = np.tile(np.linspace(0, 255, w, dtype=np.float32), (h, 1))
        return np.clip(g, 0, 255).astype(np.uint8)
    if kind == "noise":
        return rng.integers(0, 256, size=(h, w), dtype=np.uint8)
    if kind == "checker":
        t = 16
        yy, xx = np.indices((h, w))
        return (((xx // t + yy // t) % 2) * 255).astype(np.uint8)
    if kind == "shapes":
        img = np.zeros((h, w), dtype=np.float32)
        cx = rng.integers(w // 4, 3 * w // 4, size=6)
        cy = rng.integers(h // 4, 3 * h // 4, size=6)
        rad = rng.integers(15, 50, size=6)
        val = rng.integers(30, 220, size=6)
        yy, xx = np.indices((h, w))
        for i in range(6):
            mask = (xx - cx[i]) ** 2 + (yy - cy[i]) ** 2 <= rad[i] ** 2
            img[mask] = val[i]
        img = cv2.GaussianBlur(img, (0, 0), 8)
        return np.clip(img, 0, 255).astype(np.uint8)
    if kind == "edges":
        yy, xx = np.indices((h, w))
        img = 128 + 100 * np.sin(xx / 8.0) + 60 * np.cos(yy / 6.0)
        return np.clip(img, 0, 255).astype(np.uint8)
    if kind == "piecewise":
        img = np.zeros((h, w), dtype=np.uint8)
        img[0:h // 3, :] = 60
        img[h // 3:2 * h // 3, :] = 150
        img[2 * h // 3:, :] = 220
        img[:, 0:w // 3] = np.clip(img[:, 0:w // 3].astype(int) + 20, 0, 255)
        return img
    if kind == "radial":
        yy, xx = np.indices((h, w))
        cy, cx = h / 2.0, w / 2.0
        d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        img = 255 * (1.0 - d / d.max())
        return np.clip(img, 0, 255).astype(np.uint8)
    # "mixed"
    base = (np.tile(np.linspace(0, 255, w, dtype=np.float32), (h, 1)) * 0.5)
    noise = rng.integers(0, 40, size=(h, w)).astype(np.float32)
    return np.clip(base + noise, 0, 255).astype(np.uint8)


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
# 7. METRICS, EVALUATION & UNIFORM-QUANTIZER BASELINE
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
# 8. VISUALIZATION (rate-distortion plot + quadtree block outlines)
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
# 9. MAIN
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

