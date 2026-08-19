"""SIREN capacity sweep.

How does fidelity degrade as more images are crammed into one fixed-size
network? Each image is placed in its own disjoint 2-wide coordinate cell. Cells
are assigned center-out along a square spiral: image 0 sits at the origin and
higher indices spiral outward, so index corresponds directly to coordinate
magnitude while the whole layout stays roughly square and compact. For
N = 1..max_images we train a FRESH network on the first N images and record how
well it reconstructs them.

Because the cells fan out from the center, higher-index images sit at larger
coordinate magnitudes. Comparing per-image PSNR lets you tell a true capacity
limit (all images degrade together) from a large-coordinate effect (the outer
images degrade first).

Reuses the implemented model + helpers from siren.py.

    python capacity_curve.py --max-images 20
"""

import argparse
import math
import os

import matplotlib

matplotlib.use("Agg")  # headless: write PNGs, never open a window
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from siren import SIREN, make_coord_grid, psnr_from_mse, seed_everything


IMAGE_EXTS = (".webp", ".jpg", ".jpeg", ".png")

# Each cell is a 2-wide square (like [-1, 1]). Neighboring cell centers are this
# far apart, leaving a 0.5 gap between cells so regions stay disjoint while
# keeping coordinate magnitudes as small as possible.
CELL_STRIDE = 2.5


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def list_images(images_dir: str) -> list[str]:
    """Sorted list of image file paths in images_dir (deterministic order)."""
    names = [
        n for n in os.listdir(images_dir)
        if n.lower().endswith(IMAGE_EXTS)
    ]
    names.sort()
    return [os.path.join(images_dir, n) for n in names]


def load_image_rgb(path: str, size: int = 256) -> torch.Tensor:
    """Load an image as RGB, resize to size x size, return (size*size, 3) in [0,1]."""
    img = Image.open(path).convert("RGB").resize((size, size), Image.LANCZOS)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).reshape(-1, 3)


# ---------------------------------------------------------------------------
# Coordinate cells
# ---------------------------------------------------------------------------
def spiral_offsets(count: int) -> list[tuple[int, int]]:
    """Integer cell offsets ordered center-out along a square spiral.

    Returns [(0,0), then ring 1, ring 2, ...] up to `count` entries. Index 0 is
    the origin; each later index steps outward, so higher index == larger
    coordinate magnitude.
    """
    offsets = [(0, 0)]
    x, y = 0, 0
    dx, dy = 1, 0  # start heading +x; rotate left each leg
    seg_len = 1
    while len(offsets) < count:
        for _ in range(2):  # two legs per ring level, then grow the legs
            for _ in range(seg_len):
                x += dx
                y += dy
                offsets.append((x, y))
                if len(offsets) >= count:
                    return offsets
            dx, dy = -dy, dx  # left turn
        seg_len += 1
    return offsets


def make_cell_grid(size: int, offset: tuple[int, int]) -> torch.Tensor:
    """A [-1,1] coordinate grid shifted to a cell at the given integer offset."""
    base = make_coord_grid(size)  # (size*size, 2) spanning [-1, 1]
    cx = offset[0] * CELL_STRIDE
    cy = offset[1] * CELL_STRIDE
    return base + torch.tensor([cx, cy], dtype=base.dtype)


# Chunk size for the no-grad eval/render passes.
EVAL_CHUNK = 65536

# Chunk size for the training forward/backward pass. Training is chunked with
# gradient accumulation so peak VRAM is bounded regardless of N, while remaining
# mathematically equivalent to full-batch training (see the loop for details).
TRAIN_CHUNK = 65536

# Full-plane render (only with --save-fullplane): target pixels per coordinate
# unit, capped so the longest side never exceeds this many pixels.
FULLPLANE_PX_PER_UNIT = 96
FULLPLANE_MAX_SIDE = 1600


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
@torch.no_grad()
def forward_chunked(model: nn.Module, coords: torch.Tensor) -> torch.Tensor:
    """No-grad forward in mini-batches to cap peak VRAM, results concatenated.

    Each point is processed independently, so this matches a full-batch forward
    up to float32 rounding (matmul accumulates in a different order per batch
    size; observed max diff ~1e-7, invisible in PSNR/uint8 output). Used for
    PSNR and rendering only, never for training — training stays full-batch.
    """
    outs = [model(coords[i:i + EVAL_CHUNK]) for i in range(0, coords.shape[0], EVAL_CHUNK)]
    return torch.cat(outs, dim=0)


@torch.no_grad()
def image_psnr(model: nn.Module, coords: torch.Tensor, targets: torch.Tensor) -> float:
    """PSNR of one image region, computed independently."""
    model.eval()
    pred = forward_chunked(model, coords)
    mse = torch.mean((pred - targets) ** 2).item()
    model.train()
    return psnr_from_mse(mse)


# ---------------------------------------------------------------------------
# Rendering (only used when --save-renders is set)
# ---------------------------------------------------------------------------
@torch.no_grad()
def render_reconstruction(model: nn.Module, coords: torch.Tensor, size: int) -> Image.Image:
    """Query the model on one image's grid; return a clamped PIL image."""
    model.eval()
    rgb = forward_chunked(model, coords).clamp(0.0, 1.0).reshape(size, size, 3)
    model.train()
    arr = (rgb.cpu().numpy() * 255.0).round().astype("uint8")
    return Image.fromarray(arr)


@torch.no_grad()
def render_fullplane(model: nn.Module, offsets: list[tuple[int, int]],
                     device: torch.device) -> tuple[Image.Image, tuple[int, int]]:
    """One continuous render of the whole occupied region for the given cells.

    Spans min..max cell extent across all `offsets` (each cell is [-1,1] around
    its center at offset * CELL_STRIDE), INCLUDING the empty gaps between cells,
    so you can see bleed between images and whatever fills the untrained gaps.
    Resolution targets FULLPLANE_PX_PER_UNIT px/unit, scaled down if the longest
    side would exceed FULLPLANE_MAX_SIDE. Returns (image, (width, height)).
    """
    oxs = [o[0] for o in offsets]
    oys = [o[1] for o in offsets]
    min_x = min(oxs) * CELL_STRIDE - 1.0
    max_x = max(oxs) * CELL_STRIDE + 1.0
    min_y = min(oys) * CELL_STRIDE - 1.0
    max_y = max(oys) * CELL_STRIDE + 1.0

    px_w = max(1, round((max_x - min_x) * FULLPLANE_PX_PER_UNIT))
    px_h = max(1, round((max_y - min_y) * FULLPLANE_PX_PER_UNIT))
    longest = max(px_w, px_h)
    if longest > FULLPLANE_MAX_SIDE:
        scale = FULLPLANE_MAX_SIDE / longest
        px_w = max(1, round(px_w * scale))
        px_h = max(1, round(px_h * scale))

    xs = torch.linspace(min_x, max_x, px_w)
    ys = torch.linspace(min_y, max_y, px_h)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    coords = torch.stack([grid_x.reshape(-1), grid_y.reshape(-1)], dim=-1).to(device)

    model.eval()
    rgb = forward_chunked(model, coords).clamp(0.0, 1.0).reshape(px_h, px_w, 3)
    model.train()
    arr = (rgb.cpu().numpy() * 255.0).round().astype("uint8")
    return Image.fromarray(arr), (px_w, px_h)


def make_montage(tiles: list[Image.Image], cols: int, margin: int = 4,
                 bg: tuple[int, int, int] = (255, 255, 255)) -> Image.Image:
    """Tile images into a roughly-square contact sheet with margins between."""
    rows = math.ceil(len(tiles) / cols)
    tw, th = tiles[0].size
    width = cols * tw + (cols + 1) * margin
    height = rows * th + (rows + 1) * margin
    sheet = Image.new("RGB", (width, height), bg)
    for i, tile in enumerate(tiles):
        r, c = divmod(i, cols)
        x = margin + c * (tw + margin)
        y = margin + r * (th + margin)
        sheet.paste(tile, (x, y))
    return sheet


# ---------------------------------------------------------------------------
# Sweep
# ---------------------------------------------------------------------------
def run(args: argparse.Namespace) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this script but is not available.")
    device = torch.device("cuda")

    size = 256
    os.makedirs("outputs", exist_ok=True)

    paths = list_images(args.images_dir)
    if not paths:
        raise RuntimeError(f"No images ({', '.join(IMAGE_EXTS)}) found in {args.images_dir}")

    max_images = args.max_images
    if max_images > len(paths):
        print(f"Note: --max-images {max_images} exceeds the {len(paths)} files "
              f"available; capping at {len(paths)}.")
        max_images = len(paths)

    paths = paths[:max_images]

    print(f"Using {max_images} images (index: filename):")
    for i, p in enumerate(paths):
        print(f"  [{i:2d}] {os.path.basename(p)}")

    # Center-out spiral: image 0 at the origin, higher indices spiral outward.
    # Assignment is by index alone, so each image's cell is fixed regardless of N.
    offsets = spiral_offsets(max_images)
    print(f"Cell layout: center-out square spiral, stride {CELL_STRIDE}")
    print("  index -> cell offset: "
          + "  ".join(f"{i}:({ox},{oy})" for i, (ox, oy) in enumerate(offsets)) + "\n")

    # Precompute each image's coordinate grid (in its cell) and target once.
    coords_per_image = [
        make_cell_grid(size, offsets[i]).to(device) for i in range(max_images)
    ]
    targets_per_image = [load_image_rgb(p, size).to(device) for p in paths]

    # Which N's to render (only when --save-renders). Default: just the max N.
    if args.render_at:
        render_ns = {int(x) for x in args.render_at.split(",") if x.strip()}
        out_of_range = sorted(n for n in render_ns if n < 1 or n > max_images)
        if out_of_range:
            print(f"Warning: --render-at value(s) {out_of_range} fall outside "
                  f"1..{max_images} and will never be rendered.")
    else:
        render_ns = {max_images}

    loss_fn = nn.MSELoss()

    cover_psnrs: list[float] = []
    mean_psnrs: list[float] = []
    ns: list[int] = []

    for n in range(1, max_images + 1):
        # FRESH model every N — reseed so training is comparable/reproducible.
        seed_everything(args.seed)
        model = SIREN(
            hidden_layers=args.hidden_layers,
            width=args.width,
            activation=args.activation,
        ).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

        coords = torch.cat(coords_per_image[:n], dim=0)
        targets = torch.cat(targets_per_image[:n], dim=0)
        total_points = coords.shape[0]

        for _ in range(args.steps_per_model):
            # Chunked training with gradient accumulation, equivalent to a single
            # full-batch step. The full-batch loss is the mean squared error over
            # all T = total_points points: (1/T) * sum_over_all(err^2). Each chunk
            # loss from MSELoss is that chunk's OWN mean, (1/chunk_size)*sum_chunk.
            # Scaling by (chunk_size / T) turns it into (1/T)*sum_chunk, so the
            # chunk losses SUM to the exact full-batch mean. Since gradient is
            # linear, accumulating backward() over chunks (zeroing only once, up
            # front) yields exactly the full-batch gradient — one optimizer.step()
            # then matches full-batch training bit-for-bit up to float rounding.
            optimizer.zero_grad()
            for i in range(0, total_points, TRAIN_CHUNK):
                c = coords[i:i + TRAIN_CHUNK]
                t = targets[i:i + TRAIN_CHUNK]
                chunk_loss = loss_fn(model(c), t) * (c.shape[0] / total_points)
                chunk_loss.backward()
            optimizer.step()

        per_image = [
            image_psnr(model, coords_per_image[i], targets_per_image[i])
            for i in range(n)
        ]
        cover = per_image[0]
        mean = float(np.mean(per_image))

        ns.append(n)
        cover_psnrs.append(cover)
        mean_psnrs.append(mean)

        print(f"N={n:2d} | cover {cover:6.2f} dB | mean {mean:6.2f} dB")
        per_str = "  ".join(f"{i}:{db:5.2f}" for i, db in enumerate(per_image))
        print(f"       per-image (index:PSNR): {per_str}")

        if args.save_renders and n in render_ns:
            renders_dir = os.path.join("outputs", "renders")
            os.makedirs(renders_dir, exist_ok=True)
            tiles = []
            for i in range(n):
                img = render_reconstruction(model, coords_per_image[i], size)
                stem = os.path.splitext(os.path.basename(paths[i]))[0]
                img.save(os.path.join(renders_dir, f"N{n}_img{i}_{stem}.png"))
                tiles.append(img)
            montage = make_montage(tiles, math.ceil(math.sqrt(n)))
            montage.save(os.path.join(renders_dir, f"N{n}_montage.png"))
            print(f"       saved {n} renders + montage to {renders_dir}")

            if args.save_fullplane:
                fp_img, (fw, fh) = render_fullplane(model, offsets[:n], device)
                fp_img.save(os.path.join(renders_dir, f"N{n}_fullplane.png"))
                print(f"       full-plane render: {fw}x{fh} px -> N{n}_fullplane.png")

        # Free GPU memory before the next (larger) N is built.
        del model, optimizer, coords, targets
        torch.cuda.empty_cache()

    # Plot cover vs mean PSNR against N.
    plt.figure(figsize=(8, 5))
    plt.plot(ns, cover_psnrs, "o-", label="cover (image 0) PSNR")
    plt.plot(ns, mean_psnrs, "s-", label="mean PSNR")
    plt.xlabel("N (images packed into one network)")
    plt.ylabel("PSNR (dB)")
    plt.title(f"SIREN capacity: width {args.width}, {args.hidden_layers} hidden layers")
    plt.grid(True, alpha=0.3)
    plt.legend()
    out_path = os.path.join("outputs", "capacity_curve.png")
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    print(f"\nSaved {out_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SIREN capacity sweep.")
    parser.add_argument(
        "--images-dir",
        type=str,
        default="images",
        help="Folder of images to pack.",
    )
    parser.add_argument("--max-images", type=int, default=20, help="Max images to sweep to.")
    parser.add_argument("--steps-per-model", type=int, default=3000, help="Training steps per N.")
    parser.add_argument("--width", type=int, default=256, help="Width of each hidden layer.")
    parser.add_argument("--hidden-layers", type=int, default=5, help="Number of hidden layers.")
    parser.add_argument(
        "--activation",
        type=str,
        default="sine",
        choices=["sine", "relu"],
        help="Activation function.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument(
        "--save-renders",
        action="store_true",
        default=False,
        help="Save per-image reconstructions and a montage for rendered N's.",
    )
    parser.add_argument(
        "--render-at",
        type=str,
        default=None,
        help="Comma-separated N values to render (e.g. \"1,5,10,20\"). "
             "Only used with --save-renders; defaults to the max N.",
    )
    parser.add_argument(
        "--save-fullplane",
        action="store_true",
        default=False,
        help="Also save one continuous render of the whole occupied region "
             "(cells plus untrained gaps) at each rendered N. Needs --save-renders.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run(args)


if __name__ == "__main__":
    main()
