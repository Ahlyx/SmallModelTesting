"""SIREN steganography experiment.

Train ONE network to be two images at once:
  - the COVER image at coordinates in [-1, 1]
  - the SECRET image at coordinates in [2, 3]

Because the two images live in disjoint regions of the input space, a single
network can memorize both. We then measure how much hiding the secret degrades
the cover (compare each region's PSNR independently).

Reuses the implemented model + helpers from siren.py.

    python siren_steg.py --secret-path ocean.webp
"""

import argparse
import os

import torch
import torch.nn as nn

from siren import (
    SIREN,
    load_image,
    make_coord_grid,
    psnr_from_mse,
    seed_everything,
)


# ---------------------------------------------------------------------------
# Coordinate grids
# ---------------------------------------------------------------------------
def make_grid_range(size: int, lo: float, hi: float) -> torch.Tensor:
    """Build a (size * size, 2) grid with both x and y spanning [lo, hi].

    Row-major (y outer, x inner) to match a flattened image, exactly like
    make_coord_grid — this is that same layout shifted to an arbitrary range.
    """
    ys = torch.linspace(lo, hi, size)
    xs = torch.linspace(lo, hi, size)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    coords = torch.stack([grid_x.reshape(-1), grid_y.reshape(-1)], dim=-1)
    return coords


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------
@torch.no_grad()
def render_region(model: nn.Module, coords: torch.Tensor, size: int, path: str) -> None:
    """Query the model on a coordinate grid and save the result as a PNG."""
    from PIL import Image

    model.eval()
    rgb = model(coords).clamp(0.0, 1.0).reshape(size, size, 3)
    arr = (rgb.cpu().numpy() * 255.0).round().astype("uint8")
    model.train()
    Image.fromarray(arr).save(path)


@torch.no_grad()
def region_psnr(model: nn.Module, coords: torch.Tensor, targets: torch.Tensor) -> float:
    """MSE -> PSNR for one region, computed independently of the other."""
    model.eval()
    pred = model(coords)
    mse = torch.mean((pred - targets) ** 2).item()
    model.train()
    return psnr_from_mse(mse)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train(args: argparse.Namespace) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this script but is not available.")
    device = torch.device("cuda")

    size = 256
    os.makedirs("outputs", exist_ok=True)

    # Cover lives in [-1, 1]; secret lives in [2, 3].
    cover_img = load_image(args.cover_path, size).to(device)
    secret_img = load_image(args.secret_path, size).to(device)

    cover_coords = make_coord_grid(size).to(device)
    secret_coords = make_grid_range(size, 2.0, 3.0).to(device)

    cover_targets = cover_img.reshape(-1, 3)
    secret_targets = secret_img.reshape(-1, 3)

    # One combined batch: (131072, 2) coords -> (131072, 3) targets.
    coords = torch.cat([cover_coords, secret_coords], dim=0)
    targets = torch.cat([cover_targets, secret_targets], dim=0)

    model = SIREN(
        hidden_layers=args.hidden_layers,
        width=args.width,
        activation=args.activation,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.MSELoss()

    for step in range(1, args.steps + 1):
        optimizer.zero_grad()
        pred = model(coords)
        loss = loss_fn(pred, targets)
        loss.backward()
        optimizer.step()

        if step % 500 == 0 or step == 1:
            cover_db = region_psnr(model, cover_coords, cover_targets)
            secret_db = region_psnr(model, secret_coords, secret_targets)
            print(
                f"step {step:6d} | loss {loss.item():.6f} | "
                f"cover {cover_db:6.2f} dB | secret {secret_db:6.2f} dB"
            )
            print("            cover-only baseline was 51.67 dB")

    # Final renders: cover region, secret region, and the untrained gap [1, 2].
    gap_coords = make_grid_range(size, 1.0, 2.0).to(device)
    render_region(model, cover_coords, size, os.path.join("outputs", "steg_cover.png"))
    render_region(model, secret_coords, size, os.path.join("outputs", "steg_secret.png"))
    render_region(model, gap_coords, size, os.path.join("outputs", "steg_gap.png"))
    print("Saved outputs/steg_cover.png, outputs/steg_secret.png, outputs/steg_gap.png")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SIREN steganography experiment.")
    parser.add_argument(
        "--cover-path",
        type=str,
        default="images/mountain.webp",
        help="Path to the cover image (shown in [-1, 1]).",
    )
    parser.add_argument(
        "--secret-path",
        type=str,
        required=True,
        help="Path to the secret image (hidden in [2, 3]).",
    )
    parser.add_argument("--hidden-layers", type=int, default=5, help="Number of hidden layers.")
    parser.add_argument("--width", type=int, default=256, help="Width of each hidden layer.")
    parser.add_argument(
        "--activation",
        type=str,
        default="sine",
        choices=["sine", "relu"],
        help="Activation function.",
    )
    parser.add_argument("--lr", type=float, default=1e-4, help="Adam learning rate.")
    parser.add_argument("--steps", type=int, default=10000, help="Number of training steps.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    train(args)


if __name__ == "__main__":
    main()
