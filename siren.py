"""SIREN image fitting.

Trains a coordinate MLP to map (x, y) pixel positions to RGB colors, fitting a
single image.

Run:
    python siren.py --image-path images/mountain.webp --activation sine
"""

import argparse
import os
import random

import numpy as np
import torch
import torch.nn as nn
from PIL import Image


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class SIREN(nn.Module):
    """Coordinate MLP: (x, y) -> (r, g, b)."""

    def __init__(self, hidden_layers: int, width: int, activation: str):
        super().__init__()
        self.activation = activation
        self.omega_0 = 30.0

        # Build the stack of layers: 2 -> width -> ... -> width -> 3
        self.input_layer = nn.Linear(2, width)
        self.hidden = nn.ModuleList(
            [nn.Linear(width, width) for _ in range(hidden_layers)]
        )
        self.output_layer = nn.Linear(width, 3)

        # SIREN weight initialization (only for the sine version)
        if activation == "sine":
            with torch.no_grad():
                # First layer: U(-1/in, 1/in) where in = 2
                bound = 1.0 / self.input_layer.in_features
                self.input_layer.weight.uniform_(-bound, bound)

                # Hidden layers: U(-sqrt(6/in)/omega_0, +sqrt(6/in)/omega_0)
                for layer in self.hidden:
                    bound = (6.0 / layer.in_features) ** 0.5 / self.omega_0
                    layer.weight.uniform_(-bound, bound)

                # Output layer: same hidden-layer formula (paper's reference choice)
                bound = (6.0 / self.output_layer.in_features) ** 0.5 / self.omega_0
                self.output_layer.weight.uniform_(-bound, bound)

    def act(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the chosen activation."""
        if self.activation == "sine":
            return torch.sin(self.omega_0 * x)
        return torch.relu(x)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        x = self.act(self.input_layer(coords))
        for layer in self.hidden:
            x = self.act(layer(x))
        return self.output_layer(x)  # no activation on the output


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_image(image_path: str, size: int = 256) -> torch.Tensor:
    """Load an image, convert to RGB, resize to size x size.

    Returns a float tensor of shape (size, size, 3) with values in [0, 1].
    """
    img = Image.open(image_path).convert("RGB").resize((size, size), Image.LANCZOS)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr)


def make_coord_grid(size: int) -> torch.Tensor:
    """Build normalized (x, y) coordinates in [-1, 1].

    Returns a tensor of shape (size * size, 2), row-major (y outer, x inner) to
    match the flattened image below.
    """
    ys = torch.linspace(-1.0, 1.0, size)
    xs = torch.linspace(-1.0, 1.0, size)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    coords = torch.stack([grid_x.reshape(-1), grid_y.reshape(-1)], dim=-1)
    return coords


# ---------------------------------------------------------------------------
# Metrics / rendering
# ---------------------------------------------------------------------------
def psnr_from_mse(mse: float) -> float:
    """Peak signal-to-noise ratio for values in [0, 1] (max signal = 1)."""
    if mse <= 0:
        return float("inf")
    return 10.0 * np.log10(1.0 / mse)


@torch.no_grad()
def render_image(model: nn.Module, coords: torch.Tensor, size: int) -> Image.Image:
    """Run the full coordinate grid through the model and return a PIL image."""
    model.eval()
    rgb = model(coords)
    rgb = rgb.clamp(0.0, 1.0).reshape(size, size, 3)
    arr = (rgb.cpu().numpy() * 255.0).round().astype(np.uint8)
    model.train()
    return Image.fromarray(arr)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train(args: argparse.Namespace) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this script but is not available.")
    device = torch.device("cuda")

    size = 256
    os.makedirs("outputs", exist_ok=True)

    # Data: coords (N, 2) -> target RGB (N, 3).
    image = load_image(args.image_path, size).to(device)
    coords = make_coord_grid(size).to(device)
    targets = image.reshape(-1, 3)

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
            mse = loss.item()
            print(f"step {step:6d} | loss {mse:.6f} | psnr {psnr_from_mse(mse):6.2f} dB")
            img = render_image(model, coords, size)
            img.save(os.path.join("outputs", f"step_{step:06d}.png"))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SIREN image fitting (scaffold).")
    parser.add_argument(
        "--image-path",
        type=str,
        default="images/mountain.webp",
        help="Path to the image to fit.",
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
