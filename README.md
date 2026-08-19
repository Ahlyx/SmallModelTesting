# SmallModelTesting

## What this is

A hands-on research log studying SIREN (sine-activation coordinate MLP) image
fitting on an RTX 3070. `siren.py` implements SIREN from scratch with the
paper's omega_0-scaled weight initialization and compares it against a ReLU
baseline to demonstrate spectral bias (a 31.76 dB gap in practice).
`siren_steg.py` and `capacity_curve.py` extend that into a "weights as attack
surface" track: hiding a second image in disjoint coordinate regions of one
network, then sweeping how many images one fixed-size network can hide before
quality collapses, with chunked gradient-accumulation training to bound VRAM.

The real record of this project is [`notes.md`](notes.md) — predictions
written before each run, results honestly reconciled against them (including
three "I was wrong, here's why" writeups), and the actual numbers (e.g. 51.67
dB baseline SIREN, 19.91 dB ReLU). Read that for the actual findings; this
README only covers how to run the code.

## How to run it

Requires Python 3.11+ and a CUDA GPU — all three scripts raise immediately if
`torch.cuda.is_available()` is false, with no CPU fallback (this is training
code meant to run in seconds/minutes on a GPU; on CPU the same runs would take
hours to days).

```bash
pip install -r requirements.txt

# Baseline SIREN fit (sine activation) vs. a ReLU baseline
python siren.py --image-path images/mountain.webp --activation sine
python siren.py --image-path images/mountain.webp --activation relu

# Steganography: hide a second image in the same network
python siren_steg.py --cover-path images/mountain.webp --secret-path images/cat.webp

# Capacity sweep across the images/ folder
python capacity_curve.py --images-dir images
```

Each script writes PNGs to `outputs/`. `--help` on any script lists its full
argument set (hidden layers, width, steps, seed, etc).

## What it needs

- Python 3.11+
- `torch`, `numpy`, `pillow`, `matplotlib` (see `requirements.txt`)
- A CUDA GPU — developed and run against an RTX 3070
- Input images: 20 `.webp` files are included under `images/`

## Current state

Active as of 2026-07-07. All three experiments (baseline SIREN, ReLU
spectral-bias comparison, steganography, capacity sweep) are implemented and
have produced real, logged results — see `notes.md`. `outputs/` and
`cooloutput/` contain real PNGs and plots from completed runs, kept in the
repo as evidence rather than regenerated on demand.

Known issues, not fixed this session:

- `siren.py`, `siren_steg.py`, and `capacity_curve.py` each reimplement
  similar render/PSNR helper logic rather than sharing more of it beyond the
  model class itself (`siren_steg.py` and `capacity_curve.py` do import
  `SIREN`/`make_coord_grid`/`psnr_from_mse`/`seed_everything` from `siren.py`,
  but each still has its own render loop) — flagged for a future session, not
  refactored here.
- No automated tests.
- No input validation for missing image files or non-square/odd-sized inputs
  (noted in the original audit; not addressed here).
- Personal absolute Windows paths (`C:\Coding Projects\SmallModelTesting\...`)
  that were hardcoded as CLI argument defaults in all three scripts were
  replaced this session with paths relative to the working directory
  (`images/mountain.webp`, `images`), matching how `outputs/` was already
  referenced. A stale "STUB ONLY" comment and docstring in `siren.py` claiming
  the model was left unimplemented were also removed — the model is fully
  implemented and correctly matches the paper's initialization.
