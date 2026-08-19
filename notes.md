# SmallModelTesting — experiment notes

Rule 1: write the prediction BEFORE running the experiment. Numbers, not vibes.
Rule 2: if reality disagrees with the prediction, it's either a bug or a discovery. Figure out which.
Rule 3: never accept (or write) code I couldn't explain line by line.

---

## Project 1: SIREN image fitting

Fitting a coordinate MLP (x, y) -> (r, g, b) to mountain.webp at 256x256.
Architecture: 5 hidden layers, width 256, omega_0 = 30. Full-batch MSE, Adam.

### Run 1 — sine activation (baseline SIREN)

Command: `python siren.py --steps 10000` (all defaults, seed 0)

**Prediction:** final PSNR > ___ dB (fill in what I actually predicted)

**Result: final PSNR 51.67 dB. Best seen: 55.97 dB at step 9500.**

Observations:
- Step 500 was already a recognizable blurry mountain -> init is correct.
- Image emerged blurry -> sharp (low frequencies first), as predicted.
- PSNR oscillates after ~5000 steps (52 -> 45 -> 53 -> 45 -> 55...). Not a bug:
  fixed learning rate is now too large near the minimum, Adam is overshooting
  back and forth around it. Fix would be LR decay.
- Output image is slightly squashed vs original — scaffold resizes 860x573
  source to a 256x256 square. Model learned the distorted target faithfully.
  Lesson: check what your data pipeline does to the data.

### Run 2 — ReLU activation (spectral bias test)

Command: `python siren.py --activation relu --steps 10000`

**Predictions (written before the run):**
- Large structures (silhouette, sky, big color regions): mostly fine
- Fine detail (rock texture, snow speckle): blurred / smeared away
- Shadow BODIES (large dark regions): preserved (they're low frequency)
- Shadow EDGES (crisp boundaries): blurred (they're high frequency)
- PSNR gap: sine beats ReLU by at least ___ dB (commit to a number)

**Result: final PSNR 19.91 dB. Gap vs sine: 31.76 dB.**

Observations:
- Output looks like the original run through a blur filter. ReLU coord net
  behaves as a low-pass filter — keeps slow spatial variation, drops fast.
- Prediction held: shadow bodies present, shadow EDGES soft. Frequency, not
  object, is what determines what survives. This is the whole point.
- PLATEAU: hit ~19 dB by step 3000, gained <1 dB over next 7000 steps. This
  is a representational wall, not slow convergence — more steps won't help.
  Contrast: sine was still improving at step 9500. Reading "wall vs slow" off
  a loss curve is a core diagnostic skill.
- 31.76 dB gap = sine's error is ~1000x smaller. One design choice
  (activation + matching init), three orders of magnitude. Same params.

### Follow-up experiment queue (fidelity / compression track)

- [ ] Size-vs-quality curve: sweep --width (32, 64, 128, 256) and/or
      --hidden-layers, plot params vs PSNR. Where does quality collapse?
- [ ] Quantize weights to fp16, measure PSNR loss and weight-file size vs a
      JPEG of equal PSNR. (COIN comparison — weights ARE the file.)
- [ ] LR decay schedule: does the oscillation after step 5000 go away, and
      does final PSNR beat 55.97?
- [ ] Fix aspect ratio handling in the scaffold (crop or non-square grid).
- [ ] Add --run-name arg so runs don't overwrite outputs/ (~3 lines).

---

## Project 1b: SIREN security / "how do I break it" track

The premise: an INR is a *function you ship*. That makes the weights an
attack surface and a channel. Questions worth being first-to-write-down on.

### Experiment queue (security track)

- [x] STEGANOGRAPHY — hidden payload in the same weights. DONE.
      Cover (mountain) in [-1,1], secret (ocean) in [2,3], concatenated batch.
      Command: python siren_steg.py --secret-path ocean.webp

      **Prediction: visible degradation in the cover image. WRONG.**

      Result: cover 52.96 dB (baseline was 51.67 — as good or BETTER),
      secret 49.94 dB. No visible degradation in either. Prediction was not
      just off, it was backwards.

      Why I was wrong:
      1. Overestimated how much capacity ONE 256x256 image uses. Fitting the
         mountain to 51 dB used a small fraction of ~330K params. Huge spare
         headroom, so a 2nd image was nearly free. (Third underestimate.)
      2. The two coord regions are DISJOINT ([-1,1] vs [2,3]). Sine
         periodicity + flexibility let the net learn two near-independent
         functions in two input regions. Less shared compression, more one
         function doing different things in different neighborhoods.
      Honest framing: at this image size / net width, a disjoint-coordinate
      secret is NEARLY free. The 'nearly' is the whole next experiment.

      GAP render [1,2]: organic blue/white marbled texture. Never trained
      there — pure extrapolation. Carries the color palette of both images,
      the structure of neither. A window into what the net learned where
      there is no ground truth.

- [ ] CAPACITY CURVE (spawned by the steg result being backwards) — hide
      2,3,4,5 images each in its own coord band; plot cover PSNR vs number
      of hidden payloads. Where does the free lunch end? Alt: fix 1 secret,
      shrink --width (256->64->32) and watch degradation appear. This is
      where my original prediction FINALLY comes true.
      Prediction: ______

- [ ] LSB WEIGHT STEGANOGRAPHY — hide arbitrary bytes in the low bits of the
      float weights after training. How many bits/weight can I flip before
      PSNR visibly drops? (Capacity vs stealth curve.)
      Prediction: ______

- [ ] BACKDOOR / TRIGGER — can I train so one specific coordinate region
      renders a chosen "wrong" patch while global PSNR stays high? What's the
      smallest trigger region that survives training?
      Prediction: ______

- [ ] MEMORIZATION / EXTRACTION — the INR memorizes the image perfectly.
      If I only train on 50% of pixels (mask the rest), how well does it
      reconstruct the unseen ones? This is the INR version of "what did the
      model memorize vs generalize" — directly relevant to membership
      inference and training-data leakage.
      Prediction: ______

- [ ] BIT-FLIP FRAGILITY — flip single bits in the weight file (simulate
      memory corruption / fault injection). Which bits are catastrophic
      (exponent) vs harmless (low mantissa)? Maps to fault-injection attacks.
      Prediction: ______

---

## Itch list (things I noticed and want to chase)

- *** MY CAPABILITY PRIOR IS SYSTEMATICALLY TOO LOW ***. Underestimated
  final PSNR (~35 vs 52), the ReLU gap, AND the steg capacity cost (predicted
  degradation, got none/better). When unsure, guess 'more capable than I think'.
- SIREN memorizes perfectly. What happens when it CAN'T see all the data?
- The weights are a file AND a channel. Both a compression story and a
  security story live in the same object.

---

## Concepts learned (my own words, so future-me can check)

- The weights ARE the compressed file. Training = encoding.
- Spectral bias: plain ReLU MLPs learn low frequencies easily, high
  frequencies barely. Sine activations (+ correct omega_0 init) fix this.
- omega_0 init: weights are scaled DOWN by omega_0 because the forward pass
  scales UP by omega_0 — the init controls the statistics flowing through
  each layer.
- nn.ModuleList vs plain list: plain lists don't register parameters, so
  the optimizer silently trains nothing in those layers.
- Trailing underscore (uniform_, add_) = in-place op in PyTorch.
- Output layers are usually linear (no activation) so the network can hit
  any target value directly.
- Loss curve reading: a plateau (ReLU, flat after 3k steps) is a
  representational wall; still-improving (sine at 9.5k) means keep going.
- PSNR anchors: <25 dB visibly degraded, ~30 decent JPEG, 40+ near-perfect.
  Every +3 dB ~ half the error, ~10 dB ~ 1000x less error.
- DEBUGGING: when a tool reports a failure, check its ENVIRONMENT matches
  where things worked before trusting its stated CAUSE. Claude Code said
  torch's DLL was broken; siren.py had just run fine -> real cause was it ran
  in the wrong conda env (base, not smallmodels). Evidence contradicting a
  diagnosis = the diagnosis rests on a hidden assumption. That move is most
  of incident response / vuln analysis.
- 'Degraded' (PSNR drop vs baseline) and 'looks bad' (visible to the eye)
  are different claims. PSNR lets you separate them precisely.

## Environment

- conda env: smallmodels (Python 3.11), PyTorch cu126, RTX 3070 8GB
- Known trap: base env has OpenMP conflict, never work in (base)
