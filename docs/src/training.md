# Training and model transfer

Train DiffMath on Linux with ROCm. The Apple Silicon MCP build uses the exported weights through Metal and can run independently.

## Train the adaptive VAE

Place the native archives under `library/ml/diffmath/data/`. From the workspace root, run the Rust trainer directly through its Nix app. The adaptive VAE uses built-in defaults and starts with fresh weights. It finds or prepares the selected corpus under `library/ml/diffmath/prepared/` and prints the new run path.

```sh
nix run .#notability-train -- model vae train --sets mathwriting,crohme23
nix run .#notability-train -- model vae resume runs/YOUR-ADAPTIVE-VAE-RUN
nix run .#notability-train -- model vae evaluate runs/YOUR-ADAPTIVE-VAE-RUN --split test
```

Training runs until stopped by default. Press Ctrl+C once to stop after the current update and save the checkpoint. Pass `--steps N` to set a total update target. Resume and evaluate find the original prepared corpus by fingerprint. Keep the run directory and prepared data for both operations.

The VAE trains on four expressions per update by default. Set `--batch-size N` on `train` to choose a different batch size. Resume uses the batch size stored in the checkpoint to keep the same data order.

Pass `--device-packing` on `train` or `resume` to try GPU-side boundary indexing and pooling. The trainer reads one batch maximum to size attention. The same checkpoint can resume with either path, and evaluation uses serialized packed records.

The router trains against a default budget of 16 latent tokens per 100 input points across a batch. Each expression gets its own count and segment boundaries from learned scores, with a minimum of one token. The packed record includes two bytes per token for its duration in points, which the decoder uses to place the token along the trajectory. Evaluation reports packed bytes and compares held-out token counts on inputs with exactly the same point count and different pen-lift counts or amounts of turning. Earlier adaptive checkpoints still support evaluation. Start a fresh run to train with timed compression.

Existing fixed-rate checkpoints can be benchmarked using the trainer at commit `bc0a573`. The adaptive VAE evaluator also reports reconstruction metrics for the longest point-count batches separately.

## Train the DiT

Choose a trained timed adaptive VAE checkpoint and start a fresh DiT run. The trainer fits per-channel centering and scaling on selected training ink, using real latent tokens including their log duration features. It caches standardized latents for training and validation, embeds the statistics with the frozen VAE, and reverses the transform before decoding generated ink. Resuming uses the checkpoint's statistics, so start a fresh run to apply standardization to a DiT previously trained with identity statistics.

```sh
nix run .#notability-train -- model dit train --vae runs/YOUR-ADAPTIVE-VAE-RUN --batch-size 32
nix run .#notability-train -- model dit resume runs/YOUR-DIT-RUN
```

The `diffmath` size preset uses a 768-wide, 16-block DiT with rotary attention and 12 heads. It matches the published MathDiT backbone scale, but still uses this repository's conditioning and frozen adaptive VAE. It starts with microbatches of 8 and eight accumulation passes (64 examples per optimizer update); override either independently for your GPU. The original compact size remains the default.

```sh
nix run .#notability-train -- model dit train --vae runs/YOUR-ADAPTIVE-VAE-RUN \
  --size diffmath --batch-size 8 --accumulation-steps 8 --raw-latents \
  --steps 1000 --sample-every 500
nix run .#notability-train -- model dit resume runs/YOUR-DIT-RUN --steps 5000 --sample-every 1000
```

`--raw-latents` keeps the older compact run's identity normalization as a control; omit it to fit statistics. This choice is baked into each checkpoint. Resume automatically uses that checkpoint's model shape, microbatch, accumulation, and normalization. Changing shapes or normalization requires a fresh run.

DiT validation reports denoising loss at high noise and length prediction error in latent tokens. Positive length bias means the predicted median length runs long. `--sample-every` stores fixed-seed SVG probes next to the checkpoints so notation quality can be judged directly. Compare loss only between runs using the same latent scaling.

## Deploy to a Mac

```sh
nix run .#notability-train -- export-inference runs/YOUR-DIT-RUN
```

Each export atomically publishes `library/ml/diffmath/math.safetensors`. It contains the DiT, its embedded VAE, the vocabulary, and latent normalization statistics. Copy it to the same relative path on the Mac, then restart MCP. Copy `ml/scrawler/` and `ml/scrawler/styles/` for English handwriting. The Mac needs the service config and the weights and references it names. Dataset archives, optimizer checkpoints, and the training process stay on Linux.
