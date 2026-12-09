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

Existing fixed-rate checkpoints can be benchmarked using the trainer at commit `bc0a573`. DiT training is paused until it supports the adaptive VAE's packed tokens. Existing DiT checkpoints can still be exported for the deployed runtime.

## Deploy to a Mac

```sh
nix run .#notability-train -- export-inference runs/YOUR-DIT-RUN
```

Each export atomically publishes `library/ml/diffmath/math.safetensors`. It contains the DiT, its embedded VAE, the vocabulary, and latent normalization statistics. Copy it to the same relative path on the Mac, then restart MCP. Copy `ml/scrawler/` and `ml/scrawler/styles/` for English handwriting. The Mac needs the service config and the weights and references it names. Dataset archives, optimizer checkpoints, and the training process stay on Linux.
