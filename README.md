# DiffMath

Generate handwritten math from LaTeX as ordered pen trajectories. The Rust implementation ports the RelAST, MathVAE, and MathDiT pipeline from the original implementation of the [DiffMath paper](https://arxiv.org/pdf/2606.19939). It trains on [MathWriting 2024](https://github.com/google-research/google-research/tree/master/mathwriting).

## Train on the Radeon RX 9070 XT

From the repository directory, copy the example once and run the selected action.

```sh
cp diffmath.example.toml diffmath.toml
nix run .
```

All settings live in [diffmath.example.toml](diffmath.example.toml). Edit your local `diffmath.toml` and run `nix run .` after each change. The executable accepts no arguments.

1. **Prepare.** Set `action = "prepare"` to stream the archive into the SQLite database. `action = "inspect"` reports accepted and skipped examples by split. Preparation and inspection can run without GPU access.
2. **Train the VAE.** Set `action = "train_vae"`. For an initial run, set `training.steps = 25000` or choose your own budget.
3. **Train the diffusion model.** Set `action = "train_dit"` and choose the DiT step budget. This reads `latest.ot` from `training.vae_run` by default and keeps the VAE frozen. Keep the same model, data selection, and seed as the VAE run.

With `training.steps` omitted, training runs until Ctrl+C. A graceful stop saves the last completed update. Set `training.resume = true` to resume the selected run. The step budget counts all updates, including the ones in the checkpoint. Use a fresh run directory when changing the model, optimizer, training subset, seed, or batch size. Rust writes `latest.ot` checkpoints with optimizer state. Start fresh from the prepared data if your previous run used Python `.pt` checkpoints.

Nix packages the Rust executable with ROCm LibTorch for x86-64 Linux. The RX 9070 XT uses the `gfx1201` target. The host needs the AMDGPU driver and permission to access `/dev/kfd` and the DRM render device. Set `action = "device"` to check GPU visibility. Training defaults to BF16 autocast and FP32 model parameters. For full FP32, set `runtime.precision = "fp32"`, `runtime.fast_fp32_matmul = false`, and `optimizer.muon_bf16 = false`. [AMD ROCm requirements](https://rocm.docs.amd.com/projects/install-on-linux/en/develop/reference/system-requirements.html)

The first Nix build downloads the 6.2 GB ROCm wheel and needs additional disk space for the extracted libraries. To reuse an existing ROCm LibTorch installation, enter `nix develop .#toolchain`, export `LIBTORCH` to its root, and set `LD_LIBRARY_PATH` to its library directory. If the headers and libraries are split across outputs, also set `LIBTORCH_INCLUDE` and `LIBTORCH_LIB` to the respective roots. Then run `cargo run --release` from the repository directory.

## Data and model sizes

The default archive is `data/mathwriting-2024.tgz`. The default training selection is the human-written `train` split. `valid` and `test` stay available for evaluation. To include synthetic expressions, add `"synthetic"` to both `data.prepare_splits` and `data.train_splits` and choose a new database before preparing. The vocabulary uses the selected training splits.

Set `data.train_fraction` to use a fraction of the prepared training records. Optionally also set `data.train_max_examples` to cap the result. Those two settings work against an existing database. The preprocessing limits and point spacing are applied when you prepare a database. Each expression is normalized with a single isotropic transform and resampled by stroke arc length.

The defaults use model width 192, six attention heads, eight DiT blocks, and 32 latent channels. Adjust `model.width`, `model.heads`, `model.layers`, and `model.latent` before starting the VAE. Reduce `training.batch_size` to lower GPU memory use.

## Evaluate and sample

Set `action = "evaluate"` to measure held-out VAE losses or DiT denoising and length losses, depending on the checkpoint. Set `action = "sample"` with `sampling.latex` and a DiT checkpoint to generate SVG and optional stroke JSON. Each run draws a fresh random seed unless configured. Use a new SVG or JSON filename for each sample. Compare generated formulas separately from held-out losses.

The VAE compresses coordinates and stroke starts at stride four and uses coordinate, tangent, focal pen-start, KL, and auxiliary recognition losses. The DiT predicts clean latents from cosine-scheduled noise with RelAST cross-attention, AdaLN conditioning, and a learned length distribution. Sampling uses classifier-free guidance and DDIM. The Rust optimizer applies Muon to hidden matrices and uses RMSprop for auxiliary parameters. It batches same-shaped Muon matrices into GPU operations. [Muon algorithm](https://docs.pytorch.org/docs/stable/generated/torch.optim.Muon.html)
