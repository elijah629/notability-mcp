# DiffMath

Generate handwritten math from LaTeX as ordered pen trajectories. The Rust implementation ports the RelAST, MathVAE, and MathDiT pipeline from the original implementation of the [DiffMath paper](https://arxiv.org/pdf/2606.19939). It trains on [MathWriting 2024](https://github.com/google-research/google-research/tree/master/mathwriting).

## Train on the Radeon RX 9070 XT

Run these commands from the repository root. The checked-in [diffmath.toml](diffmath.toml) contains separate model, optimizer, and training settings under `[vae.*]` and `[dit.*]`. The stages share the runtime and MathWriting database. The `[dit]` table also sets the frozen VAE and batch accumulation.

1. Check that ROCm selects the card with about 16 GiB of VRAM.
   ```sh
   nix run .#pipeline -- device
   ```
   If needed, set `runtime.gpu_index` explicitly. The host needs the AMDGPU driver and access to `/dev/kfd` and the DRM render device. [AMD ROCm requirements](https://rocm.docs.amd.com/projects/install-on-linux/en/docs-7.2.0/reference/system-requirements.html)
2. Prepare the database from the MathWriting archive. Skip `prepare` if you already have a prepared database at `data.database`.
   ```sh
   nix run .#pipeline -- prepare
   nix run .#pipeline -- inspect
   ```
3. Train the VAE. The checked-in config stops at 150,000 updates and saves `runs/vae-stroke-w512-l16-z192/latest.ot`.
   ```sh
   nix run .#pipeline -- train_vae
   ```
4. Train the DiT using a frozen VAE checkpoint. The checked-in config runs until you press Ctrl+C. Use `dit.vae_checkpoint` to select a trained Rust VAE checkpoint. The DiT uses that VAE's latent channel count and can have its own width, heads, data selection, and seed. It measures latent normalization on the DiT training examples. Checkpoints embed the VAE, so resuming and sampling need only the DiT checkpoint.
   ```sh
   nix run .#pipeline -- train_dit
   ```

### Resume and find output

Ctrl+C saves the last completed update. Resume the configured DiT or VAE with the corresponding command.

```sh
nix run .#pipeline -- train_dit --resume
nix run .#pipeline -- train_vae --resume
```

Use `runs/dit-<name>` or `runs/vae-<name>` for each stage's run directory. Each run keeps its `latest.ot` checkpoint and an append-only `train.log` there. The log includes training and validation metrics, checkpoint saves, and optional profiling. The DiT also stores its optional latent caches there. The entire `runs/` directory is ignored by Git. Follow the configured DiT log with `tail -f runs/dit-relast-rope-w512-l16-b128/train.log`.

The `vae.training.steps` and `dit.training.steps` limits count all updates, including the ones in a resumed checkpoint. Zero runs until interrupted. Use a fresh run directory when changing the model, optimizer, training subset, seed, or batch size. Rust checkpoints use `.ot`. Start a fresh run from prepared data if your earlier checkpoint was a Python `.pt` file.

To export a DiffMath `.ot` checkpoint for use by another tensor runtime, pass the checkpoint file or run directory and a new SafeTensors path.

```sh
nix run .#pipeline -- convert_checkpoint runs/dit-relast-rope-w512-l16-b128 runs/dit-import.safetensors
```

The CPU converter exports the model, optimizer tensors, manifest, and any embedded VAE and latent statistics. It preserves names, shapes, and dtypes and publishes the export atomically. The current `--resume` commands continue to read `.ot` checkpoints.

Set `quiet = true` under `[vae.training]` or `[dit.training]` to hide routine terminal output. Training still writes the full run log, and errors still appear in the terminal.

To train the DiT with a larger effective batch, set `dit.accumulation_steps`. For example, `dit.training.batch_size = 16` and `dit.accumulation_steps = 8` use eight sequential microbatches for up to 128 expressions per optimizer update. Training limits, learning-rate schedules, saves, and validation count optimizer updates. Keep the same accumulation setting when resuming. The VAE takes one optimizer update per batch.

The checked-in config uses BF16 autocast, BF16 Muon iterations, and microbatches of 16 for the RX 9070 XT (`gfx1201`). The length buckets limit padding. For full FP32, set `runtime.precision = "fp32"`, `runtime.fast_fp32_matmul = false`, and `muon_bf16 = false` under the stage’s optimizer table. [AMD GPU specifications](https://rocm.docs.amd.com/en/docs-7.2.3/reference/gpu-arch-specs.html)

Keep `runtime.memory_efficient_attention = false` with ROCm 7.2 on the RX 9070 XT. LibTorch can use its other scaled dot-product attention backends with BF16 still enabled.

The first Nix build downloads the 6.2 GB ROCm wheel and needs additional disk space for the extracted libraries. To reuse an existing ROCm LibTorch installation, enter `nix develop .#toolchain`, export `LIBTORCH` to its root, and set `LD_LIBRARY_PATH` to its library directory. If the headers and libraries are split across outputs, also set `LIBTORCH_INCLUDE` and `LIBTORCH_LIB` to the respective roots. Then run `cargo run --release -- <action>` from the repository directory.

## Data and model sizes

The default archive is `data/mathwriting-2024.tgz`. The default training selection is the human-written `train` split. `valid` and `test` stay available for evaluation. To include synthetic expressions, add `"synthetic"` to both `data.prepare_splits` and `data.train_splits` and choose a new database before preparing. The vocabulary uses the selected training splits.

Set `data.train_fraction` to use a fraction of the prepared training records. Optionally also set `data.train_max_examples` to cap the result. Those two settings work against an existing database. The preprocessing limits and point spacing are applied when you prepare a database. Each expression is normalized with a single isotropic transform and resampled by stroke arc length.

The checked-in VAE and DiT each use width 512, eight attention heads and 16 layers. The VAE uses 192 latent channels. The DiT inherits that latent width from its VAE checkpoint.

For a 32-example DiT memorization run, set `data.train_fraction = 1.0` and
`data.train_max_examples = 32`. Point `dit.vae_checkpoint` at your
trained VAE. Set `dit.training.run` to a fresh directory and
then run `nix run .#pipeline -- train_dit`.

## Resume-safe runtime optimizations

Positional frequency vectors and RoPE tables are cached by device and dtype; global gradient norms are reduced without concatenating the entire model. These changes do not alter checkpoint tensor names or optimizer settings. Floating-point reduction order can differ, so bitwise continuation from earlier binaries is not promised. The ROCm memory-efficient attention workaround remains unchanged.

The checked-in config enables `dit.cache_latents = true` and `dit.prefetch_batches = 2`. The first DiT launch creates persistent FP32 latent and encoded graph caches for the training and validation splits as `latents-<hash>.sqlite` in the DiT run directory. The DiT builds them atomically and verifies representative live encodings, including shuffled batches. This takes disk space and a one-time encoding pass. CPU prefetch follows the original deterministic batch order, and GPU transfers run on the training thread. These options can be changed when using `--resume`. The cache check uses a tolerance for floating-point differences across batch shapes. Set `dit.cache_latents = false` to use live VAE encodings.

With `dit.pin_prefetched_batches = true`, the prefetch worker page-locks cached batches and the trainer queues non-blocking copies on the training stream. DiT blocks fuse pointwise AdaLN and gated residual arithmetic. The optimizer batches gradient norms and tensor writebacks. These changes use the same checkpoint, optimizer state, and batch plan. Floating-point rounding may differ.

The checked-in DiT config records loss and throughput every five optimizer updates (`log_every = 5`) and disables synchronized phase profiling (`profile_every = 0`). Set `profile_every` to a positive update interval to record time spent waiting for a batch, transferring it, encoding with the live VAE, running forward and backward passes, collecting metrics, computing gradient norms, and running each optimizer. Checkpoint saves and validation each report elapsed wall time on their own lines. These settings can be changed on resume.

## Retrain DiT with direct structural conditioning

The DiT now interleaves relation and depth-aware symbol features, aligns them
to the valid trajectory length, and concatenates them with noisy latents before
the input projection. Cross-attention remains available for flexible alignment.
The count prior uses the time-dependent scaling in DiffMath Eq. 6. Length-head
gradients are isolated from the shared structural encoder.

Set `dit.model.dit_rope = true` in a fresh DiT run to use convolutional input position features and rotary self-attention as in Appendix A.3 of the paper. Existing checkpoints keep their original position encoding.

The DiT input projection and count modulation have changed, so old DiT
checkpoints are not compatible. The VAE architecture and weights are unchanged.
Use a new DiT run directory:

```toml
[dit]
vae_checkpoint = "runs/vae-stroke-w512-l16-z192/latest.ot"
symbol_weight = 0.05

[dit.training]
run = "runs/dit-structural"
```

Point `evaluation.checkpoint` at `runs/dit-structural`. Sampling uses the
configured DiT training run by default. Run `nix run .#pipeline -- train_dit`. Pass
`--resume` to continue after the first run has saved a checkpoint. Do not retrain the
VAE or overwrite the previous DiT checkpoint. Alignment is a normalized-position
interpolation because symbol-to-stroke durations are not explicitly annotated;
it is an implementation choice, not an exact reproduction of the paper.

## DiT optimizer

New DiT runs use Muon for hidden matrices and AdamW for auxiliary parameters
(input projection, embeddings, output heads, biases, norms, and scalars).
AdamW uses bias-corrected moments, per-parameter update counts in checkpoints,
and decoupled decay only on matrix weights. Both optimizers share a 1,000-step
warmup followed by cosine decay to 10% of their peak LR at step 150,000.
The default peak rates are 0.003 (Muon) and 0.0003 (AdamW).
These settings are optional in existing TOML files. See `diffmath.toml` for the current run's settings.
The VAE uses Muon + RMSprop. DiT resume requires an AdamW checkpoint.

The optional `[dit.optimizer.decay_extension]` table sets the endpoint and
floor of the DiT cosine schedule while keeping the original optimizer settings
intact. The first extension of an existing run must end after its original
schedule. Once the checkpoint has an active extension, you can move its
endpoint earlier or later. Set the new endpoint after the current update and
choose a floor at or below the current LR. On `--resume`, a revised schedule
starts from the saved LR (or the end of warmup if earlier). The checkpoint
stores this anchor, and subsequent resumes with the same table reuse it.
The original model and optimizer tensors, update counters, batch plan and
latent cache are restored normally. A fresh DiT run with the table uses the
configured horizon after warmup.
Training still runs until interrupted when `dit.training.steps = 0`.
Older binaries do not understand the new manifest field once an extended
checkpoint has been saved; keep a backup of the original checkpoint if you
need to roll back.

## Fine-tune DiT symbol legibility

DiT training uses the frozen VAE recognizer to score symbol identities in predicted clean latents. The default `dit.symbol_weight = 0.05` enables this loss and logs it as `dit_symbol`. When the vocabularies differ, the loss uses the VAE's symbol IDs and skips symbols absent from its vocabulary. Set the weight to zero to recover the original loss. Existing DiT checkpoints can resume with this setting and reuse their frozen VAE. Compare `diffusion`, `dit_symbol`, and generated ink separately because the total loss now includes an additional term.

## Evaluate and sample

```sh
nix run .#pipeline -- evaluate
nix run .#pipeline -- sample '\frac{x^2+1}{\sqrt{y}}'
nix run .#pipeline -- sample '\frac{1}{2}' --seed 2026 --steps 64 --guidance 2 --svg fraction.svg --json fraction.json
nix run .#pipeline -- sample --help
```

Evaluation reports held-out VAE losses or DiT denoising and length losses according to the checkpoint. Pass the formula as a single quoted argument to `sample`. Use `--checkpoint` to select a different run directory or checkpoint file. By default, the sampler draws a random seed and writes or replaces `sample.svg` beside the checkpoint. Use a fresh filename with `--json` to also export stroke data. Compare generated formulas separately from held-out losses.

The VAE compresses coordinates and stroke starts at stride four and uses coordinate, tangent, focal pen-start, KL, and auxiliary recognition losses. The DiT predicts clean latents from cosine-scheduled noise with RelAST cross-attention, AdaLN conditioning, and a learned length distribution. Sampling uses classifier-free guidance and DDIM. The Rust optimizer applies Muon to hidden matrices, AdamW to DiT auxiliary parameters, and RMSprop to VAE auxiliary parameters. It batches same-shaped Muon matrices into GPU operations. [Muon algorithm](https://docs.pytorch.org/docs/stable/generated/torch.optim.Muon.html)
