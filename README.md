# DiffMath

Generate handwritten math from LaTeX as ordered pen trajectories. The Rust implementation ports the RelAST, MathVAE, and MathDiT pipeline from the original implementation of the [DiffMath paper](https://arxiv.org/pdf/2606.19939). It trains on [MathWriting 2024](https://github.com/google-research/google-research/tree/master/mathwriting).

## Train on the Radeon RX 9070 XT

Run these commands from the repository root. The action comes after `--`. All settings, including paths and training limits, live in `diffmath.toml`. See [diffmath.example.toml](diffmath.example.toml).

1. Create the local config if it is missing.
   ```sh
   test -f diffmath.toml || cp diffmath.example.toml diffmath.toml
   ```
   If you have a config from the old CLI, remove the top-level `action` line. The updated example has the RX 9070 XT settings.
2. Check that ROCm selects the card with about 16 GiB of VRAM.
   ```sh
   nix run .#pipeline -- device
   ```
   If needed, set `runtime.gpu_index` explicitly. The host needs the AMDGPU driver and access to `/dev/kfd` and the DRM render device. [AMD ROCm requirements](https://rocm.docs.amd.com/projects/install-on-linux/en/docs-7.2.0/reference/system-requirements.html)
3. Prepare the database from the MathWriting archive. Skip `prepare` if you already have a prepared database at `data.database`.
   ```sh
   nix run .#pipeline -- prepare
   nix run .#pipeline -- inspect
   ```
4. Train the VAE. The default stops at 25,000 updates and saves `runs/vae/latest.ot`.
   ```sh
   nix run .#pipeline -- train_vae
   ```
5. Train the DiT using a frozen VAE checkpoint. The default runs until you press Ctrl+C. Use `training.vae_checkpoint` to select a trained Rust VAE checkpoint. The DiT uses that VAE's latent channel count and can have its own width, heads, data selection, and seed. It measures latent normalization on the DiT training examples. Checkpoints embed the VAE, so resuming and sampling need only the DiT checkpoint.
   ```sh
   nix run .#pipeline -- train_dit
   ```

Ctrl+C saves the last completed update. To continue a run, set `training.resume = true` and repeat that stage's command. Set it back to `false` when starting a fresh stage. The `vae_steps` and `dit_steps` limits count all updates, including the ones in a resumed checkpoint. Zero runs until interrupted. A previous `training.steps` setting overrides both stage limits. Use a fresh run directory when changing the model, optimizer, training subset, seed, or batch size. Rust checkpoints use `.ot`. Start a fresh run from prepared data if your earlier checkpoint was a Python `.pt` file.

Set `quiet = true` under `[training]` to hide routine training output. Checkpointing and validation continue, and errors still appear.

To train the DiT with a larger effective batch, set `training.dit_accumulation_steps`. For example, `training.batch_size = 16` and `training.dit_accumulation_steps = 8` use eight sequential microbatches for up to 128 expressions per optimizer update. Training limits, learning-rate schedules, saves, and validation count optimizer updates. Keep the same accumulation setting when resuming. The VAE takes one optimizer update per batch.

The example uses BF16 autocast, BF16 Muon iterations, and batches of 32 for the RX 9070 XT (`gfx1201`). The length buckets limit padding. Batch size 32 is a starting point for a card that also drives the desktop. If training reports a GPU memory error, try `training.batch_size = 16` in a fresh run. For full FP32, set `runtime.precision = "fp32"`, `runtime.fast_fp32_matmul = false`, and `optimizer.muon_bf16 = false`. [AMD GPU specifications](https://rocm.docs.amd.com/en/docs-7.2.3/reference/gpu-arch-specs.html)

Keep `runtime.memory_efficient_attention = false` with ROCm 7.2 on the RX 9070 XT. LibTorch can use its other scaled dot-product attention backends with BF16 still enabled.

The first Nix build downloads the 6.2 GB ROCm wheel and needs additional disk space for the extracted libraries. To reuse an existing ROCm LibTorch installation, enter `nix develop .#toolchain`, export `LIBTORCH` to its root, and set `LD_LIBRARY_PATH` to its library directory. If the headers and libraries are split across outputs, also set `LIBTORCH_INCLUDE` and `LIBTORCH_LIB` to the respective roots. Then run `cargo run --release -- <action>` from the repository directory.

## Data and model sizes

The default archive is `data/mathwriting-2024.tgz`. The default training selection is the human-written `train` split. `valid` and `test` stay available for evaluation. To include synthetic expressions, add `"synthetic"` to both `data.prepare_splits` and `data.train_splits` and choose a new database before preparing. The vocabulary uses the selected training splits.

Set `data.train_fraction` to use a fraction of the prepared training records. Optionally also set `data.train_max_examples` to cap the result. Those two settings work against an existing database. The preprocessing limits and point spacing are applied when you prepare a database. Each expression is normalized with a single isotropic transform and resampled by stroke arc length.

The defaults use model width 192, six attention heads, eight DiT blocks, and 32 VAE latent channels. Reduce `training.batch_size` to lower GPU memory use.

For a 32-example DiT memorization run, set `data.train_fraction = 1.0` and
`data.train_max_examples = 32`. Point `training.vae_checkpoint` at your
trained VAE. Set `training.dit_run` to a fresh directory and
`training.resume = false`, then run `nix run .#pipeline -- train_dit`.

## Resume-safe runtime optimizations

Positional frequency vectors and RoPE tables are cached by device and dtype; global gradient norms are reduced without concatenating the entire model. These changes do not alter checkpoint tensor names or optimizer settings. Floating-point reduction order can differ, so bitwise continuation from earlier binaries is not promised. The ROCm memory-efficient attention workaround remains unchanged.

Set `training.cache_latents = true` and `training.prefetch_batches = 2` to build and reuse persistent FP32 latent/encoded graph caches for the selected training and validation splits. The cache is stored in the DiT run directory, keyed by corpus, vocabulary, selected IDs, VAE weights and normalization statistics. It is built atomically and verified against representative live encodings including shuffled batches before use. It requires disk space and a one-time encoding pass. Cached batches are CPU-prefetched in the original deterministic order; GPU transfers remain on the training thread. Set `cache_latents = false` to use the old path if verification fails. These options are not part of the checkpoint manifest; set `resume = true` and leave model, optimizer, and batch settings unchanged. Cache results are checked within tolerance, not guaranteed bitwise identical across batch shapes.

For opt-in timing, set `training.profile_every = 100` (or another positive interval). This prints synchronized wall times for batch preparation/transfers, live VAE encoding, forward, backward and optimizer phases. The measurement introduces synchronization, so use `profile_every = 0` for sustained throughput benchmarks. It does not alter the checkpoint or batch order.

## Retrain DiT with direct structural conditioning

The DiT now interleaves relation and depth-aware symbol features, aligns them
to the valid trajectory length, and concatenates them with noisy latents before
the input projection. Cross-attention remains available for flexible alignment.
The count prior uses the time-dependent scaling in DiffMath Eq. 6. Length-head
gradients are isolated from the shared structural encoder.

Set `model.dit_rope = true` in a fresh DiT run to use convolutional input position features and rotary self-attention as in Appendix A.3 of the paper. Existing checkpoints keep their original position encoding.

The DiT input projection and count modulation have changed, so old DiT
checkpoints are not compatible. The VAE architecture and weights are unchanged.
Use a new DiT run directory:

```toml
[training]
vae_run = "runs/vae"
dit_run = "runs/dit-structural"
resume = false
dit_symbol_weight = 0.05
```

Point both `evaluation.checkpoint` and `sampling.checkpoint` at
`runs/dit-structural`. Run `nix run .#pipeline -- train_dit`. Set
`resume = true` after the first run has saved a checkpoint. Do not retrain the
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
These settings are optional in existing TOML files; see the example config.
The VAE retains its original Muon + RMSprop optimizer and schedule, including
legacy checkpoint compatibility. Start a new DiT run rather than resuming
a checkpoint with RMSprop moments.

## Fine-tune DiT symbol legibility

DiT training uses the frozen VAE recognizer to score symbol identities in predicted clean latents. The default `training.dit_symbol_weight = 0.05` enables this loss and logs it as `dit_symbol`. When the vocabularies differ, the loss uses the VAE's symbol IDs and skips symbols absent from its vocabulary. Set the weight to zero to recover the original loss. Existing DiT checkpoints can resume with this setting and reuse their frozen VAE. Compare `diffusion`, `dit_symbol`, and generated ink separately because the total loss now includes an additional term.

## Evaluate and sample

```sh
nix run .#pipeline -- evaluate
nix run .#pipeline -- sample '\frac{x^2+1}{\sqrt{y}}'
```

Evaluation reports held-out VAE losses or DiT denoising and length losses according to the checkpoint. Pass the formula as a single quoted argument to `sample`. Each successful sample replaces the SVG at `sampling.svg` and draws a fresh random seed unless configured. If `sampling.json` is enabled, use a fresh JSON filename for each run. Compare generated formulas separately from held-out losses.

The VAE compresses coordinates and stroke starts at stride four and uses coordinate, tangent, focal pen-start, KL, and auxiliary recognition losses. The DiT predicts clean latents from cosine-scheduled noise with RelAST cross-attention, AdaLN conditioning, and a learned length distribution. Sampling uses classifier-free guidance and DDIM. The Rust optimizer applies Muon to hidden matrices and uses AdamW for DiT auxiliary parameters (RMSprop for the legacy VAE). It batches same-shaped Muon matrices into GPU operations. [Muon algorithm](https://docs.pytorch.org/docs/stable/generated/torch.optim.Muon.html)
