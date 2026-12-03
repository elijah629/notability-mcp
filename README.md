## ReLaST and vocabulary selection

ReLaST v5 uses a shared table builder for binomial coefficients, matrix environments, plain-TeX matrix commands, stacked expressions, and infix stacks. `\binom{n}{r}`, `{n\choose r}`, and `\begin{pmatrix}n\\r\end{pmatrix}` produce the same graph without a binomial token. Fractions retain their visible bar. Equivalent accent commands, arrow spellings, large union/intersection glyphs, and dot sequences normalize to shared written shapes. Different delimiters and visibly different mathematical notations remain distinct. The selected `vocab.json` is unchanged.

The default parser preserves escaped currency symbols, expands named functions such as `\sin`, `\log`, and `\lim` into handwritten letters, canonicalizes equivalent glyphs, preserves distinct script/double-struck wrappers, handles text wrappers, and keeps enclosures structurally distinct. Relation IDs and graph tensor layout are unchanged. Native dataset imports and union caches use new content keys; existing cached corpora/checkpoints are left intact. There is no parser opt-in. Sampling an older DiT uses the new parser and warns about compatibility; train a fresh DiT for the new representation.

Export the observed training tokens as a JSON array, edit that file to keep only desired tokens, then preview or train:

```sh
nix develop -c cargo run --release --locked -- vocab --sets mathwriting,crohme23,hwrt | save -f vocab.json
nix develop -c cargo run --release --locked -- inspect --sets mathwriting,crohme23,hwrt --vocab vocab.json
nix develop -c cargo run --release --locked -- model vae train --sets mathwriting,crohme23,hwrt --vocab vocab.json --steps 150000
```

The optional `data.vocab_file` config setting also selects the allowlist. Filtering rejects entire samples containing an excluded token across all three splits, not individual labels or strokes. `<table>`, `<row>`, `<cell>`, and `<empty>` are retained automatically; `<pad>` and `<unk>` remain reserved model IDs. The file is normalized, sorted and included in the union fingerprint; changing it rebuilds only the union, not prepared source caches. Resume uses the saved filtered corpus. Imports remain unfiltered. Logs report excluded counts by split and offending symbols. The JSON array is emitted alone on stdout by `vocab`. The export lists observed training tokens; validation-only and test-only tokens are not included. `save -f` in the example is Nushell syntax.

# Multi-dataset training (new CLI)

MathWriting is human-only: synthetic inks are excluded, including when reading previously converted archives. All real records, including isolated symbols and former official train/validation/test splits, are pooled. Rust independently partitions the union by trajectory hash (approximately 90/5/5). Use the native MathWriting importer to include isolated symbols. These new splits are not official benchmarks, and a resumed model may already have seen some newly held-out ink. To expand an existing base run without restarting:

```sh
nix develop -c cargo run --release --locked -- model vae migrate runs/vae-stroke-w512-l16-z192 --sets mathwriting,crohme23,hwrt
nix develop -c cargo run --release --locked -- model vae resume runs/vae-stroke-w512-l16-z192 --steps 150000
```

Migration is CPU-only and changes only the checkpoint manifest, not any training tensors or step counter. It preserves all model/optimizer tensors, step and learning-rate schedule; an immutable pre-migration checkpoint is retained. Resume is a separate operation. The existing token IDs remain fixed. Equivalent LaTeX/Unicode glyph aliases (e.g. `\neq`/`\ne`, `\leq`/`\le`, `\to`/`\rightarrow`) reuse an existing ID only if there is no exact match. Migration reports recovered counts. Other VAE unknown symbols map to `<unk>` (trajectories still train), and DiT migration rejects remaining unknown training symbols. Aliases also work when sampling; no corpus rebuild or tensor resize is needed. The logs report per-source split counts, rejection reasons, and unknown symbol frequencies. Use `datasets`, `status RUN`, and `inspect --sets ...` to inspect your inputs and checkpoints without the GPU. Fine-tune runs must still branch into new outputs.


Import all archives directly with the Rust CLI (CPU-only, parallel preprocessing):

```sh
nix develop -c cargo run --release --locked -- import --sets mathwriting,crohme23,hwrt
```

TAR compression (plain, gzip, or bzip2) is detected by magic bytes; the official HWRT .tar download is bzip2-compressed. Each dataset is prepared as a content-addressed binary SQLite database alongside its archive; no JSONL or extracted archive is written. The train/inspect commands import automatically if needed and merge prepared databases using SQL without reprocessing. The old Python converter scripts have been removed. Native Rust import is the supported workflow for built-in datasets; existing custom ink.jsonl.gz files can still be read.

All prepared data live alongside their source archives (`data/mathwriting/`, `data/crohme23/`, `data/hwrt/`) and are ignored by Git. Combined SQLite corpora are cached under `data/.cache/`. The former `crohme` CLI spelling remains an alias for `crohme23`. CASIA is not supported. The existing database and checkpoints remain untouched.

```sh
# Fresh base training; the run path is printed at startup.
nix develop -c cargo run --release --locked -- model vae train --sets mathwriting,crohme23,hwrt
# Branch from existing weights into a distinct, automatically named output.
nix develop -c cargo run --release --locked -- model vae fine_tune runs/vae-stroke-w512-l16-z192 --sets mathwriting,crohme23,hwrt --steps 25000 --lr-scale 0.1
# Resume the printed run, using the same data selection.
nix develop -c cargo run --release --locked -- model vae resume runs/vae-ft-REPLACE-WITH-PRINTED-NAME
# Fresh DiT with an explicit trained VAE.
nix develop -c cargo run --release --locked -- model dit train --sets mathwriting,crohme23,hwrt --vae-checkpoint runs/vae-base-REPLACE-WITH-PRINTED-NAME
# Prepare or inspect without a GPU.
nix develop -c cargo run --release --locked -- inspect --sets mathwriting,crohme23,hwrt
```

Use `model dit fine_tune CHECKPOINT --sets ...` for DiT fine-tuning. `model <vae|dit> status RUN` inspects a checkpoint. Legacy commands remain accepted. Branching loads model weights and inherited architecture/vocabulary but resets optimizer state and update count; it never writes to the source run. A VAE branch maps new symbols to its existing unknown token; a DiT branch rejects training labels outside its fixed vocabulary. Train a new DiT if a larger vocabulary is required. Resume preserves the original corpus fingerprint, vocabulary, optimizer, and training state. You can omit --sets on resume to locate the original cached union (or use the original configured MathWriting database). Legacy fresh commands now also generate names; prefer the unified command and explicit --resume RUN.

For evaluation set [evaluation].checkpoint to the run to evaluate, then use evaluate --sets with its original selection. For sampling use sample --checkpoint with the desired DiT.

---

# DiffMath

Generate handwritten math from LaTeX as ordered pen trajectories. The Rust implementation ports the RelAST, MathVAE, and MathDiT pipeline from the original implementation of the [DiffMath paper](https://arxiv.org/pdf/2606.19939). It trains on [MathWriting 2024](https://github.com/google-research/google-research/tree/master/mathwriting).

## Train the DiffMath recipe

From the repository root, train the stroke VAE first, then train the DiT with its frozen checkpoint.

```sh
export DIFFMATH_CONFIG=diffmath-paper.toml
nix run .#pipeline -- train_vae
nix run .#pipeline -- train_dit
nix run .#pipeline -- sample 'x^2+y^2=1' --seed 2026 --steps 20 --guidance 3
```

Add `--resume` to continue an existing run. Both stages use the prepared MathWriting 2024 database and select only human-written `train` examples. The 384-wide VAE uses the stroke reconstruction objective, 256 latent channels, and one batch of 128 expressions per update for 179,538 updates.

The 384-wide, 10-layer DiT uses the paper's ConvNeXt-V2 content encoder and clean-latent MSE. It runs for 700,000 updates at an effective batch of 320, totaling 224 million example exposures. Cosine decay reaches `3e-6` on the final update. Four microbatches are packed per GPU pass. The first DiT launch builds the latent cache from the new VAE checkpoint. DiT checkpoints also embed the frozen VAE.

The DiT saves a comparison set every 10,000 updates under `runs/dit-paper-w384-l10-z256-stroke/samples/step-<update>/`. Match SVG filenames across steps to compare the same formula and guidance scale with the same seed and point budget. The SVG title contains the input formula. Set `dit.sampling.every = 0` to disable the set, or edit `[dit.sampling]` to change its interval, expressions, seed, sampling steps, or guidance scales.

The recipe uses this implementation’s RelAST parser, train-only vocabulary, and prepared stroke resampling. Sampling estimates trajectory length from the symbol count when `--points` is omitted. Use `--points` when comparing checkpoints at the same trajectory length.

## Fine-tune on your handwriting

Put one InkML file per expression in `data/personal-ink/train/` or
`data/personal-ink/valid/`. With about 2,000 examples, reserve roughly 200 for
validation. Keep repeats of the same formula in one split. Label each expression
with its normalized LaTeX and provide one ordered `x y` trace per pen stroke.
This InkML example shows two strokes for `x`.

```xml
<ink xmlns="http://www.w3.org/2003/InkML">
  <annotation type="normalizedLabel">x</annotation>
  <trace>0 0, 1 1, 2 2</trace>
  <trace>2 0, 1 1, 0 2</trace>
</ink>
```

From the repository root, package the ink, prepare it, then start from the
trained DiT in [diffmath-personal.toml](diffmath-personal.toml).

```sh
tar -czf data/personal-ink.tgz -C data/personal-ink train valid
nix run .#pipeline -- --config diffmath-personal.toml prepare
nix run .#pipeline -- --config diffmath-personal.toml finetune_dit
```

`finetune.base_checkpoint` accepts a run directory or a `.safetensors` file.
The personal run inherits the model, token IDs, embedded frozen VAE, and latent
normalization. It starts at step zero with fresh optimizer state and its own
cosine schedule. Keep labels within the base model's vocabulary. The template
starts with 1,000 updates, batches of 16, and 10% of the base optimizer's peak
learning rates. It saves previews and reports validation loss every 100 updates.
Put expressions you held out into `[dit.sampling]` to compare new checkpoints.

```sh
nix run .#pipeline -- --config diffmath-personal.toml finetune_dit --resume
nix run .#pipeline -- --config diffmath-personal.toml evaluate
```

With the personal config, `evaluate` and `sample` default to `finetune.run`.
Compare base and personal samples using the same formula and sampling options.

```sh
nix run .#pipeline -- --config diffmath-personal.toml sample '8(x-2)+2(x^{2})' --checkpoint runs/dit-paper-w384-l10-z256-stroke --seed 2026 --length-variation 0 --svg runs/base-style.svg
nix run .#pipeline -- --config diffmath-personal.toml sample '8(x-2)+2(x^{2})' --seed 2026 --length-variation 0 --svg runs/personal-style.svg
```

To try different optimizer settings, start another personal run from the base
checkpoint by changing `finetune.run`.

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
3. Train the VAE. The checked-in config stops at 150,000 updates and saves `runs/vae-stroke-w512-l16-z192/latest.safetensors`.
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

Use `runs/dit-<name>` or `runs/vae-<name>` for each stage's run directory. Each run keeps its `latest.safetensors` checkpoint and an append-only `train.log` there. The log includes training and validation metrics, checkpoint saves, and optional profiling. The DiT also stores its optional latent caches there. The entire `runs/` directory is ignored by Git. Follow the paper recipe's DiT log with `tail -f runs/dit-paper-w384-l10-z256-stroke/train.log`.

The `vae.training.steps` and `dit.training.steps` limits count all updates, including the ones in a resumed checkpoint. Zero runs until interrupted. Use a fresh run directory when changing the model, optimizer, training subset, seed, or batch size.


Set `quiet = true` under `[vae.training]` or `[dit.training]` to hide routine terminal output. Training still writes the full run log, and errors still appear in the terminal.

To train the DiT with a larger effective batch, set `dit.accumulation_steps`. For example, `dit.training.batch_size = 16` and `dit.accumulation_steps = 8` use eight logical microbatches for up to 128 expressions per optimizer update. Training limits, learning-rate schedules, saves, and validation count optimizer updates. Keep the same accumulation setting when resuming. Use `vae.accumulation_steps` to configure VAE accumulation, which defaults to one.

For cached DiT training with zero symbol loss weight, `dit.microbatch_pack` controls how many logical microbatches share a forward and backward pass. The RX 9070 XT config groups four microbatches per pass (64 examples), with two passes per optimizer update. Packing preserves per-microbatch loss weighting and random draws and can be changed when resuming. Use one for devices with less VRAM.

The checked-in config uses BF16 mixed precision, BF16 Muon iterations, and microbatches of 16 for the RX 9070 XT (`gfx1201`). The length buckets limit padding. For full FP32, set `runtime.precision = "fp32"`, and `muon_bf16 = false` under the stage’s optimizer table. [AMD GPU specifications](https://rocm.docs.amd.com/en/docs-7.2.3/reference/gpu-arch-specs.html)

The Nix launcher supplies the ROCm libraries and CubeCL compiler dependencies. Use `nix develop` for a local Cargo build.

## Data and model sizes

The legacy archive preparation command uses the original human `train`, `valid`, and `test` splits for checkpoint compatibility. The unified `train --sets ...` workflow pools all human samples and creates fresh deterministic splits. Vocabulary is fitted only on the selected training split.

Set `data.train_fraction` to use a fraction of the prepared training records. Optionally also set `data.train_max_examples` to cap the result. Those two settings work against an existing database. The preprocessing limits and point spacing are applied when you prepare a database. Each expression is normalized with a single isotropic transform and resampled by stroke arc length.

The checked-in VAE and DiT each use width 512, eight attention heads and 16 layers. The VAE uses 192 latent channels. The DiT inherits that latent width from its VAE checkpoint.

For a 32-example DiT memorization run, set `data.train_fraction = 1.0` and
`data.train_max_examples = 32`. Point `dit.vae_checkpoint` at your
trained VAE. Set `dit.training.run` to a fresh directory and
then run `nix run .#pipeline -- train_dit`.

## Resume-safe runtime optimizations

The Rust and Nix builds target Zen 4 for the Ryzen 7 7700X. ROCm prefers the RX 9070 XT (`gfx1201`) when available and uses the selected GPU's native target for kernel compilation. `runtime.gpu_index` overrides automatic selection. Burn and CubeCL fuse and autotune supported operations and persist compiled kernels and tuning results across runs.

Mixed-precision training uses BF16 projections, convolutions, attention matmuls, and residuals. Softmax, normalization, loss reductions, master weights, accumulated gradients, and optimizer states use FP32. Burn uses Flash Attention for eligible inference calls. Training uses differentiable Burn operations and reuses compute weights across all microbatches in an optimizer step. DiT training pads nearby shapes into shared buckets while preserving the batch order, random draws, and valid positions. Floating-point rounding can differ from earlier builds.

The DiT can cache FP32 VAE latents and RelAST inputs in `latents-<hash>.sqlite` files in the run directory. The cache is built atomically. The prefetch worker follows the deterministic batch plan and uploads future batches on a separate GPU stream. `dit.pin_prefetched_batches` enables pinned host staging for those uploads. Set `dit.cache_latents = false` to encode with the VAE during training.

Set `profile_every` to a positive update interval to log synchronized batch, forward, backward, and optimizer timings. Checkpoint saves and validation report their wall time separately.

The checked-in config packs two DiT microbatches per GPU pass and prefetches one batch. To enforce a VRAM budget, set `runtime.vram_limit_gib` and `runtime.require_hard_vram_limit = true`. At startup, the trainer subtracts existing card usage and applies the remaining budget to the training cgroup through `dmem.max`. Run training in a dedicated cgroup with `dmem` delegated, or with a sufficiently low limit already set. If the configured kernel limit is unavailable, training exits before loading weights.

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
vae_checkpoint = "runs/vae-stroke-w512-l16-z192/latest.safetensors"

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

DiT uses Burn's Muon for hidden matrices and AdamW for auxiliary parameters
(input projection, embeddings, output heads, biases, norms, and scalars).
AdamW uses bias-corrected moments, per-parameter update counts in checkpoints,
and decoupled decay only on matrix weights. Both optimizers share a 1,000-step
warmup followed by cosine decay to 10% of their peak LR at step 150,000.
The default peak rates are 0.003 (Muon) and 0.0003 (AdamW).
These settings are optional in existing TOML files. See `diffmath.toml` for the current run's settings.
The VAE uses Burn's Muon and RMSprop. DiT resume requires an AdamW checkpoint.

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

## DiT training objective

The denoiser uses masked MSE on the predicted clean latent, with RelAST conditioning, a symbol-count prior, 1,000 cosine timesteps, and 10% conditioning dropout. The separate sequence-length head learns from detached graph features and supplies a point count at sampling time. Its NLL appears in the logged total. Symbol and layout recognition losses belong to VAE training.

The local run uses BF16 on ROCm, four-way microbatch packing, 128 examples per update, and the checkpoint's Muon and AdamW schedule. The paper reports a PyTorch FP32 AdamW recipe with a larger effective batch. See [DiffMath §3.5 and Appendix B.1](https://arxiv.org/html/2606.19939v1#S3.SS5).

## Evaluate and sample

```sh
nix run .#pipeline -- evaluate
nix run .#pipeline -- sample '\frac{x^2+1}{\sqrt{y}}'
nix run .#pipeline -- sample '\frac{1}{2}' --seed 2026 --steps 64 --guidance 2 --svg fraction.svg --json fraction.json
nix run .#pipeline -- sample --help
```

Evaluation reports held-out VAE losses or DiT denoising and length losses according to the checkpoint. Pass the formula as a single quoted argument to `sample`. Use `--checkpoint` to select a different run directory or checkpoint file. By default, the sampler draws a random seed and writes or replaces `sample.svg` beside the checkpoint. Use a fresh filename with `--json` to also export stroke data. Compare generated formulas separately from held-out losses.

The VAE compresses coordinates and stroke starts at stride four and uses coordinate, tangent, focal pen-start, KL, and auxiliary recognition losses. The DiT predicts clean latents from cosine-scheduled noise with RelAST cross-attention, AdaLN conditioning, and a learned length distribution. Sampling uses classifier-free guidance and DDIM.

Interactive terminal output uses ANSI colors and formatted sections; `train.log`, redirected logs and JSON remain plain. Set `NO_COLOR=1` to disable color, or `CLICOLOR_FORCE=1` to force it.

The repository's `vocab.json` contains the selected mathematics and handwriting allowlist. Pass `--vocab vocab.json` to select it for training or inspection. Functions are expanded into letters and grouping syntax is represented structurally rather than as standalone vocabulary entries.

Equivalent notation is normalized into canonical ReLaST graphs during import, before hashing, deduplication, vocabulary statistics, and filtering. Original labels are retained for provenance; they are not used as training tokens. The GPU batch path uses direct ID lookup with compatibility aliases precomputed once, rather than resolving each token repeatedly. Algebraic rewrites such as changing operand order are intentionally not performed because they would change the target ink.

### Dataset statistics and training output

`inspect --sets ... --vocab vocab.json` prints a detailed CPU-only report of source records, synthetic exclusions, rejects, duplicates, filter losses, split sizes, vocabulary frequencies, unseen held-out symbols, and length distributions. `inspect_json --sets ...` exports full machine-readable metadata on stdout. New imports store shape histograms in SQLite metadata in the existing statistics pass; inspection of older caches calculates lengths only on request. Training prints a compact dataset and batch plan before GPU setup, then retains the existing periodic metrics, checkpoint and validation schedule. No extra GPU synchronization or per-update analysis is introduced. Existing `train.log` metric lines stay plain and unchanged.

### Tests

`nix develop -c cargo test --release --locked` runs CPU-only regressions, using Burn Flex for neural-network and optimizer fixtures. VAE integration tests use FP32 throughout, including Muon, independent of production ROCm/BF16 settings. There are no GPU-only or ignored test cases. Manifest migration also has a backend-independent checkpoint byte-preservation test. ROCm-specific performance and mixed-precision behavior should be validated separately with actual training runs, not hardware-dependent unit tests.
