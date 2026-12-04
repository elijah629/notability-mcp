# Training and model transfer

Train DiffMath on Linux with ROCm. The Apple Silicon MCP build uses the exported weights through Metal and can run independently.

From the workspace root, set up a new training library if needed:

```sh
install -d -m 700 library/ml/diffmath
test -e library/ml/diffmath/diffmath.toml || install -m 600 docs/examples/diffmath.toml library/ml/diffmath/diffmath.toml
test -e library/ml/diffmath/cubecl.toml || install -m 600 docs/examples/cubecl.toml library/ml/diffmath/cubecl.toml
test -e library/ml/diffmath/vocab.json || install -m 600 crates/notability-diffmath/vocab.json library/ml/diffmath/vocab.json
nix run .#notability-train -- datasets
```

Put source archives under `library/ml/diffmath/data/`. Set `data.prepared_dir = "prepared"` to keep converted databases and combined corpora separate from downloads. Existing checkpoints keep their original corpus fingerprint. The trainer resolves paths such as `data/`, `runs/`, and `vocab.json` relative to the training TOML. Pass `--config library/ml/diffmath/custom.toml` before the action to use a different recipe in the same directory. The `pipeline` Nix app is an alias for the trainer.

## Start or resume a run

```sh
nix run .#notability-train -- import --sets mathwriting,crohme23,hwrt
nix run .#notability-train -- model vae train --sets mathwriting,crohme23,hwrt --vocab vocab.json
nix run .#notability-train -- model dit train --sets mathwriting,crohme23,hwrt \
  --vocab vocab.json --vae-checkpoint runs/YOUR-VAE-RUN
```

Use the path printed by the trainer. To resume an existing run, preserve its directory, optimizer checkpoint, and prepared corpus cache.

```sh
nix run .#notability-train -- model dit status runs/YOUR-DIT-RUN
nix run .#notability-train -- model dit resume runs/YOUR-DIT-RUN
```

The resume path resolves the original corpus by fingerprint. Pass `--steps N` to set the total update limit; fine-tuning into a new run uses its own update budget. Use `model --help` for branching or explicit corpus migration. Vocabulary allowlists drop complete samples containing excluded symbols. The math model's trained vocabulary limits the formulas it can generate. `[dit.sampling]` controls optional visual progress previews written inside the training run.

## Deploy to a Mac

```sh
nix run .#notability-train -- export-inference runs/YOUR-DIT-RUN
```

Each export atomically publishes `library/ml/models/diffmath/math.safetensors` by default. Set `[export] path` in the training TOML to choose another native inference bundle. It contains the DiT, its embedded VAE, the vocabulary, and latent normalization statistics. Copy it to the same relative path on the Mac, then restart MCP. Copy `ml/models/scrawler/` and `ml/styles/` for English handwriting. The Mac needs the service config and the weights and references it names. Dataset archives, optimizer checkpoints, and the training process stay on Linux.
