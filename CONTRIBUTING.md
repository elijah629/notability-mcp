# Contributing

This project distributes one skill, `notability-form-latex`. Keep models, local run data, source samples and generated handwriting under `.private/`.

## Skill and PDF tools

Edit `skills/notability-form-latex/` and keep its instructions usable outside this repository. Use synthetic fixtures in tests.

```sh
nix run .#test
nix run .#check -- --history
```

Without Nix, run `node scripts/test-tools.mjs` and `node scripts/check-public.mjs --history`.

## Rust engine

Edit `src/`. The executable remains `ink`; there is no root `bin/` wrapper.

```sh
nix develop . --command cargo test --locked --manifest-path src/Cargo.toml
```

Use a compatible local Rust toolchain for the same Cargo command without Nix. Native optimizer changes need the separate `.#rocm` shell and relevant fixture tests. Building or installing the ordinary skill must not start training or fetch LibTorch.

Preserve original curves, source groups and split boundaries. Check actual generated output before making readability claims. A lower training loss is not a content or style score.

## Public files

The source allowlist rejects raw notes, archives, model checkpoints, symlinks and unexpected large files. Retain dependency notices when changing bundled code.

A new clone can enable the tracked pre-push guard with `git config core.hooksPath .githooks`. Review source prose for personal details too. The owner must choose a project license before offering general redistribution.
