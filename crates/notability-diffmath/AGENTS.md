# DiffMath repository guide

- Run `nix run .#notability-train -- <action>` from the workspace root with settings in `library/ml/diffmath/diffmath.toml`. See `docs/src/training.md` for preparation, resume, and deployment.
- Use the native import --sets name[,name] command for source archives; model <vae|dit> train --sets name[,name] automatically imports and combines binary SQLite data. Use model <vae|dit> migrate RUN --sets ... to migrate a base checkpoint without training, and resume RUN to continue it. Keep archives, prepared databases, weights, and run output local under ignored paths. Use synthetic fixtures for automated tests.
- Fit vocabulary on training splits. Reserve validation for development and test for final evaluation. Report free-generation quality separately from reconstruction and denoising loss.
- Use Muon for hidden weight matrices, AdamW for DiT auxiliary parameters, and retain RMSprop for VAE checkpoint compatibility.
- Check and commit each coherent completed change.

- ReLaST v5 is the default parser; bump prepared corpus format on graph changes. Vocabulary allowlists are JSON arrays passed with --vocab PATH or data.vocab_file; filter whole samples when preparing a union, never inside GPU training.

- Native archives are the supported built-in ingestion path; obsolete scripts/datasets converters are removed. Keep dataset diagnostics in preparation/inspection or pre-GPU startup, never add work to the update loop for reporting.
