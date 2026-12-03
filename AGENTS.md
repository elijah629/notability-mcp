# DiffMath repository guide

- Run `nix run .#pipeline -- <action>` from the repository root with settings in `diffmath.toml`. Read `README.md` for preparation, training, resuming, and sampling.
- Convert supported datasets into data/datasets/<name>/ink.jsonl.gz with scripts/datasets; use train <vae|dit> --sets name[,name]. Keep archives, prepared databases, weights, and run output local under ignored paths. Use synthetic fixtures for automated tests.
- Fit vocabulary on training splits. Reserve validation for development and test for final evaluation. Report free-generation quality separately from reconstruction and denoising loss.
- Use Muon for hidden weight matrices, AdamW for DiT auxiliary parameters, and retain RMSprop for VAE checkpoint compatibility.
- Check and commit each coherent completed change.
