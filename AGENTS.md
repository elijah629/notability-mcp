# DiffMath repository guide

- Run `nix run .#pipeline -- <action>` from the repository root with settings in `diffmath.toml`. Read `README.md` for preparation, training, resuming, and sampling.
- Train with MathWriting. Keep the archive, prepared database, weights, and run output local under ignored paths. Use synthetic fixtures for automated tests.
- Fit vocabulary on training splits. Reserve validation for development and test for final evaluation. Report free-generation quality separately from reconstruction and denoising loss.
- Use Muon for hidden weight matrices, AdamW for DiT auxiliary parameters, and retain RMSprop for VAE checkpoint compatibility.
- Check and commit each coherent completed change.
