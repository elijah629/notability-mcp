# DiffMath repository guide

- Training, checkpoint evaluation, and model transfer commands are in `docs/src/training.md`. Run the trainer from the workspace root.
- Use the native `import --sets name[,name]` command for source archives. Training automatically imports and combines the selected binary SQLite data. Keep archives, prepared databases, weights, and run output local under ignored paths. Use synthetic fixtures for automated tests.
- Fit vocabulary on training splits. Reserve validation for development and test for final evaluation. Report free-generation quality separately from reconstruction and denoising loss.
- Use Muon for hidden weight matrices, AdamW for DiT auxiliary parameters, and use RMSprop for VAE auxiliary parameters.
- Check and commit each coherent completed change.

- ReLaST v5 is the default parser; bump prepared corpus format on graph changes. Vocabulary allowlists are JSON arrays passed with --vocab PATH; filter whole samples when preparing a union, never inside GPU training.

- Native archives are the supported built-in ingestion path; obsolete scripts/datasets converters are removed. Keep dataset diagnostics in preparation/inspection or pre-GPU startup, never add work to the update loop for reporting.
