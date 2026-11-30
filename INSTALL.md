# Install the Notability skill

Run from the checkout on x86_64 Linux.

```sh
nix run .#install
nix run . -- --help
```

The installer places the skill at `~/.agents/skills/notability-form-latex` and registers its Nix runtime. Start a fresh agent session and invoke `$notability-form-latex`. For an existing installation, verify a fresh copy with `--to /path/to/new-directory` before replacing the discovered copy. Use one discovered copy of this skill. A local model is required only for handwriting.

From the installed directory, run `bin/notability --help` and `node scripts/verify.mjs`. To verify your workflow, make and view a synthetic note using the [object specification](skills/notability-form-latex/references/native-notes.md).

## Without Nix

Build with Cargo and a system installation of libplist 2.7. Install Ghostscript for PDF page backgrounds. Node.js 18 or later runs the skill installer and PDF tools.

```sh
cargo build --release --locked --manifest-path src/Cargo.toml -p notability-cli
node scripts/install-skill.mjs --to /path/to/agent/skills/notability-form-latex
```

Put the built `notability` on PATH or copy it to the installed skill's `bin/`. The local model training workflow is the same. [Handwriting workflow](skills/notability-form-latex/references/handwriting.md)

## Legacy workflows

- `nix run .#form -- inspect /absolute/input.pdf` inspects PDF fields. [PDF form guide](skills/notability-form-latex/references/pdf-forms.md)
- `nix run .#ink -- --help` runs the earlier model CLI. `nix run .#training -- --help` runs its optional native training backend.
- `nix run .#install-legacy -- --trained --to /path/to/legacy-skill` installs the previously published m027 ZIP. Keep this in a separate directory whenever the current skill is installed.
