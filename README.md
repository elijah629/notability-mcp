# DiffMath

Generate handwritten math as ordered pen trajectories from LaTeX. This implementation follows the RelAST → MathVAE → MathDiT pipeline in the [DiffMath paper](https://arxiv.org/pdf/2606.19939) and uses [MathWriting 2024](https://github.com/google-research/google-research/tree/master/mathwriting) as its only data source.

## Train on the Radeon RX 9070 XT

Run from the repository root. The ROCm flake targets the RX 9070 XT's `gfx1201` architecture on x86-64 Linux. The first ROCm invocation can build PyTorch and its dependencies if they are unavailable from your Nix substituters. The host needs the AMDGPU kernel driver and access to `/dev/kfd` and the DRM render device. [AMD ROCm requirements](https://rocm.docs.amd.com/projects/install-on-linux/en/develop/reference/system-requirements.html)

```sh
nix run .#rocm -- device
nix run . -- prepare
nix run .#rocm -- train vae --run runs/vae --steps 25000
nix run .#rocm -- train dit --vae runs/vae --run runs/dit
```

`device` reports the GPU, target, HIP version, and native BF16 support. Training defaults to ROCm and uses BF16 autocast where supported. `--precision fp32` forces full precision. With a separate HIP-enabled PyTorch installation (2.9 or newer), the same CLI is available as `python -m diffmath`. [AMD PyTorch installation](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/frameworks/pytorch/install.html?fam=radeon&gfx=gfx1201&gpu=rx-9070-xt&i=pip&os=linux&pytorch-ver=2.12.0&w=compute)

The VAE step count is a starting budget. An omitted `--steps` runs until interrupted. Ctrl+C finishes the current update and saves `latest.pt`. `--resume` restores the model, optimizer states, step, and Torch RNG state. `--steps` on resume is the total target step, and the latest DiT checkpoint includes its frozen VAE.

```sh
nix run .#rocm -- train dit --run runs/dit --resume
nix run .#rocm -- evaluate --run runs/dit --split valid --batches 32
nix run .#rocm -- sample --run runs/dit --latex '\frac{x^2+1}{\sqrt{y}}' \
  --out runs/example.svg --json runs/example.json
```

`evaluate` reports held-out reconstruction or diffusion losses. Judge unfamiliar formulas with `sample`, whose SVG preserves stroke order and a uniform pen width across the expression. Each call draws a fresh seed unless you set `--seed`. `--guidance`, `--steps`, and `--points` adjust conditioning, denoising, and trajectory length. See `nix run . -- --help` and `nix run . -- train --help` for options.

## Data preparation

`prepare` streams the ignored `data/mathwriting-2024.tgz` archive into `data/mathwriting.sqlite`. It resamples strokes by arc length, normalizes each expression with one isotropic transform, and reports accepted and skipped items by split. `nix run . -- inspect` shows those counts. On another checkout, use `--archive /path/to/mathwriting-2024.tgz`.

The default uses human-written `train` examples and reserves `valid` and `test` for evaluation. To include the archive's optional synthetic expressions, prepare a separate database with `--out data/with-synthetic.sqlite --splits train,valid,test,synthetic`. Pass `--data data/with-synthetic.sqlite --splits train,synthetic` to both training stages. The vocabulary comes from their selected training splits. The parser covers common normalized math, including fractions, roots, scripts, and matrices. Sampling requires symbols seen in the training vocabulary.

## Model

- **RelAST** encodes each symbol, relation, structural depth, and parent pointer. One graph represents the whole two-dimensional expression.
- **MathVAE** compresses position and stroke starts at stride four. It uses coordinate, tangent, pen-start, KL, and auxiliary symbol/relation/depth losses. The coordinate and slot-query recognition heads simplify the paper's mixture-density and CTC heads.
- **MathDiT** trains on the frozen VAE's normalized latents and uses cross-attention to the graph. It predicts clean latents with a cosine schedule, AdaLN time and symbol-count conditioning, and classifier-free guidance. A learned length distribution supplies an initial sequence length for DDIM sampling.
- Both stages use PyTorch Muon for hidden matrices, including flattened convolution kernels. RMSprop handles embeddings, scalar and vector parameters, and output heads. Defaults use width 192, eight DiT blocks, 32 latent channels, and length-bucketed batches of 16. [PyTorch Muon](https://docs.pytorch.org/docs/stable/generated/torch.optim.Muon.html)
