"""Training, evaluation, and checkpoint lifecycle for both model stages."""

from contextlib import ExitStack, closing, contextmanager
import fcntl
import os
from pathlib import Path
import signal
import sys
import tempfile
import time

import torch
from torch import nn

from .corpus import BatchSource, metadata
from .model import Config, MathDiT, MathVAE, mask_values


CHECKPOINT_VERSION = 1
DEFAULTS = dict(batch_size=16, seed=42, muon_lr=.003, aux_lr=.0002, warmup=200,
                precision="auto")


def report(message):
    print(message, file=sys.stderr, flush=True)


def device_for(name):
    if name == "cpu":
        return torch.device("cpu")
    if name == "rocm" and not torch.version.hip:
        raise ValueError("ROCm needs HIP PyTorch. Run nix run .#rocm -- device.")
    if not torch.cuda.is_available():
        raise ValueError(f"{name.upper()} could not see a GPU. For ROCm, check the amdgpu "
                         "driver and access to /dev/kfd and /dev/dri/renderD*.")
    device = torch.device("cuda", torch.cuda.current_device())
    if torch.version.hip:
        target = torch.cuda.get_device_properties(device).gcnArchName.split(":", 1)[0]
        targets = {arch.split(":", 1)[0] for arch in torch.cuda.get_arch_list()}
        if targets and target not in targets:
            raise ValueError(f"This PyTorch build targets {', '.join(sorted(targets))}, "
                             f"but the GPU needs {target}.")
    return device


def mixed_precision(device, precision):
    available = device.type == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)
    if precision == "bf16" and not available:
        raise ValueError("This device does not support native BF16. Use --precision fp32.")
    return precision != "fp32" and available


def checkpoint(path):
    path = Path(path)
    if path.is_dir():
        path /= "latest.pt"
    if not path.is_file():
        raise ValueError(f"Checkpoint missing at {path}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("version") != CHECKPOINT_VERSION:
        raise ValueError("Unsupported checkpoint version")
    return state


def save(path, state):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".latest-", delete=False) as file:
            temporary = Path(file.name)
            torch.save(state, file)
            file.flush()
            os.fsync(file.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


@contextmanager
def lock_run(path):
    path.mkdir(parents=True, exist_ok=True)
    with (path / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(f"A trainer already holds {path}") from None
        yield


@contextmanager
def stop_signals():
    stopping = False

    def interrupt(*_):
        nonlocal stopping
        if stopping:
            raise KeyboardInterrupt
        stopping = True
        report("Finishing the current step and saving the checkpoint.")

    signals = (signal.SIGINT, signal.SIGTERM)
    previous = [signal.signal(sig, interrupt) for sig in signals]
    try:
        yield lambda: stopping
    finally:
        for sig, handler in zip(signals, previous):
            signal.signal(sig, handler)


def optimizer_pair(model, options):
    if not hasattr(torch.optim, "Muon"):
        raise ValueError("PyTorch 2.9 or newer with torch.optim.Muon is required.")
    if isinstance(model, MathVAE):
        heads = (model.posterior, model.trajectory, model.symbol, model.relation, model.depth)
    else:
        heads = (model.output, model.graph.length_head[-1])
    auxiliary_modules = (*heads, *(m for m in model.modules() if isinstance(m, nn.Embedding)))
    excluded = {id(p) for module in auxiliary_modules for p in module.parameters()}
    matrices, auxiliary = [], []
    for parameter in model.parameters():
        group = matrices if parameter.ndim == 2 and id(parameter) not in excluded else auxiliary
        group.append(parameter)
    return (
        torch.optim.Muon(matrices, lr=options["muon_lr"], momentum=.95, weight_decay=.01),
        torch.optim.RMSprop(auxiliary, lr=options["aux_lr"], alpha=.99, momentum=.9),
    )


def fit_vocabulary(data, splits):
    counts = {}
    for split in splits:
        for symbol, count in data["frequencies"].get(split, {}).items():
            counts[symbol] = counts.get(symbol, 0) + count
    if not counts or not all(data["accepted"].get(split) for split in splits):
        raise ValueError(f"Prepare the selected training splits first: {', '.join(splits)}")
    return ["<pad>", "<unk>"] + sorted(counts, key=lambda symbol: (-counts[symbol], symbol))


@torch.no_grad()
def latent_stats(vae, batches, device):
    size = min(batches.batches, 64)
    total = torch.zeros(vae.config.latent, device=device)
    square = torch.zeros_like(total)
    count = torch.zeros((), device=device)
    for i in range(size):
        ink, _, _ = batches.batch(i * batches.batches // size, device, shuffled=False)
        mean, _, valid = vae.encode(ink)
        total += mean.sum((0, 1))
        square += mean.square().sum((0, 1))
        count += valid.sum()
    mean = total / count
    return mean, (square / count - mean.square()).clamp_min(.05 ** 2).sqrt()


def build_model(stage, config, weights, device):
    network = (MathVAE if stage == "vae" else MathDiT)(config)
    if weights is not None:
        network.load_state_dict(weights)
    return network.to(device)


def batch_loss(model, batch, step, vae=None, stats=None, rng=None):
    ink, tree, counts = batch
    if isinstance(model, MathVAE):
        return model.loss(ink, tree, stochastic=model.training,
                          kl_weight=1e-4 * min(1, (step + 1) / 1000))
    with torch.no_grad(), torch.autocast(ink.device.type, enabled=False):
        mean, _, valid = vae.encode(ink)
        clean = mask_values((mean - stats[0]) / stats[1], valid)
    return model.loss(clean, valid, tree, counts, ink[..., 3].sum(1), generator=rng)


@torch.no_grad()
def evaluate_batches(model, batches, device, bf16, limit, step, vae, stats):
    was_training = model.training
    model.eval()
    rng = torch.Generator(device=device).manual_seed(2026)
    size = min(batches.batches, limit)
    totals = {}
    try:
        for i in range(size):
            batch = batches.batch(i * batches.batches // size, device, shuffled=False)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
                loss, parts = batch_loss(model, batch, step, vae, stats, rng)
            for name, value in dict(loss=loss, **parts).items():
                totals[name] = totals.get(name, 0.0) + value.item()
    finally:
        model.train(was_training)
    return {name: value / size for name, value in totals.items()}


def metrics_text(values):
    return "  ".join(f"{key} {value:.4f}" for key, value in values.items())


def load_frozen_vae(state, config, device):
    vae = build_model("vae", config, state, device).eval()
    return vae.requires_grad_(False)


def train(args):
    device = device_for(args.device)
    directory = Path(args.run)
    with lock_run(directory), ExitStack() as resources:
        latest = directory / "latest.pt"
        if latest.exists() != args.resume:
            raise ValueError(f"Use --resume for an existing run, or choose a new --run path: {latest}")
        state = checkpoint(latest) if args.resume else None
        data = metadata(args.data)
        if state and (args.stage != state["stage"] or data["fingerprint"] != state["corpus"]):
            raise ValueError("Run stage or prepared corpus differs from the saved checkpoint")
        options = dict(state["options"] if state else DEFAULTS)
        for key in DEFAULTS:
            value = getattr(args, key)
            if value is not None:
                if state and key != "precision" and value != options[key]:
                    raise ValueError(f"Resume requires the saved --{key.replace('_', '-')}")
                options[key] = value
        bf16 = mixed_precision(device, options["precision"])
        splits = args.splits or (state["splits"] if state else ("train",))
        if state and tuple(splits) != tuple(state["splits"]):
            raise ValueError("Resume requires the saved --splits")
        tokens = fit_vocabulary(data, splits)
        vae, stats = None, None
        if args.stage == "dit":
            if state:
                if args.vae:
                    raise ValueError("A resumed DiT already contains its frozen VAE")
                predecessor = state
                vae_weights = state["vae"]
            else:
                if not args.vae:
                    raise ValueError("A new DiT run requires --vae RUN_OR_CHECKPOINT")
                predecessor = checkpoint(args.vae)
                if predecessor["stage"] != "vae" or predecessor["step"] < 1:
                    raise ValueError("--vae must name a trained VAE checkpoint")
                vae_weights = predecessor["weights"]
            if data["fingerprint"] != predecessor["corpus"] or tokens != predecessor["tokens"]:
                raise ValueError("The VAE and DiT must use the same prepared corpus and vocabulary")
            config = Config(**predecessor["config"])
        elif args.vae:
            raise ValueError("--vae is only used for a new DiT run")
        elif state:
            config = Config(**state["config"])
        else:
            overrides = {key: getattr(args, key) for key in ("width", "heads", "layers", "latent")
                         if getattr(args, key) is not None}
            config = Config(len(tokens), data["max_tokens"], data["max_points"], **overrides)
        for key in ("width", "heads", "layers", "latent"):
            value = getattr(args, key)
            if value is not None and value != getattr(config, key):
                raise ValueError(f"--{key} conflicts with the checkpoint architecture")

        torch.manual_seed(options["seed"])
        if device.type == "cuda":
            torch.set_float32_matmul_precision("high")
        model = build_model(args.stage, config, state["weights"] if state else None, device)
        optimizers = optimizer_pair(model, options)
        vocabulary = {token: index for index, token in enumerate(tokens)}
        source = resources.enter_context(closing(BatchSource(
            args.data, splits, options["batch_size"], options["seed"], vocabulary)))
        valid = None
        if args.validate_every and data["accepted"].get("valid"):
            valid = resources.enter_context(closing(BatchSource(
                args.data, ("valid",), options["batch_size"], options["seed"], vocabulary)))
        if args.stage == "dit":
            vae = load_frozen_vae(vae_weights, config, device)
            if state:
                stats = tuple(tensor.to(device) for tensor in state["stats"])
            else:
                report("Measuring latent normalization on training data.")
                stats = latent_stats(vae, source, device)
        step = state["step"] if state else 0
        if state:
            for optimizer, saved in zip(optimizers, state["optimizers"]):
                optimizer.load_state_dict(saved)
            torch.set_rng_state(state["cpu_rng"])
            if device.type == "cuda" and state["gpu_rng"] is not None:
                torch.cuda.set_rng_state(state["gpu_rng"], device)
        report(f"{args.stage.upper()}  {torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU'}"
               f"  {'BF16' if bf16 else 'FP32'}  {len(source.ids):,} expressions  batch {source.size}"
               f"  step {step:,}  Muon + RMSprop")
        if args.steps is not None and step >= args.steps:
            report(f"Run already reached step {args.steps:,}.")
            return

        def write():
            payload = dict(version=CHECKPOINT_VERSION, stage=args.stage, step=step,
                           corpus=data["fingerprint"], config=config.serialize(), splits=tuple(splits),
                           tokens=tokens, options=options, weights=model.state_dict(),
                           optimizers=[optimizer.state_dict() for optimizer in optimizers],
                           cpu_rng=torch.get_rng_state(),
                           gpu_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None)
            if vae is not None:
                payload.update(vae=vae.state_dict(), stats=stats)
            save(latest, payload)
            report(f"Saved step {step:,} to {latest}")

        stopping = resources.enter_context(stop_signals())
        saved_step = step
        started, examples = time.monotonic(), 0
        while not stopping() and (args.steps is None or step < args.steps):
            batch = source.batch(step, device)
            multiplier = .1 + .9 * min(1, (step + 1) / max(1, options["warmup"]))
            for optimizer, name in zip(optimizers, ("muon_lr", "aux_lr")):
                optimizer.param_groups[0]["lr"] = options[name] * multiplier
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
                loss, parts = batch_loss(model, batch, step, vae, stats)
            loss.backward()
            norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            for optimizer in optimizers:
                optimizer.step()
            step += 1
            examples += batch[0].size(0)
            if step == 1 or step % args.log_every == 0:
                duration = max(time.monotonic() - started, .001)
                values = {name: item.detach().item() for name, item in
                          dict(loss=loss, grad=norm, **parts).items()}
                report(f"step {step:>8,}  {examples / duration:>7.1f} expr/s  {metrics_text(values)}")
                started, examples = time.monotonic(), 0
            if step % args.save_every == 0:
                write()
                saved_step = step
            if valid is not None and not stopping() and step % args.validate_every == 0:
                values = evaluate_batches(model, valid, device, bf16, args.eval_batches, step, vae, stats)
                report(f"valid {step:>8,}  {metrics_text(values)}")
        if step != saved_step:
            write()


def evaluate(args):
    device = device_for(args.device)
    state = checkpoint(args.run)
    data = metadata(args.data)
    if state["corpus"] != data["fingerprint"]:
        raise ValueError("Evaluation corpus differs from the saved checkpoint")
    config = Config(**state["config"])
    model = build_model(state["stage"], config, state["weights"], device)
    vae, stats = None, None
    if state["stage"] == "dit":
        vae = load_frozen_vae(state["vae"], config, device)
        stats = tuple(tensor.to(device) for tensor in state["stats"])
    vocabulary = {token: index for index, token in enumerate(state["tokens"])}
    with closing(BatchSource(args.data, (args.split,), args.batch_size, 0, vocabulary)) as source:
        size = source.batches if args.batches is None else args.batches
        values = evaluate_batches(model, source, device, mixed_precision(device, args.precision),
                                  size, state["step"], vae, stats)
    report(f"{args.split}  step {state['step']:,}  {metrics_text(values)}")
