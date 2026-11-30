"""Command-line tools for the MathWriting DiffMath pipeline."""
import argparse
import json
import math
from pathlib import Path
import secrets
import sqlite3
import sys
import tarfile

from . import corpus
from .relast import encode, parse, symbol_count
from .render import save_sample


ARCHIVE = Path("data/mathwriting-2024.tgz")
DATABASE = Path("data/mathwriting.sqlite")


def nonnegative(text):
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError("expected a nonnegative integer")
    return value


def positive(text):
    value = nonnegative(text)
    if value == 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def positive_float(text):
    value = float(text)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("expected a finite positive number")
    return value


def probability(text):
    value = float(text)
    if not 0 < value < 1:
        raise argparse.ArgumentTypeError("expected a number between 0 and 1")
    return value


def seed_value(text):
    value = nonnegative(text)
    if value >= 2**63:
        raise argparse.ArgumentTypeError("seed must be below 2^63")
    return value


def split_list(choices):
    def convert(value):
        names = tuple(name.strip() for name in value.split(","))
        if len(set(names)) != len(names) or set(names) - set(choices):
            raise argparse.ArgumentTypeError(f"expected distinct comma-separated splits from {', '.join(choices)}")
        return names
    return convert


def add_device(command):
    command.add_argument("--device", choices=("rocm", "cuda", "cpu"), default="rocm",
                         help="execution backend (default: rocm)")


def add_precision(command, default="auto"):
    command.add_argument("--precision", choices=("auto", "bf16", "fp32"), default=default,
                         help="auto uses BF16 on supported GPUs; fp32 forces full precision")


def add_data(command):
    command.add_argument("--data", type=Path, default=DATABASE, help=f"prepared corpus (default: {DATABASE})")


def build_parser():
    parser = argparse.ArgumentParser(
        prog="diffmath", description="Train a Muon-based DiffMath model and sample handwritten math.",
        epilog="Use nix run .#rocm -- COMMAND for GPU training, evaluation, and sampling.")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="index the MathWriting archive")
    prepare.add_argument("--archive", type=Path, default=ARCHIVE, help=f"MathWriting archive (default: {ARCHIVE})")
    prepare.add_argument("--out", type=Path, default=DATABASE, help=f"new SQLite corpus (default: {DATABASE})")
    prepare.add_argument("--splits", type=split_list(corpus.SPLITS), default=("train", "valid", "test"),
                         help="comma-separated splits (default: train,valid,test)")
    prepare.add_argument("--limit", type=positive, help="maximum examples per selected split")
    prepare.add_argument("--max-points", type=positive, default=512, help="trajectory budget (default: 512)")
    prepare.add_argument("--max-tokens", type=positive, default=192, help="graph node budget (default: 192)")

    inspect = commands.add_parser("inspect", help="show prepared splits and preprocessing statistics")
    add_data(inspect)
    device = commands.add_parser("device", help="show the active PyTorch backend and GPU")
    add_device(device)

    train = commands.add_parser("train", help="train the trajectory VAE or diffusion Transformer")
    train.add_argument("stage", choices=("vae", "dit"))
    add_data(train)
    add_device(train)
    add_precision(train, default=None)
    train.add_argument("--run", required=True, type=Path, help="directory for the latest checkpoint")
    train.add_argument("--vae", type=Path, help="VAE run directory or checkpoint for a new DiT run")
    train.add_argument("--resume", action="store_true", help="continue from the saved step and optimizer state")
    train.add_argument("--steps", type=positive, help="final global step; omit to train until interrupted")
    train.add_argument("--splits", type=split_list(corpus.TRAIN_SPLITS),
                       help="training splits (default: train); use the same splits for both stages")
    train.add_argument("--batch-size", type=positive, help="examples per step (default: 16)")
    train.add_argument("--seed", type=seed_value, help="initial data and model seed (default: 42)")
    train.add_argument("--muon-lr", type=positive_float, help="hidden matrix learning rate (default: 0.003)")
    train.add_argument("--aux-lr", type=positive_float, help="RMSprop learning rate (default: 0.0002)")
    train.add_argument("--warmup", type=nonnegative, help="learning-rate warmup steps (default: 200)")
    train.add_argument("--log-every", type=positive, default=25, help="log interval in steps (default: 25)")
    train.add_argument("--save-every", type=positive, default=250, help="checkpoint interval in steps (default: 250)")
    train.add_argument("--validate-every", type=nonnegative, default=500,
                       help="validation interval in steps; 0 disables it (default: 500)")
    train.add_argument("--eval-batches", type=positive, default=24, help="validation batches (default: 24)")
    architecture = train.add_argument_group("architecture for a new VAE, inherited by DiT")
    architecture.add_argument("--width", type=positive, help="hidden width (default: 192)")
    architecture.add_argument("--heads", type=positive, help="attention heads (default: 6)")
    architecture.add_argument("--latent", type=positive, help="trajectory latent channels (default: 32)")
    architecture.add_argument("--layers", type=positive, help="DiT blocks (default: 8)")

    evaluate = commands.add_parser("evaluate", help="report held-out reconstruction or diffusion loss")
    add_data(evaluate)
    add_device(evaluate)
    add_precision(evaluate)
    evaluate.add_argument("--run", required=True, type=Path, help="run directory or checkpoint")
    evaluate.add_argument("--split", choices=("valid", "test"), default="valid")
    evaluate.add_argument("--batch-size", type=positive, default=16)
    evaluate.add_argument("--batches", type=positive, help="evenly spaced batch subset; omit for the full split")

    sample = commands.add_parser("sample", help="generate vector ink from LaTeX")
    add_device(sample)
    sample.add_argument("--run", required=True, type=Path, help="DiT run directory or checkpoint")
    sample.add_argument("--latex", required=True, help="math expression, typically enclosed in shell single quotes")
    sample.add_argument("--out", required=True, type=Path, help="destination SVG")
    sample.add_argument("--json", type=Path, help="also save raw normalized polylines")
    sample.add_argument("--seed", type=seed_value, help="set the random seed for repeatable ink")
    sample.add_argument("--steps", type=positive, default=32, help="DDIM sampling steps (default: 32)")
    sample.add_argument("--guidance", type=positive_float, default=3.0,
                        help="conditioning strength; 1 disables guidance (default: 3)")
    sample.add_argument("--points", type=positive, help="override the learned trajectory length")
    sample.add_argument("--pen-threshold", type=probability, default=.5, help="stroke start threshold (default: 0.5)")
    return parser


def print_metadata(data):
    values = dict(data)
    frequencies = values.pop("frequencies")
    values["symbols_by_split"] = {name: len(counts) for name, counts in frequencies.items()}
    print(json.dumps(values, indent=2))


def device_info(args):
    import torch

    from .training import device_for

    device = device_for(args.device)
    print(f"PyTorch {torch.__version__}")
    if device.type == "cuda":
        info = torch.cuda.get_device_properties(device)
        print(f"Backend: {'ROCm ' + torch.version.hip if torch.version.hip else 'CUDA ' + torch.version.cuda}")
        print(f"GPU: {info.name}, {info.total_memory / 2**30:.2f} GiB")
        if torch.version.hip:
            target = info.gcnArchName.split(":", 1)[0]
            print(f"GPU target: {target}")
        print(f"Native BF16: {torch.cuda.is_bf16_supported(including_emulation=False)}")
    else:
        print("Backend: CPU")


def sample(args):
    import torch

    from .model import Config, generate
    from .training import build_model, checkpoint, device_for, load_frozen_vae

    if args.out.suffix.lower() != ".svg":
        raise ValueError("--out must name an SVG file")
    for path in (args.out, args.json):
        if path is not None and path.exists():
            raise ValueError(f"Output already exists: {path}")
    if args.json is not None and args.json.resolve() == args.out.resolve():
        raise ValueError("--out and --json must be different files")
    device = device_for(args.device)
    state = checkpoint(args.run)
    if state["stage"] != "dit":
        raise ValueError("Sampling requires a trained DiT checkpoint")
    config = Config(**state["config"])
    rows = parse(args.latex)
    if len(rows) > config.max_tokens:
        raise ValueError(f"Expression has {len(rows)} nodes, exceeding the {config.max_tokens} node limit")
    if args.points is not None and args.points > config.max_points:
        raise ValueError(f"--points exceeds the model limit of {config.max_points}")
    vocabulary = {token: index for index, token in enumerate(state["tokens"])}
    unknown = sorted({row[0] for row in rows} - vocabulary.keys())
    if unknown:
        raise ValueError(f"Symbols outside the training vocabulary: {', '.join(unknown)}")
    tree = torch.tensor([encode(rows, vocabulary)], device=device)
    count = torch.tensor([symbol_count(rows)], device=device)
    vae = load_frozen_vae(state["vae"], config, device)
    dit = build_model("dit", config, state["weights"], device).eval()
    seed = args.seed if args.seed is not None else secrets.randbits(63)
    ink = generate(dit, vae, tree, count, state["stats"], args.steps, seed, args.points, args.guidance)
    strokes = save_sample(ink.tolist(), args.out, args.json, args.pen_threshold, seed, args.latex)
    print(f"Saved {strokes} strokes to {args.out}  seed {seed}")


def main():
    parser = build_parser()
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            if args.max_points % 4:
                raise ValueError("--max-points must be divisible by four")
            print_metadata(corpus.prepare(args.archive, args.out, args.splits, args.limit,
                                          args.max_points, args.max_tokens))
        elif args.command == "inspect":
            print_metadata(corpus.metadata(args.data))
        elif args.command == "device":
            device_info(args)
        elif args.command == "sample":
            sample(args)
        else:
            from . import training

            (training.train if args.command == "train" else training.evaluate)(args)
        return 0
    except KeyboardInterrupt:
        return 130
    except (ImportError, OSError, ValueError, RuntimeError, sqlite3.Error, tarfile.TarError) as error:
        print(f"diffmath: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
