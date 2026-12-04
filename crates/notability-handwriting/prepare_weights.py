#!/usr/bin/env python3
"""Convert the published Scrawler English and photo tracer checkpoints for Rust inference."""

import argparse
import json
import hashlib
import tempfile
import shutil
from pathlib import Path

import torch
from safetensors.torch import save_file

REPO = "levossadtchi/Scrawler-open"
REVISION = "877ff5905a1d6fe4e2097d78c97046040ee15eae"

FILES = {
    "writer": ("ckpt_dl/u4s2/fp16/step020000_fp16.pt", "e"),
    "planner": ("ckpt_dl/planner7/best.pt", "m"),
    "style": ("ckpt_semb4/best.pt", "m"),
    "recognizer": ("ckpt_ctc6/ctc_fp16.pt", "m"),
    "tracer": ("trace/weights/trace8_fp16.pt", "e"),
    "restorer": ("trace/weights/inkfix1.pt", "e"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-cache", type=Path, help="use local NAME.pt files")
    parser.add_argument("--library", type=Path, default=Path("library"),
                        help="managed library directory")
    args = parser.parse_args()
    ml = args.library / "ml"
    output = ml / "scrawler"
    output.mkdir(parents=True, exist_ok=True)
    # Stage the complete conversion before replacing any deployed file.
    staging = tempfile.TemporaryDirectory(prefix=".scrawler-", dir=output.parent)
    stage = Path(staging.name)
    vocab = None
    for name, (source, key) in FILES.items():
        path = (args.download_cache or output) / f"{name}.pt"
        if not path.is_file():
            if args.download_cache:
                raise FileNotFoundError(path)
            from huggingface_hub import hf_hub_download
            # Use a temporary HF cache; retain just the named source checkpoint.
            with tempfile.TemporaryDirectory(prefix=".download-", dir=output) as cache:
                downloaded = hf_hub_download(repo_id=REPO, revision=REVISION, filename=source,
                                             cache_dir=cache)
                temporary = Path(cache) / f"{name}.pt"
                shutil.copyfile(downloaded, temporary)
                temporary.replace(path)
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if "itos" in checkpoint:
            if vocab is not None and checkpoint["itos"] != vocab:
                raise ValueError(f"{name} has a different vocabulary")
            vocab = checkpoint["itos"]
        tensors = {
            k: v.detach().contiguous().clone()
            for k, v in checkpoint[key].items()
            if not k.startswith(("enc.proj.", "enc.cls."))
        }
        save_file(tensors, stage / f"{name}.safetensors")
    if vocab is None:
        raise ValueError("No vocabulary found in source checkpoints")
    (stage / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False) + "\n")
    hashes = {}
    for path in sorted(stage.iterdir()):
        with path.open("rb") as handle:
            digest = hashlib.sha256()
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
            hashes[path.name] = digest.hexdigest()
    manifest = {"source": REPO, "revision": REVISION, "local_override": args.download_cache is not None,
                "format": "safetensors", "components": {name: source for name, (source, _) in FILES.items()},
                "sha256": hashes}
    (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    for name in hashes:
        (stage / name).replace(output / name)
    (stage / "manifest.json").replace(output / "manifest.json")
    staging.cleanup()


if __name__ == "__main__":
    main()
