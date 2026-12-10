"""Local, single-job MLX worker. JSON lines over stdio; no network or note access."""

import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys


def segments(result, backend, language):
    for segment in result.segments:
        tokens = segment["text"].split()
        words = segment.get("words", [])
        # Preserve the model's original punctuation and casing. Use word timing
        # only when there is an unambiguous one-to-one word mapping.
        if words and len(tokens) == len(words) and all(
            token.casefold().strip(".,!?;:\"'¿¡()") == item["word"].casefold().strip(".,!?;:\"'¿¡()")
            for token, item in zip(tokens, words, strict=True)
        ):
            for token, item in zip(tokens, words, strict=True):
                yield {
                    "offsets": {
                        "from": round(item["start"] * 1000),
                        "to": round(item["end"] * 1000),
                    },
                    "text": token,
                }
        elif tokens:
            yield {
                "offsets": {
                    "from": round(segment["start"] * 1000),
                    "to": round(segment["end"] * 1000),
                },
                "text": segment["text"],
                "language": segment.get("language") if backend == "qwen" else (
                    language if language != "auto" else None
                ),
            }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("backend", choices=("cohere", "qwen"))
    parser.add_argument("model", type=Path)
    parser.add_argument("language")
    args = parser.parse_args()
    model = None
    # Keep progress and library logging separate from the protocol.
    for raw in sys.stdin:
        try:
            with redirect_stdout(sys.stderr):
                if model is None:
                    from mlx_audio.stt.utils import load_model
                    model = load_model(args.model.resolve(), strict=True)
                wav = json.loads(raw)
                if args.backend == "cohere":
                    result = model.generate(
                        wav, language=args.language, transcript_mode="verbatim",
                        word_timestamps=True, verbose=False,
                    )
                else:
                    result = model.generate(
                        wav, language=None if args.language == "auto" else args.language,
                        chunk_duration=30.0, min_chunk_duration=0.01, verbose=False,
                    )
                message = {
                    "result": {"language": args.language} if args.language != "auto" else None,
                    "transcription": list(segments(result, args.backend, args.language)),
                }
        except (OSError, ValueError, RuntimeError, ImportError, KeyError, TypeError) as error:
            print(f"{type(error).__name__}: {error}", file=sys.stderr)
            # Don't return local file paths or third-party error text to callers.
            message = {"error": f"{args.backend} inference failed ({type(error).__name__})"}
        print(json.dumps(message, ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
