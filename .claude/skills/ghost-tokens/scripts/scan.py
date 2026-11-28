"""Run Ghost Tokens' Haunt Scan on text and print the result as JSON."""
import argparse
import contextlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT))

DEFAULT_THRESHOLD_BITS = 9.5


def is_content_word(token_str: str) -> bool:
    """Whitespace- and punctuation-only tokens are not counted."""
    return any(ch.isalnum() for ch in token_str)


def main() -> int:
    parser = argparse.ArgumentParser(description="Haunt Scan: find words a small model found unexpected.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text", help="Text to scan.")
    source.add_argument("--file", help="Path to a text file to scan.")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD_BITS,
                        help="Surprise (bits) at or above which a word counts as a ghost.")
    args = parser.parse_args()

    text = args.text if args.text is not None else Path(args.file).read_text(encoding="utf-8")

    model_dir = REPO_ROOT / "models" / "SmolLM2-135M"
    if not model_dir.exists():
        print(json.dumps({"error": "Model weights not found. Run: python download_model.py"}), file=sys.stderr)
        return 1

    try:
        from glassbox.model import Transformer
        from glassbox.scan import scan_text
        from glassbox.tokenizer import Tokenizer

        # Keep stdout clean so only the JSON result is printed there.
        with contextlib.redirect_stdout(sys.stderr):
            tokenizer = Tokenizer(model_dir)
            model = Transformer(model_dir)
        result = scan_text(text, model, tokenizer)
    except ValueError as error:
        print(json.dumps({"error": str(error)}), file=sys.stderr)
        return 1

    counted = [t for t in result["tokens"] if is_content_word(t["token_str"])]
    ghosts = [t for t in counted if t["surprise_bits"] >= args.threshold]

    output = {
        "haunt_level_percent": round(100 * len(ghosts) / len(counted)) if counted else 0,
        "counted_tokens": len(counted),
        "ghost_count": len(ghosts),
        "ghosts": [
            {
                "word": t["token_str"].strip(),
                "probability_percent": round(100 * t["p_chosen"], 3),
                "surprise_bits": round(t["surprise_bits"], 2),
                "expected_instead": [a["token_str"].strip() for a in t["alternatives"]],
            }
            for t in ghosts
        ],
        "trimmed": result["trimmed"],
        "rule": f"ghost = content word with surprise >= {args.threshold} bits (punctuation and whitespace ignored)",
    }
    print(json.dumps(output, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())