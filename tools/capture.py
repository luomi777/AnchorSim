"""Phase 1: decode trajectories and save them to the capture store.

    python tools/capture.py --n_samples 100
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from anchorsim.capture import run_capture  # noqa: E402
from anchorsim.model import DEFAULT_MODEL  # noqa: E402
from anchorsim.paths import DATA_TSV, STORE_DIR  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n_samples", type=int, default=150)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--store_dir", type=str, default=str(STORE_DIR))
    parser.add_argument("--data_path", type=str, default=str(DATA_TSV))
    parser.add_argument("--model_path", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--attn", type=str, default="eager",
                        choices=["eager", "flash_attention_2", "sdpa"])
    parser.add_argument("--shuffle_seed", type=int, default=0)
    parser.add_argument("--category", type=str, default=None,
                        help="Only use rows of this category, e.g. direct_attributes.")
    parser.add_argument("--min_pixels", type=int, default=256 * 28 * 28)
    parser.add_argument("--max_pixels", type=int, default=2048 * 28 * 28)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    run_capture(
        store_dir=args.store_dir, data_path=args.data_path,
        model_path=args.model_path, attn=args.attn,
        n_samples=args.n_samples, max_new_tokens=args.max_new_tokens,
        shuffle_seed=args.shuffle_seed, category=args.category,
        min_pixels=args.min_pixels, max_pixels=args.max_pixels,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
