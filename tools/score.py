"""Phase 2: score one probe (or all of them) on the capture store.

    python tools/score.py --probe anchor_chunk
    python tools/score.py --probe all
    python tools/score.py --probe vision_pad --summarize_only

Probes:
  anchor_chunk  vision = whole <|anchor_start|>...<|anchor_end|> chunks,
                text = content with <think>/</think>/<answer> fixed (main)
  vision_pad    vision = <|*_pad|> runs only
  text_segment  text = whole reasoning segments (template included)
  text_content  text = content tokens, template and anchor brackets fixed
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from anchorsim.model import DEFAULT_MODEL  # noqa: E402
from anchorsim.paths import RESULTS, STORE_DIR  # noqa: E402
from anchorsim.probes import PROBES  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--probe", required=True,
                        choices=list(PROBES) + ["all"])
    parser.add_argument("--store_dir", type=str, default=str(STORE_DIR))
    parser.add_argument("--out", type=str, default=None,
                        help="Output jsonl (single probe only). "
                             "Default: outputs/<probe>.jsonl")
    parser.add_argument("--model_path", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--attn", type=str, default="eager",
                        choices=["eager", "flash_attention_2", "sdpa"])
    parser.add_argument("--n_perms", type=int, default=3)
    parser.add_argument("--shuffle_seed", type=int, default=0)
    parser.add_argument("--inject_layer", type=int, default=0,
                        help="vision_pad only: decoder layer whose input is "
                             "overridden (0 = input side).")
    parser.add_argument("--no_random", action="store_true",
                        help="vision_pad only: skip the gaussian-noise condition.")
    parser.add_argument("--summarize_only", action="store_true",
                        help="Reprint the summary of an existing output.")
    args = parser.parse_args()

    names = list(PROBES) if args.probe == "all" else [args.probe]
    if args.out and len(names) > 1:
        parser.error("--out needs a single --probe")

    for name in names:
        probe = PROBES[name]
        out = args.out or str(RESULTS[name])
        if args.summarize_only:
            probe.summarize(out)
            continue
        kwargs = dict(store_dir=args.store_dir, out=out,
                      model_path=args.model_path, attn=args.attn,
                      n_perms=args.n_perms, shuffle_seed=args.shuffle_seed)
        if name == "vision_pad":
            kwargs.update(inject_layer=args.inject_layer,
                          no_random=args.no_random)
        print(f"[probe] {name} -> {out}", flush=True)
        probe.run(**kwargs)


if __name__ == "__main__":
    main()
