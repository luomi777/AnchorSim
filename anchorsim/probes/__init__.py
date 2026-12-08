"""Phase-2 probes. Each module exposes NAME, KEYS, score_one, run and
summarize; `PROBES` maps a probe name to its module."""
from . import anchor_chunk, text_content, text_segment, vision_pad

PROBES = {m.NAME: m for m in (anchor_chunk, vision_pad, text_segment,
                              text_content)}
