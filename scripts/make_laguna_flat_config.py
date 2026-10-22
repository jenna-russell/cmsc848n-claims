"""Build a local Laguna-S-2.1 model dir that vLLM 0.30 can parse.

The checkpoint's config.json stores rope settings per layer type
({"full_attention": {...}, "sliding_attention": {...}}), which vLLM 0.30's LagunaConfig
mistranslates. vLLM's Laguna model code also accepts the older flat form: `rope_parameters`
for full-attention layers plus `swa_rope_parameters` for sliding-window layers. This writes
that form into a new directory whose other files are symlinks to the HF cache snapshot, so
the downloaded weights are neither copied nor modified.

Usage: python scripts/make_laguna_flat_config.py <hf-snapshot-dir> <out-dir>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def main(snapshot: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for f in snapshot.iterdir():
        link = out / f.name
        if f.name != "config.json" and not link.exists():
            link.symlink_to(f.resolve())
    config = json.loads((snapshot / "config.json").read_text())
    rope = config["rope_parameters"]
    if set(rope) <= {"full_attention", "sliding_attention"}:
        config["rope_parameters"] = rope["full_attention"]
        config["swa_rope_parameters"] = rope["sliding_attention"]
    (out / "config.json").write_text(json.dumps(config, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
