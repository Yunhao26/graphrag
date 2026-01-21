"""
Shorten `reply` fields in a JSONL file (in-place).

This is used to post-process batch outputs without re-running the backend.
Note: If you need to preserve full responses, do NOT use this script.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict


def _strip_sources(text: Any) -> str:
    s = text if isinstance(text, str) else str(text)
    s = re.split(
        r"\n\s*#{1,6}\s*Donn[ée]es\s+cit[ée]es\b",
        s,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]
    s = re.split(
        r"\n\s*#{1,6}\s*(references?|r[ée]f[ée]rences?)\b",
        s,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]
    s = re.split(r"\n\s*#{1,6}\s*sources?\b", s, maxsplit=1, flags=re.IGNORECASE)[0]
    for token in ("{'data'", '{"data"', "Chunks", "source_file"):
        idx = s.find(token)
        if idx != -1:
            s = s[:idx]
    return s


def _brief(text: Any, limit: int) -> str:
    s = _strip_sources(text)
    s = re.sub(r"\s+", " ", s).strip()
    if len(s) <= limit:
        return s
    return s[:limit].rstrip() + "..."


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--path",
        default="outputs/graphrag_hybrid_answers_with_latency.jsonl",
        help="JSONL file to process (in-place).",
    )
    parser.add_argument("--limit", type=int, default=80, help="Max chars for reply.")
    args = parser.parse_args()

    path = Path(args.path)
    tmp = path.with_suffix(path.suffix + ".tmp")

    count = 0
    with path.open("r", encoding="utf-8") as rf, tmp.open(
        "w", encoding="utf-8", newline="\n"
    ) as wf:
        for line in rf:
            line = line.strip()
            if not line:
                continue
            obj: Dict[str, Any] = json.loads(line)
            obj["reply"] = _brief(obj.get("reply", ""), limit=args.limit)
            wf.write(json.dumps(obj, ensure_ascii=False) + "\n")
            count += 1

    tmp.replace(path)
    print(f"Done. Rewrote {count} lines in {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

