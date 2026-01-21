"""
Batch-run questions from a JSON dataset against the local GraphRAG backend.

Safety:
- Only reads the `question` field from each item.
- Output never includes the dataset's `answer` or `source_file` fields.
- Attempts to strip any citations/sources sections returned by the backend.
"""

from __future__ import annotations

import argparse
import json
import re
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List

import requests


def _strip_sources(text: Any) -> str:
    """Remove citation/source sections that might contain provenance."""
    s = text if isinstance(text, str) else str(text)

    # Remove markdown sections like:
    # ### Données citées
    # ### References / Références
    # ### Sources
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

    # If JSON/dict blobs are appended, truncate early.
    for token in ("{'data'", '{"data"', "Chunks", "source_file"):
        idx = s.find(token)
        if idx != -1:
            s = s[:idx]

    return s


def _brief(text: Any, limit: int) -> str:
    s = _strip_sources(text)
    s = re.sub(r"\s+", " ", s).strip()
    # limit <= 0 代表不截断（保持完整回复）
    if limit <= 0 or len(s) <= limit:
        return s
    return s[:limit].rstrip() + "..."


def _load_questions(input_path: Path) -> List[str]:
    data = json.loads(input_path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("Input JSON must be a list of objects.")
    questions: List[str] = []
    for item in data:
        if isinstance(item, dict) and item.get("question"):
            questions.append(str(item["question"]))
    return questions


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="Question_Answer-GraphRA.json")
    parser.add_argument("--output", default="outputs/graphrag_short_answers.jsonl")
    parser.add_argument("--api", default="http://localhost:8002")
    parser.add_argument("--agent", default="hybrid_agent")
    parser.add_argument(
        "--disable-cache",
        action="store_true",
        help="跳过缓存读写，强制执行检索+生成（用于 latency 口径）",
    )
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--sleep", type=float, default=0.05)
    # 注意：用户要求“不能截断 response”时，把 limit 设为 0 即可。
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    questions = _load_questions(input_path)
    print(f"Loaded {len(questions)} questions", flush=True)

    session_id = str(uuid.uuid4())

    with output_path.open("w", encoding="utf-8", newline="\n") as wf:
        for i, q in enumerate(questions, 1):
            payload: Dict[str, Any] = {
                "message": q,
                "session_id": session_id,
                "debug": False,
                "agent_type": args.agent,
                "disable_cache": bool(args.disable_cache),
            }
            try:
                r = requests.post(f"{args.api}/chat", json=payload, timeout=args.timeout)
                r.raise_for_status()
                data = r.json()
                ans = data.get("answer", "")
                latency_ms = data.get("latency_ms")
            except Exception as e:
                ans = f"[ERROR] {e}"
                latency_ms = None

            rec = {
                "question": q,
                "reply": _brief(ans, limit=args.limit),
                "latency_ms": latency_ms,
            }
            wf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            wf.flush()

            print(
                f"[{i}/{len(questions)}] {rec['reply']} (latency_ms={rec['latency_ms']})",
                flush=True,
            )
            time.sleep(args.sleep)

    print(f"Done. Written: {output_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

