"""
Évaluation alignée (FR) pour GraphRAG (focus: graph_agent).

Objectif
--------
- Mesurer la performance de réponse (latence, taux de succès) et la qualité (EM/F1, couverture des keypoints)
- Vérifier la présence / extraction des citations (`### Données citées` + `{'data': ...}`)
- Supporte deux modes :
  1) direct: appel direct à l'Agent Python (GraphAgent)
  2) api: appel HTTP à l'API FastAPI (/chat)
  3) both: exécute les deux et compare

Le jeu de données recommandé est un fichier JSONL dans `graphrag_agent/evaluation/datasets/`.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import requests

from graphrag_agent.evaluation.preprocessing.reference_extractor import (
    extract_references_from_answer,
)
from graphrag_agent.evaluation.preprocessing.text_cleaner import clean_references
from graphrag_agent.evaluation.utils.text_utils import normalize_answer


def _is_error_answer(answer: Any) -> bool:
    if not isinstance(answer, str):
        return True
    if not answer.strip():
        return True
    if answer.startswith("[ERREUR]"):
        return True
    # Agent-side error message (ZH)
    if answer.startswith("抱歉") and "错误详情" in answer:
        return True
    if answer.startswith("搜索过程中出现错误"):
        return True
    if answer.startswith("无法获取"):
        return True
    return False


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            raw = line.strip()
            if not raw:
                continue
            try:
                rows.append(json.loads(raw))
            except json.JSONDecodeError as exc:  # noqa: PERF203
                raise ValueError(f"JSONL invalide à la ligne {line_no}: {exc}") from exc
    return rows


def _percentile(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    vs = sorted(values)
    if p <= 0:
        return float(vs[0])
    if p >= 100:
        return float(vs[-1])
    idx = int(round((p / 100.0) * (len(vs) - 1)))
    idx = max(0, min(idx, len(vs) - 1))
    return float(vs[idx])


def _tokenize_fr(text: str) -> List[str]:
    # normalize_answer() enlève la ponctuation / met en minuscules / retire des articles
    tokens = normalize_answer(text).split()
    # stopwords FR (compact, suffisant pour keypoints)
    stop = {
        "de",
        "du",
        "des",
        "la",
        "le",
        "les",
        "un",
        "une",
        "et",
        "ou",
        "à",
        "a",
        "au",
        "aux",
        "en",
        "dans",
        "sur",
        "pour",
        "par",
        "avec",
        "sans",
        "est",
        "sont",
        "etre",
        "être",
        "ce",
        "cet",
        "cette",
        "ces",
        "que",
        "qui",
        "quoi",
        "dont",
        "mais",
        "ne",
        "pas",
    }
    return [t for t in tokens if len(t) > 1 and t not in stop]


def _f1_sets(pred: str, gold: str) -> float:
    pred_tokens = set(_tokenize_fr(pred))
    gold_tokens = set(_tokenize_fr(gold))
    if not pred_tokens or not gold_tokens:
        return 0.0
    common = pred_tokens & gold_tokens
    precision = len(common) / len(pred_tokens) if pred_tokens else 0.0
    recall = len(common) / len(gold_tokens) if gold_tokens else 0.0
    if precision + recall == 0:
        return 0.0
    return (2 * precision * recall) / (precision + recall)


def _exact_match(pred: str, gold: str) -> float:
    if not pred or not gold:
        return 0.0
    return float(normalize_answer(pred) == normalize_answer(gold))


def _keypoint_coverage(answer: str, keypoints: List[str]) -> float:
    if not keypoints:
        return 0.0
    ans_norm = normalize_answer(answer)
    ans_tokens = set(_tokenize_fr(answer))
    matched = 0
    for kp in keypoints:
        kp = (kp or "").strip()
        if not kp:
            continue
        kp_norm = normalize_answer(kp)
        if kp_norm and kp_norm in ans_norm:
            matched += 1
            continue
        kp_tokens = set(_tokenize_fr(kp))
        if not kp_tokens:
            continue
        # recall-like overlap
        overlap = len(kp_tokens & ans_tokens) / len(kp_tokens)
        if overlap >= 0.6:
            matched += 1
    denom = max(1, len([kp for kp in keypoints if (kp or "").strip()]))
    return matched / denom


@dataclass(frozen=True)
class SampleResult:
    sample_id: str
    ok: bool
    latency_s: float
    answer: str
    em: float
    f1: float
    keypoint_coverage: float
    citations: Dict[str, Any]


def _run_direct(
    *,
    samples: List[Dict[str, Any]],
    limit: Optional[int],
    agent_type: str,
) -> List[SampleResult]:
    # Lazy import to avoid heavy initialization when only running API mode
    if agent_type != "graph":
        raise ValueError("Ce runner FR est focalisé sur graph_agent (agent_type=graph).")
    from graphrag_agent.agents.graph_agent import GraphAgent

    agent = GraphAgent()
    results: List[SampleResult] = []
    for row in samples[: (limit or len(samples))]:
        sid = str(row.get("id") or row.get("question_id") or uuid.uuid4())
        q = str(row.get("question_fr") or "").strip()
        gold = str(row.get("golden_answer_fr") or "").strip()
        keypoints = row.get("keypoints_fr") or []
        if not q:
            continue
        thread_id = str(uuid.uuid4())
        t0 = time.perf_counter()
        try:
            ans = agent.ask(q, thread_id=thread_id)
            ok = not _is_error_answer(ans)
        except Exception as exc:  # noqa: BLE001
            ans = f"[ERREUR] {type(exc).__name__}: {exc}"
            ok = False
        latency = time.perf_counter() - t0
        citations = extract_references_from_answer(ans)
        clean_ans = clean_references(ans)
        em = _exact_match(clean_ans, gold) if gold else 0.0
        f1 = _f1_sets(clean_ans, gold) if gold else 0.0
        kp_cov = _keypoint_coverage(clean_ans, list(keypoints) if isinstance(keypoints, list) else [])
        results.append(
            SampleResult(
                sample_id=sid,
                ok=ok,
                latency_s=float(latency),
                answer=ans,
                em=float(em),
                f1=float(f1),
                keypoint_coverage=float(kp_cov),
                citations=citations,
            )
        )
    return results


def _run_api(
    *,
    samples: List[Dict[str, Any]],
    limit: Optional[int],
    api_url: str,
    timeout_s: float,
    agent_type: str,
) -> List[SampleResult]:
    api_url = api_url.rstrip("/")
    results: List[SampleResult] = []
    for row in samples[: (limit or len(samples))]:
        sid = str(row.get("id") or row.get("question_id") or uuid.uuid4())
        q = str(row.get("question_fr") or "").strip()
        gold = str(row.get("golden_answer_fr") or "").strip()
        keypoints = row.get("keypoints_fr") or []
        if not q:
            continue
        session_id = str(uuid.uuid4())
        payload = {
            "message": q,
            "session_id": session_id,
            "debug": False,
            "agent_type": "graph_agent" if agent_type == "graph" else agent_type,
        }
        t0 = time.perf_counter()
        try:
            resp = requests.post(f"{api_url}/chat", json=payload, timeout=timeout_s)
            data = resp.json()
            ans = str(data.get("answer") or "")
            ok = resp.status_code == 200 and not _is_error_answer(ans)
        except Exception as exc:  # noqa: BLE001
            ans = f"[ERREUR] {type(exc).__name__}: {exc}"
            ok = False
        latency = time.perf_counter() - t0
        citations = extract_references_from_answer(ans)
        clean_ans = clean_references(ans)
        em = _exact_match(clean_ans, gold) if gold else 0.0
        f1 = _f1_sets(clean_ans, gold) if gold else 0.0
        kp_cov = _keypoint_coverage(clean_ans, list(keypoints) if isinstance(keypoints, list) else [])
        results.append(
            SampleResult(
                sample_id=sid,
                ok=ok,
                latency_s=float(latency),
                answer=ans,
                em=float(em),
                f1=float(f1),
                keypoint_coverage=float(kp_cov),
                citations=citations,
            )
        )
    return results


def _summarize(results: List[SampleResult]) -> Dict[str, Any]:
    lat = [r.latency_s for r in results if r.ok]
    success = sum(1 for r in results if r.ok)
    total = len(results)
    ems = [r.em for r in results if r.ok]
    f1s = [r.f1 for r in results if r.ok]
    kps = [r.keypoint_coverage for r in results if r.ok]
    cite_any = [r for r in results if r.ok and (r.citations.get("chunks") or r.citations.get("entities") or r.citations.get("relationships") or r.citations.get("reports"))]
    cite_rate = (len(cite_any) / success) if success else 0.0
    chunk_counts = [len(r.citations.get("chunks") or []) for r in results if r.ok]
    return {
        "samples_total": total,
        "success": success,
        "success_rate": (success / total) if total else 0.0,
        "latency_s": {
            "mean": statistics.mean(lat) if lat else 0.0,
            "p50": _percentile(lat, 50) if lat else 0.0,
            "p95": _percentile(lat, 95) if lat else 0.0,
            "max": max(lat) if lat else 0.0,
        },
        "answer_quality": {
            "em": statistics.mean(ems) if ems else 0.0,
            "f1": statistics.mean(f1s) if f1s else 0.0,
            "keypoint_coverage": statistics.mean(kps) if kps else 0.0,
        },
        "citations": {
            "has_any_rate": cite_rate,
            "avg_chunk_count": statistics.mean(chunk_counts) if chunk_counts else 0.0,
        },
    }


def _write_report(
    *,
    out_dir: Path,
    title: str,
    summary: Dict[str, Any],
    results: List[SampleResult],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    # JSON
    payload = {
        "title": title,
        "summary": summary,
        "samples": [
            {
                "id": r.sample_id,
                "ok": r.ok,
                "latency_s": r.latency_s,
                "em": r.em,
                "f1": r.f1,
                "keypoint_coverage": r.keypoint_coverage,
                "citations": r.citations,
                "answer": r.answer,
            }
            for r in results
        ],
    }
    (out_dir / "results.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # Markdown (FR)
    lat = summary["latency_s"]
    aq = summary["answer_quality"]
    cite = summary["citations"]
    md = []
    md.append(f"# {title}\n")
    md.append("## Résumé\n")
    md.append(f"- Échantillons: **{summary['samples_total']}**\n")
    md.append(f"- Succès: **{summary['success']}** (taux **{summary['success_rate']:.2%}**)\n")
    md.append("\n## Latence (succès uniquement)\n")
    md.append(f"- mean: {lat['mean']:.3f}s\n- p50: {lat['p50']:.3f}s\n- p95: {lat['p95']:.3f}s\n- max: {lat['max']:.3f}s\n")
    md.append("\n## Qualité de réponse\n")
    md.append(f"- EM: {aq['em']:.3f}\n- F1: {aq['f1']:.3f}\n- Couverture keypoints: {aq['keypoint_coverage']:.3f}\n")
    md.append("\n## Citations\n")
    md.append(f"- Taux de réponses avec citations: {cite['has_any_rate']:.2%}\n")
    md.append(f"- Nombre moyen de chunks cités: {cite['avg_chunk_count']:.2f}\n")
    md.append("\n## Détails (échantillons)\n")
    for r in results:
        md.append(f"### {r.sample_id}\n")
        md.append(f"- ok: {r.ok}\n- latency_s: {r.latency_s:.3f}\n- em: {r.em:.3f}\n- f1: {r.f1:.3f}\n- keypoint_coverage: {r.keypoint_coverage:.3f}\n")
        md.append(f"- citations: chunks={len(r.citations.get('chunks') or [])}, entities={len(r.citations.get('entities') or [])}\n")
        md.append("\n**Réponse (brute)**\n\n```text\n")
        md.append((r.answer or "")[:4000])
        md.append("\n```\n")
    (out_dir / "report.md").write_text("\n".join(md), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Évaluer GraphRAG (FR) – graph_agent")
    parser.add_argument(
        "--dataset",
        type=str,
        default="graphrag_agent/evaluation/datasets/fr_template.jsonl",
        help="Chemin vers le dataset JSONL (FR).",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="both",
        choices=["direct", "api", "both"],
        help="Mode d'exécution: direct / api / both",
    )
    parser.add_argument(
        "--api-url",
        type=str,
        default=os.getenv("EVAL_API_URL", os.getenv("FRONTEND_API_URL", "http://127.0.0.1:8001")),
        help="URL de l'API FastAPI (ex: http://127.0.0.1:8001).",
    )
    parser.add_argument("--timeout", type=float, default=120.0, help="Timeout HTTP (secondes).")
    parser.add_argument("--limit", type=int, default=10, help="Nombre d'exemples à évaluer.")
    parser.add_argument(
        "--out-dir",
        type=str,
        default="evaluation_results/graphrag_fr_graph",
        help="Répertoire de sortie des rapports.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    dataset_path = Path(args.dataset)
    samples = _read_jsonl(dataset_path)
    if not samples:
        raise ValueError(f"Dataset vide: {dataset_path}")

    ts = time.strftime("%Y%m%d-%H%M%S")
    base_out = Path(args.out_dir) / ts

    if args.mode in ("direct", "both"):
        direct_results = _run_direct(samples=samples, limit=args.limit, agent_type="graph")
        direct_summary = _summarize(direct_results)
        _write_report(
            out_dir=base_out / "direct",
            title="GraphRAG (FR) – graph_agent – mode direct",
            summary=direct_summary,
            results=direct_results,
        )
        print("[direct] summary:", json.dumps(direct_summary, ensure_ascii=False))

    if args.mode in ("api", "both"):
        api_results = _run_api(
            samples=samples,
            limit=args.limit,
            api_url=args.api_url,
            timeout_s=args.timeout,
            agent_type="graph",
        )
        api_summary = _summarize(api_results)
        _write_report(
            out_dir=base_out / "api",
            title="GraphRAG (FR) – graph_agent – mode API",
            summary=api_summary,
            results=api_results,
        )
        print("[api] summary:", json.dumps(api_summary, ensure_ascii=False))

    print(f"Rapports générés dans: {base_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

