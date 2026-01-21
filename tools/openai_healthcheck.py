"""
Healthcheck OpenAI API (stabilité / latence / codes d'erreur).

Objectif
--------
Ce script aide à vérifier si l'API OpenAI est utilisable de manière stable depuis
votre machine/réseau (succès, p95 latence, 429 rate limit, timeouts, etc.).

Usage (Windows PowerShell)
-------------------------
  1) Définir la clé (évitez de la coller dans l'historique si possible) :
     $env:OPENAI_API_KEY="sk-..."

  2) Test basique (sans coût, endpoint /v1/models) :
     python tools/openai_healthcheck.py --endpoint models --n 50 --concurrency 4

  3) Test réaliste (coût minime, endpoint chat completions) :
     python tools/openai_healthcheck.py --endpoint chat --model gpt-4o-mini --n 50 --concurrency 2

Remarques
---------
- Le test "models" valide la connectivité + auth, mais ne mesure pas la latence
  d'un appel LLM. Pour un signal réaliste, utilisez "chat" avec le même modèle
  que votre pipeline.
- Si vous voyez beaucoup de 429, réduisez la concurrence (concurrency) et/ou
  ajoutez un backoff.
"""

from __future__ import annotations

import argparse
import json
import os
import ssl
import statistics
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


@dataclass(frozen=True)
class Result:
    ok: bool
    status: Optional[int]
    elapsed_ms: float
    error: Optional[str]


def _percentile(sorted_values: List[float], p: float) -> float:
    if not sorted_values:
        return 0.0
    if p <= 0:
        return float(sorted_values[0])
    if p >= 100:
        return float(sorted_values[-1])
    idx = int(round((p / 100.0) * (len(sorted_values) - 1)))
    idx = max(0, min(idx, len(sorted_values) - 1))
    return float(sorted_values[idx])


def _build_request(
    *,
    base_url: str,
    endpoint: str,
    api_key: str,
    model: Optional[str],
) -> Tuple[urllib.request.Request, Optional[bytes]]:
    base_url = base_url.rstrip("/")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "User-Agent": "graph-rag-agent/openai-healthcheck",
    }

    if endpoint == "models":
        url = f"{base_url}/v1/models"
        return urllib.request.Request(url=url, headers=headers, method="GET"), None

    if endpoint == "chat":
        if not model:
            raise ValueError("--model est requis quand --endpoint=chat")
        url = f"{base_url}/v1/chat/completions"
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": "ping"}],
            "max_tokens": 1,
            "temperature": 0,
        }
        body = json.dumps(payload).encode("utf-8")
        return urllib.request.Request(url=url, headers=headers, method="POST"), body

    if endpoint == "responses":
        if not model:
            raise ValueError("--model est requis quand --endpoint=responses")
        url = f"{base_url}/v1/responses"
        payload = {
            "model": model,
            "input": "ping",
            "max_output_tokens": 1,
        }
        body = json.dumps(payload).encode("utf-8")
        return urllib.request.Request(url=url, headers=headers, method="POST"), body

    raise ValueError(f"endpoint inconnu: {endpoint}")


def _one_call(
    *,
    req: urllib.request.Request,
    body: Optional[bytes],
    timeout_s: float,
    ssl_context: ssl.SSLContext,
) -> Result:
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, data=body, timeout=timeout_s, context=ssl_context) as resp:
            _ = resp.read()  # consommer pour éviter les sockets pendantes
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            status = getattr(resp, "status", None)
            ok = status is not None and 200 <= status < 300
            return Result(ok=ok, status=status, elapsed_ms=elapsed_ms, error=None if ok else "HTTP non-2xx")
    except urllib.error.HTTPError as e:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        try:
            snippet = (e.read() or b"")[:300].decode("utf-8", errors="replace")
        except Exception:
            snippet = ""
        msg = f"HTTP {e.code}" + (f" | {snippet}" if snippet else "")
        return Result(ok=False, status=int(getattr(e, "code", 0) or 0), elapsed_ms=elapsed_ms, error=msg)
    except Exception as e:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return Result(ok=False, status=None, elapsed_ms=elapsed_ms, error=f"{type(e).__name__}: {e}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--endpoint", choices=["models", "chat", "responses"], default="models")
    parser.add_argument("--model", default=None, help="Requis pour chat/responses")
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument(
        "--progress-every",
        type=int,
        default=0,
        help="Afficher un progrès toutes les N réponses (0 = désactivé).",
    )
    parser.add_argument("--base-url", default=os.getenv("OPENAI_BASE_URL", "https://api.openai.com"))
    args = parser.parse_args()

    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        print("Erreur: OPENAI_API_KEY n'est pas défini.")
        print('Exemple PowerShell:  $env:OPENAI_API_KEY="sk-..."')
        return 2

    if args.n <= 0:
        print("Erreur: --n doit être > 0")
        return 2

    concurrency = max(1, int(args.concurrency))
    timeout_s = max(1.0, float(args.timeout))

    req, body = _build_request(
        base_url=args.base_url,
        endpoint=args.endpoint,
        api_key=api_key,
        model=args.model,
    )

    ssl_context = ssl.create_default_context()

    print("=== OpenAI API Healthcheck ===")
    print(f"endpoint     : {args.endpoint}")
    print(f"base_url     : {args.base_url}")
    if args.model:
        print(f"model        : {args.model}")
    print(f"n            : {args.n}")
    print(f"concurrency  : {concurrency}")
    print(f"timeout(s)   : {timeout_s}")
    print("")

    results: List[Result] = []
    done = 0
    ok_so_far = 0
    t_all0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        futures = [ex.submit(_one_call, req=req, body=body, timeout_s=timeout_s, ssl_context=ssl_context) for _ in range(args.n)]
        for fut in as_completed(futures):
            r = fut.result()
            results.append(r)
            done += 1
            if r.ok:
                ok_so_far += 1
            if args.progress_every and done % max(1, int(args.progress_every)) == 0:
                print(f"progress     : {done}/{args.n} (succès {ok_so_far})")
    total_ms = (time.perf_counter() - t_all0) * 1000.0

    ok_results = [r for r in results if r.ok]
    fail_results = [r for r in results if not r.ok]

    codes: Dict[str, int] = {}
    for r in results:
        key = str(r.status) if r.status is not None else "EXC"
        codes[key] = codes.get(key, 0) + 1

    lat_ok = sorted([r.elapsed_ms for r in ok_results])

    print("=== Résumé ===")
    print(f"succès       : {len(ok_results)}/{len(results)} ({(len(ok_results)/len(results))*100:.1f}%)")
    print(f"échecs       : {len(fail_results)}")
    print(f"durée totale : {total_ms/1000.0:.2f}s")
    print(f"throughput   : {len(results)/(total_ms/1000.0):.2f} req/s")
    print("")
    print("codes HTTP (ou EXC):")
    for k in sorted(codes.keys(), key=lambda x: (x == "EXC", x)):
        print(f"  {k}: {codes[k]}")

    if lat_ok:
        print("")
        print("latence (succès uniquement):")
        print(f"  min : {lat_ok[0]:.0f} ms")
        print(f"  p50 : {_percentile(lat_ok, 50):.0f} ms")
        print(f"  p95 : {_percentile(lat_ok, 95):.0f} ms")
        print(f"  max : {lat_ok[-1]:.0f} ms")
        try:
            print(f"  avg : {statistics.mean(lat_ok):.0f} ms")
        except Exception:
            pass

    # Aide d'interprétation
    print("")
    print("=== Interprétation rapide ===")
    print("- Si succès >= 99% et p95 stable (pas de pics fréquents), c'est généralement OK.")
    print("- Beaucoup de 429 => rate limit : réduisez concurrency et ajoutez un backoff.")
    print("- Beaucoup de EXC/timeout => réseau instable (proxy/VPN/Wi-Fi) ou blocage intermittent.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

