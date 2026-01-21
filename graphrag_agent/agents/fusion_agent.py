import asyncio
import re
from typing import Any, AsyncGenerator, Dict, Optional, Tuple

from graphrag_agent.config.settings import AGENT_SETTINGS

from graphrag_agent.agents.multi_agent.integration.legacy_facade import MultiAgentFacade

import hashlib
import json
import time

# region agent log
def _dbg(hypothesisId: str, location: str, message: str, data: Dict[str, Any]) -> None:
    try:
        with open(r"c:\Users\ZHOU\graph-rag-agent\.cursor\debug.log", "a", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {
                        "sessionId": "debug-session",
                        "runId": "pre-fix",
                        "hypothesisId": hypothesisId,
                        "location": location,
                        "message": message,
                        "data": data,
                        "timestamp": int(time.time() * 1000),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    except Exception:
        pass
# endregion


class _MemoryShim:
    """兼容旧版接口的记忆占位实现，仅提供空消息列表。"""

    def get(self, _config: Dict[str, Any]) -> Dict[str, Any]:
        return {"channel_values": {"messages": []}}


class _GraphShim:
    """兼容LangGraph所需接口的空实现。"""

    def update_state(self, *_args: Any, **_kwargs: Any) -> None:  # pragma: no cover
        return None


class FusionGraphRAGAgent:
    """Fusion GraphRAG Agent 的轻量封装版本，完全委托给多智能体编排栈。"""

    def __init__(self, cache_dir: str = "./cache/fusion_graphrag") -> None:
        self.cache_dir = cache_dir
        self.multi_agent = MultiAgentFacade()
        self.memory = _MemoryShim()
        self.graph = _GraphShim()
        self.execution_log: list[Any] = []
        self._global_cache: Dict[str, str] = {}
        self._session_cache: Dict[str, Dict[str, str]] = {}
        self._last_payload: Dict[str, Any] = {}
        self._flush_threshold = AGENT_SETTINGS["fusion_stream_flush_threshold"]
        self._default_recursion_limit = AGENT_SETTINGS["default_recursion_limit"]

    def ask(self, query: str, thread_id: str = "default", recursion_limit: Optional[int] = None) -> str:
        return self._execute(query, thread_id)[0]

    def ask_with_trace(
        self,
        query: str,
        thread_id: str = "default",
        recursion_limit: Optional[int] = None,
        disable_cache: bool = False,
    ) -> Dict[str, Any]:
        answer, payload = self._execute(query, thread_id)
        return {"answer": answer, "payload": payload}

    async def ask_stream(self, query: str, thread_id: str = "default", recursion_limit: Optional[int] = None) -> AsyncGenerator[str, None]:
        cached = self._read_cache(query, thread_id)
        if cached is None:
            cached, _ = await asyncio.to_thread(self._execute, query, thread_id)
        async for chunk in self._stream_chunks(cached):
            yield chunk

    def close(self) -> None:
        self._global_cache.clear()
        self._session_cache.clear()

    def _execute(self, query: str, thread_id: str, *, assumptions: Optional[list[str]] = None, report_type: Optional[str] = None) -> Tuple[str, Dict[str, Any]]:
        q = (query or "").strip()
        q_fp = hashlib.sha1(q.encode("utf-8")).hexdigest()[:12] if q else "empty"
        _dbg(
            "FUS-D1",
            "fusion_agent.py:_execute",
            "entry",
            {"query_len": len(q), "thread_id": thread_id, "query_fp": q_fp},
        )
        cached = self._read_cache(query, thread_id)
        if cached is not None:
            _dbg(
                "FUS-D2",
                "fusion_agent.py:_execute",
                "cache_hit",
                {"query_fp": q_fp, "cached_len": len(cached or "")},
            )
            return cached, {"status": "cached"}
        _dbg(
            "FUS-D3",
            "fusion_agent.py:_execute",
            "cache_miss",
            {"query_fp": q_fp},
        )
        _dbg(
            "FUS-H1",
            "fusion_agent.py:_execute",
            "calling multi_agent.process_query",
            {"query_len": len(query or ""), "thread_id": thread_id},
        )
        payload = self.multi_agent.process_query(query.strip(), assumptions=assumptions, report_type=report_type)
        _dbg(
            "FUS-D4",
            "fusion_agent.py:_execute",
            "raw payload summary",
            {
                "query_fp": q_fp,
                "payload_type": type(payload).__name__,
                "payload_keys": sorted(list(payload.keys())) if isinstance(payload, dict) else None,
                "status": payload.get("status") if isinstance(payload, dict) else None,
                "errors_len": len(payload.get("errors") or []) if isinstance(payload, dict) else None,
                "has_planner": isinstance(payload, dict) and ("planner" in payload),
                "planner_type": type(payload.get("planner")).__name__ if isinstance(payload, dict) else None,
                "has_response": isinstance(payload, dict) and ("response" in payload),
                "response_type": type(payload.get("response")).__name__ if isinstance(payload, dict) else None,
            },
        )
        _dbg(
            "FUS-H2",
            "fusion_agent.py:_execute",
            "multi_agent.process_query returned",
            {
                "payload_keys": sorted(list(payload.keys())) if isinstance(payload, dict) else str(type(payload)),
                "status": payload.get("status") if isinstance(payload, dict) else None,
                "has_response_key": isinstance(payload, dict) and ("response" in payload),
                "response_type": type(payload.get("response")).__name__ if isinstance(payload, dict) else None,
                "response_len": len(payload.get("response") or "") if isinstance(payload, dict) and isinstance(payload.get("response"), str) else None,
                "errors_len": len(payload.get("errors") or []) if isinstance(payload, dict) else None,
            },
        )
        answer = self._compose_answer(payload)
        _dbg(
            "FUS-D5",
            "fusion_agent.py:_execute",
            "_compose_answer returned",
            {"query_fp": q_fp, "answer_len": len(answer or ""), "is_default": answer == "未能生成回答"},
        )
        _dbg(
            "FUS-H3",
            "fusion_agent.py:_execute",
            "normalized answer",
            {"answer_len": len(answer or ""), "answer_is_default": answer == "未能生成回答"},
        )
        self._write_cache(query, thread_id, answer)
        self.execution_log = payload.get("execution_records", [])
        self._last_payload = payload
        return answer, payload

    def _read_cache(self, query: str, thread_id: str) -> Optional[str]:
        key = query.strip()
        return self._global_cache.get(key) or self._session_cache.get(thread_id, {}).get(key)

    def _write_cache(self, query: str, thread_id: str, answer: str) -> None:
        key = query.strip()
        self._global_cache[key] = answer
        self._session_cache.setdefault(thread_id, {})[key] = answer

    @staticmethod
    def _normalize_answer(answer: Any) -> Optional[str]:
        if isinstance(answer, str):
            stripped = answer.strip()
            return stripped if stripped else None
        if answer is None:
            return None
        return str(answer).strip() or None

    @classmethod
    def _compose_answer(cls, payload: Any) -> str:
        """
        从 multi_agent 返回的 payload 中生成最终可展示的答案。

        约定：
        - 优先使用 payload["response"]（正常完成时为最终报告/答案）
        - 若 response 缺失/为空，则优先展示澄清问题（needs_clarification）
        - 若仍无内容，则展示 errors（failed/partial 等）
        - 最后才回退到固定兜底文案
        """
        if not isinstance(payload, dict):
            _dbg(
                "FUS-D6",
                "fusion_agent.py:_compose_answer",
                "payload is not dict",
                {"payload_type": type(payload).__name__},
            )
            normalized = cls._normalize_answer(payload)
            return normalized if normalized is not None else "未能生成回答"

        response = cls._normalize_answer(payload.get("response"))
        if response is not None:
            _dbg(
                "FUS-D7",
                "fusion_agent.py:_compose_answer",
                "using payload.response",
                {"response_len": len(response)},
            )
            return response

        status = cls._normalize_answer(payload.get("status")) or "unknown"

        # 1) needs_clarification：尽量把澄清问题呈现出来
        if status == "needs_clarification":
            planner = payload.get("planner") or {}
            clarification = planner.get("clarification") if isinstance(planner, dict) else None
            questions = None
            if isinstance(clarification, dict):
                questions = clarification.get("questions")
            if isinstance(questions, list):
                questions = [str(q).strip() for q in questions if str(q).strip()]
            if questions:
                _dbg(
                    "FUS-D8",
                    "fusion_agent.py:_compose_answer",
                    "needs_clarification with questions",
                    {"questions_len": len(questions)},
                )
                lines = ["需要你补充澄清信息："]
                for idx, q in enumerate(questions, start=1):
                    lines.append(f"{idx}. {q}")
                return "\n".join(lines)
            _dbg(
                "FUS-D9",
                "fusion_agent.py:_compose_answer",
                "needs_clarification but no questions",
                {
                    "planner_type": type(planner).__name__,
                    "clarification_type": type(clarification).__name__ if clarification is not None else None,
                },
            )
            return "需要你补充澄清信息后才能继续回答（当前未提供具体澄清问题）。"

        # 2) failed/partial：展示 errors，便于定位
        errors = payload.get("errors")
        if isinstance(errors, list):
            errors = [str(e).strip() for e in errors if str(e).strip()]
        else:
            errors = []
        if errors:
            _dbg(
                "FUS-D10",
                "fusion_agent.py:_compose_answer",
                "using payload.errors",
                {"status": status, "errors_len": len(errors)},
            )
            head = "多智能体流程执行失败：" if status == "failed" else "多智能体流程未能完整生成答案："
            lines = [head]
            for idx, err in enumerate(errors, start=1):
                lines.append(f"{idx}. {err}")
            return "\n".join(lines)

        _dbg(
            "FUS-D11",
            "fusion_agent.py:_compose_answer",
            "no response/clarification/errors, fallback default",
            {"status": status, "payload_keys": sorted(list(payload.keys()))},
        )
        return "未能生成回答"

    async def _stream_chunks(self, answer: str) -> AsyncGenerator[str, None]:
        buffer = ""
        for idx, part in enumerate(re.split(r"([。！？.!?]\s*)", answer)):
            buffer += part
            if (idx % 2 and buffer.strip()) or len(buffer) >= self._flush_threshold:
                yield buffer
                buffer = ""
                await asyncio.sleep(0)
        if buffer.strip():
            yield buffer
