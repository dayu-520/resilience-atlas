import asyncio
import json
import re
import uuid
import weakref
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

import httpx

from .config import settings
from .telemetry import record_call

# Reusable HTTP/1.1 keep-alive connection pool per running asyncio event loop
_LOOP_HTTP_CLIENTS: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, httpx.AsyncClient] = (
    weakref.WeakKeyDictionary()
)


def _get_shared_http_client() -> httpx.AsyncClient:
    loop = asyncio.get_running_loop()
    client = _LOOP_HTTP_CLIENTS.get(loop)
    if client is None or client.is_closed:
        client = httpx.AsyncClient(
            limits=httpx.Limits(
                max_connections=48,
                max_keepalive_connections=24,
                keepalive_expiry=60.0,
            ),
            http2=False,
        )
        _LOOP_HTTP_CLIENTS[loop] = client
    return client


@asynccontextmanager
async def _shared_http_client() -> AsyncIterator[httpx.AsyncClient]:
    yield _get_shared_http_client()

_XML_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL | re.IGNORECASE)
_XML_STRAY_OPEN_RE = re.compile(r"<tool_call>[\s\S]*$", re.IGNORECASE)
_XML_STRAY_CLOSE_RE = re.compile(r"(?:\}\s*)?</tool_call>", re.IGNORECASE)
_INLINE_THINK_RE = re.compile(r"<think>([\s\S]*?)</think>", re.IGNORECASE)
_INLINE_THINK_STRAY_OPEN_RE = re.compile(r"<think>[\s\S]*$", re.IGNORECASE)
_INLINE_THINK_STRAY_CLOSE_RE = re.compile(r"</think>", re.IGNORECASE)


def _strip_inline_think_blocks(content: str) -> tuple[str, str]:
    """Strip inline <think>...</think> scratchpad blocks from visible text while capturing reasoning."""
    if not content or "<think>" not in content.lower() and "</think>" not in content.lower():
        return content, ""
    thoughts = [m.group(1).strip() for m in _INLINE_THINK_RE.finditer(content) if m.group(1).strip()]
    cleaned = _INLINE_THINK_RE.sub("", content)
    cleaned = _INLINE_THINK_STRAY_OPEN_RE.sub("", cleaned)
    cleaned = _INLINE_THINK_STRAY_CLOSE_RE.sub("", cleaned).strip()
    return cleaned, "\n".join(thoughts)


def _try_parse_json_lenient(raw_body: str) -> dict[str, Any] | None:
    text = raw_body.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE).strip()
    candidates = [text]
    if text.startswith("{{"):
        trimmed = text[1:]
        if trimmed.endswith("}}"):
            trimmed = trimmed[:-1]
        candidates.append(trimmed)
    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            start = cand.find("{")
            if start != -1:
                try:
                    obj, _ = json.JSONDecoder().raw_decode(cand[start:])
                    if isinstance(obj, dict):
                        return obj
                except json.JSONDecodeError:
                    pass
    return None


def _extract_and_strip_xml_tool_calls(
    content: str,
    native_tool_calls: list["ToolCallData"],
) -> tuple[str, list["ToolCallData"]]:
    """Extract <tool_call>...</tool_call> JSON payloads when native tool_calls are empty/incomplete,
    and strip all <tool_call> tags/fragments from visible content."""
    if not content:
        return "", native_tool_calls

    has_valid_native = bool(native_tool_calls) and all(tc.name.strip() for tc in native_tool_calls)
    extracted: list[ToolCallData] = []

    for match in _XML_TOOL_CALL_RE.finditer(content):
        obj = _try_parse_json_lenient(match.group(1))
        if not obj:
            continue
        fn_name = str(obj.get("name") or "").strip()
        if not fn_name:
            continue
        raw_args = obj.get("arguments", {})
        if isinstance(raw_args, str):
            args_str = raw_args
        else:
            args_str = json.dumps(raw_args if raw_args is not None else {}, ensure_ascii=False)
        extracted.append(
            ToolCallData(
                id=str(obj.get("id") or f"call_xml_{uuid.uuid4().hex[:8]}"),
                name=fn_name,
                arguments_raw=args_str,
            )
        )

    cleaned = _XML_TOOL_CALL_RE.sub("", content)
    cleaned = _XML_STRAY_OPEN_RE.sub("", cleaned)
    cleaned = _XML_STRAY_CLOSE_RE.sub("", cleaned).strip()

    final_tool_calls = native_tool_calls if has_valid_native else (extracted or native_tool_calls)
    return cleaned, final_tool_calls


def _safe_stream_prefix_len(buf: str, inside_tag: bool) -> int:
    """Return how many leading chars of `buf` are guaranteed not to be part of <tool_call> or <think> tags."""
    if inside_tag:
        return 0
    lower = buf.lower()
    markers = ("<tool_call>", "</tool_call>", "<think>", "</think>")
    earliest = len(buf)
    for marker in markers:
        pos = lower.find(marker)
        if pos != -1 and pos < earliest:
            earliest = pos
    if earliest < len(buf):
        return earliest
    # Hold back potential partial tag prefix at the tail (e.g. '<', '<tool', '<thi', '}\n</tool')
    for marker in markers:
        for k in range(min(len(buf), len(marker) - 1), 0, -1):
            if lower.endswith(marker[:k]):
                return len(buf) - k
    # Also hold back trailing '}' or '}\n' in case '}\n</tool_call>' is about to arrive
    if buf.endswith("}") or buf.endswith("}\n") or buf.endswith("}\r\n"):
        idx = buf.rfind("}")
        return idx
    return len(buf)


class LLMNotConfiguredError(RuntimeError):
    """Raised when the studio LLM API key is missing in backend environment."""


@dataclass
class ToolCallData:
    id: str
    name: str
    arguments_raw: str = ""

    def parsed_arguments(self) -> dict[str, Any]:
        text = self.arguments_raw.strip()
        if not text:
            return {}
        # Strip leaked <tool_call> tags or markdown fences from open-source models (e.g. SiliconFlow Qwen2.5)
        text = _XML_STRAY_OPEN_RE.sub("", text)
        text = _XML_STRAY_CLOSE_RE.sub("", text).strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE).strip()
        try:
            value = json.loads(text)
            return value if isinstance(value, dict) else {"value": value}
        except json.JSONDecodeError:
            # Handle trailing garbage such as ' }}\n</tool_call>' using raw_decode from the first '{'
            start = text.find("{")
            if start != -1:
                try:
                    value, _ = json.JSONDecoder().raw_decode(text[start:])
                    return value if isinstance(value, dict) else {"value": value}
                except json.JSONDecodeError:
                    pass
            return {"_raw": text}


@dataclass
class ChatCompletionResult:
    content: str = ""
    reasoning_content: str = ""
    tool_calls: list[ToolCallData] = field(default_factory=list)
    finish_reason: str | None = None

    def as_assistant_message(self) -> dict[str, Any]:
        msg: dict[str, Any] = {"role": "assistant", "content": self.content or ""}
        if self.reasoning_content:
            msg["reasoning_content"] = self.reasoning_content
        if self.tool_calls:
            msg["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.name, "arguments": tc.arguments_raw or "{}"},
                }
                for tc in self.tool_calls
            ]
        return msg


class LLMClient:
    """Async HTTP client for standard /chat/completions endpoints (DeepSeek, SiliconFlow, DashScope, Ollama, vLLM, etc.)."""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        timeout: int | None = None,
    ) -> None:
        self.base_url = (base_url or settings.llm_base_url).rstrip("/")
        self.api_key = (api_key if api_key is not None else settings.llm_api_key).strip()
        self.model = model or settings.llm_model
        self.timeout = timeout or settings.llm_timeout_seconds

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key and self.base_url)

    def _headers(self) -> dict[str, str]:
        if not self.is_configured:
            raise LLMNotConfiguredError(
                "尚未在后端 .env 中配置 LLM_API_KEY（例如 DeepSeek API Key），请联系管理员配置后重试"
            )
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def _build_payload(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.2,
        stream: bool = False,
        max_tokens: int | None = None,
        response_format: dict[str, Any] | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": stream,
        }
        # DeepSeek reasoner ignores/rejects temperature in some versions; only pass for standard chat models.
        if "reasoner" not in self.model.lower():
            payload["temperature"] = temperature
        if max_tokens is not None and max_tokens > 0:
            payload["max_tokens"] = max_tokens
        if response_format:
            payload["response_format"] = response_format
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        if extra_body:
            for key, value in extra_body.items():
                if key not in payload:
                    payload[key] = value
        return payload

    async def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.2,
        max_tokens: int | None = None,
        response_format: dict[str, Any] | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> ChatCompletionResult:
        url = f"{self.base_url}/chat/completions"
        payload = self._build_payload(
            messages,
            tools=tools,
            temperature=temperature,
            stream=False,
            max_tokens=max_tokens,
            response_format=response_format,
            extra_body=extra_body,
        )
        async with _shared_http_client() as client:
            response: httpx.Response | None = None
            for attempt in range(4):
                record_call("llm")
                response = await client.post(url, headers=self._headers(), json=payload, timeout=self.timeout)
                if response.status_code in (400, 422) and (extra_body or response_format):
                    # Fallback cleanly if a third-party model endpoint rejects extra_body/response_format
                    payload = self._build_payload(
                        messages,
                        tools=tools,
                        temperature=temperature,
                        stream=False,
                        max_tokens=max_tokens,
                    )
                    extra_body = None
                    response_format = None
                    record_call("llm")
                    response = await client.post(
                        url, headers=self._headers(), json=payload, timeout=self.timeout
                    )
                if response.status_code in (429, 502, 503, 504) and attempt < 3:
                    retry_after_hdr = response.headers.get("Retry-After")
                    wait_sec = min(22.0, 4.0 * (2 ** attempt))
                    if retry_after_hdr:
                        try:
                            wait_sec = max(wait_sec, min(30.0, float(retry_after_hdr)))
                        except ValueError:
                            pass
                    await asyncio.sleep(wait_sec)
                    continue
                break
            assert response is not None
            if response.status_code >= 400:
                raise RuntimeError(f"大模型接口调用失败 ({response.status_code}): {response.text[:400]}")
            data = response.json()

        choice = (data.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        tool_calls: list[ToolCallData] = []
        for raw_tc in message.get("tool_calls") or []:
            fn = raw_tc.get("function") or {}
            tool_calls.append(
                ToolCallData(
                    id=str(raw_tc.get("id") or ""),
                    name=str(fn.get("name") or ""),
                    arguments_raw=str(fn.get("arguments") or "{}"),
                )
            )
        raw_content = str(message.get("content") or "")
        cleaned_content, final_tool_calls = _extract_and_strip_xml_tool_calls(raw_content, tool_calls)
        cleaned_content, inline_reasoning = _strip_inline_think_blocks(cleaned_content)
        reasoning_text = str(message.get("reasoning_content") or "") or inline_reasoning
        return ChatCompletionResult(
            content=cleaned_content,
            reasoning_content=reasoning_text,
            tool_calls=final_tool_calls,
            finish_reason=choice.get("finish_reason"),
        )

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.2,
    ) -> AsyncIterator[tuple[str, Any]]:
        """
        Yields tuples:
          ("delta", str)              - visible assistant text token
          ("reasoning", str)          - reasoning token (e.g. deepseek-reasoner)
          ("done", ChatCompletionResult) - final accumulated message & tool calls
        """
        url = f"{self.base_url}/chat/completions"
        payload = self._build_payload(messages, tools=tools, temperature=temperature, stream=True)
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        tool_map: dict[int, ToolCallData] = {}
        finish_reason: str | None = None
        stream_buf = ""
        inside_xml_tool_call = False
        inside_think_block = False

        async with _shared_http_client() as client:
            record_call("llm")
            async with client.stream(
                "POST", url, headers=self._headers(), json=payload, timeout=self.timeout
            ) as response:
                if response.status_code >= 400:
                    body = (await response.aread()).decode("utf-8", errors="replace")
                    raise RuntimeError(f"大模型流式接口调用失败 ({response.status_code}): {body[:400]}")

                async for line in response.aiter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    raw = line[5:].strip()
                    if not raw or raw == "[DONE]":
                        continue
                    try:
                        chunk = json.loads(raw)
                    except json.JSONDecodeError:
                        continue
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    choice = choices[0]
                    if choice.get("finish_reason"):
                        finish_reason = str(choice["finish_reason"])
                    delta = choice.get("delta") or {}

                    if delta.get("reasoning_content"):
                        token = str(delta["reasoning_content"])
                        reasoning_parts.append(token)
                        yield ("reasoning", token)

                    if delta.get("content"):
                        token = str(delta["content"])
                        content_parts.append(token)
                        stream_buf += token
                        while stream_buf:
                            lower_buf = stream_buf.lower()
                            if inside_xml_tool_call:
                                end_idx = lower_buf.find("</tool_call>")
                                if end_idx == -1:
                                    break
                                stream_buf = stream_buf[end_idx + len("</tool_call>") :]
                                inside_xml_tool_call = False
                                continue
                            if inside_think_block:
                                end_idx = lower_buf.find("</think>")
                                if end_idx == -1:
                                    break
                                thought = stream_buf[:end_idx]
                                if thought:
                                    reasoning_parts.append(thought)
                                    yield ("reasoning", thought)
                                stream_buf = stream_buf[end_idx + len("</think>") :]
                                inside_think_block = False
                                continue
                            open_idx = lower_buf.find("<tool_call>")
                            close_idx = lower_buf.find("</tool_call>")
                            think_open = lower_buf.find("<think>")
                            think_close = lower_buf.find("</think>")
                            # Handle whichever tag opens/closes earliest in stream_buf
                            candidates = [
                                (pos, tag)
                                for pos, tag in (
                                    (open_idx, "tool_open"),
                                    (close_idx, "tool_close"),
                                    (think_open, "think_open"),
                                    (think_close, "think_close"),
                                )
                                if pos != -1
                            ]
                            if candidates:
                                pos, tag = min(candidates, key=lambda item: item[0])
                                if tag == "tool_open":
                                    prefix = stream_buf[:pos]
                                    if prefix:
                                        yield ("delta", prefix)
                                    stream_buf = stream_buf[pos + len("<tool_call>") :]
                                    inside_xml_tool_call = True
                                    continue
                                if tag == "tool_close":
                                    prefix = _XML_STRAY_CLOSE_RE.sub("", stream_buf[: pos + len("</tool_call>")])
                                    if prefix:
                                        yield ("delta", prefix)
                                    stream_buf = stream_buf[pos + len("</tool_call>") :]
                                    continue
                                if tag == "think_open":
                                    prefix = stream_buf[:pos]
                                    if prefix:
                                        yield ("delta", prefix)
                                    stream_buf = stream_buf[pos + len("<think>") :]
                                    inside_think_block = True
                                    continue
                                if tag == "think_close":
                                    prefix = stream_buf[:pos]
                                    if prefix:
                                        yield ("delta", prefix)
                                    stream_buf = stream_buf[pos + len("</think>") :]
                                    continue
                            safe_len = _safe_stream_prefix_len(stream_buf, inside_xml_tool_call or inside_think_block)
                            if safe_len > 0:
                                yield ("delta", stream_buf[:safe_len])
                                stream_buf = stream_buf[safe_len:]
                            break

                    for tc_delta in delta.get("tool_calls") or []:
                        idx = int(tc_delta.get("index", 0))
                        entry = tool_map.get(idx)
                        if entry is None:
                            entry = ToolCallData(id="", name="", arguments_raw="")
                            tool_map[idx] = entry
                        if tc_delta.get("id"):
                            entry.id = str(tc_delta["id"])
                        fn = tc_delta.get("function") or {}
                        if fn.get("name"):
                            entry.name += str(fn["name"])
                        if fn.get("arguments"):
                            entry.arguments_raw += str(fn["arguments"])

        if stream_buf and not inside_xml_tool_call and not inside_think_block:
            tail = _XML_STRAY_CLOSE_RE.sub("", _XML_STRAY_OPEN_RE.sub("", stream_buf))
            tail, _ = _strip_inline_think_blocks(tail)
            if tail:
                yield ("delta", tail)

        ordered_tools = [tool_map[idx] for idx in sorted(tool_map)]
        raw_full_content = "".join(content_parts)
        cleaned_content, final_tools = _extract_and_strip_xml_tool_calls(raw_full_content, ordered_tools)
        cleaned_content, inline_reasoning = _strip_inline_think_blocks(cleaned_content)
        full_reasoning = "".join(reasoning_parts) or inline_reasoning
        yield (
            "done",
            ChatCompletionResult(
                content=cleaned_content,
                reasoning_content=full_reasoning,
                tool_calls=final_tools,
                finish_reason=finish_reason,
            ),
        )


class EmbeddingClient:
    """Optional async HTTP client for standard /embeddings endpoints; returns None cleanly when unconfigured."""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        timeout: int = 60,
    ) -> None:
        self.base_url = (base_url if base_url is not None else settings.embedding_base_url).rstrip("/")
        self.api_key = (api_key if api_key is not None else settings.embedding_api_key).strip()
        self.model = model or settings.embedding_model
        self.timeout = timeout

    @property
    def is_configured(self) -> bool:
        return bool(self.base_url and self.api_key and self.model)

    async def embed_texts(
        self,
        texts: list[str],
        batch_size: int = 32,
        max_concurrency: int = 4,
    ) -> list[list[float]] | None:
        if not self.is_configured or not texts:
            return None
        url = f"{self.base_url}/embeddings"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        batches: list[list[str]] = [
            [text[:6000] for text in texts[start : start + batch_size]]
            for start in range(0, len(texts), batch_size)
        ]
        client = _get_shared_http_client()

        async def _embed_one_batch(batch: list[str]) -> list[list[float]]:
            last_exc: Exception | None = None
            for attempt in range(3):
                try:
                    record_call("embedding")
                    response = await client.post(
                        url,
                        headers=headers,
                        json={"model": self.model, "input": batch},
                        timeout=self.timeout,
                    )
                    if response.status_code in (429, 502, 503, 504) and attempt < 2:
                        await asyncio.sleep(min(4.0, 0.5 * (2**attempt)))
                        continue
                    if response.status_code >= 400:
                        raise RuntimeError(
                            f"Embedding 接口调用失败 ({response.status_code}): {response.text[:300]}"
                        )
                    payload = response.json()
                    items = sorted(payload.get("data") or [], key=lambda item: item.get("index", 0))
                    return [item["embedding"] for item in items]
                except (httpx.TimeoutException, httpx.ConnectError) as exc:
                    last_exc = exc
                    if attempt < 2:
                        await asyncio.sleep(min(4.0, 0.5 * (2**attempt)))
                        continue
                    raise
            if last_exc is not None:
                raise last_exc
            raise RuntimeError("Embedding 接口调用失败")

        if len(batches) == 1:
            vectors = await _embed_one_batch(batches[0])
        else:
            sem = asyncio.Semaphore(max(1, min(max_concurrency, len(batches))))

            async def _guarded(batch: list[str]) -> list[list[float]]:
                async with sem:
                    return await _embed_one_batch(batch)

            results = await asyncio.gather(*(_guarded(batch) for batch in batches))
            vectors = [vec for part in results for vec in part]

        return vectors if len(vectors) == len(texts) else None


def get_llm_client() -> LLMClient:
    return LLMClient()


def get_embedding_client() -> EmbeddingClient:
    return EmbeddingClient()
