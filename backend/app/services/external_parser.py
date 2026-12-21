"""
Pluggable External High-Precision Document Parser Gateway (`mineru` | `docling`).

When `DOC_PARSER_PROVIDER` is configured (`mineru` for MinerU 2.5 FastAPI / Cloud service,
or `docling` for IBM `docling-serve`), PDF conversion attempts the external VLM/layout service first
and seamlessly falls back to the built-in deterministic layout + cleaning engine on any error.
"""

from __future__ import annotations

import logging
import urllib.request
import json
from uuid import uuid4

from ..config import settings

logger = logging.getLogger(__name__)


def try_parse_pdf_via_external_gateway(filename: str, content: bytes) -> str | None:
    """
    Attempt external PDF -> Markdown parsing via MinerU 2.5 HTTP service or IBM Docling-Serve.
    Returns raw Markdown string on success, or None if unconfigured / unreachable.
    """
    if not settings.external_parser_configured:
        return None

    provider = settings.doc_parser_provider.strip().lower()
    base_url = settings.doc_parser_base_url.strip().rstrip("/")
    api_key = settings.doc_parser_api_key.strip()
    timeout = max(15, int(settings.doc_parser_timeout_seconds))

    boundary = f"----ResilienceAtlasParser{uuid4().hex}"
    headers: dict[str, str] = {"Content-Type": f"multipart/form-data; boundary={boundary}"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    if provider == "mineru":
        # Compatible with MinerU 2.x official FastAPI `/file_parse` endpoint
        endpoint = f"{base_url}/file_parse" if not base_url.endswith("/file_parse") else base_url
        file_field = "files"
        extra_fields = {"return_md": "true", "parse_method": "auto"}
    elif provider == "docling":
        # Compatible with IBM `docling-serve` `/v1/convert/file` endpoint
        endpoint = f"{base_url}/v1/convert/file" if "/convert/" not in base_url else base_url
        file_field = "files"
        extra_fields = {"to_formats": "md"}
    else:
        return None

    body_parts: list[bytes] = []
    for k, v in extra_fields.items():
        body_parts.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode("utf-8")
        )
    safe_name = filename.replace('"', "_")
    body_parts.append(
        (
            f"--{boundary}\r\n"
            f"Content-Disposition: form-data; name=\"{file_field}\"; filename=\"{safe_name}\"\r\n"
            f"Content-Type: application/pdf\r\n\r\n"
        ).encode("utf-8")
        + content
        + b"\r\n"
    )
    body_parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    payload = b"".join(body_parts)

    try:
        req = urllib.request.Request(endpoint, data=payload, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw_bytes = resp.read()
        parsed = json.loads(raw_bytes.decode("utf-8", errors="replace"))
        if isinstance(parsed, dict):
            # MinerU responses: `{"md_content": "..."}` or `{"results": {"<name>": {"md_content": "..."}}}`
            if isinstance(parsed.get("md_content"), str) and parsed["md_content"].strip():
                return parsed["md_content"]
            results = parsed.get("results")
            if isinstance(results, dict):
                for val in results.values():
                    if isinstance(val, dict) and isinstance(val.get("md_content"), str) and val["md_content"].strip():
                        return val["md_content"]
            # Docling-serve responses: `{"document": {"md_content": "..."}}`
            doc_obj = parsed.get("document")
            if isinstance(doc_obj, dict) and isinstance(doc_obj.get("md_content"), str) and doc_obj["md_content"].strip():
                return doc_obj["md_content"]
    except Exception as exc:
        logger.warning("外部文档解析网关 (%s) 调用失败，自动回退内置引擎: %s", provider, exc)

    return None
