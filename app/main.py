from __future__ import annotations

import asyncio
import json
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel
from typing import Literal

from app.config import ApiKeyConfig, AppConfig, load_config
from app.db import DEFAULT_PRICING_KEY, DuplicateKeyNameError, UsageDB

STATIC_DIR = Path(__file__).parent / "static"
INFERENCE_PATHS = {"chat/completions", "completions", "responses", "messages"}


class CreateKeyRequest(BaseModel):
    name: str
    role: Literal["friend", "owner"] = "friend"


class PricingUpdateRequest(BaseModel):
    label: str = ""
    input_cost_per_1m: float = 0.0
    cached_input_cost_per_1m: float | None = None
    output_cost_per_1m: float = 0.0
    recalculate: bool = True


def mask_api_key(secret: str) -> str:
    if len(secret) > 14:
        return f"{secret[:10]}...{secret[-4:]}"
    if len(secret) > 8:
        return f"{secret[:4]}...{secret[-2:]}"
    return "***"


def serialize_key_row(row: dict[str, Any], *, include_secret: bool = False) -> dict[str, Any]:
    out: dict[str, Any] = {
        "id": row["id"],
        "name": row["name"],
        "role": row["role"],
        "key_preview": mask_api_key(row["key"]),
        "created_at": row.get("created_at"),
        "last_used_at": row.get("last_used_at"),
    }
    if "requests" in row:
        out.update(
            {
                "requests": int(row["requests"] or 0),
                "ok_requests": int(row["ok_requests"] or 0),
                "error_requests": int(row["error_requests"] or 0),
                "prompt_tokens": int(row["prompt_tokens"] or 0),
                "cached_tokens": int(row.get("cached_tokens") or 0),
                "completion_tokens": int(row["completion_tokens"] or 0),
                "total_tokens": int(row["total_tokens"] or 0),
                "saved_usd": float(row["saved_usd"] or 0.0),
                "avg_latency_ms": float(row["avg_latency_ms"] or 0.0),
                "last_seen": row.get("last_seen"),
            }
        )
    if include_secret:
        out["key"] = row["key"]
    return out


def extract_usage(payload: dict[str, Any]) -> tuple[int, int, int, int] | None:
    """Extract (prompt_tokens, completion_tokens, total_tokens, cached_tokens) from OpenAI/oMLX/Anthropic payloads."""
    usage = payload.get("usage")
    if not isinstance(usage, dict):
        msg = payload.get("message")
        if isinstance(msg, dict) and isinstance(msg.get("usage"), dict):
            usage = msg["usage"]
        else:
            return None

    prompt = usage.get("prompt_tokens")
    if prompt is None:
        prompt = usage.get("input_tokens")

    completion = usage.get("completion_tokens")
    if completion is None:
        completion = usage.get("output_tokens")

    total = usage.get("total_tokens")

    cached = usage.get("cached_tokens")
    if cached is None:
        ptd = usage.get("prompt_tokens_details")
        if isinstance(ptd, dict):
            cached = ptd.get("cached_tokens")
    if cached is None:
        itd = usage.get("input_tokens_details")
        if isinstance(itd, dict):
            cached = itd.get("cached_tokens")
    if cached is None:
        cached = usage.get("cache_read_input_tokens")

    if prompt is None and completion is None and total is None and cached is None:
        return None

    p = int(prompt or 0)
    c = int(completion or 0)
    t = int(total) if total is not None else (p + c)
    k = int(cached or 0)
    return (p, c, t, k)


class SSEUsageTracker:
    """Incrementally parses SSE `data: {...}` lines without buffering the stream."""

    def __init__(self) -> None:
        self._buf = ""
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_tokens = 0
        self.cached_tokens = 0

    def feed(self, chunk: bytes) -> None:
        self._buf += chunk.decode("utf-8", errors="ignore")
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            line = line.strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if not data_str or data_str == "[DONE]":
                continue
            try:
                parsed = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            if not isinstance(parsed, dict):
                continue
            usage = extract_usage(parsed)
            if usage:
                p, c, t, k = usage
                if p:
                    self.prompt_tokens = p
                if c:
                    self.completion_tokens = c
                if k:
                    self.cached_tokens = k
                self.total_tokens = (
                    t
                    if t >= (self.prompt_tokens + self.completion_tokens)
                    else (self.prompt_tokens + self.completion_tokens)
                )


class ProxyState:
    def __init__(
        self,
        config: AppConfig,
        db: UsageDB,
        omlx_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.config = config
        self.db = db
        self._external_omlx_client = omlx_client is not None
        self.omlx_client = omlx_client
        self.load_lock = asyncio.Lock()
        self.owner_locked_model: str | None = None


def create_app(
    config: AppConfig | None = None,
    db: UsageDB | None = None,
    omlx_client: httpx.AsyncClient | None = None,
) -> FastAPI:
    cfg = config or load_config()
    usage_db = db or UsageDB(cfg.server.db_path)
    usage_db.seed_api_keys(cfg.api_keys.values())
    usage_db.seed_pricing(cfg.pricing)
    cfg.pricing = usage_db.get_pricing_config()
    state = ProxyState(cfg, usage_db, omlx_client=omlx_client)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if state.omlx_client is None:
            headers = (
                {"Authorization": f"Bearer {state.config.omlx.api_key}"}
                if state.config.omlx.api_key
                else {}
            )
            state.omlx_client = httpx.AsyncClient(
                base_url=state.config.omlx.url,
                headers=headers,
                timeout=httpx.Timeout(connect=5.0, read=None, write=30.0, pool=5.0),
            )
        try:
            yield
        finally:
            if not state._external_omlx_client and state.omlx_client is not None:
                await state.omlx_client.aclose()
            if db is None:
                state.db.close()

    app = FastAPI(title="bulletPROXY", description="oMLX Proxy and usage dashboard", lifespan=lifespan)
    app.state.proxy = state

    # --- Auth Helpers ---

    def authenticate(request: Request) -> ApiKeyConfig:
        auth = request.headers.get("authorization", "")
        token = ""
        if auth.lower().startswith("bearer "):
            token = auth[7:].strip()
        elif request.headers.get("x-api-key"):
            token = request.headers["x-api-key"].strip()

        row = state.db.get_api_key_by_secret(token)
        if not row:
            raise HTTPException(status_code=401, detail="Invalid or missing API key")
        state.db.touch_api_key(int(row["id"]))
        return ApiKeyConfig(
            id=int(row["id"]),
            name=row["name"],
            key=row["key"],
            role=row["role"],
        )

    def require_owner(request: Request) -> ApiKeyConfig:
        key_cfg = authenticate(request)
        if key_cfg.role != "owner":
            raise HTTPException(status_code=403, detail="Owner API key required")
        return key_cfg

    # --- oMLX Status & Lock Helpers ---

    async def fetch_omlx_status_payload() -> dict[str, Any]:
        assert state.omlx_client is not None
        resp = await state.omlx_client.get("/v1/models/status", timeout=3.0)
        resp.raise_for_status()
        return resp.json()

    def get_loaded_heavy(models: list[dict[str, Any]]) -> list[str]:
        heavy = set(state.config.omlx.heavy_types)
        return [
            m["id"]
            for m in models
            if (m.get("loaded") or m.get("is_loading")) and m.get("model_type") in heavy
        ]

    def get_active_owner_lock(models: list[dict[str, Any]], loaded: list[str]) -> str | None:
        if state.owner_locked_model and state.owner_locked_model in loaded:
            return state.owner_locked_model
        state.owner_locked_model = None

        if state.config.omlx.treat_pinned_as_owner_lock:
            heavy = set(state.config.omlx.heavy_types)
            for m in models:
                if (
                    (m.get("pinned") or m.get("is_pinned"))
                    and m["id"] in loaded
                    and m.get("model_type") in heavy
                ):
                    return m["id"]
        return None

    def strip_local_prefix(model_id: str) -> str:
        prefix = state.config.omlx.model_prefix
        if prefix and model_id.startswith(prefix):
            return model_id[len(prefix) :]
        return model_id

    def format_local_id(raw_id: str) -> str:
        prefix = state.config.omlx.model_prefix
        if prefix and not raw_id.startswith(prefix):
            return f"{prefix}{raw_id}"
        return raw_id

    def is_active_alias(model_id: str) -> bool:
        alias = state.config.omlx.active_alias
        return model_id == alias or strip_local_prefix(model_id) == alias

    async def unload_other_models(loaded: list[str], keep: str) -> None:
        if not state.config.omlx.unload_before_swap:
            return
        assert state.omlx_client is not None
        for model_id in loaded:
            if model_id != keep:
                try:
                    await state.omlx_client.post(f"/v1/models/{model_id}/unload", timeout=10.0)
                except httpx.HTTPError:
                    pass

    # --- Health & Dashboard UI ---

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.get("/")
    async def endpoint_info():
        return FileResponse(STATIC_DIR / "info.html")

    @app.get("/ui")
    async def dashboard_index():
        index_path = STATIC_DIR / "index.html"
        if not index_path.exists():
            raise HTTPException(status_code=404, detail="Dashboard UI not found")
        return FileResponse(index_path)

    def build_model_info(raw_model: dict[str, Any], display_id: str) -> dict[str, Any]:
        raw_id = raw_model["id"]
        model_type = str(raw_model.get("model_type") or "llm")
        if model_type == "embedding":
            mode = "embedding"
        elif model_type == "reranker":
            mode = "rerank"
        else:
            mode = "chat"

        info: dict[str, Any] = {
            "id": display_id,
            "mode": mode,
            "owned_by": raw_model.get("owned_by", "omlx"),
            "model_type": model_type,
        }

        max_input = raw_model.get("max_context_window") or raw_model.get("model_context_length")
        if max_input is not None:
            info["max_input_tokens"] = int(max_input)

        max_out = raw_model.get("max_tokens")
        if max_out is not None:
            info["max_output_tokens"] = int(max_out)
            info["max_tokens"] = int(max_out)

        reasoning = raw_model.get("reasoning_levels") or raw_model.get("reasoning_efforts") or []
        if isinstance(reasoning, list):
            reasoning = [str(lvl) for lvl in reasoning]
        else:
            reasoning = []

        if mode == "chat":
            info["supports_system_messages"] = True
            info["supports_vision"] = model_type == "vlm"
            info["supports_function_calling"] = True
            info["supports_tool_choice"] = True
            info["supports_response_schema"] = True
            if reasoning:
                info["supports_reasoning"] = True
                info["reasoning_effort_levels"] = reasoning
                if "low" in reasoning:
                    info["supports_low_reasoning_effort"] = True
                if "xhigh" in reasoning:
                    info["supports_xhigh_reasoning_effort"] = True
                if "max" in reasoning:
                    info["supports_max_reasoning_effort"] = True
                active_levels = [lvl for lvl in reasoning if lvl != "off"]
                if "high" in active_levels:
                    info["default_reasoning_effort"] = "high"
                elif active_levels:
                    info["default_reasoning_effort"] = active_levels[-1]

        overrides = state.config.omlx.model_info_overrides
        override = overrides.get(raw_id) or overrides.get(format_local_id(raw_id))
        if override:
            info.update(override)
            info["id"] = display_id

        return info

    def collect_visible_models(
        payload: dict[str, Any],
        is_owner: bool,
    ) -> list[tuple[str, str, dict[str, Any]]]:
        """Returns list of (display_id, owned_by, raw_omlx_model) visible to the caller."""
        models = payload.get("models", [])
        by_id = {m["id"]: m for m in models if "id" in m}
        loaded = get_loaded_heavy(models)
        locked = get_active_owner_lock(models, loaded)
        heavy = set(state.config.omlx.heavy_types)

        visible: list[tuple[str, str, dict[str, Any]]] = []
        seen: set[str] = set()

        def add(display_id: str, owned_by: str, raw_m: dict[str, Any]) -> None:
            if display_id not in seen:
                seen.add(display_id)
                visible.append((display_id, owned_by, raw_m))

        active_raw = by_id.get(locked) if locked else (by_id.get(loaded[0]) if loaded else None)

        if is_owner:
            if active_raw is not None:
                add(state.config.omlx.active_alias, "omlx-proxy", active_raw)
            for m in models:
                add(format_local_id(m["id"]), m.get("owned_by", "omlx"), m)
        elif locked and active_raw is not None:
            add(state.config.omlx.active_alias, "omlx-proxy", active_raw)
            add(format_local_id(locked), "omlx", active_raw)
        else:
            if active_raw is not None:
                add(state.config.omlx.active_alias, "omlx-proxy", active_raw)
            for m in models:
                if m.get("model_type") in heavy:
                    add(format_local_id(m["id"]), m.get("owned_by", "omlx"), m)

        return visible

    # --- OpenAI-Compatible Proxy Endpoints ---

    @app.get("/v1/models")
    async def list_models(request: Request):
        key_cfg = authenticate(request)
        is_owner = key_cfg.role == "owner"

        try:
            payload = await fetch_omlx_status_payload()
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail=f"oMLX backend unreachable: {exc}")

        data = []
        for display_id, owned_by, raw_m in collect_visible_models(payload, is_owner):
            entry: dict[str, Any] = {
                "id": display_id,
                "object": "model",
                "owned_by": owned_by,
            }
            if raw_m.get("model_type"):
                entry["model_type"] = raw_m["model_type"]
            max_len = raw_m.get("max_context_window") or raw_m.get("model_context_length")
            if max_len is not None:
                entry["max_model_len"] = int(max_len)
            data.append(entry)

        return {"object": "list", "data": data}

    @app.get("/v1/model/info")
    async def list_model_info(request: Request):
        """LiteLLM-compatible /v1/model/info endpoint with oMLX metadata + config overrides."""
        key_cfg = authenticate(request)
        is_owner = key_cfg.role == "owner"

        try:
            payload = await fetch_omlx_status_payload()
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail=f"oMLX backend unreachable: {exc}")

        items = [
            {
                "model_name": display_id,
                "litellm_params": {"model": raw_m["id"]},
                "model_info": build_model_info(raw_m, display_id),
            }
            for display_id, _owned_by, raw_m in collect_visible_models(payload, is_owner)
        ]
        return {"data": items}

    @app.post("/v1/{path:path}")
    async def proxy_post(path: str, request: Request):
        key_cfg = authenticate(request)
        is_owner = key_cfg.role == "owner"
        start_time = time.monotonic()

        # Restrict manual load/unload endpoints to owner
        if not is_owner and (path.endswith("/load") or path.endswith("/unload")):
            state.db.log_request(
                key_id=key_cfg.id,
                key_name=key_cfg.name,
                role=key_cfg.role,
                model=path,
                endpoint=f"/v1/{path}",
                status_code=403,
                error_detail="Only the host can manually load or unload models.",
            )
            raise HTTPException(
                status_code=403,
                detail="Only the host can manually load or unload models.",
            )

        raw_body = await request.body()
        body: dict[str, Any] = {}
        if raw_body:
            try:
                body = json.loads(raw_body)
            except json.JSONDecodeError:
                body = {}

        requested_model = str(body.get("model") or "")
        is_stream = bool(body.get("stream", False))

        # Keep owner lock in sync if owner manually calls /v1/models/{id}/load|unload
        if is_owner and path.startswith("models/"):
            parts = path.split("/")
            if len(parts) == 3 and parts[2] == "load":
                state.owner_locked_model = strip_local_prefix(parts[1])
            elif len(parts) == 3 and parts[2] == "unload":
                if state.owner_locked_model == strip_local_prefix(parts[1]):
                    state.owner_locked_model = None

        effective_model = strip_local_prefix(requested_model)

        if requested_model and path in INFERENCE_PATHS:
            async with state.load_lock:
                try:
                    status_payload = await fetch_omlx_status_payload()
                except httpx.HTTPError as exc:
                    detail = f"oMLX backend unreachable: {exc}"
                    state.db.log_request(
                        key_id=key_cfg.id,
                        key_name=key_cfg.name,
                        role=key_cfg.role,
                        model=effective_model,
                        endpoint=f"/v1/{path}",
                        status_code=502,
                        latency_ms=(time.monotonic() - start_time) * 1000,
                        error_detail=detail,
                    )
                    raise HTTPException(status_code=502, detail=detail)

                models = status_payload.get("models", [])
                loaded = get_loaded_heavy(models)
                locked = get_active_owner_lock(models, loaded)

                if is_owner:
                    if is_active_alias(requested_model):
                        if not loaded:
                            raise HTTPException(
                                status_code=503,
                                detail="No model is currently loaded. Specify a model name to load one.",
                            )
                        effective_model = loaded[0]
                    body["model"] = effective_model
                    await unload_other_models(loaded, keep=effective_model)
                    state.owner_locked_model = effective_model
                else:
                    if is_active_alias(requested_model):
                        if not loaded:
                            detail = "No model is currently loaded. Pick a specific model to load one."
                            state.db.log_request(
                                key_id=key_cfg.id,
                                key_name=key_cfg.name,
                                role=key_cfg.role,
                                model=requested_model,
                                endpoint=f"/v1/{path}",
                                status_code=503,
                                latency_ms=(time.monotonic() - start_time) * 1000,
                                error_detail=detail,
                            )
                            raise HTTPException(status_code=503, detail=detail)
                        effective_model = locked or loaded[0]
                    body["model"] = effective_model

                    if locked and effective_model != locked:
                        detail = (
                            f"Host is currently using '{format_local_id(locked)}'. "
                            f"You can use '{format_local_id(locked)}' (or '{state.config.omlx.active_alias}'), "
                            f"but cannot load '{format_local_id(effective_model)}'."
                        )
                        state.db.log_request(
                            key_id=key_cfg.id,
                            key_name=key_cfg.name,
                            role=key_cfg.role,
                            model=effective_model,
                            endpoint=f"/v1/{path}",
                            status_code=503,
                            latency_ms=(time.monotonic() - start_time) * 1000,
                            error_detail=detail,
                        )
                        raise HTTPException(status_code=503, detail=detail)

                    # Friend loading/swapping while unlocked -> unload old heavy model first
                    if not locked and effective_model not in loaded:
                        await unload_other_models(loaded, keep=effective_model)

            if is_stream and path in ("chat/completions", "completions") and "stream_options" not in body:
                body["stream_options"] = {"include_usage": True}
            raw_body = json.dumps(body).encode("utf-8")

        assert state.omlx_client is not None
        target_url = f"/v1/{path}"
        forward_headers = {
            "content-type": request.headers.get("content-type", "application/json"),
        }
        logged_model = effective_model or path

        if is_stream:
            req = state.omlx_client.build_request("POST", target_url, headers=forward_headers, content=raw_body)
            try:
                upstream = await state.omlx_client.send(req, stream=True)
            except httpx.HTTPError as exc:
                detail = f"Upstream error: {exc}"
                state.db.log_request(
                    key_id=key_cfg.id,
                    key_name=key_cfg.name,
                    role=key_cfg.role,
                    model=logged_model,
                    endpoint=f"/v1/{path}",
                    status_code=502,
                    latency_ms=(time.monotonic() - start_time) * 1000,
                    stream=True,
                    error_detail=detail,
                )
                raise HTTPException(status_code=502, detail=detail)

            tracker = SSEUsageTracker()
            status_code = upstream.status_code
            ttft_ms: float | None = None
            error_chunks: list[bytes] = []

            async def stream_response():
                nonlocal ttft_ms
                try:
                    async for chunk in upstream.aiter_bytes():
                        if chunk:
                            if ttft_ms is None:
                                ttft_ms = (time.monotonic() - start_time) * 1000
                            if status_code >= 400 and len(error_chunks) < 4:
                                error_chunks.append(chunk)
                            else:
                                tracker.feed(chunk)
                            yield chunk
                finally:
                    await upstream.aclose()
                    latency_ms = (time.monotonic() - start_time) * 1000
                    saved = state.config.pricing.compute_saved_usd(
                        logged_model,
                        tracker.prompt_tokens,
                        tracker.completion_tokens,
                        tracker.cached_tokens,
                    )
                    err_text = b"".join(error_chunks).decode("utf-8", errors="ignore") if error_chunks else None
                    state.db.log_request(
                        key_id=key_cfg.id,
                        key_name=key_cfg.name,
                        role=key_cfg.role,
                        model=logged_model,
                        endpoint=f"/v1/{path}",
                        status_code=status_code,
                        prompt_tokens=tracker.prompt_tokens,
                        cached_tokens=tracker.cached_tokens,
                        completion_tokens=tracker.completion_tokens,
                        total_tokens=tracker.total_tokens,
                        saved_usd=saved,
                        latency_ms=latency_ms,
                        ttft_ms=ttft_ms,
                        stream=True,
                        error_detail=err_text,
                    )

            return StreamingResponse(
                stream_response(),
                status_code=status_code,
                media_type=upstream.headers.get("content-type"),
            )

        # --- Non-streaming Request ---
        try:
            upstream = await state.omlx_client.post(target_url, headers=forward_headers, content=raw_body)
        except httpx.HTTPError as exc:
            detail = f"Upstream error: {exc}"
            state.db.log_request(
                key_id=key_cfg.id,
                key_name=key_cfg.name,
                role=key_cfg.role,
                model=logged_model,
                endpoint=f"/v1/{path}",
                status_code=502,
                latency_ms=(time.monotonic() - start_time) * 1000,
                error_detail=detail,
            )
            raise HTTPException(status_code=502, detail=detail)

        latency_ms = (time.monotonic() - start_time) * 1000
        prompt_tokens = 0
        cached_tokens = 0
        completion_tokens = 0
        total_tokens = 0
        error_detail: str | None = None

        if upstream.status_code >= 400:
            error_detail = upstream.text[:500]
        else:
            try:
                resp_json = upstream.json()
                if isinstance(resp_json, dict):
                    usage = extract_usage(resp_json)
                    if usage:
                        prompt_tokens, completion_tokens, total_tokens, cached_tokens = usage
            except ValueError:
                pass

        saved = state.config.pricing.compute_saved_usd(
            logged_model, prompt_tokens, completion_tokens, cached_tokens
        )
        state.db.log_request(
            key_id=key_cfg.id,
            key_name=key_cfg.name,
            role=key_cfg.role,
            model=logged_model,
            endpoint=f"/v1/{path}",
            status_code=upstream.status_code,
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            saved_usd=saved,
            latency_ms=latency_ms,
            stream=False,
            error_detail=error_detail,
        )

        return Response(
            content=upstream.content,
            status_code=upstream.status_code,
            media_type=upstream.headers.get("content-type"),
        )

    # --- Dashboard API (Owner Only) ---

    @app.get("/dashboard/api/status")
    async def dashboard_status(request: Request):
        require_owner(request)
        try:
            payload = await fetch_omlx_status_payload()
            models = payload.get("models", [])
            loaded = get_loaded_heavy(models)
            locked = get_active_owner_lock(models, loaded)
            return {
                "reachable": True,
                "owner_locked_model": locked,
                "loaded_heavy": loaded,
                "current_model_memory": payload.get("current_model_memory", 0),
                "final_ceiling": payload.get("final_ceiling", 0),
                "models": models,
            }
        except httpx.HTTPError as exc:
            return {
                "reachable": False,
                "error": str(exc),
                "owner_locked_model": state.owner_locked_model,
                "loaded_heavy": [],
                "current_model_memory": 0,
                "final_ceiling": 0,
                "models": [],
            }

    @app.post("/dashboard/api/unlock")
    async def dashboard_unlock(request: Request):
        require_owner(request)
        prev = state.owner_locked_model
        state.owner_locked_model = None
        return {"unlocked": True, "previous_lock": prev}

    @app.post("/dashboard/api/unload/{model_id:path}")
    async def dashboard_unload(model_id: str, request: Request):
        require_owner(request)
        assert state.omlx_client is not None
        raw_id = strip_local_prefix(model_id)
        try:
            resp = await state.omlx_client.post(f"/v1/models/{raw_id}/unload", timeout=15.0)
            if state.owner_locked_model == raw_id:
                state.owner_locked_model = None
            return JSONResponse(status_code=resp.status_code, content={"unloaded": raw_id, "status": resp.status_code})
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail=f"Failed to unload '{raw_id}': {exc}")

    def range_to_since_ts(range_key: str) -> float | None:
        now = time.time()
        return {
            "24h": now - 86400,
            "7d": now - 7 * 86400,
            "30d": now - 30 * 86400,
            "all": None,
        }[range_key]

    @app.get("/dashboard/api/summary")
    async def dashboard_summary(
        request: Request,
        range: str = Query("7d", pattern="^(24h|7d|30d|all)$"),
    ):
        require_owner(request)
        summary = state.db.get_summary(since_ts=range_to_since_ts(range), hourly=range == "24h")
        summary["pricing"] = {
            "reference_label": state.config.pricing.reference_label,
            "default_input_cost_per_1m": state.config.pricing.default_input_cost_per_1m,
            "default_output_cost_per_1m": state.config.pricing.default_output_cost_per_1m,
        }
        return summary

    @app.get("/dashboard/api/keys")
    async def dashboard_list_keys(
        request: Request,
        range: str = Query("7d", pattern="^(24h|7d|30d|all)$"),
    ):
        owner = require_owner(request)
        rows = state.db.list_api_keys_with_stats(since_ts=range_to_since_ts(range))
        owner_count = sum(1 for r in rows if r["role"] == "owner")
        keys = []
        for r in rows:
            item = serialize_key_row(r)
            item["is_current"] = r["id"] == owner.id
            item["can_delete"] = not (item["is_current"] or (r["role"] == "owner" and owner_count <= 1))
            keys.append(item)
        return {"keys": keys}

    @app.post("/dashboard/api/keys", status_code=201)
    async def dashboard_create_key(body: CreateKeyRequest, request: Request):
        require_owner(request)
        try:
            row = state.db.create_api_key(name=body.name, role=body.role)
        except DuplicateKeyNameError as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return serialize_key_row(row, include_secret=True)

    @app.post("/dashboard/api/keys/{key_id}/rotate")
    async def dashboard_rotate_key(key_id: int, request: Request):
        require_owner(request)
        row = state.db.rotate_api_key(key_id)
        if row is None:
            raise HTTPException(status_code=404, detail="API key not found")
        return serialize_key_row(row, include_secret=True)

    @app.delete("/dashboard/api/keys/{key_id}")
    async def dashboard_delete_key(key_id: int, request: Request):
        owner = require_owner(request)
        target = state.db.get_api_key_by_id(key_id)
        if target is None:
            raise HTTPException(status_code=404, detail="API key not found")
        if target["id"] == owner.id:
            raise HTTPException(
                status_code=400,
                detail="Cannot delete the owner key you are currently signed in with.",
            )
        if target["role"] == "owner" and state.db.count_owner_keys() <= 1:
            raise HTTPException(
                status_code=400,
                detail="Cannot delete the last remaining owner key.",
            )
        state.db.delete_api_key(key_id)
        return {"deleted": True, "id": key_id, "name": target["name"]}

    @app.get("/dashboard/api/logs")
    async def dashboard_logs(
        request: Request,
        limit: int = Query(50, ge=1, le=500),
        offset: int = Query(0, ge=0),
        key_name: str | None = None,
        model: str | None = None,
        status: str | None = Query(None, pattern="^(ok|error)$"),
    ):
        require_owner(request)
        return state.db.get_logs(
            limit=limit,
            offset=offset,
            key_name=key_name or None,
            model=model or None,
            status=status,
        )

    @app.get("/dashboard/api/pricing")
    async def dashboard_get_pricing(request: Request):
        require_owner(request)
        pricing = state.config.pricing
        known_set: set[str] = set(state.db.list_logged_models()) | set(pricing.model_overrides.keys())
        omlx_models_meta: dict[str, dict[str, Any]] = {}

        try:
            payload = await fetch_omlx_status_payload()
            for m in payload.get("models", []):
                mid = m.get("id")
                if mid:
                    known_set.add(mid)
                    omlx_models_meta[mid] = {
                        "loaded": bool(m.get("loaded")),
                        "model_type": m.get("model_type") or "llm",
                    }
        except httpx.HTTPError:
            pass

        default_cached = (
            pricing.default_cached_input_cost_per_1m
            if pricing.default_cached_input_cost_per_1m is not None
            else pricing.default_input_cost_per_1m
        )

        models_list = []
        for mid in sorted(known_set):
            ov = pricing.model_overrides.get(mid)
            meta = omlx_models_meta.get(mid, {})
            models_list.append(
                {
                    "model": mid,
                    "has_override": ov is not None,
                    "label": ov.label if ov is not None else "",
                    "input_cost_per_1m": ov.input_cost_per_1m if ov is not None else pricing.default_input_cost_per_1m,
                    "cached_input_cost_per_1m": (
                        ov.cached_input_cost_per_1m
                        if ov is not None
                        else pricing.default_cached_input_cost_per_1m
                    ),
                    "output_cost_per_1m": ov.output_cost_per_1m if ov is not None else pricing.default_output_cost_per_1m,
                    "loaded": meta.get("loaded", False),
                    "model_type": meta.get("model_type"),
                }
            )

        return {
            "default": {
                "label": pricing.reference_label,
                "input_cost_per_1m": pricing.default_input_cost_per_1m,
                "cached_input_cost_per_1m": pricing.default_cached_input_cost_per_1m,
                "effective_cached_input_cost_per_1m": default_cached,
                "output_cost_per_1m": pricing.default_output_cost_per_1m,
            },
            "models": models_list,
        }

    @app.put("/dashboard/api/pricing/default")
    async def dashboard_update_default_pricing(body: PricingUpdateRequest, request: Request):
        require_owner(request)
        try:
            state.db.upsert_model_pricing(
                DEFAULT_PRICING_KEY,
                input_cost_per_1m=body.input_cost_per_1m,
                cached_input_cost_per_1m=body.cached_input_cost_per_1m,
                output_cost_per_1m=body.output_cost_per_1m,
                label=body.label or "Paid API Equivalent",
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        state.config.pricing = state.db.get_pricing_config()
        recalculated = (
            state.db.recalculate_saved_usd(state.config.pricing)
            if body.recalculate
            else 0
        )
        return {"updated": True, "recalculated_rows": recalculated}

    @app.put("/dashboard/api/pricing/models/{model_id:path}")
    async def dashboard_upsert_model_pricing(
        model_id: str, body: PricingUpdateRequest, request: Request
    ):
        require_owner(request)
        raw_id = strip_local_prefix(model_id).strip()
        if not raw_id or raw_id == DEFAULT_PRICING_KEY:
            raise HTTPException(status_code=400, detail="Invalid model name.")
        try:
            state.db.upsert_model_pricing(
                raw_id,
                input_cost_per_1m=body.input_cost_per_1m,
                cached_input_cost_per_1m=body.cached_input_cost_per_1m,
                output_cost_per_1m=body.output_cost_per_1m,
                label=body.label,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        state.config.pricing = state.db.get_pricing_config()
        recalculated = (
            state.db.recalculate_saved_usd(state.config.pricing, model=raw_id)
            if body.recalculate
            else 0
        )
        return {"updated": True, "model": raw_id, "recalculated_rows": recalculated}

    @app.delete("/dashboard/api/pricing/models/{model_id:path}")
    async def dashboard_delete_model_pricing(
        model_id: str,
        request: Request,
        recalculate: bool = Query(True),
    ):
        require_owner(request)
        raw_id = strip_local_prefix(model_id).strip()
        deleted = state.db.delete_model_pricing(raw_id)
        state.config.pricing = state.db.get_pricing_config()
        recalculated = (
            state.db.recalculate_saved_usd(state.config.pricing, model=raw_id)
            if recalculate
            else 0
        )
        return {"deleted": deleted, "model": raw_id, "recalculated_rows": recalculated}

    @app.post("/dashboard/api/pricing/recalculate")
    async def dashboard_recalculate_pricing(request: Request):
        require_owner(request)
        updated = state.db.recalculate_saved_usd(state.config.pricing)
        return {"recalculated_rows": updated}

    @app.get("/dashboard/api/config")
    async def dashboard_config(request: Request):
        require_owner(request)
        key_rows = state.db.list_api_keys_with_stats()
        keys = [serialize_key_row(k) for k in key_rows]
        overrides = [
            {
                "model": model_id,
                "label": ov.label or "Custom Override",
                "input_cost_per_1m": ov.input_cost_per_1m,
                "cached_input_cost_per_1m": (
                    ov.cached_input_cost_per_1m
                    if ov.cached_input_cost_per_1m is not None
                    else ov.input_cost_per_1m
                ),
                "output_cost_per_1m": ov.output_cost_per_1m,
            }
            for model_id, ov in state.config.pricing.model_overrides.items()
        ]
        default_cached = (
            state.config.pricing.default_cached_input_cost_per_1m
            if state.config.pricing.default_cached_input_cost_per_1m is not None
            else state.config.pricing.default_input_cost_per_1m
        )
        return {
            "omlx_url": state.config.omlx.url,
            "active_alias": state.config.omlx.active_alias,
            "model_prefix": state.config.omlx.model_prefix,
            "unload_before_swap": state.config.omlx.unload_before_swap,
            "keys": keys,
            "pricing": {
                "reference_label": state.config.pricing.reference_label,
                "default_input_cost_per_1m": state.config.pricing.default_input_cost_per_1m,
                "default_cached_input_cost_per_1m": default_cached,
                "default_output_cost_per_1m": state.config.pricing.default_output_cost_per_1m,
                "overrides": overrides,
            },
        }

    return app


def get_app() -> FastAPI:
    return create_app()
