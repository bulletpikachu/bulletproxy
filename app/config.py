from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def _expand_env(value: Any) -> Any:
    if isinstance(value, str):
        return _ENV_PATTERN.sub(lambda m: os.getenv(m.group(1), ""), value)
    if isinstance(value, list):
        return [_expand_env(v) for v in value]
    if isinstance(value, dict):
        return {k: _expand_env(v) for k, v in value.items()}
    return value


@dataclass
class ServerConfig:
    host: str = "0.0.0.0"
    port: int = 4000
    db_path: str = "data/usage.db"


@dataclass
class OmlxConfig:
    url: str = "http://127.0.0.1:8001"
    api_key: str = ""
    active_alias: str = "local-active"
    model_prefix: str = "omlx/"
    heavy_types: list[str] = field(default_factory=lambda: ["llm", "vlm"])
    unload_before_swap: bool = True
    treat_pinned_as_owner_lock: bool = True
    model_info_overrides: dict[str, dict[str, Any]] = field(default_factory=dict)


@dataclass
class ModelPricingOverride:
    input_cost_per_1m: float
    output_cost_per_1m: float
    cached_input_cost_per_1m: float | None = None
    label: str = ""


@dataclass
class ReferencePricingConfig:
    reference_label: str = "Paid API Equivalent"
    default_input_cost_per_1m: float = 0.0
    default_output_cost_per_1m: float = 0.0
    default_cached_input_cost_per_1m: float | None = None
    model_overrides: dict[str, ModelPricingOverride] = field(default_factory=dict)

    def rates_for_model(self, model_id: str) -> tuple[float, float, float]:
        """Returns (input_per_1m, cached_input_per_1m, output_per_1m)."""
        override = self.model_overrides.get(model_id)
        if override is not None:
            cached_in = (
                override.cached_input_cost_per_1m
                if override.cached_input_cost_per_1m is not None
                else override.input_cost_per_1m
            )
            return (override.input_cost_per_1m, cached_in, override.output_cost_per_1m)
        cached_default = (
            self.default_cached_input_cost_per_1m
            if self.default_cached_input_cost_per_1m is not None
            else self.default_input_cost_per_1m
        )
        return (self.default_input_cost_per_1m, cached_default, self.default_output_cost_per_1m)

    def compute_saved_usd(
        self,
        model_id: str,
        prompt_tokens: int,
        completion_tokens: int,
        cached_tokens: int = 0,
    ) -> float:
        in_rate, cached_in_rate, out_rate = self.rates_for_model(model_id)
        cached = max(0, min(cached_tokens, prompt_tokens))
        uncached_prompt = max(0, prompt_tokens - cached)
        in_cost = (uncached_prompt / 1_000_000.0) * in_rate
        cached_cost = (cached / 1_000_000.0) * cached_in_rate
        out_cost = (completion_tokens / 1_000_000.0) * out_rate
        return round(in_cost + cached_cost + out_cost, 8)


@dataclass
class ApiKeyConfig:
    name: str
    key: str
    role: str = "friend"  # "owner" or "friend"
    id: int | None = None

    def __post_init__(self) -> None:
        if self.role not in ("owner", "friend"):
            raise ValueError(f"Invalid role '{self.role}' for key '{self.name}'")


@dataclass
class AppConfig:
    server: ServerConfig = field(default_factory=ServerConfig)
    omlx: OmlxConfig = field(default_factory=OmlxConfig)
    pricing: ReferencePricingConfig = field(default_factory=ReferencePricingConfig)
    api_keys: dict[str, ApiKeyConfig] = field(default_factory=dict)

    def key_by_name(self, name: str) -> ApiKeyConfig | None:
        for cfg in self.api_keys.values():
            if cfg.name == name:
                return cfg
        return None


def load_config(path: str | Path | None = None) -> AppConfig:
    cfg_path = Path(path or os.getenv("OMLX_PROXY_CONFIG", "config.yaml"))
    env_path = cfg_path.parent / ".env"
    if env_path.exists():
        load_dotenv(env_path, override=False)
    if not cfg_path.exists():
        raise FileNotFoundError(
            f"Config file not found at '{cfg_path}'. "
            "Copy config.example.yaml to config.yaml and edit your keys."
        )

    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    raw = _expand_env(raw)

    server_raw = raw.get("server") or {}
    server = ServerConfig(
        host=server_raw.get("host", "0.0.0.0"),
        port=int(server_raw.get("port", 4000)),
        db_path=server_raw.get("db_path", "data/usage.db"),
    )

    omlx_raw = raw.get("omlx") or {}
    raw_info_overrides = omlx_raw.get("model_info_overrides") or {}
    model_info_overrides = {
        str(k): dict(v) for k, v in raw_info_overrides.items() if isinstance(v, dict)
    }
    omlx = OmlxConfig(
        url=str(omlx_raw.get("url", "http://127.0.0.1:8001")).rstrip("/"),
        api_key=str(omlx_raw.get("api_key", "")),
        active_alias=str(omlx_raw.get("active_alias", "local-active")),
        model_prefix=str(omlx_raw.get("model_prefix", "omlx/")),
        heavy_types=list(omlx_raw.get("heavy_types", ["llm", "vlm"])),
        unload_before_swap=bool(omlx_raw.get("unload_before_swap", True)),
        treat_pinned_as_owner_lock=bool(omlx_raw.get("treat_pinned_as_owner_lock", True)),
        model_info_overrides=model_info_overrides,
    )

    pricing_raw = raw.get("pricing") or {}
    overrides: dict[str, ModelPricingOverride] = {}
    for model_id, entry in (pricing_raw.get("model_overrides") or {}).items():
        overrides[str(model_id)] = ModelPricingOverride(
            input_cost_per_1m=float(entry.get("input_cost_per_1m", 0.0)),
            output_cost_per_1m=float(entry.get("output_cost_per_1m", 0.0)),
            cached_input_cost_per_1m=(
                float(entry["cached_input_cost_per_1m"])
                if entry.get("cached_input_cost_per_1m") is not None
                else None
            ),
            label=str(entry.get("label", "")),
        )
    pricing = ReferencePricingConfig(
        reference_label=str(pricing_raw.get("reference_label", "Paid API Equivalent")),
        default_input_cost_per_1m=float(pricing_raw.get("default_input_cost_per_1m", 0.0)),
        default_output_cost_per_1m=float(pricing_raw.get("default_output_cost_per_1m", 0.0)),
        default_cached_input_cost_per_1m=(
            float(pricing_raw["default_cached_input_cost_per_1m"])
            if pricing_raw.get("default_cached_input_cost_per_1m") is not None
            else None
        ),
        model_overrides=overrides,
    )

    api_keys: dict[str, ApiKeyConfig] = {}
    for entry in raw.get("api_keys") or []:
        ak = ApiKeyConfig(
            name=entry["name"],
            key=entry["key"],
            role=entry.get("role", "friend"),
        )
        api_keys[ak.key] = ak

    return AppConfig(
        server=server,
        omlx=omlx,
        pricing=pricing,
        api_keys=api_keys,
    )
