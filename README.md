# bulletPROXY

A lightweight FastAPI reverse proxy and usage dashboard for [oMLX](https://github.com/jundot/omlx), designed for sharing a single Mac with friends without letting them evict your active model.

## Features

- **Owner-Priority Model Lock**
  - **Nothing loaded:** Friends see and can load any heavy local model (`llm` / `vlm`).
  - **Friend loaded a model:** Friends can use it or swap to another (the proxy unloads the previous heavy model first so only one runs at a time).
  - **Owner loaded a model** (or pinned it in oMLX): Friends only see that model (plus `local-active`) and can use it, but cannot swap it out or load more (`503`). The lock clears automatically when the model unloads.
- **Usage, Cache Hits & Savings Tracking**
  - Logs requests, input/output tokens, prefix cache hits (`cached_tokens`), latency, and TTFT to SQLite (`data/usage.db`) for both streaming and non-streaming calls.
  - Configurable per-model reference pricing (input, cached input, output per 1M tokens) to estimate `$` saved vs. paid APIs, editable live from the dashboard.
- **Built-in Dashboard (`/ui`)**
  - Live oMLX RAM & lock controls (`Release Lock`, `Unload`).
  - Overview charts, per-user and per-model breakdowns, filterable request logs, SQLite-backed API key management (1 key per person with rotate/revoke), and per-model pricing editor.

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp config.example.yaml config.yaml
# Edit config.yaml with your oMLX URL and initial owner API key
# Optional: create .env with OMLX_API_KEY=... if your oMLX server requires auth

python run.py
```

## Endpoints

| Path | Description |
| :--- | :--- |
| `/v1/*` | OpenAI-compatible proxy (`chat/completions`, `completions`, `responses`, `messages`, `models`) |
| `/v1/model/info` | LiteLLM-compatible model metadata endpoint |
| `/ui` | Owner web dashboard (sign in with an `owner` key) |
| `/` | Public landing page |
| `/health` | Health check |

## Running in the Background (macOS `launchd`)

1. Copy `com.omlx-proxy.plist.example` to `~/Library/LaunchAgents/com.omlx-proxy.plist` and replace `/path/to/llm_proxy` and `YOUR_USER`.
2. Load the agent:
   ```bash
   launchctl load ~/Library/LaunchAgents/com.omlx-proxy.plist
   ```

## Tests

```bash
.venv/bin/python -m unittest discover -s tests -v
```
