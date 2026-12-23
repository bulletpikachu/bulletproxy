from __future__ import annotations

import json
import unittest

import httpx

from app.config import (
    ApiKeyConfig,
    AppConfig,
    ModelPricingOverride,
    OmlxConfig,
    ReferencePricingConfig,
    ServerConfig,
)
from app.db import UsageDB
from app.main import create_app


class FakeOmlxBackend:
    def __init__(self) -> None:
        self.models = {
            "llama-8b": {
                "id": "llama-8b",
                "model_type": "llm",
                "loaded": False,
                "is_loading": False,
                "pinned": False,
                "max_context_window": 131072,
                "max_tokens": 32768,
            },
            "qwen-32b": {
                "id": "qwen-32b",
                "model_type": "vlm",
                "loaded": False,
                "is_loading": False,
                "pinned": False,
                "max_context_window": 1048576,
                "max_tokens": 32768,
                "reasoning_levels": ["low", "high", "xhigh"],
            },
            "bge-small": {
                "id": "bge-small",
                "model_type": "embedding",
                "loaded": True,
                "is_loading": False,
                "pinned": True,
                "max_context_window": 8192,
            },
        }
        self.unload_calls: list[str] = []
        self.chat_calls: list[dict] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if request.method == "GET" and path == "/v1/models/status":
            loaded_count = sum(1 for m in self.models.values() if m["loaded"])
            return httpx.Response(
                200,
                json={
                    "object": "list",
                    "loaded_count": loaded_count,
                    "model_count": len(self.models),
                    "current_model_memory": loaded_count * 8 * 1024**3,
                    "final_ceiling": 24 * 1024**3,
                    "models": list(self.models.values()),
                },
            )
        if request.method == "POST" and path.startswith("/v1/models/") and path.endswith("/unload"):
            model_id = path[len("/v1/models/") : -len("/unload")]
            self.unload_calls.append(model_id)
            if model_id in self.models:
                self.models[model_id]["loaded"] = False
            return httpx.Response(200, json={"status": "unloaded", "model": model_id})
        if request.method == "POST" and path == "/v1/chat/completions":
            body = json.loads(request.content)
            model_id = body["model"]
            self.chat_calls.append(body)
            if model_id in self.models:
                self.models[model_id]["loaded"] = True
            if body.get("stream"):
                sse = (
                    'data: {"id":"1","choices":[{"delta":{"content":"hi"}}]}\n\n'
                    'data: {"id":"1","choices":[],"usage":{"prompt_tokens":1000,"completion_tokens":500,"total_tokens":1500,"prompt_tokens_details":{"cached_tokens":800}}}\n\n'
                    "data: [DONE]\n\n"
                ).encode("utf-8")
                return httpx.Response(200, content=sse, headers={"content-type": "text/event-stream"})
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-local",
                    "model": model_id,
                    "choices": [{"message": {"role": "assistant", "content": f"hello from {model_id}"}}],
                    "usage": {
                        "prompt_tokens": 2000,
                        "completion_tokens": 1000,
                        "total_tokens": 3000,
                        "cached_tokens": 1500,
                        "prompt_tokens_details": {"cached_tokens": 1500},
                    },
                },
            )
        return httpx.Response(404, json={"error": f"unhandled {request.method} {path}"})


class ProxyTestCase(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.omlx = FakeOmlxBackend()
        self.db = UsageDB(":memory:")

        self.cfg = AppConfig(
            server=ServerConfig(),
            omlx=OmlxConfig(
                url="http://omlx.local",
                active_alias="local-active",
                model_prefix="omlx/",
                model_info_overrides={
                    "qwen-32b": {
                        "max_output_tokens": 262144,
                        "max_tokens": 262144,
                        "default_reasoning_effort": "xhigh",
                    }
                },
            ),
            pricing=ReferencePricingConfig(
                reference_label="vs. Paid API",
                default_input_cost_per_1m=0.0,
                default_output_cost_per_1m=0.0,
                model_overrides={
                    "llama-8b": ModelPricingOverride(
                        input_cost_per_1m=0.50,
                        cached_input_cost_per_1m=0.10,
                        output_cost_per_1m=1.50,
                        label="vs. Small API",
                    )
                },
            ),
            api_keys={
                "sk-owner": ApiKeyConfig(name="Owner", key="sk-owner", role="owner"),
                "sk-friend": ApiKeyConfig(name="Alice", key="sk-friend", role="friend"),
            },
        )

        self.omlx_client = httpx.AsyncClient(
            base_url="http://omlx.local",
            transport=httpx.MockTransport(self.omlx.handler),
        )
        self.app = create_app(
            config=self.cfg,
            db=self.db,
            omlx_client=self.omlx_client,
        )
        self.client = httpx.AsyncClient(
            base_url="http://proxy.local",
            transport=httpx.ASGITransport(app=self.app),
        )

    async def asyncTearDown(self) -> None:
        await self.client.aclose()
        await self.omlx_client.aclose()
        self.db.close()

    async def test_public_info_and_dashboard(self) -> None:
        home = await self.client.get("/")
        self.assertEqual(home.status_code, 200)
        self.assertIn("BULLETSHIMEJI's inference endpoint.", home.text)
        self.assertIn("Contact me for an API key.", home.text)
        self.assertNotIn("loginOverlay", home.text)
        dashboard = await self.client.get("/ui")
        self.assertEqual(dashboard.status_code, 200)
        self.assertIn("loginOverlay", dashboard.text)

    async def test_lock_state_machine(self) -> None:
        owner_hdr = {"Authorization": "Bearer sk-owner"}
        friend_hdr = {"Authorization": "Bearer sk-friend"}

        # 1. Nothing loaded -> friend sees all heavy local models (with omlx/ prefix)
        r = await self.client.get("/v1/models", headers=friend_hdr)
        self.assertEqual(r.status_code, 200)
        self.assertEqual([m["id"] for m in r.json()["data"]], ["omlx/llama-8b", "omlx/qwen-32b"])

        # LiteLLM-compatible /v1/model/info matches and includes metadata + overrides
        r = await self.client.get("/v1/model/info", headers=friend_hdr)
        self.assertEqual(r.status_code, 200)
        info_by_name = {m["model_name"]: m["model_info"] for m in r.json()["data"]}
        self.assertEqual(list(info_by_name.keys()), ["omlx/llama-8b", "omlx/qwen-32b"])
        self.assertEqual(info_by_name["omlx/llama-8b"]["max_input_tokens"], 131072)
        self.assertFalse(info_by_name["omlx/llama-8b"]["supports_vision"])
        self.assertEqual(info_by_name["omlx/qwen-32b"]["max_input_tokens"], 1048576)
        self.assertEqual(info_by_name["omlx/qwen-32b"]["max_output_tokens"], 262144)
        self.assertTrue(info_by_name["omlx/qwen-32b"]["supports_vision"])
        self.assertTrue(info_by_name["omlx/qwen-32b"]["supports_reasoning"])
        self.assertEqual(info_by_name["omlx/qwen-32b"]["reasoning_effort_levels"], ["low", "high", "xhigh"])
        self.assertEqual(info_by_name["omlx/qwen-32b"]["default_reasoning_effort"], "xhigh")

        # Friend loads omlx/llama-8b -> proxy strips prefix
        r = await self.client.post(
            "/v1/chat/completions",
            headers=friend_hdr,
            json={"model": "omlx/llama-8b", "messages": [{"role": "user", "content": "hi"}]},
        )
        self.assertEqual(r.status_code, 200)
        self.assertEqual(self.omlx.chat_calls[-1]["model"], "llama-8b")
        self.assertTrue(self.omlx.models["llama-8b"]["loaded"])

        # 2. Friend loaded -> friend can swap to qwen-32b (unloads llama-8b first)
        r = await self.client.post(
            "/v1/chat/completions",
            headers=friend_hdr,
            json={"model": "qwen-32b", "messages": [{"role": "user", "content": "swap"}]},
        )
        self.assertEqual(r.status_code, 200)
        self.assertIn("llama-8b", self.omlx.unload_calls)
        self.assertFalse(self.omlx.models["llama-8b"]["loaded"])
        self.assertTrue(self.omlx.models["qwen-32b"]["loaded"])

        # 3. Owner loads omlx/llama-8b -> unloads qwen-32b and locks llama-8b
        r = await self.client.post(
            "/v1/chat/completions",
            headers=owner_hdr,
            json={"model": "omlx/llama-8b", "messages": [{"role": "user", "content": "owner work"}]},
        )
        self.assertEqual(r.status_code, 200)
        self.assertIn("qwen-32b", self.omlx.unload_calls)

        # Friend now only sees local-active and omlx/llama-8b
        r = await self.client.get("/v1/models", headers=friend_hdr)
        self.assertEqual([m["id"] for m in r.json()["data"]], ["local-active", "omlx/llama-8b"])

        # Friend CAN use owner's loaded model via local-active
        r = await self.client.post(
            "/v1/chat/completions",
            headers=friend_hdr,
            json={"model": "local-active", "messages": [{"role": "user", "content": "use active"}]},
        )
        self.assertEqual(r.status_code, 200)
        self.assertEqual(self.omlx.chat_calls[-1]["model"], "llama-8b")

        # Friend CANNOT load omlx/qwen-32b while owner lock is active
        r = await self.client.post(
            "/v1/chat/completions",
            headers=friend_hdr,
            json={"model": "omlx/qwen-32b", "messages": [{"role": "user", "content": "steal"}]},
        )
        self.assertEqual(r.status_code, 503)

        # Friend CANNOT manually unload
        r = await self.client.post("/v1/models/llama-8b/unload", headers=friend_hdr)
        self.assertEqual(r.status_code, 403)

        # Simulate oMLX idle unload -> lock clears automatically
        self.omlx.models["llama-8b"]["loaded"] = False
        r = await self.client.get("/v1/models", headers=friend_hdr)
        self.assertEqual([m["id"] for m in r.json()["data"]], ["omlx/llama-8b", "omlx/qwen-32b"])

        # Simulate model pinned directly in oMLX UI (`pinned: True`) -> treated as owner lock
        self.omlx.models["qwen-32b"]["loaded"] = True
        self.omlx.models["qwen-32b"]["pinned"] = True
        r = await self.client.get("/v1/model/info", headers=friend_hdr)
        info_by_name = {m["model_name"]: m["model_info"] for m in r.json()["data"]}
        self.assertEqual(list(info_by_name.keys()), ["local-active", "omlx/qwen-32b"])
        self.assertEqual(info_by_name["local-active"]["max_output_tokens"], 262144)
        self.assertTrue(info_by_name["local-active"]["supports_vision"])

    async def test_cost_saved_streaming_and_dashboard(self) -> None:
        owner_hdr = {"Authorization": "Bearer sk-owner"}
        friend_hdr = {"Authorization": "Bearer sk-friend"}

        # Streaming call to llama-8b (override: $0.50 in, $0.10 cached in, $1.50 out per 1M)
        # 1000 prompt (800 cached + 200 uncached), 500 out:
        # (200/1e6)*0.50 + (800/1e6)*0.10 + (500/1e6)*1.50 = 0.0001 + 0.00008 + 0.00075 = 0.00093
        r = await self.client.post(
            "/v1/chat/completions",
            headers=friend_hdr,
            json={"model": "omlx/llama-8b", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
        )
        self.assertEqual(r.status_code, 200)
        self.assertEqual(self.omlx.chat_calls[-1]["stream_options"], {"include_usage": True})

        # Non-streaming call to qwen-32b (default 0/0 -> $0.00 saved, 1500 cached tokens tracked)
        r = await self.client.post(
            "/v1/chat/completions",
            headers=owner_hdr,
            json={"model": "omlx/qwen-32b", "messages": [{"role": "user", "content": "hi 2"}]},
        )
        self.assertEqual(r.status_code, 200)

        # Dashboard API requires owner key
        r = await self.client.get("/dashboard/api/summary", headers=friend_hdr)
        self.assertEqual(r.status_code, 403)

        r = await self.client.get("/dashboard/api/summary?range=24h", headers=owner_hdr)
        self.assertEqual(r.status_code, 200)
        summary = r.json()
        self.assertAlmostEqual(summary["totals"]["total_saved_usd"], 0.00093, places=6)
        self.assertEqual(summary["totals"]["total_tokens"], 4500)
        self.assertEqual(summary["totals"]["cached_tokens"], 2300)

        r = await self.client.get("/dashboard/api/logs", headers=owner_hdr)
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["total"], 2)
        logs = r.json()["logs"]
        self.assertEqual(logs[0]["cached_tokens"], 1500)
        self.assertEqual(logs[0]["saved_usd"], 0.0)
        self.assertEqual(logs[1]["cached_tokens"], 800)

    async def test_key_management_one_per_person_and_stats(self) -> None:
        owner_hdr = {"Authorization": "Bearer sk-owner"}
        friend_hdr = {"Authorization": "Bearer sk-friend"}

        # Friends cannot access key management endpoints
        r = await self.client.get("/dashboard/api/keys", headers=friend_hdr)
        self.assertEqual(r.status_code, 403)
        r = await self.client.post("/dashboard/api/keys", headers=friend_hdr, json={"name": "Eve"})
        self.assertEqual(r.status_code, 403)

        # Create a key for Bob
        r = await self.client.post(
            "/dashboard/api/keys",
            headers=owner_hdr,
            json={"name": "Bob", "role": "friend"},
        )
        self.assertEqual(r.status_code, 201)
        bob = r.json()
        self.assertTrue(bob["key"].startswith("sk-friend-"))
        bob_id = bob["id"]
        bob_key = bob["key"]

        # Duplicate person name (case-insensitive) is blocked -> 409 Conflict
        r = await self.client.post(
            "/dashboard/api/keys",
            headers=owner_hdr,
            json={"name": "bob", "role": "friend"},
        )
        self.assertEqual(r.status_code, 409)

        # Bob's generated key works immediately for inference
        r = await self.client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {bob_key}"},
            json={"model": "omlx/llama-8b", "messages": [{"role": "user", "content": "hi from bob"}]},
        )
        self.assertEqual(r.status_code, 200)

        # Rotate Bob's key -> old key stops working, new key works & stats stay intact
        r = await self.client.post(f"/dashboard/api/keys/{bob_id}/rotate", headers=owner_hdr)
        self.assertEqual(r.status_code, 200)
        new_bob_key = r.json()["key"]
        self.assertNotEqual(new_bob_key, bob_key)

        r = await self.client.get("/v1/models", headers={"Authorization": f"Bearer {bob_key}"})
        self.assertEqual(r.status_code, 401)

        r = await self.client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {new_bob_key}"},
            json={"model": "omlx/llama-8b", "messages": [{"role": "user", "content": "after rotate"}]},
        )
        self.assertEqual(r.status_code, 200)

        # Per-key stats aggregate both requests under Bob's single key record
        r = await self.client.get("/dashboard/api/keys?range=24h", headers=owner_hdr)
        self.assertEqual(r.status_code, 200)
        keys_by_name = {k["name"]: k for k in r.json()["keys"]}
        self.assertNotIn("key", keys_by_name["Bob"])  # list endpoint never leaks secrets
        self.assertEqual(keys_by_name["Bob"]["requests"], 2)
        self.assertEqual(keys_by_name["Bob"]["total_tokens"], 6000)
        self.assertEqual(keys_by_name["Bob"]["cached_tokens"], 3000)
        # 2 calls * ((500/1e6)*0.50 + (1500/1e6)*0.10 + (1000/1e6)*1.50) = 2 * 0.0019 = 0.0038
        self.assertAlmostEqual(keys_by_name["Bob"]["saved_usd"], 0.0038, places=6)

        # Cannot delete current / last owner key
        owner_id = keys_by_name["Owner"]["id"]
        r = await self.client.delete(f"/dashboard/api/keys/{owner_id}", headers=owner_hdr)
        self.assertEqual(r.status_code, 400)

        # Delete Bob's key -> immediately revoked
        r = await self.client.delete(f"/dashboard/api/keys/{bob_id}", headers=owner_hdr)
        self.assertEqual(r.status_code, 200)
        r = await self.client.get("/v1/models", headers={"Authorization": f"Bearer {new_bob_key}"})
        self.assertEqual(r.status_code, 401)

        # Deleting frees up Bob's slot so a new key for Bob can be issued if needed
        r = await self.client.post(
            "/dashboard/api/keys",
            headers=owner_hdr,
            json={"name": "Bob", "role": "friend"},
        )
        self.assertEqual(r.status_code, 201)

    async def test_pricing_management_and_recalculate(self) -> None:
        owner_hdr = {"Authorization": "Bearer sk-owner"}
        friend_hdr = {"Authorization": "Bearer sk-friend"}

        # Friends cannot access pricing endpoints
        r = await self.client.get("/dashboard/api/pricing", headers=friend_hdr)
        self.assertEqual(r.status_code, 403)

        # Call qwen-32b while it has default 0/0 pricing -> saved_usd == 0.0
        r = await self.client.post(
            "/v1/chat/completions",
            headers=owner_hdr,
            json={"model": "omlx/qwen-32b", "messages": [{"role": "user", "content": "test"}]},
        )
        self.assertEqual(r.status_code, 200)
        summary = (await self.client.get("/dashboard/api/summary?range=24h", headers=owner_hdr)).json()
        self.assertEqual(summary["totals"]["total_saved_usd"], 0.0)

        # GET /dashboard/api/pricing lists discovered oMLX models
        r = await self.client.get("/dashboard/api/pricing", headers=owner_hdr)
        self.assertEqual(r.status_code, 200)
        models_by_id = {m["model"]: m for m in r.json()["models"]}
        self.assertIn("qwen-32b", models_by_id)
        self.assertFalse(models_by_id["qwen-32b"]["has_override"])

        # Set custom pricing for qwen-32b (with recalculate=True)
        # 2000 prompt (1500 cached + 500 uncached), 1000 completion:
        # (500/1e6)*2.00 + (1500/1e6)*0.20 + (1000/1e6)*8.00 = 0.001 + 0.0003 + 0.008 = 0.0093
        r = await self.client.put(
            "/dashboard/api/pricing/models/omlx/qwen-32b",
            headers=owner_hdr,
            json={
                "label": "vs. Frontier",
                "input_cost_per_1m": 2.00,
                "cached_input_cost_per_1m": 0.20,
                "output_cost_per_1m": 8.00,
                "recalculate": True,
            },
        )
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["model"], "qwen-32b")
        self.assertEqual(r.json()["recalculated_rows"], 1)

        # Summary immediately reflects recalculated savings
        summary = (await self.client.get("/dashboard/api/summary?range=24h", headers=owner_hdr)).json()
        self.assertAlmostEqual(summary["totals"]["total_saved_usd"], 0.0093, places=6)

        # Reset qwen-32b back to default (0/0) with recalculate=True -> back to $0.00
        r = await self.client.delete(
            "/dashboard/api/pricing/models/qwen-32b?recalculate=true",
            headers=owner_hdr,
        )
        self.assertEqual(r.status_code, 200)
        summary = (await self.client.get("/dashboard/api/summary?range=24h", headers=owner_hdr)).json()
        self.assertEqual(summary["totals"]["total_saved_usd"], 0.0)


if __name__ == "__main__":
    unittest.main()
