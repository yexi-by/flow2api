"""Unit tests for declarative model catalog, 8K upsample, thinking level, and image limits."""

import base64
import json
import types
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
from fastapi import FastAPI

from src.api import routes
from src.core.auth import verify_api_key_flexible
from src.core.model_catalog import (
    DEFAULT_IMAGE_MAX_IMAGES,
    EXTENDED_IMAGE_ASPECTS,
    MODEL_CONFIG as CATALOG_MODEL_CONFIG,
    NANO_BANANA_3_MAX_IMAGES,
    PRIMARY_IMAGE_ASPECTS,
    UPSAMPLE_IMAGE_8K,
)
from src.core.model_resolver import (
    extract_thinking_level,
    normalize_thinking_level,
    resolve_model_name,
)
from src.core.models import (
    ChatCompletionRequest,
    ChatMessage,
    GeminiContent,
    GeminiGenerateContentRequest,
    GeminiPart,
    GenerationConfigParam,
)
from src.services.generation_handler import (
    MODEL_CONFIG as HANDLER_MODEL_CONFIG,
    GenerationHandler,
    _format_image_upsample_label,
)


def _dummy_token(tier: str = "PAYGATE_TIER_TWO"):
    return types.SimpleNamespace(
        id=1,
        email="ultra@example.com",
        at="at-token",
        st="st-token",
        google_cookies="SID=dummy",
        user_paygate_tier=tier,
        image_enabled=True,
        video_enabled=True,
        image_concurrency=-1,
        video_concurrency=-1,
    )


def _make_handler_for_image(
    *,
    token=None,
    image_url: str = "https://flow-content.google/image/base.png",
    media_id: str = "media-1",
    upsample_result: str = "https://flow-content.google/image/upscaled.png",
):
    token = token or _dummy_token()
    token_manager = MagicMock()
    token_manager.ensure_valid_token = AsyncMock(return_value=token)
    token_manager.ensure_project_exists = AsyncMock(return_value="project-1")
    token_manager.record_usage = AsyncMock()
    token_manager.record_success = AsyncMock()
    token_manager.record_error = AsyncMock()

    load_balancer = MagicMock()
    load_balancer.select_token = AsyncMock(return_value=token)
    load_balancer.release_pending = AsyncMock()
    load_balancer.clear_quota_cooldown = MagicMock()

    flow_client = MagicMock()
    flow_client.clear_request_fingerprint = MagicMock()
    flow_client.prefill_remote_browser_pool = AsyncMock()
    flow_client.upload_image = AsyncMock(
        side_effect=[f"uploaded-{i}" for i in range(1, 20)]
    )
    flow_client.generate_image = AsyncMock(
        return_value=(
            {
                "media": [
                    {
                        "name": media_id,
                        "image": {"generatedImage": {"fifeUrl": image_url}},
                    }
                ]
            },
            "session-1",
            {"generation_attempts": [{"launch_queue_ms": 0, "launch_stagger_ms": 0}]},
        )
    )
    flow_client.upsample_image = AsyncMock(return_value=upsample_result)

    handler = GenerationHandler.__new__(GenerationHandler)
    handler.flow_client = flow_client
    handler.token_manager = token_manager
    handler.load_balancer = load_balancer
    handler.db = MagicMock()
    handler.concurrency_manager = MagicMock()
    handler.proxy_manager = MagicMock()
    handler.file_cache = MagicMock()
    handler._log_request = AsyncMock(return_value=1)
    handler._update_request_log_progress = AsyncMock()
    return handler


class ModelCatalogStructureTests(unittest.TestCase):
    def test_generation_handler_reexports_catalog_identically(self):
        self.assertIs(HANDLER_MODEL_CONFIG, CATALOG_MODEL_CONFIG)

    def test_public_catalog_contains_only_active_families(self):
        openai_ids = {item["id"] for item in routes._get_openai_model_catalog()}
        gemini_ids = set(routes._get_gemini_model_catalog().keys())
        self.assertEqual(openai_ids, gemini_ids)

        # Retired Dec 5 families must never appear in public listings.
        for model_id in openai_ids:
            self.assertFalse(model_id.startswith("veo-3.1-fast"), model_id)
            self.assertFalse(model_id.startswith("veo-3.1-quality"), model_id)
            self.assertFalse(model_id.startswith("omni-1.1-flash"), model_id)
            self.assertFalse(model_id.startswith("gemini-3.0-pro-image"), model_id)
            self.assertNotIn("_", model_id)

        # Active families must all be present.
        self.assertIn("nano-banana-3-landscape-8k", openai_ids)
        self.assertIn("gemini-3.1-flash-image-landscape-4k", openai_ids)
        self.assertIn("gemini-3.1-flash-lite-image-square", openai_ids)
        self.assertIn("veo-3.1-lite-8s-landscape", openai_ids)
        self.assertIn("omni-1.2-flash-15s-portrait", openai_ids)

    def test_nano_banana_3_8k_variants_cover_all_14_aspects(self):
        primary_slugs = [slug for slug, _ in PRIMARY_IMAGE_ASPECTS]
        extended_slugs = [slug for slug, _ in EXTENDED_IMAGE_ASPECTS]

        for slug in primary_slugs:
            cfg = CATALOG_MODEL_CONFIG[f"nano-banana-3-{slug}-8k"]
            self.assertTrue(cfg["listed"])
            self.assertEqual(cfg["upsample"], UPSAMPLE_IMAGE_8K)
            self.assertEqual(cfg["image_resolution"], "1k")
            self.assertEqual(cfg["thinking_level"], "medium")
            self.assertEqual(cfg["max_images"], NANO_BANANA_3_MAX_IMAGES)

        for slug in extended_slugs:
            cfg = CATALOG_MODEL_CONFIG[f"nano-banana-3-{slug}-8k"]
            self.assertFalse(cfg["listed"])
            self.assertEqual(cfg["upsample"], UPSAMPLE_IMAGE_8K)
            self.assertEqual(cfg["max_images"], NANO_BANANA_3_MAX_IMAGES)

    def test_image_reference_limits_by_family(self):
        self.assertEqual(
            CATALOG_MODEL_CONFIG["nano-banana-3-square"]["max_images"],
            NANO_BANANA_3_MAX_IMAGES,
        )
        self.assertEqual(
            CATALOG_MODEL_CONFIG["gemini-3.1-flash-image-square"]["max_images"],
            DEFAULT_IMAGE_MAX_IMAGES,
        )
        self.assertEqual(
            CATALOG_MODEL_CONFIG["gemini-3.1-flash-lite-image-square"]["max_images"],
            DEFAULT_IMAGE_MAX_IMAGES,
        )


class ModelResolverAndThinkingTests(unittest.TestCase):
    def test_resolve_8k_for_nano_banana_3_and_ignore_for_other_models(self):
        for size_token in ("8k", "8K"):
            req = ChatCompletionRequest(
                model="nano-banana-3",
                messages=[ChatMessage(role="user", content="draw")],
                aspectRatio="21:9",
                imageSize=size_token,
            )
            self.assertEqual(
                resolve_model_name(
                    "nano-banana-3", request=req, model_config=CATALOG_MODEL_CONFIG
                ),
                "nano-banana-3-ultrawide-8k",
            )

        req_square = routes.ImageGenerationRequest(
            model="nano-banana-3",
            prompt="draw",
            size="1024x1024",
            quality="8k",
        )
        self.assertEqual(
            resolve_model_name(
                "nano-banana-3", request=req_square, model_config=CATALOG_MODEL_CONFIG
            ),
            "nano-banana-3-square-8k",
        )

        # BELUGA does not support 8k -> gracefully ignores 8k and keeps base size.
        req_beluga = ChatCompletionRequest(
            model="gemini-3.1-flash-image",
            messages=[ChatMessage(role="user", content="draw")],
            aspectRatio="1:1",
            imageSize="8k",
        )
        self.assertEqual(
            resolve_model_name(
                "gemini-3.1-flash-image",
                request=req_beluga,
                model_config=CATALOG_MODEL_CONFIG,
            ),
            "gemini-3.1-flash-image-square",
        )

    def test_normalize_thinking_level_aliases_and_defaults(self):
        self.assertEqual(normalize_thinking_level("MINIMAL"), "minimal")
        self.assertEqual(normalize_thinking_level("min"), "minimal")
        self.assertEqual(normalize_thinking_level("none"), "minimal")
        self.assertEqual(normalize_thinking_level(" Low "), "low")
        self.assertEqual(normalize_thinking_level("med"), "medium")
        self.assertEqual(normalize_thinking_level("MEDIUM"), "medium")
        self.assertEqual(normalize_thinking_level("HIGH"), "high")
        self.assertIsNone(normalize_thinking_level(None))
        self.assertIsNone(normalize_thinking_level(""))
        self.assertIsNone(normalize_thinking_level("default"))
        self.assertIsNone(normalize_thinking_level("auto"))
        self.assertIsNone(normalize_thinking_level("unsupported"))

    def test_extract_thinking_level_priority(self):
        # 1. thinking_level beats thinkingLevel, generationConfig, and reasoning_effort
        req1 = ChatCompletionRequest(
            model="nano-banana-3",
            messages=[ChatMessage(role="user", content="hi")],
            thinking_level="high",
            thinkingLevel="low",
            generationConfig=GenerationConfigParam(
                thinkingConfig={"thinkingLevel": "MINIMAL"}
            ),
            reasoning_effort="low",
        )
        self.assertEqual(extract_thinking_level(req1), "high")

        # 2. generationConfig.thinkingConfig.thinkingLevel beats reasoning_effort
        req2 = ChatCompletionRequest(
            model="nano-banana-3",
            messages=[ChatMessage(role="user", content="hi")],
            thinking_level="",
            generationConfig=GenerationConfigParam(
                thinkingConfig={"thinkingLevel": "MINIMAL"}
            ),
            reasoning_effort="high",
        )
        self.assertEqual(extract_thinking_level(req2), "minimal")

        # 3. OpenAI reasoning_effort and reasoning.effort work when explicit fields omitted
        req3 = ChatCompletionRequest(
            model="nano-banana-3",
            messages=[ChatMessage(role="user", content="hi")],
            reasoning_effort="LOW",
        )
        self.assertEqual(extract_thinking_level(req3), "low")

        req4 = ChatCompletionRequest(
            model="nano-banana-3",
            messages=[ChatMessage(role="user", content="hi")],
            reasoning={"effort": "high"},
        )
        self.assertEqual(extract_thinking_level(req4), "high")

        # 4. extra_body passthrough works
        req5 = ChatCompletionRequest(
            model="nano-banana-3",
            messages=[ChatMessage(role="user", content="hi")],
            extra_body={"thinkingLevel": "high"},
        )
        self.assertEqual(extract_thinking_level(req5), "high")

        # 5. Gemini request extracts generationConfig.thinkingConfig.thinkingLevel
        gemini_req = GeminiGenerateContentRequest(
            contents=[GeminiContent(role="user", parts=[GeminiPart(text="cat")])],
            generationConfig=GenerationConfigParam(
                thinkingConfig={"thinkingLevel": "HIGH"}
            ),
        )
        self.assertEqual(extract_thinking_level(gemini_req), "high")

    def test_format_image_upsample_label(self):
        self.assertEqual(_format_image_upsample_label("UPSAMPLE_IMAGE_RESOLUTION_2K"), "2K")
        self.assertEqual(_format_image_upsample_label("UPSAMPLE_IMAGE_RESOLUTION_4K"), "4K")
        self.assertEqual(_format_image_upsample_label("UPSAMPLE_IMAGE_RESOLUTION_E"), "8K")
        self.assertEqual(_format_image_upsample_label("8k"), "8K")


class GenerationHandlerThinking8KAndLimitsTests(unittest.IsolatedAsyncioTestCase):
    async def test_thinking_level_override_and_default_passthrough(self):
        handler = _make_handler_for_image()
        with patch("src.services.generation_handler.record_generation_result"):
            chunks = [
                chunk
                async for chunk in handler.handle_generation(
                    model="nano-banana-3-square",
                    prompt="a futuristic skyline",
                    thinking_level="high",
                )
            ]
        self.assertNotIn("error", json.loads(chunks[-1]))
        call_kwargs = handler.flow_client.generate_image.await_args.kwargs
        self.assertEqual(call_kwargs["thinking_level"], "high")
        self.assertEqual(call_kwargs["image_resolution"], "1k")

        # Default thinking_level when not overridden remains "medium".
        handler_default = _make_handler_for_image()
        with patch("src.services.generation_handler.record_generation_result"):
            chunks = [
                chunk
                async for chunk in handler_default.handle_generation(
                    model="nano-banana-3-square",
                    prompt="a calm lake",
                )
            ]
        self.assertNotIn("error", json.loads(chunks[-1]))
        self.assertEqual(
            handler_default.flow_client.generate_image.await_args.kwargs["thinking_level"],
            "medium",
        )

    async def test_nano_banana_3_8k_invokes_upsampler_e_with_8k_label(self):
        handler = _make_handler_for_image(
            token=_dummy_token("PAYGATE_TIER_TWO"),
            upsample_result="https://flow-content.google/image/8k-result.png",
        )
        with patch("src.services.generation_handler.record_generation_result"):
            chunks = [
                chunk
                async for chunk in handler.handle_generation(
                    model="nano-banana-3-square-8k",
                    prompt="ultra detailed mountain",
                    stream=True,
                )
            ]

        upsample_kwargs = handler.flow_client.upsample_image.await_args.kwargs
        self.assertEqual(upsample_kwargs["target_resolution"], UPSAMPLE_IMAGE_8K)
        combined = "".join(chunks)
        self.assertIn("8K", combined)
        self.assertIn("https://flow-content.google/image/8k-result.png", combined)

        # Pro (PAYGATE_TIER_ONE) must be blocked with 403 for 8K Ultra upscaling.
        pro_handler = _make_handler_for_image(token=_dummy_token("PAYGATE_TIER_ONE"))
        with patch("src.services.generation_handler.record_generation_result"):
            pro_chunks = [
                chunk
                async for chunk in pro_handler.handle_generation(
                    model="nano-banana-3-square-8k",
                    prompt="ultra detailed mountain",
                )
            ]
        pro_error = json.loads(pro_chunks[-1])
        self.assertEqual(pro_error["error"]["status_code"], 403)
        pro_handler.flow_client.generate_image.assert_not_awaited()

    async def test_nano_banana_3_accepts_14_reference_images_and_rejects_15(self):
        handler = _make_handler_for_image()
        fourteen_images = [b"\x89PNG\r\n\x1a\n" + bytes([i]) for i in range(14)]
        with patch("src.services.generation_handler.record_generation_result"):
            chunks = [
                chunk
                async for chunk in handler.handle_generation(
                    model="nano-banana-3-landscape",
                    prompt="combine all references",
                    images=fourteen_images,
                )
            ]
        self.assertNotIn("error", json.loads(chunks[-1]))
        self.assertEqual(handler.flow_client.upload_image.await_count, 14)
        self.assertEqual(
            len(handler.flow_client.generate_image.await_args.kwargs["image_inputs"]),
            14,
        )

        # 15 images rejected cleanly with 400 before touching tokens.
        handler_reject = _make_handler_for_image()
        with patch("src.services.generation_handler.record_generation_result"):
            chunks = [
                chunk
                async for chunk in handler_reject.handle_generation(
                    model="nano-banana-3-landscape",
                    prompt="too many references",
                    images=fourteen_images + [b"extra"],
                )
            ]
        error_payload = json.loads(chunks[-1])
        self.assertEqual(error_payload["error"]["status_code"], 400)
        self.assertIn("14", error_payload["error"]["message"])
        handler_reject.load_balancer.select_token.assert_not_awaited()
        handler_reject.token_manager.record_error.assert_not_awaited()

    async def test_nano_banana_2_1_rejects_11_reference_images(self):
        handler = _make_handler_for_image()
        eleven_images = [b"img"] * 11
        with patch("src.services.generation_handler.record_generation_result"):
            chunks = [
                chunk
                async for chunk in handler.handle_generation(
                    model="gemini-3.1-flash-image-square",
                    prompt="too many",
                    images=eleven_images,
                )
            ]
        error_payload = json.loads(chunks[-1])
        self.assertEqual(error_payload["error"]["status_code"], 400)
        self.assertIn("10", error_payload["error"]["message"])


class RouteThinkingAndImagesEndpointTests(unittest.IsolatedAsyncioTestCase):
    def _build_app(self, fake_handler):
        app = FastAPI()
        app.include_router(routes.router)
        app.dependency_overrides[verify_api_key_flexible] = lambda: "test-key"
        routes.set_generation_handler(fake_handler)
        return app

    async def test_chat_completions_images_generations_and_gemini_forward_thinking_level(self):
        captured_calls = []

        class FakeHandler:
            async def handle_generation(self, **kwargs):
                captured_calls.append(kwargs)
                yield json.dumps(
                    {
                        "id": "chatcmpl-1",
                        "object": "chat.completion",
                        "created": 1,
                        "model": "flow2api",
                        "choices": [
                            {
                                "index": 0,
                                "message": {
                                    "role": "assistant",
                                    "content": "![Generated Image](https://example.com/out.png)",
                                },
                                "finish_reason": "stop",
                            }
                        ],
                    }
                )

        previous_handler = routes.generation_handler
        app = self._build_app(FakeHandler())
        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://localhost"
            ) as client:
                # 1. OpenAI /v1/chat/completions with aspectRatio, imageSize, thinking_level
                r1 = await client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "nano-banana-3",
                        "messages": [{"role": "user", "content": "sunset"}],
                        "aspectRatio": "21:9",
                        "imageSize": "2k",
                        "thinking_level": "high",
                    },
                )
                self.assertEqual(r1.status_code, 200)

                # 2. OpenAI /v1/images/generations with size, quality=8k, reasoning_effort=low
                r2 = await client.post(
                    "/v1/images/generations",
                    json={
                        "model": "nano-banana-3",
                        "prompt": "crystal castle",
                        "size": "1024x1024",
                        "quality": "8k",
                        "reasoning_effort": "low",
                    },
                )
                self.assertEqual(r2.status_code, 200)
                self.assertEqual(
                    r2.json()["data"], [{"url": "https://example.com/out.png"}]
                )

                # 3. OpenAI /v1/images/generations with b64_json response format
                with patch(
                    "src.api.routes.retrieve_image_data",
                    new=AsyncMock(return_value=b"png-bytes"),
                ):
                    r3 = await client.post(
                        "/v1/images/generations",
                        json={
                            "model": "nano-banana-3-square",
                            "prompt": "pixel cat",
                            "response_format": "b64_json",
                            "thinkingLevel": "minimal",
                        },
                    )
                self.assertEqual(r3.status_code, 200)
                self.assertEqual(
                    r3.json()["data"][0]["b64_json"],
                    base64.b64encode(b"png-bytes").decode("ascii"),
                )

                # 4. Gemini /v1beta/models/{model}:generateContent with thinkingConfig
                with patch(
                    "src.api.routes.retrieve_image_data",
                    new=AsyncMock(return_value=b"\x89PNG\r\n\x1a\n1234"),
                ):
                    r4 = await client.post(
                        "/v1beta/models/nano-banana-3:generateContent",
                        json={
                            "contents": [{"role": "user", "parts": [{"text": "aurora"}]}],
                            "generationConfig": {
                                "imageConfig": {
                                    "aspectRatio": "21:9",
                                    "imageSize": "8K",
                                },
                                "thinkingConfig": {"thinkingLevel": "HIGH"},
                            },
                        },
                    )
                self.assertEqual(r4.status_code, 200)
        finally:
            routes.set_generation_handler(previous_handler)

        self.assertEqual(len(captured_calls), 4)
        self.assertEqual(captured_calls[0]["model"], "nano-banana-3-ultrawide-2k")
        self.assertEqual(captured_calls[0]["thinking_level"], "high")

        self.assertEqual(captured_calls[1]["model"], "nano-banana-3-square-8k")
        self.assertEqual(captured_calls[1]["thinking_level"], "low")

        self.assertEqual(captured_calls[2]["model"], "nano-banana-3-square")
        self.assertEqual(captured_calls[2]["thinking_level"], "minimal")

        self.assertEqual(captured_calls[3]["model"], "nano-banana-3-ultrawide-8k")
        self.assertEqual(captured_calls[3]["thinking_level"], "high")

    async def test_append_history_reference_image_respects_max_images(self):
        messages = [
            ChatMessage(role="user", content="first"),
            ChatMessage(role="assistant", content="![prev](https://example.com/p.png)"),
            ChatMessage(role="user", content="edit"),
        ]
        existing = [b"img"] * NANO_BANANA_3_MAX_IMAGES
        with patch(
            "src.api.routes.retrieve_image_data",
            new=AsyncMock(return_value=b"history"),
        ) as mock_retrieve:
            result = await routes._append_openai_reference_images(
                "nano-banana-3-square", messages, list(existing)
            )
        self.assertEqual(len(result), NANO_BANANA_3_MAX_IMAGES)
        mock_retrieve.assert_not_awaited()


if __name__ == "__main__":
    unittest.main()
