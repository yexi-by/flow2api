import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock

from src.core.account_tiers import (
    PAYGATE_TIER_NOT_PAID,
    PAYGATE_TIER_ONE,
    PAYGATE_TIER_TWO,
    get_required_paygate_tier_for_model,
    normalize_user_paygate_tier,
    supports_model_for_tier,
)
from src.services.flow_client import FlowClient


PROJECT_ID = "01234567-89ab-cdef-0123-456789abcdef"
MEDIA_ID = "11234567-89ab-cdef-0123-456789abcdef"


class FlowClientImageGenerationArgumentTests(unittest.TestCase):
    def setUp(self):
        self.client = FlowClient(proxy_manager=None)

    def test_reference_images_use_media_envelope(self):
        argument = self.client._build_frontend_image_generation_argument(
            project_id=PROJECT_ID,
            prompt="换成针织开衫",
            model_name="BELUGA",
            aspect_ratio="IMAGE_ASPECT_RATIO_LANDSCAPE",
            recaptcha_token="recaptcha-token",
            session_id="session-id",
            image_inputs=[{"name": MEDIA_ID}],
        )

        request = argument[1][0]
        # the reference slot is a 5-field envelope, not [1, mediaId]
        self.assertEqual(request[2], [[MEDIA_ID, None, None, None, 1]])
        # slot 9 stays null; a serialized settings blob here is rejected
        self.assertIsNone(request[9])
        self.assertEqual(request[8], [[["换成针织开衫"]]])

    def test_text_only_generation_omits_reference_slot(self):
        argument = self.client._build_frontend_image_generation_argument(
            project_id=PROJECT_ID,
            prompt="一只红苹果",
            model_name="BELUGA",
            aspect_ratio="IMAGE_ASPECT_RATIO_LANDSCAPE",
            recaptcha_token="recaptcha-token",
            session_id="session-id",
        )

        request = argument[1][0]
        self.assertIsNone(request[2])
        self.assertIsNone(request[9])

    def test_image_requests_follow_frontend_slot_layout(self):
        for model_name in ("BELUGA", "HARBOR_SEAL", "GEM_PIX_2"):
            for image_inputs in (
                None,
                [],
                [{"name": MEDIA_ID}],
                [{"mediaId": MEDIA_ID}],
                [{"name": MEDIA_ID}, {"mediaId": "second-reference"}],
            ):
                with self.subTest(model=model_name, references=bool(image_inputs)):
                    argument = self.client._build_frontend_image_generation_argument(
                        project_id=PROJECT_ID,
                        prompt="an apple",
                        model_name=model_name,
                        aspect_ratio="IMAGE_ASPECT_RATIO_LANDSCAPE",
                        recaptcha_token="recaptcha-token",
                        session_id="session-id",
                        image_inputs=image_inputs,
                    )
                    request = argument[1][0]
                    self.assertEqual(len(request), 15 if image_inputs else 14)
                    self.assertEqual(request[14:], [4] if image_inputs else [])
                    self.assertEqual(request[5], model_name)
                    self.assertEqual(request[9:12], [None, None, None])
                    self.assertEqual(request[12], "session-id")
                    self.assertRegex(request[13], r"^[0-9A-F-]{36}$")
                    self.assertEqual(argument[4], ["session-id"])

    def test_empty_reference_ids_keep_text_only_layout(self):
        for image_inputs in (
            [{}],
            [{"name": " "}],
            [{"mediaId": None}, None],
        ):
            with self.subTest(image_inputs=image_inputs):
                argument = self.client._build_frontend_image_generation_argument(
                    project_id=PROJECT_ID,
                    prompt="an apple",
                    model_name="BELUGA",
                    aspect_ratio="IMAGE_ASPECT_RATIO_LANDSCAPE",
                    recaptcha_token="recaptcha-token",
                    session_id="session-id",
                    image_inputs=image_inputs,
                )
                request = argument[1][0]
                self.assertIsNone(request[2])
                self.assertEqual(len(request), 14)

    def test_nano_banana_3_thinking_resolution_and_extended_aspect_ratio(self):
        argument = self.client._build_frontend_image_generation_argument(
            project_id=PROJECT_ID,
            prompt="a golden banana",
            model_name="BELUGA_THINKING_MED",
            aspect_ratio="IMAGE_ASPECT_RATIO_ULTRAWIDE",
            recaptcha_token="recaptcha-token",
            session_id="session-id",
            image_resolution="2k",
            thinking_level="medium",
        )
        request = argument[1][0]
        self.assertEqual(request[4], 10)
        self.assertEqual(request[5], "BELUGA_THINKING_MED")
        self.assertEqual(len(request), 18)
        self.assertEqual(request[14], 3)
        self.assertEqual(request[15:17], [None, None])
        self.assertEqual(request[17], 2)

    def test_fourteen_reference_images_with_explicit_thinking_level(self):
        refs = [{"name": f"media-{index}"} for index in range(14)]
        argument = self.client._build_frontend_image_generation_argument(
            project_id=PROJECT_ID,
            prompt="combine all 14 references",
            model_name="BELUGA_THINKING_MED",
            aspect_ratio="IMAGE_ASPECT_RATIO_SQUARE",
            recaptcha_token="recaptcha-token",
            session_id="session-id",
            image_inputs=refs,
            image_resolution="2k",
            thinking_level="low",
        )
        request = argument[1][0]
        self.assertEqual(len(request[2]), 14)
        self.assertEqual(request[2][0], ["media-0", None, None, None, 1])
        self.assertEqual(request[2][-1], ["media-13", None, None, None, 1])
        # 显式 thinking_level="low" 不应被有参考图时的默认 high(4) 覆盖
        self.assertEqual(request[14], 2)
        self.assertEqual(request[17], 2)


class FlowCreditsAndPaygateTierTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.client = FlowClient(proxy_manager=None)

    async def test_get_credits_identifies_live_ultra_pro_and_free_payloads(self):
        cases = [
            # 实测 Ultra 账号 nzlxg 响应：[credits=25050, userPaygateTier=2(TWO), sku=3, serviceTier=3(Ultra), ...]
            (
                [25050, 2, 3, 3, None, 25050, [1797694953, 325000000]],
                25050,
                PAYGATE_TIER_TWO,
                "PAYGATE_TIER_TWO",
                3,
            ),
            # 0 积分 Ultra 账号仍应识别为 Ultra（proto3 可能把 0 序列化为 null）
            ([0, 2, 3, 3, None, 0], 0, PAYGATE_TIER_TWO, "PAYGATE_TIER_TWO", 3),
            ([None, 2, 3, 3], 0, PAYGATE_TIER_TWO, "PAYGATE_TIER_TWO", 3),
            # Pro 账号（含购买额外充值包导致积分超过 10000 的情况，显式字段 2 优先）
            ([1000, 1, 2, 2, None, 1000], 1000, PAYGATE_TIER_ONE, "PAYGATE_TIER_ONE", 2),
            ([15000, 1, 2, 2, 14000, 1000], 15000, PAYGATE_TIER_ONE, "PAYGATE_TIER_ONE", 2),
            # Free 账号（有试用积分或 0/null 积分时均不能误判为 Pro，也不应把枚举 3 当积分）
            ([100, 3, 1, 1], 100, PAYGATE_TIER_NOT_PAID, "PAYGATE_TIER_NOT_PAID", 1),
            ([None, 3, None, 1], 0, PAYGATE_TIER_NOT_PAID, "PAYGATE_TIER_NOT_PAID", 1),
            ([0, 5, 0, 1], 0, PAYGATE_TIER_NOT_PAID, "PAYGATE_TIER_ZERO", 1),
        ]
        for payload, expected_credits, expected_tier, expected_raw, expected_service in cases:
            with self.subTest(payload=payload):
                self.client._current_rpc = AsyncMock(return_value=payload)
                result = await self.client.get_credits("unused", google_cookies="SID=a; OSID=b")
                self.assertEqual(result["credits"], expected_credits)
                self.assertEqual(result["userPaygateTier"], expected_tier)
                self.assertEqual(result.get("rawUserPaygateTier"), expected_raw)
                self.assertEqual(result.get("serviceTier"), expected_service)
                self.assertEqual(result["frontendRpc"], "nzlxg")

    def test_parse_nzlxg_service_tier_exotic_enum_and_credit_fallbacks(self):
        # field 2 为 UNSPECIFIED(0)/None 时按 field 4 serviceTier 解析
        self.assertEqual(
            self.client._parse_nzlxg_credits_payload([500, 0, None, 3])["userPaygateTier"],
            PAYGATE_TIER_TWO,
        )
        self.assertEqual(
            self.client._parse_nzlxg_credits_payload([500, None, None, 2])["userPaygateTier"],
            PAYGATE_TIER_ONE,
        )
        self.assertEqual(
            self.client._parse_nzlxg_credits_payload([500, 0, None, 1])["userPaygateTier"],
            PAYGATE_TIER_NOT_PAID,
        )
        # 特殊枚举（EXEMPT / TIER1P5 / GEMNOVA / UNSUBSCRIBED_WITH_CREDITS）
        self.assertEqual(
            self.client._parse_nzlxg_credits_payload([1000, 6])["userPaygateTier"],
            PAYGATE_TIER_TWO,
        )
        self.assertEqual(
            self.client._parse_nzlxg_credits_payload([1000, 8])["userPaygateTier"],
            PAYGATE_TIER_ONE,
        )
        self.assertEqual(
            self.client._parse_nzlxg_credits_payload([1000, 7])["userPaygateTier"],
            PAYGATE_TIER_ONE,
        )
        self.assertEqual(
            self.client._parse_nzlxg_credits_payload([200, 4])["userPaygateTier"],
            PAYGATE_TIER_NOT_PAID,
        )
        # 字符串枚举直出
        self.assertEqual(
            self.client._parse_nzlxg_credits_payload([25050, "PAYGATE_TIER_TWO"])[
                "userPaygateTier"
            ],
            PAYGATE_TIER_TWO,
        )
        # 截断响应无显式 tier 字段时按积分阈值回退
        self.assertEqual(
            self.client._parse_nzlxg_credits_payload([25050])["userPaygateTier"],
            PAYGATE_TIER_TWO,
        )
        self.assertEqual(
            self.client._parse_nzlxg_credits_payload([120])["userPaygateTier"],
            PAYGATE_TIER_ONE,
        )
        self.assertEqual(
            self.client._parse_nzlxg_credits_payload([])["userPaygateTier"],
            PAYGATE_TIER_NOT_PAID,
        )


class FlowUpsampleAndTierPolicyTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.client = FlowClient(proxy_manager=None)

    def test_upsample_resolution_enum_mapping(self):
        self.assertEqual(
            self.client._map_upsample_image_resolution("UPSAMPLE_IMAGE_RESOLUTION_2K"), 1
        )
        self.assertEqual(self.client._map_upsample_image_resolution("2K"), 1)
        self.assertEqual(
            self.client._map_upsample_image_resolution("UPSAMPLE_IMAGE_RESOLUTION_4K"), 2
        )
        self.assertEqual(self.client._map_upsample_image_resolution("4k"), 2)
        self.assertEqual(
            self.client._map_upsample_image_resolution("UPSAMPLE_IMAGE_RESOLUTION_E"), 3
        )
        self.assertEqual(
            self.client._map_upsample_image_resolution("upsample_image_resolution_e"), 3
        )
        self.assertEqual(self.client._map_upsample_image_resolution("UPSAMPLER_E"), 3)
        self.assertEqual(
            self.client._map_upsample_image_resolution("UPSAMPLE_IMAGE_RESOLUTION_8K"), 3
        )
        self.assertEqual(self.client._map_upsample_image_resolution("8k"), 3)

    async def test_upsample_image_sends_resolution_3_for_upsampler_e_and_8k(self):
        self.client._get_recaptcha_token = AsyncMock(return_value=("captcha-token", None))
        self.client._notify_browser_captcha_request_finished = AsyncMock()
        self.client._get_runtime_config = lambda: SimpleNamespace(upsample_timeout=180)
        self.client._current_rpc = AsyncMock(
            return_value=[["https://flow-content.google/image/upsampled-8k"]]
        )

        for target, expected_enum in (
            ("UPSAMPLE_IMAGE_RESOLUTION_E", 3),
            ("8K", 3),
            ("UPSAMPLE_IMAGE_RESOLUTION_4K", 2),
            ("UPSAMPLE_IMAGE_RESOLUTION_2K", 1),
        ):
            with self.subTest(target=target):
                self.client._current_rpc.reset_mock()
                url = await self.client.upsample_image(
                    "access",
                    PROJECT_ID,
                    f"media/{MEDIA_ID}",
                    target_resolution=target,
                    google_cookies="SID=a; OSID=b",
                )
                self.assertEqual(url, "https://flow-content.google/image/upsampled-8k")
                rpc_kwargs = self.client._current_rpc.await_args.kwargs
                self.assertEqual(rpc_kwargs["rpc_id"], "SPrCad")
                self.assertEqual(rpc_kwargs["argument"][0], MEDIA_ID)
                self.assertEqual(rpc_kwargs["argument"][1], expected_enum)

    async def test_generate_image_forwards_image_resolution_and_thinking_level(self):
        self.client._frontend_cookie = AsyncMock(return_value="SID=a; OSID=b")
        self.client._resolve_flow_frontend_cookie_storage = AsyncMock(
            return_value="SID=a; OSID=b"
        )
        self.client._get_runtime_config = lambda: SimpleNamespace(
            flow_max_retries=1,
            flow_image_request_timeout=90,
        )
        self.client._get_recaptcha_token = AsyncMock(return_value=("captcha-token", None))
        self.client._notify_browser_captcha_request_finished = AsyncMock()
        self.client._current_rpc = AsyncMock(
            return_value=[[[MEDIA_ID, "https://flow-content.google/image/nb3"]]]
        )

        result, _session_id, _trace = await self.client.generate_image(
            at="access",
            project_id=PROJECT_ID,
            prompt="a golden banana",
            model_name="BELUGA_THINKING_MED",
            aspect_ratio="IMAGE_ASPECT_RATIO_ULTRAWIDE",
            google_cookies="SID=a; OSID=b",
            image_resolution="2k",
            thinking_level="high",
        )
        self.assertEqual(result["media"][0]["name"], MEDIA_ID)
        rpc_kwargs = self.client._current_rpc.await_args.kwargs
        self.assertEqual(rpc_kwargs["rpc_id"], "ogiZ0b")
        request = rpc_kwargs["argument"][1][0]
        self.assertEqual(request[4], 10)
        self.assertEqual(request[14], 4)  # high
        self.assertEqual(request[17], 2)  # 2k

    def test_account_tier_rules_for_8k_4k_2k_and_ultrawide(self):
        # 8K / 4K / _ultra 均需 Ultra (PAYGATE_TIER_TWO)
        for model in (
            "nano-banana-3-square-8k",
            "nano-banana-3-ultrawide-8k",
            "custom_model_8k",
            "nano-banana-3-square-4k",
            "veo_3_1_upsampler_4k",
            "veo_3_1_t2v_fast_ultra",
        ):
            with self.subTest(ultra_model=model):
                self.assertEqual(get_required_paygate_tier_for_model(model), PAYGATE_TIER_TWO)
                self.assertFalse(supports_model_for_tier(model, PAYGATE_TIER_ONE))
                self.assertTrue(supports_model_for_tier(model, PAYGATE_TIER_TWO))

        # 2K / 1080p / nano-banana-3（含 ultrawide 21:9！）仅需 Pro (PAYGATE_TIER_ONE)
        for model in (
            "nano-banana-3-square",
            "nano-banana-3-ultrawide",
            "nano-banana-3-ultrawide-2k",
            "gemini-3.1-flash-image-square-2k",
            "veo_3_1_upsampler_1080p",
        ):
            with self.subTest(pro_model=model):
                self.assertEqual(get_required_paygate_tier_for_model(model), PAYGATE_TIER_ONE)
                self.assertFalse(supports_model_for_tier(model, PAYGATE_TIER_NOT_PAID))
                self.assertTrue(supports_model_for_tier(model, PAYGATE_TIER_ONE))
                self.assertTrue(supports_model_for_tier(model, PAYGATE_TIER_TWO))

        # Free 模型全部等级可用
        self.assertEqual(
            get_required_paygate_tier_for_model("gemini-3.1-flash-image-square"),
            PAYGATE_TIER_NOT_PAID,
        )
        self.assertTrue(
            supports_model_for_tier("gemini-3.1-flash-image-square", PAYGATE_TIER_NOT_PAID)
        )

        # normalize_user_paygate_tier 归一已知枚举与大小写
        self.assertEqual(normalize_user_paygate_tier("paygate_tier_two"), PAYGATE_TIER_TWO)
        self.assertEqual(normalize_user_paygate_tier("PAYGATE_TIER_EXEMPT"), PAYGATE_TIER_TWO)
        self.assertEqual(normalize_user_paygate_tier("PAYGATE_TIER_TIER1P5"), PAYGATE_TIER_ONE)
        self.assertEqual(normalize_user_paygate_tier("PAYGATE_TIER_ZERO"), PAYGATE_TIER_NOT_PAID)
        self.assertEqual(normalize_user_paygate_tier(None), PAYGATE_TIER_NOT_PAID)


if __name__ == "__main__":
    unittest.main()
