"""Model name resolver - converts simplified model names + generationConfig params to internal MODEL_CONFIG keys.

When upstream services (e.g. New API) send requests with a generic model name
along with generationConfig containing aspectRatio / imageSize, this module
resolves them to the specific internal model name used by flow2api.

Example:
    model = "gemini-3.0-pro-image"
    generationConfig.imageConfig.aspectRatio = "16:9"
    generationConfig.imageConfig.imageSize = "2k"
    → resolved to "gemini-3.0-pro-image-landscape-2k"
"""

import re
from io import BytesIO
from typing import Optional, Dict, Any, Tuple
from ..core.logger import debug_logger

# ──────────────────────────────────────────────
# 简化模型名 → 基础模型名前缀 的映射
# ──────────────────────────────────────────────
IMAGE_BASE_MODELS = {
    # Nano Banana 3 (BELUGA_THINKING_MED / paper_volcano)
    "nano-banana-3": "nano-banana-3",
    "nano-banana-3-image": "nano-banana-3",
    "gemini-nano-banana-3": "nano-banana-3",
    # Gemini 3.0 Pro (GEM_PIX_2)
    "gemini-3.0-pro-image": "gemini-3.0-pro-image",
    # Nano Banana 2.1, with the existing Gemini 3.1 alias retained.
    "gemini-3.1-flash-image": "gemini-3.1-flash-image",
    "gemini-3.1-flash-lite-image": "gemini-3.1-flash-lite-image",
}

# ──────────────────────────────────────────────
# aspectRatio 转换映射
# 支持 Gemini 原生格式 ("16:9") 和内部格式 ("landscape")
# ──────────────────────────────────────────────
ASPECT_RATIO_MAP = {
    # Gemini / Flow 标准 ratio 格式
    "16:9": "landscape",
    "9:16": "portrait",
    "1:1": "square",
    "4:3": "four-three",
    "3:4": "three-four",
    "3:2": "three-two",
    "2:3": "two-three",
    "5:4": "five-four",
    "4:5": "four-five",
    "21:9": "ultrawide",
    "4:1": "four-one",
    "1:4": "one-four",
    "8:1": "eight-one",
    "1:8": "one-eight",
    # 英文名直接映射
    "landscape": "landscape",
    "portrait": "portrait",
    "square": "square",
    "four-three": "four-three",
    "three-four": "three-four",
    "four_three": "four-three",
    "three_four": "three-four",
    "three-two": "three-two",
    "three_two": "three-two",
    "two-three": "two-three",
    "two_three": "two-three",
    "five-four": "five-four",
    "five_four": "five-four",
    "four-five": "four-five",
    "four_five": "four-five",
    "ultrawide": "ultrawide",
    "four-one": "four-one",
    "four_one": "four-one",
    "one-four": "one-four",
    "one_four": "one-four",
    "eight-one": "eight-one",
    "eight_one": "eight-one",
    "one-eight": "one-eight",
    "one_eight": "one-eight",
    # 大写形式
    "LANDSCAPE": "landscape",
    "PORTRAIT": "portrait",
    "SQUARE": "square",
    "ULTRAWIDE": "ultrawide",
}

ALL_FLOW_IMAGE_ASPECTS = [
    "landscape",
    "portrait",
    "square",
    "four-three",
    "three-four",
    "three-two",
    "two-three",
    "five-four",
    "four-five",
    "ultrawide",
    "four-one",
    "one-four",
    "eight-one",
    "one-eight",
]

# 每个基础模型支持的 aspectRatio 列表
# 如果请求的 ratio 不在支持列表中，降级到默认值
MODEL_SUPPORTED_ASPECTS = {
    "nano-banana-3": list(ALL_FLOW_IMAGE_ASPECTS),
    "gemini-3.0-pro-image": [
        "landscape",
        "portrait",
        "square",
        "four-three",
        "three-four",
    ],
    "gemini-3.1-flash-image": list(ALL_FLOW_IMAGE_ASPECTS),
    "gemini-3.1-flash-lite-image": [
        "landscape", "portrait", "square", "four-three", "three-four",
    ],
}

# 每个基础模型支持的 imageSize（分辨率）列表
MODEL_SUPPORTED_SIZES = {
    "nano-banana-3": ["2k", "4k", "8k"],
    "gemini-3.0-pro-image": ["2k", "4k"],
    "gemini-3.1-flash-image": ["2k", "4k"],
    "gemini-3.1-flash-lite-image": ["2k", "4k"],
}

# imageSize 归一化映射
IMAGE_SIZE_MAP = {
    "1k": "1k",
    "1K": "1k",
    "2k": "2k",
    "2K": "2k",
    "4k": "4k",
    "4K": "4k",
    "8k": "8k",
    "8K": "8k",
    "1080p": "1080p",
    "1080P": "1080p",
    "": "",
}

# 思考深度归一化映射（Nano Banana 3）
THINKING_LEVEL_MAP = {
    "minimal": "minimal",
    "min": "minimal",
    "none": "minimal",
    "low": "low",
    "medium": "medium",
    "med": "medium",
    "high": "high",
}
THINKING_LEVEL_DEFAULT_TOKENS = frozenset({"", "default", "auto"})

# 默认 aspectRatio
DEFAULT_ASPECT = "landscape"

OPENAI_IMAGE_SIZE_RE = re.compile(r"^(?P<w>\d{2,5})\s*[xX]\s*(?P<h>\d{2,5})$")

# OpenAI 常见 quality → imageSize 映射
# - 这里的 imageSize 是 flow2api 的“放大档位”，并不等价于 OpenAI 的像素尺寸；
#   但可用作“画质/清晰度”的近似映射。
OPENAI_QUALITY_MAP = {
    "low": None,
    "standard": None,
    "medium": "2k",
    "high": "4k",
    "hd": "4k",
    "ultra": "4k",
}

# 用于把 OpenAI size（如 1024x1792）映射到最接近的 flow2api aspect 选项
ASPECT_RATIO_FLOAT_MAP = {
    "landscape": 16 / 9,
    "portrait": 9 / 16,
    "square": 1.0,
    "four-three": 4 / 3,
    "three-four": 3 / 4,
}


def _aspect_from_dimensions(
    width: int, height: int, *, video_mode: bool = False
) -> Optional[str]:
    if width <= 0 or height <= 0:
        return None

    ratio = width / height
    inferred = min(
        ASPECT_RATIO_FLOAT_MAP.items(),
        key=lambda item: abs(ratio - item[1]),
    )[0]

    if video_mode and inferred not in {"landscape", "portrait"}:
        return "portrait" if height > width else "landscape"
    return inferred


def _infer_aspect_ratio_from_images(
    images: Any,
    *,
    video_mode: bool = False,
) -> Optional[str]:
    if not isinstance(images, (list, tuple)):
        return None

    source_bytes = next(
        (
            bytes(item)
            for item in images
            if isinstance(item, (bytes, bytearray)) and item
        ),
        None,
    )
    if not source_bytes:
        return None

    try:
        from PIL import Image, ImageOps

        with Image.open(BytesIO(source_bytes)) as image:
            normalized = ImageOps.exif_transpose(image)
            width, height = normalized.size
    except Exception as exc:
        debug_logger.log_warning(
            f"[MODEL_RESOLVER] 参考图尺寸解析失败，跳过自动比例跟随: {exc}"
        )
        return None

    inferred = _aspect_from_dimensions(width, height, video_mode=video_mode)
    if inferred:
        debug_logger.log_info(
            f"[MODEL_RESOLVER] 未显式指定 aspectRatio，已按参考图尺寸自动推断: {width}x{height} -> {inferred}"
        )
    return inferred


# ──────────────────────────────────────────────
# 视频模型简化名映射
# ──────────────────────────────────────────────
VIDEO_BASE_MODELS = {
    # T2V models
    "veo_3_1_t2v_fast": {
        "landscape": "veo_3_1_t2v_fast_landscape",
        "portrait": "veo_3_1_t2v_fast_portrait",
    },
    "veo_3_1_t2v_fast_4s": {
        "landscape": "veo_3_1_t2v_fast_4s",
        "portrait": "veo_3_1_t2v_fast_portrait_4s",
    },
    "veo_3_1_t2v_fast_6s": {
        "landscape": "veo_3_1_t2v_fast_6s",
        "portrait": "veo_3_1_t2v_fast_portrait_6s",
    },
    "veo_3_1_t2v_fast_8s": {
        "landscape": "veo_3_1_t2v_fast_8s",
        "portrait": "veo_3_1_t2v_fast_portrait_8s",
    },
    "veo_3_1_t2v_fast_ultra": {
        "landscape": "veo_3_1_t2v_fast_ultra",
        "portrait": "veo_3_1_t2v_fast_portrait_ultra",
    },
    "veo_3_1_t2v_fast_ultra_relaxed": {
        "landscape": "veo_3_1_t2v_fast_ultra_relaxed",
        "portrait": "veo_3_1_t2v_fast_portrait_ultra_relaxed",
    },
    "veo_3_1_t2v": {
        "landscape": "veo_3_1_t2v_landscape",
        "portrait": "veo_3_1_t2v_portrait",
    },
    "veo_3_1_t2v_4s": {
        "landscape": "veo_3_1_t2v_4s",
        "portrait": "veo_3_1_t2v_portrait_4s",
    },
    "veo_3_1_t2v_6s": {
        "landscape": "veo_3_1_t2v_6s",
        "portrait": "veo_3_1_t2v_portrait_6s",
    },
    "veo_3_1_t2v_8s": {
        "landscape": "veo_3_1_t2v_8s",
        "portrait": "veo_3_1_t2v_portrait_8s",
    },
    "veo_3_1_t2v_4s_4k": {
        "landscape": "veo_3_1_t2v_4s_4k",
        "portrait": "veo_3_1_t2v_portrait_4s_4k",
    },
    "veo_3_1_t2v_4s_1080p": {
        "landscape": "veo_3_1_t2v_4s_1080p",
        "portrait": "veo_3_1_t2v_portrait_4s_1080p",
    },
    "veo_3_1_t2v_6s_4k": {
        "landscape": "veo_3_1_t2v_6s_4k",
        "portrait": "veo_3_1_t2v_portrait_6s_4k",
    },
    "veo_3_1_t2v_6s_1080p": {
        "landscape": "veo_3_1_t2v_6s_1080p",
        "portrait": "veo_3_1_t2v_portrait_6s_1080p",
    },
    "veo_3_1_t2v_8s_4k": {
        "landscape": "veo_3_1_t2v_8s_4k",
        "portrait": "veo_3_1_t2v_portrait_8s_4k",
    },
    "veo_3_1_t2v_8s_1080p": {
        "landscape": "veo_3_1_t2v_8s_1080p",
        "portrait": "veo_3_1_t2v_portrait_8s_1080p",
    },
    "veo_3_1_t2v_4k": {
        "landscape": "veo_3_1_t2v_4k",
        "portrait": "veo_3_1_t2v_portrait_4k",
    },
    "veo_3_1_t2v_1080p": {
        "landscape": "veo_3_1_t2v_1080p",
        "portrait": "veo_3_1_t2v_portrait_1080p",
    },
    "veo_3_1_t2v_lite": {
        "landscape": "veo_3_1_t2v_lite_landscape",
        "portrait": "veo_3_1_t2v_lite_portrait",
    },
    "veo_3_1_t2v_lite_4s": {
        "landscape": "veo_3_1_t2v_lite_4s_landscape",
        "portrait": "veo_3_1_t2v_lite_4s_portrait",
    },
    "veo_3_1_t2v_lite_6s": {
        "landscape": "veo_3_1_t2v_lite_6s_landscape",
        "portrait": "veo_3_1_t2v_lite_6s_portrait",
    },
    "veo_3_1_t2v_lite_8s": {
        "landscape": "veo_3_1_t2v_lite_8s_landscape",
        "portrait": "veo_3_1_t2v_lite_8s_portrait",
    },
    "omni": {
        "landscape": "omni",
        "portrait": "omni_portrait",
    },
    # I2V models
    "veo_3_1_i2v_s_fast_fl": {
        "landscape": "veo_3_1_i2v_s_fast_fl",
        "portrait": "veo_3_1_i2v_s_fast_portrait_fl",
    },
    "veo_3_1_i2v_s_fast_4s_fl": {
        "landscape": "veo_3_1_i2v_s_fast_4s_fl",
        "portrait": "veo_3_1_i2v_s_fast_portrait_4s_fl",
    },
    "veo_3_1_i2v_s_fast_6s_fl": {
        "landscape": "veo_3_1_i2v_s_fast_6s_fl",
        "portrait": "veo_3_1_i2v_s_fast_portrait_6s_fl",
    },
    "veo_3_1_i2v_s_fast_8s_fl": {
        "landscape": "veo_3_1_i2v_s_fast_8s_fl",
        "portrait": "veo_3_1_i2v_s_fast_portrait_8s_fl",
    },
    "veo_3_1_i2v_s_fast_ultra_fl": {
        "landscape": "veo_3_1_i2v_s_fast_ultra_fl",
        "portrait": "veo_3_1_i2v_s_fast_portrait_ultra_fl",
    },
    "veo_3_1_i2v_s_fast_ultra_relaxed": {
        "landscape": "veo_3_1_i2v_s_fast_ultra_relaxed",
        "portrait": "veo_3_1_i2v_s_fast_portrait_ultra_relaxed",
    },
    "veo_3_1_i2v_s": {
        "landscape": "veo_3_1_i2v_s_landscape",
        "portrait": "veo_3_1_i2v_s_portrait",
    },
    "veo_3_1_i2v_s_4s": {
        "landscape": "veo_3_1_i2v_s_4s",
        "portrait": "veo_3_1_i2v_s_portrait_4s",
    },
    "veo_3_1_i2v_s_6s": {
        "landscape": "veo_3_1_i2v_s_6s",
        "portrait": "veo_3_1_i2v_s_portrait_6s",
    },
    "veo_3_1_i2v_s_8s": {
        "landscape": "veo_3_1_i2v_s_8s",
        "portrait": "veo_3_1_i2v_s_portrait_8s",
    },
    "veo_3_1_i2v_s_4s_4k": {
        "landscape": "veo_3_1_i2v_s_4s_4k",
        "portrait": "veo_3_1_i2v_s_portrait_4s_4k",
    },
    "veo_3_1_i2v_s_4s_1080p": {
        "landscape": "veo_3_1_i2v_s_4s_1080p",
        "portrait": "veo_3_1_i2v_s_portrait_4s_1080p",
    },
    "veo_3_1_i2v_s_6s_4k": {
        "landscape": "veo_3_1_i2v_s_6s_4k",
        "portrait": "veo_3_1_i2v_s_portrait_6s_4k",
    },
    "veo_3_1_i2v_s_6s_1080p": {
        "landscape": "veo_3_1_i2v_s_6s_1080p",
        "portrait": "veo_3_1_i2v_s_portrait_6s_1080p",
    },
    "veo_3_1_i2v_s_8s_4k": {
        "landscape": "veo_3_1_i2v_s_8s_4k",
        "portrait": "veo_3_1_i2v_s_portrait_8s_4k",
    },
    "veo_3_1_i2v_s_8s_1080p": {
        "landscape": "veo_3_1_i2v_s_8s_1080p",
        "portrait": "veo_3_1_i2v_s_portrait_8s_1080p",
    },
    "veo_3_1_i2v_s_4k": {
        "landscape": "veo_3_1_i2v_s_4k",
        "portrait": "veo_3_1_i2v_s_portrait_4k",
    },
    "veo_3_1_i2v_s_1080p": {
        "landscape": "veo_3_1_i2v_s_1080p",
        "portrait": "veo_3_1_i2v_s_portrait_1080p",
    },
    "veo_3_1_i2v_lite": {
        "landscape": "veo_3_1_i2v_lite_landscape",
        "portrait": "veo_3_1_i2v_lite_portrait",
    },
    "veo_3_1_i2v_lite_4s": {
        "landscape": "veo_3_1_i2v_lite_4s_landscape",
        "portrait": "veo_3_1_i2v_lite_4s_portrait",
    },
    "veo_3_1_i2v_lite_6s": {
        "landscape": "veo_3_1_i2v_lite_6s_landscape",
        "portrait": "veo_3_1_i2v_lite_6s_portrait",
    },
    "veo_3_1_i2v_lite_8s": {
        "landscape": "veo_3_1_i2v_lite_8s_landscape",
        "portrait": "veo_3_1_i2v_lite_8s_portrait",
    },
    "veo_3_1_interpolation_lite": {
        "landscape": "veo_3_1_interpolation_lite_landscape",
        "portrait": "veo_3_1_interpolation_lite_portrait",
    },
    "veo_3_1_interpolation_lite_4s": {
        "landscape": "veo_3_1_interpolation_lite_4s_landscape",
        "portrait": "veo_3_1_interpolation_lite_4s_portrait",
    },
    "veo_3_1_interpolation_lite_6s": {
        "landscape": "veo_3_1_interpolation_lite_6s_landscape",
        "portrait": "veo_3_1_interpolation_lite_6s_portrait",
    },
    "veo_3_1_interpolation_lite_8s": {
        "landscape": "veo_3_1_interpolation_lite_8s_landscape",
        "portrait": "veo_3_1_interpolation_lite_8s_portrait",
    },
    # R2V models
    "veo_3_1_r2v_fast": {
        "landscape": "veo_3_1_r2v_fast",
        "portrait": "veo_3_1_r2v_fast_portrait",
    },
    "veo_3_1_r2v_fast_8s": {
        "landscape": "veo_3_1_r2v_fast_8s",
        "portrait": "veo_3_1_r2v_fast_portrait_8s",
    },
    "veo_3_1_r2v_fast_ultra": {
        "landscape": "veo_3_1_r2v_fast_ultra",
        "portrait": "veo_3_1_r2v_fast_portrait_ultra",
    },
    "veo_3_1_r2v_fast_ultra_8s": {
        "landscape": "veo_3_1_r2v_fast_ultra_8s",
        "portrait": "veo_3_1_r2v_fast_portrait_ultra_8s",
    },
    "veo_3_1_r2v_fast_ultra_relaxed": {
        "landscape": "veo_3_1_r2v_fast_ultra_relaxed",
        "portrait": "veo_3_1_r2v_fast_portrait_ultra_relaxed",
    },
    "veo_3_1_r2v_fast_ultra_relaxed_8s": {
        "landscape": "veo_3_1_r2v_fast_ultra_relaxed_8s",
        "portrait": "veo_3_1_r2v_fast_portrait_ultra_relaxed_8s",
    },
    # Extend models (视频续写)
    "veo_3_1_extend": {
        "landscape": "veo_3_1_extend",
        "portrait": "veo_3_1_extend_portrait",
    },
}


def _normalize_str(value: Any) -> Optional[str]:
    if not isinstance(value, str):
        return None
    text = value.strip()
    return text if text else None


def _read_value(obj: Any, *keys: str) -> Any:
    if obj is None:
        return None

    def _is_present(value: Any) -> bool:
        if value is None:
            return False
        if isinstance(value, str) and not value.strip():
            return False
        return True

    if isinstance(obj, dict):
        for key in keys:
            if key in obj:
                value = obj.get(key)
                if _is_present(value):
                    return value
        return None

    for key in keys:
        if hasattr(obj, key):
            value = getattr(obj, key, None)
            if _is_present(value):
                return value

    extra = getattr(obj, "__pydantic_extra__", None) or {}
    for key in keys:
        if key in extra:
            value = extra.get(key)
            if _is_present(value):
                return value
    return None


def _collect_generation_configs(request: Any) -> list[Any]:
    configs: list[Any] = []
    if request is None:
        return configs

    top_gc = _read_value(request, "generationConfig", "generation_config")
    if top_gc is not None:
        configs.append(top_gc)

    extra_body = _read_value(request, "extra_body", "extraBody")
    if isinstance(extra_body, dict):
        eb_gc = _read_value(extra_body, "generationConfig", "generation_config")
        if eb_gc is not None and eb_gc is not top_gc:
            configs.append(eb_gc)

    return configs


def normalize_thinking_level(value: Any) -> Optional[str]:
    """将请求中的思考深度值归一到 minimal / low / medium / high。

    空字符串、None、default、auto 返回 None（表示沿用模型默认值）。
    """
    if value is None:
        return None
    if not isinstance(value, str):
        debug_logger.log_warning(
            f"[MODEL_RESOLVER] 忽略非字符串 thinking_level: {value!r}"
        )
        return None

    token = value.strip().lower()
    if token in THINKING_LEVEL_DEFAULT_TOKENS:
        return None

    mapped = THINKING_LEVEL_MAP.get(token)
    if mapped:
        return mapped

    debug_logger.log_warning(
        f"[MODEL_RESOLVER] 忽略不支持的 thinking_level={value!r}"
    )
    return None


def extract_thinking_level(request: Any) -> Optional[str]:
    """从 OpenAI 或 Gemini 请求中提取思考深度档位。

    优先级：
    1. 顶层 / extra_body 的 thinking_level / thinkingLevel
    2. generationConfig.thinkingConfig.thinkingLevel (含 snake_case)
    3. generationConfig 顶层的 thinkingLevel / thinking_level
    4. OpenAI reasoning_effort / reasoningEffort / reasoning.effort
    """
    if request is None:
        return None

    extra_body = _read_value(request, "extra_body", "extraBody")
    gen_configs = _collect_generation_configs(request)

    def _first_valid(candidates) -> Optional[str]:
        for raw in candidates:
            normalized = normalize_thinking_level(raw)
            if normalized:
                return normalized
        return None

    # 1) 顶层与 extra_body 的显式 thinking_level / thinkingLevel
    direct_candidates = [
        _read_value(request, "thinking_level", "thinkingLevel"),
    ]
    if isinstance(extra_body, dict):
        direct_candidates.append(
            _read_value(extra_body, "thinking_level", "thinkingLevel")
        )
    resolved = _first_valid(direct_candidates)
    if resolved:
        return resolved

    # 2) generationConfig.thinkingConfig.thinkingLevel
    thinking_cfg_candidates = []
    for gc in gen_configs:
        thinking_cfg = _read_value(gc, "thinkingConfig", "thinking_config")
        if thinking_cfg is not None:
            thinking_cfg_candidates.append(
                _read_value(thinking_cfg, "thinkingLevel", "thinking_level")
            )
    resolved = _first_valid(thinking_cfg_candidates)
    if resolved:
        return resolved

    # 3) generationConfig 顶层兜底
    gc_top_candidates = [
        _read_value(gc, "thinkingLevel", "thinking_level") for gc in gen_configs
    ]
    resolved = _first_valid(gc_top_candidates)
    if resolved:
        return resolved

    # 4) OpenAI reasoning_effort / reasoning.effort
    reasoning_candidates = [
        _read_value(request, "reasoning_effort", "reasoningEffort"),
    ]
    top_reasoning = _read_value(request, "reasoning")
    if top_reasoning is not None:
        reasoning_candidates.append(_read_value(top_reasoning, "effort"))

    if isinstance(extra_body, dict):
        reasoning_candidates.append(
            _read_value(extra_body, "reasoning_effort", "reasoningEffort")
        )
        eb_reasoning = _read_value(extra_body, "reasoning")
        if eb_reasoning is not None:
            reasoning_candidates.append(_read_value(eb_reasoning, "effort"))

    for gc in gen_configs:
        reasoning_candidates.append(
            _read_value(gc, "reasoning_effort", "reasoningEffort")
        )

    return _first_valid(reasoning_candidates)


def _extract_generation_params(request) -> Tuple[Optional[str], Optional[str]]:
    """从请求中提取 aspectRatio 和 imageSize 参数。

    优先级：
    1. request.generationConfig.imageConfig (顶层 Gemini 参数)
    2. extra fields 中的 generationConfig (extra_body 透传)
    3. OpenAI 风格字段（size/quality）或顶层 aspectRatio/imageSize 兼容

    Returns:
        (aspect_ratio, image_size) 归一化后的值
    """

    def _normalize_aspect_ratio(value: Any) -> Optional[str]:
        raw = _normalize_str(value)
        if not raw:
            return None

        token = (
            raw.replace("：", ":")
            .replace("/", ":")
            .replace("x", ":")
            .replace("X", ":")
            .replace(" ", "")
            .strip()
        )

        mapped = ASPECT_RATIO_MAP.get(token)
        if mapped:
            return mapped
        mapped = ASPECT_RATIO_MAP.get(token.lower())
        if mapped:
            return mapped
        mapped = ASPECT_RATIO_MAP.get(token.upper())
        if mapped:
            return mapped
        return token

    def _normalize_image_size(value: Any) -> Optional[str]:
        raw = _normalize_str(value)
        if not raw:
            return None

        token = raw.replace(" ", "").strip()
        mapped = IMAGE_SIZE_MAP.get(token)
        if mapped is not None:
            return mapped or None
        mapped = IMAGE_SIZE_MAP.get(token.lower())
        if mapped is not None:
            return mapped or None
        mapped = IMAGE_SIZE_MAP.get(token.upper())
        if mapped is not None:
            return mapped or None
        return token.lower()

    def _aspect_from_openai_size(value: Any) -> Optional[str]:
        raw = _normalize_str(value)
        if not raw:
            return None

        match = OPENAI_IMAGE_SIZE_RE.match(raw)
        if match:
            try:
                width = int(match.group("w"))
                height = int(match.group("h"))
            except Exception:
                return None
            return _aspect_from_dimensions(width, height)

        token = raw.replace("：", ":").replace("/", ":").replace(" ", "").strip()
        return (
            ASPECT_RATIO_MAP.get(token)
            or ASPECT_RATIO_MAP.get(token.lower())
            or ASPECT_RATIO_MAP.get(token.upper())
        )

    def _image_size_from_openai_quality(value: Any) -> Optional[str]:
        raw = _normalize_str(value)
        if not raw:
            return None

        token = raw.strip().lower()
        if token in IMAGE_SIZE_MAP:
            return _normalize_image_size(token)

        mapped = OPENAI_QUALITY_MAP.get(token)
        if mapped:
            return mapped
        return None

    def _apply_image_config(
        image_config: Any, aspect_ratio: Optional[str], image_size: Optional[str]
    ) -> Tuple[Optional[str], Optional[str]]:
        # 显式 aspectRatio/imageSize
        if not aspect_ratio:
            aspect_ratio = _normalize_aspect_ratio(
                _read_value(image_config, "aspectRatio", "aspect_ratio", "aspect")
            )
        if not image_size:
            image_size = _normalize_image_size(
                _read_value(image_config, "imageSize", "image_size", "resolution")
            )

        # OpenAI size/quality
        if not aspect_ratio:
            aspect_ratio = _aspect_from_openai_size(_read_value(image_config, "size"))
        if not image_size:
            image_size = _image_size_from_openai_quality(
                _read_value(image_config, "quality", "imageQuality", "image_quality")
            )

        return aspect_ratio, image_size

    aspect_ratio: Optional[str] = None
    image_size: Optional[str] = None

    # 1) 优先从 generationConfig（顶层或 extra_body）解析
    for gen_config in _collect_generation_configs(request):
        image_config = _read_value(gen_config, "imageConfig", "image_config")
        if image_config is not None:
            aspect_ratio, image_size = _apply_image_config(
                image_config, aspect_ratio, image_size
            )

        # 有些上游会把字段放在 generationConfig 顶层
        if not aspect_ratio:
            aspect_ratio = _normalize_aspect_ratio(
                _read_value(gen_config, "aspectRatio", "aspect_ratio")
            )
        if not image_size:
            image_size = _normalize_image_size(
                _read_value(gen_config, "imageSize", "image_size")
            )

        if not aspect_ratio:
            aspect_ratio = _aspect_from_openai_size(_read_value(gen_config, "size"))
        if not image_size:
            image_size = _image_size_from_openai_quality(
                _read_value(gen_config, "quality")
            )

    # 2) OpenAI 风格 size/quality 及顶层 / extra_body aspectRatio/imageSize 兼容
    extra_body = _read_value(request, "extra_body", "extraBody")
    for source in (request, extra_body if isinstance(extra_body, dict) else None):
        if source is None:
            continue
        if aspect_ratio is None:
            aspect_ratio = _normalize_aspect_ratio(
                _read_value(source, "aspect_ratio", "aspectRatio")
            )
        if image_size is None:
            image_size = _normalize_image_size(
                _read_value(source, "image_size", "imageSize")
            )
        if aspect_ratio is None:
            aspect_ratio = _aspect_from_openai_size(_read_value(source, "size"))
        if image_size is None:
            image_size = _image_size_from_openai_quality(_read_value(source, "quality"))

    return aspect_ratio, image_size


def resolve_model_name(
    model: str, request=None, model_config: Dict[str, Any] = None, images: Any = None
) -> str:
    """将简化模型名 + generationConfig 参数解析为内部 MODEL_CONFIG key。

    如果 model 已经是有效的 MODEL_CONFIG key，直接返回。
    如果 model 是简化名（基础模型名），则根据 generationConfig 中的
    aspectRatio / imageSize 拼接出完整的内部模型名。

    Args:
        model: 请求中的模型名
        request: ChatCompletionRequest 实例（用于提取 generationConfig）
        model_config: MODEL_CONFIG 字典（用于验证解析后的模型名）

    Returns:
        解析后的内部模型名
    """
    # ────── 图片模型解析 ──────
    if model in IMAGE_BASE_MODELS:
        base = IMAGE_BASE_MODELS[model]
        aspect_ratio, image_size = (
            _extract_generation_params(request) if request else (None, None)
        )

        if not aspect_ratio:
            aspect_ratio = _infer_aspect_ratio_from_images(images)

        # 默认 aspect ratio
        if not aspect_ratio:
            aspect_ratio = DEFAULT_ASPECT

        # 检查支持的 aspect ratio
        supported_aspects = MODEL_SUPPORTED_ASPECTS.get(base, [])
        if aspect_ratio not in supported_aspects and supported_aspects:
            debug_logger.log_warning(
                f"[MODEL_RESOLVER] 模型 {base} 不支持 aspectRatio={aspect_ratio}，"
                f"降级到 {DEFAULT_ASPECT}"
            )
            aspect_ratio = DEFAULT_ASPECT

        # 拼接模型名
        resolved = f"{base}-{aspect_ratio}"

        # 检查支持的 imageSize
        if image_size and image_size != "1k":
            supported_sizes = MODEL_SUPPORTED_SIZES.get(base, [])
            if image_size in supported_sizes:
                resolved = f"{resolved}-{image_size}"
            else:
                debug_logger.log_warning(
                    f"[MODEL_RESOLVER] 模型 {base} 不支持 imageSize={image_size}，忽略"
                )

        # 最终验证
        if model_config and resolved not in model_config:
            debug_logger.log_warning(
                f"[MODEL_RESOLVER] 解析后的模型名 {resolved} 不在 MODEL_CONFIG 中，"
                f"回退到原始模型名 {model}"
            )
            return model

        debug_logger.log_info(
            f"[MODEL_RESOLVER] 模型名转换: {model} → {resolved} "
            f"(aspectRatio={aspect_ratio}, imageSize={image_size or 'default'})"
        )
        return resolved

    # ────── 视频模型解析 ──────
    if model in VIDEO_BASE_MODELS:
        aspect_ratio, image_size = (
            _extract_generation_params(request) if request else (None, None)
        )

        if not aspect_ratio:
            aspect_ratio = _infer_aspect_ratio_from_images(images, video_mode=True)

        # 视频默认横屏
        if not aspect_ratio or aspect_ratio not in ("landscape", "portrait"):
            aspect_ratio = "landscape"

        if (
            image_size in ("4k", "1080p")
            and f"{model}_{image_size}" in VIDEO_BASE_MODELS
        ):
            model = f"{model}_{image_size}"

        orientation_map = VIDEO_BASE_MODELS[model]
        resolved = orientation_map.get(aspect_ratio)

        if resolved and model_config and resolved in model_config:
            debug_logger.log_info(
                f"[MODEL_RESOLVER] 视频模型名转换: {model} → {resolved} "
                f"(aspectRatio={aspect_ratio})"
            )
            return resolved

        debug_logger.log_warning(
            f"[MODEL_RESOLVER] 视频模型 {model} 解析失败 (aspect={aspect_ratio})，"
            f"使用原始模型名"
        )
        return model

    # 如果已经是有效的 MODEL_CONFIG key，直接返回
    if model_config and model in model_config:
        return model

    # 未知模型名，原样返回（由下游 MODEL_CONFIG 校验报错）
    return model


def get_base_model_aliases() -> Dict[str, str]:
    """返回所有简化模型名（别名）及其描述，用于 /v1/models 接口展示。"""
    aliases = {}

    for alias, base in IMAGE_BASE_MODELS.items():
        aspects = MODEL_SUPPORTED_ASPECTS.get(base, [])
        sizes = MODEL_SUPPORTED_SIZES.get(base, [])
        desc_parts = [f"aspects: {', '.join(aspects)}"]
        if sizes:
            desc_parts.append(f"sizes: {', '.join(sizes)}")
        aliases[alias] = f"Image generation (alias) - {'; '.join(desc_parts)}"

    for alias in VIDEO_BASE_MODELS:
        aliases[alias] = (
            "Video generation (alias) - supports landscape/portrait via generationConfig"
        )

    return aliases
