"""Declarative Flow2API model catalog.

Centralizes all active public image/video model families and hidden legacy
aliases so `generation_handler.py` stays focused on execution logic.
"""

from typing import Any, Dict, Iterable, Optional, Sequence, Tuple

VIDEO_ASPECT_LANDSCAPE = "VIDEO_ASPECT_RATIO_LANDSCAPE"
VIDEO_ASPECT_PORTRAIT = "VIDEO_ASPECT_RATIO_PORTRAIT"

UPSAMPLE_IMAGE_2K = "UPSAMPLE_IMAGE_RESOLUTION_2K"
UPSAMPLE_IMAGE_4K = "UPSAMPLE_IMAGE_RESOLUTION_4K"
UPSAMPLE_IMAGE_8K = "UPSAMPLE_IMAGE_RESOLUTION_E"

VIDEO_UPSAMPLES: Tuple[Tuple[str, Dict[str, str]], ...] = (
    ("4k", {"resolution": "VIDEO_RESOLUTION_4K", "model_key": "veo_3_1_upsampler_4k"}),
    (
        "1080p",
        {"resolution": "VIDEO_RESOLUTION_1080P", "model_key": "veo_3_1_upsampler_1080p"},
    ),
)

NANO_BANANA_3_MAX_IMAGES = 14
DEFAULT_IMAGE_MAX_IMAGES = 10

PRIMARY_IMAGE_ASPECTS: Tuple[Tuple[str, str], ...] = (
    ("landscape", "IMAGE_ASPECT_RATIO_LANDSCAPE"),
    ("portrait", "IMAGE_ASPECT_RATIO_PORTRAIT"),
    ("square", "IMAGE_ASPECT_RATIO_SQUARE"),
    ("four-three", "IMAGE_ASPECT_RATIO_LANDSCAPE_FOUR_THREE"),
    ("three-four", "IMAGE_ASPECT_RATIO_PORTRAIT_THREE_FOUR"),
)

EXTENDED_IMAGE_ASPECTS: Tuple[Tuple[str, str], ...] = (
    ("three-two", "IMAGE_ASPECT_RATIO_LANDSCAPE_THREE_TWO"),
    ("two-three", "IMAGE_ASPECT_RATIO_PORTRAIT_TWO_THREE"),
    ("five-four", "IMAGE_ASPECT_RATIO_LANDSCAPE_FIVE_FOUR"),
    ("four-five", "IMAGE_ASPECT_RATIO_PORTRAIT_FOUR_FIVE"),
    ("ultrawide", "IMAGE_ASPECT_RATIO_ULTRAWIDE"),
    ("four-one", "IMAGE_ASPECT_RATIO_LANDSCAPE_FOUR_ONE"),
    ("one-four", "IMAGE_ASPECT_RATIO_PORTRAIT_ONE_FOUR"),
    ("eight-one", "IMAGE_ASPECT_RATIO_LANDSCAPE_EIGHT_ONE"),
    ("one-eight", "IMAGE_ASPECT_RATIO_PORTRAIT_ONE_EIGHT"),
)

VIDEO_ORIENTATIONS: Tuple[Tuple[str, str], ...] = (
    ("landscape", VIDEO_ASPECT_LANDSCAPE),
    ("portrait", VIDEO_ASPECT_PORTRAIT),
)


def _make_image_config(
    model_name: str,
    aspect_ratio: str,
    *,
    listed: bool,
    display_name: Optional[str] = None,
    upsample: Optional[str] = None,
    image_resolution: Optional[str] = None,
    thinking_level: Optional[str] = None,
    max_images: int = DEFAULT_IMAGE_MAX_IMAGES,
) -> Dict[str, Any]:
    cfg: Dict[str, Any] = {
        "type": "image",
        "model_name": model_name,
        "aspect_ratio": aspect_ratio,
        "max_images": max_images,
        "listed": listed,
    }
    if display_name:
        cfg["display_name"] = display_name
    if image_resolution is not None:
        cfg["image_resolution"] = image_resolution
    if thinking_level is not None:
        cfg["thinking_level"] = thinking_level
    if upsample is not None:
        cfg["upsample"] = upsample
    return cfg


def _make_video_config(
    video_type: str,
    model_key: str,
    aspect_ratio: str,
    *,
    supports_images: bool = False,
    min_images: Optional[int] = None,
    max_images: Optional[int] = None,
    requires_video_id: bool = False,
    use_v2_model_config: bool = False,
    allow_tier_upgrade: bool = True,
    upsample: Optional[Dict[str, str]] = None,
    listed: bool = False,
    display_name: Optional[str] = None,
) -> Dict[str, Any]:
    cfg: Dict[str, Any] = {
        "type": "video",
        "video_type": video_type,
        "model_key": model_key,
        "aspect_ratio": aspect_ratio,
        "supports_images": supports_images,
        "listed": listed,
    }
    if min_images is not None:
        cfg["min_images"] = min_images
    if max_images is not None:
        cfg["max_images"] = max_images
    if requires_video_id:
        cfg["requires_video_id"] = True
    if use_v2_model_config:
        cfg["use_v2_model_config"] = True
    if not allow_tier_upgrade:
        cfg["allow_tier_upgrade"] = False
    if upsample:
        cfg["upsample"] = dict(upsample)
    if display_name:
        cfg["display_name"] = display_name
    return cfg


def _make_t2v(model_key: str, aspect_ratio: str, **kwargs: Any) -> Dict[str, Any]:
    return _make_video_config("t2v", model_key, aspect_ratio, **kwargs)


def _make_i2v(
    model_key: str,
    aspect_ratio: str,
    *,
    min_images: int = 1,
    max_images: int = 2,
    **kwargs: Any,
) -> Dict[str, Any]:
    return _make_video_config(
        "i2v",
        model_key,
        aspect_ratio,
        supports_images=True,
        min_images=min_images,
        max_images=max_images,
        **kwargs,
    )


def _make_r2v(
    model_key: str,
    aspect_ratio: str,
    *,
    min_images: int = 0,
    max_images: int = 3,
    **kwargs: Any,
) -> Dict[str, Any]:
    return _make_video_config(
        "r2v",
        model_key,
        aspect_ratio,
        supports_images=True,
        min_images=min_images,
        max_images=max_images,
        **kwargs,
    )


def _make_extend(model_key: str, aspect_ratio: str, **kwargs: Any) -> Dict[str, Any]:
    return _make_video_config("extend", model_key, aspect_ratio, **kwargs)


def _make_omni(
    family_key: str,
    seconds: int,
    aspect_ratio: str,
    *,
    listed: bool = False,
    display_name: Optional[str] = None,
    reference_model_display_name: Optional[str] = None,
) -> Dict[str, Any]:
    cfg = _make_video_config(
        "omni",
        f"{family_key}_t2v_{seconds}s",
        aspect_ratio,
        supports_images=True,
        min_images=0,
        max_images=3,
        use_v2_model_config=True,
        allow_tier_upgrade=False,
        listed=listed,
        display_name=display_name,
    )
    cfg["reference_model_key"] = f"{family_key}_r2v_{seconds}s"
    cfg["reference_duration"] = seconds
    if reference_model_display_name:
        cfg["reference_model_display_name"] = reference_model_display_name
    return cfg


def _register_image_family(
    catalog: Dict[str, Dict[str, Any]],
    *,
    prefix: str,
    model_name: str,
    aspects: Sequence[Tuple[str, str]],
    size_specs: Sequence[Tuple[str, Dict[str, Any]]],
    listed: bool,
    display_name: Optional[str] = None,
    thinking_level: Optional[str] = None,
    max_images: int = DEFAULT_IMAGE_MAX_IMAGES,
) -> None:
    for size_suffix, extra_cfg in size_specs:
        for aspect_slug, aspect_enum in aspects:
            catalog[f"{prefix}-{aspect_slug}{size_suffix}"] = _make_image_config(
                model_name=model_name,
                aspect_ratio=aspect_enum,
                listed=listed,
                display_name=display_name,
                thinking_level=thinking_level,
                max_images=max_images,
                **extra_cfg,
            )


def _register_image_models(catalog: Dict[str, Dict[str, Any]]) -> None:
    nb3_sizes: Tuple[Tuple[str, Dict[str, Any]], ...] = (
        ("", {"image_resolution": "1k"}),
        ("-2k", {"image_resolution": "2k"}),
        ("-4k", {"image_resolution": "1k", "upsample": UPSAMPLE_IMAGE_4K}),
        ("-8k", {"image_resolution": "1k", "upsample": UPSAMPLE_IMAGE_8K}),
    )
    standard_sizes: Tuple[Tuple[str, Dict[str, Any]], ...] = (
        ("", {}),
        ("-2k", {"upsample": UPSAMPLE_IMAGE_2K}),
        ("-4k", {"upsample": UPSAMPLE_IMAGE_4K}),
    )

    # Active: Nano Banana 3 (5 primary listed + 9 extended hidden, 1K/2K/4K/8K, up to 14 refs).
    for aspects, listed in (
        (PRIMARY_IMAGE_ASPECTS, True),
        (EXTENDED_IMAGE_ASPECTS, False),
    ):
        _register_image_family(
            catalog,
            prefix="nano-banana-3",
            model_name="BELUGA_THINKING_MED",
            aspects=aspects,
            size_specs=nb3_sizes,
            listed=listed,
            display_name="Nano Banana 3",
            thinking_level="medium",
            max_images=NANO_BANANA_3_MAX_IMAGES,
        )

    # Active: Nano Banana 2.1 (5 primary listed + 9 extended hidden).
    for aspects, listed in (
        (PRIMARY_IMAGE_ASPECTS, True),
        (EXTENDED_IMAGE_ASPECTS, False),
    ):
        _register_image_family(
            catalog,
            prefix="gemini-3.1-flash-image",
            model_name="BELUGA",
            aspects=aspects,
            size_specs=standard_sizes,
            listed=listed,
            display_name="Nano Banana 2.1",
        )

    # Active: Nano Banana 2 Lite.
    _register_image_family(
        catalog,
        prefix="gemini-3.1-flash-lite-image",
        model_name="HARBOR_SEAL",
        aspects=PRIMARY_IMAGE_ASPECTS,
        size_specs=standard_sizes,
        listed=True,
        display_name="Nano Banana 2 Lite",
    )

    # Hidden legacy: Gemini 3.0 Pro (GEM_PIX_2).
    _register_image_family(
        catalog,
        prefix="gemini-3.0-pro-image",
        model_name="GEM_PIX_2",
        aspects=PRIMARY_IMAGE_ASPECTS,
        size_specs=standard_sizes,
        listed=False,
    )


def _register_modern_video_models(catalog: Dict[str, Dict[str, Any]]) -> None:
    """Register modern hyphenated video models.

    Active (`listed=True`): Veo 3.1 Lite, Omni 1.2 Flash (3s-15s).
    Retired 2026-12-05 (`listed=False`): Veo 3.1 Fast, Veo 3.1 Quality, Omni 1.1 Flash.
    """
    modern_v2 = {"use_v2_model_config": True, "allow_tier_upgrade": False}

    # T2V families: (family_slug, label, listed, [(seconds, landscape_key, portrait_key), ...])
    t2v_families = (
        (
            "lite",
            "Lite",
            True,
            (
                (4, "veo_3_1_t2v_lite_4s", "veo_3_1_t2v_lite_4s"),
                (6, "veo_3_1_t2v_lite_6s", "veo_3_1_t2v_lite_6s"),
                (8, "veo_3_1_t2v_lite", "veo_3_1_t2v_lite"),
            ),
        ),
        (
            "fast",
            "Fast",
            False,
            (
                (4, "veo_3_1_t2v_fast_4s_relaxed", "veo_3_1_t2v_fast_4s_relaxed"),
                (6, "veo_3_1_t2v_fast_6s_relaxed", "veo_3_1_t2v_fast_6s_relaxed"),
                (8, "veo_3_1_t2v_fast", "veo_3_1_t2v_fast_portrait"),
            ),
        ),
        (
            "quality",
            "Quality",
            False,
            (
                (4, "veo_3_1_t2v_quality_4s", "veo_3_1_t2v_quality_4s"),
                (6, "veo_3_1_t2v_quality_6s", "veo_3_1_t2v_quality_6s"),
                (8, "veo_3_1_t2v", "veo_3_1_t2v_portrait"),
            ),
        ),
    )
    for family, label, listed, durations in t2v_families:
        for seconds, landscape_key, portrait_key in durations:
            catalog[f"veo-3.1-{family}-{seconds}s-landscape"] = _make_t2v(
                landscape_key,
                VIDEO_ASPECT_LANDSCAPE,
                listed=listed,
                display_name=f"Veo 3.1 - {label} · {seconds}s · landscape",
                **modern_v2,
            )
            catalog[f"veo-3.1-{family}-{seconds}s-portrait"] = _make_t2v(
                portrait_key,
                VIDEO_ASPECT_PORTRAIT,
                listed=listed,
                display_name=f"Veo 3.1 - {label} · {seconds}s · portrait",
                **modern_v2,
            )
        default_key = durations[-1][1]
        catalog[f"veo-3.1-{family}"] = _make_t2v(
            default_key,
            VIDEO_ASPECT_LANDSCAPE,
            listed=listed,
            display_name=f"Veo 3.1 - {label} · 8s · landscape",
            **modern_v2,
        )

    # I2V families (4s & 6s).
    i2v_specs = (
        ("lite", "Lite", True, ((4, "veo_3_1_i2v_s_lite_4s_fl"), (6, "veo_3_1_i2v_s_lite_6s_fl"))),
        ("fast", "Fast", False, ((4, "veo_3_1_i2v_s_fast_4s_fl_relaxed"), (6, "veo_3_1_i2v_s_fast_6s_fl_relaxed"))),
        ("quality", "Quality", False, ((4, "veo_3_1_i2v_s_quality_4s_fl"), (6, "veo_3_1_i2v_s_quality_6s_fl"))),
    )
    for family, label, listed, durations in i2v_specs:
        for seconds, key in durations:
            for orientation, ratio in VIDEO_ORIENTATIONS:
                catalog[f"veo-3.1-{family}-i2v-{seconds}s-{orientation}"] = _make_i2v(
                    key,
                    ratio,
                    listed=listed,
                    display_name=f"Veo 3.1 - {label} I2V · {seconds}s · {orientation}",
                    **modern_v2,
                )

    # R2V & Extend families (8s).
    r2v_specs = (
        ("lite", "Lite", True, "veo_3_1_r2v_lite", "veo_3_1_r2v_lite"),
        ("fast", "Fast", False, "veo_3_1_r2v_fast_landscape", "veo_3_1_r2v_fast_portrait"),
    )
    for family, label, listed, landscape_key, portrait_key in r2v_specs:
        for orientation, ratio, key in (
            ("landscape", VIDEO_ASPECT_LANDSCAPE, landscape_key),
            ("portrait", VIDEO_ASPECT_PORTRAIT, portrait_key),
        ):
            catalog[f"veo-3.1-{family}-r2v-8s-{orientation}"] = _make_r2v(
                key,
                ratio,
                min_images=1,
                listed=listed,
                display_name=f"Veo 3.1 - {label} R2V · 8s · {orientation}",
                **modern_v2,
            )

    extend_specs = (
        ("lite", "Lite", True, "veo_3_1_extension_lite", "veo_3_1_extension_lite"),
        (
            "fast",
            "Fast",
            False,
            "veo_3_1_extend_fast_landscape_ultra_relaxed",
            "veo_3_1_extend_fast_portrait_ultra_relaxed",
        ),
        ("quality", "Quality", False, "veo_3_1_extend_landscape", "veo_3_1_extend_portrait"),
    )
    for family, label, listed, landscape_key, portrait_key in extend_specs:
        for orientation, ratio, key in (
            ("landscape", VIDEO_ASPECT_LANDSCAPE, landscape_key),
            ("portrait", VIDEO_ASPECT_PORTRAIT, portrait_key),
        ):
            catalog[f"veo-3.1-{family}-extend-8s-{orientation}"] = _make_extend(
                key,
                ratio,
                listed=listed,
                display_name=f"Veo 3.1 - {label} Extend · {orientation}",
                **modern_v2,
            )

    # Omni 1.2 Flash (active, 3s-15s) and Omni 1.1 Flash (retired 2026-12-05, hidden).
    omni_families = (
        ("omni-1.2-flash", "Omni 1.2 Flash", "macaron_cookie", range(3, 16), True),
        ("omni-1.1-flash", "Omni 1.1 Flash", "abra", (4, 6, 8, 10), False),
    )
    for slug, label, family_key, durations, listed in omni_families:
        for seconds in durations:
            for orientation, ratio in VIDEO_ORIENTATIONS:
                catalog[f"{slug}-{seconds}s-{orientation}"] = _make_omni(
                    family_key,
                    seconds,
                    ratio,
                    listed=listed,
                    display_name=f"{label} · {seconds}s · {orientation}",
                )
        catalog[slug] = _make_omni(
            family_key,
            8,
            VIDEO_ASPECT_LANDSCAPE,
            listed=listed,
            display_name=f"{label} · 8s · landscape",
        )


def _register_legacy_video_aliases(catalog: Dict[str, Dict[str, Any]]) -> None:
    """Register hidden underscore Veo 3.1 and legacy Omni aliases for backwards compatibility."""
    landscape = VIDEO_ASPECT_LANDSCAPE
    portrait = VIDEO_ASPECT_PORTRAIT
    lite_flags = {"use_v2_model_config": True, "allow_tier_upgrade": False}

    def add_alias(alias: str, target: str) -> None:
        catalog[alias] = dict(catalog[target])

    def add_8s_aliases(
        base: str, landscape_target: str, portrait_target: str, *, fl_suffix: bool = False
    ) -> None:
        tail = "_8s_fl" if fl_suffix else "_8s"
        add_alias(f"{base}{tail}", landscape_target)
        add_alias(f"{base}_portrait{tail}", portrait_target)
        add_alias(f"{base}_landscape{tail}", landscape_target)

    # Base legacy T2V / I2V / R2V / Extend / Omni entries.
    for model_id, key, ratio, allow_upgrade in (
        ("veo_3_1_t2v_fast_portrait", "veo_3_1_t2v_fast_portrait", portrait, True),
        ("veo_3_1_t2v_fast_landscape", "veo_3_1_t2v_fast", landscape, True),
        ("veo_3_1_t2v_fast_portrait_ultra", "veo_3_1_t2v_fast_portrait_ultra", portrait, True),
        ("veo_3_1_t2v_fast_ultra", "veo_3_1_t2v_fast_ultra", landscape, True),
        ("veo_3_1_t2v_fast_portrait_ultra_relaxed", "veo_3_1_t2v_fast_portrait_ultra_relaxed", portrait, True),
        ("veo_3_1_t2v_fast_ultra_relaxed", "veo_3_1_t2v_fast_ultra_relaxed", landscape, True),
        ("veo_3_1_t2v_portrait", "veo_3_1_t2v_portrait", portrait, True),
        ("veo_3_1_t2v_landscape", "veo_3_1_t2v", landscape, True),
        ("veo_3_1_t2v_lite_portrait", "veo_3_1_t2v_lite", portrait, False),
        ("veo_3_1_t2v_lite_landscape", "veo_3_1_t2v_lite", landscape, False),
    ):
        catalog[model_id] = _make_t2v(
            key, ratio, use_v2_model_config=True, allow_tier_upgrade=allow_upgrade
        )

    for model_id, key, ratio, min_i, max_i, use_v2, allow_upgrade in (
        ("veo_3_1_i2v_s_fast_portrait_fl", "veo_3_1_i2v_s_fast_portrait_fl", portrait, 1, 2, False, True),
        ("veo_3_1_i2v_s_fast_fl", "veo_3_1_i2v_s_fast_fl", landscape, 1, 2, False, True),
        ("veo_3_1_i2v_s_fast_portrait_ultra_fl", "veo_3_1_i2v_s_fast_portrait_ultra_fl", portrait, 1, 2, False, True),
        ("veo_3_1_i2v_s_fast_ultra_fl", "veo_3_1_i2v_s_fast_ultra_fl", landscape, 1, 2, False, True),
        ("veo_3_1_i2v_s_fast_portrait_ultra_relaxed", "veo_3_1_i2v_s_fast_portrait_ultra_relaxed", portrait, 1, 2, False, True),
        ("veo_3_1_i2v_s_fast_ultra_relaxed", "veo_3_1_i2v_s_fast_ultra_relaxed", landscape, 1, 2, False, True),
        ("veo_3_1_i2v_s_portrait", "veo_3_1_i2v_s_portrait_fl", portrait, 1, 2, False, True),
        ("veo_3_1_i2v_s_landscape", "veo_3_1_i2v_s_fl", landscape, 1, 2, False, True),
        ("veo_3_1_i2v_lite_portrait", "veo_3_1_i2v_lite", portrait, 1, 1, True, False),
        ("veo_3_1_i2v_lite_landscape", "veo_3_1_i2v_lite", landscape, 1, 1, True, False),
        ("veo_3_1_interpolation_lite_portrait", "veo_3_1_interpolation_lite", portrait, 2, 2, True, False),
        ("veo_3_1_interpolation_lite_landscape", "veo_3_1_interpolation_lite", landscape, 2, 2, True, False),
    ):
        catalog[model_id] = _make_i2v(
            key,
            ratio,
            min_images=min_i,
            max_images=max_i,
            use_v2_model_config=use_v2,
            allow_tier_upgrade=allow_upgrade,
        )

    for model_id, key, ratio in (
        ("veo_3_1_r2v_fast_portrait", "veo_3_1_r2v_fast_portrait", portrait),
        ("veo_3_1_r2v_fast", "veo_3_1_r2v_fast_landscape", landscape),
        ("veo_3_1_r2v_fast_portrait_ultra", "veo_3_1_r2v_fast_portrait_ultra", portrait),
        ("veo_3_1_r2v_fast_ultra", "veo_3_1_r2v_fast_landscape_ultra", landscape),
        ("veo_3_1_r2v_fast_portrait_ultra_relaxed", "veo_3_1_r2v_fast_portrait_ultra_relaxed", portrait),
        ("veo_3_1_r2v_fast_ultra_relaxed", "veo_3_1_r2v_fast_landscape_ultra_relaxed", landscape),
    ):
        catalog[model_id] = _make_r2v(key, ratio)

    for res_name, upsample in VIDEO_UPSAMPLES:
        for model_id, key, ratio in (
            (f"veo_3_1_t2v_fast_portrait_{res_name}", "veo_3_1_t2v_fast_portrait", portrait),
            (f"veo_3_1_t2v_fast_{res_name}", "veo_3_1_t2v_fast", landscape),
            (f"veo_3_1_t2v_fast_portrait_ultra_{res_name}", "veo_3_1_t2v_fast_portrait_ultra", portrait),
            (f"veo_3_1_t2v_fast_ultra_{res_name}", "veo_3_1_t2v_fast_ultra", landscape),
            (f"veo_3_1_t2v_{res_name}", "veo_3_1_t2v", landscape),
            (f"veo_3_1_t2v_portrait_{res_name}", "veo_3_1_t2v_portrait", portrait),
        ):
            catalog[model_id] = _make_t2v(key, ratio, upsample=upsample)
        for model_id, key, ratio in (
            (f"veo_3_1_i2v_s_fast_portrait_ultra_fl_{res_name}", "veo_3_1_i2v_s_fast_portrait_ultra_fl", portrait),
            (f"veo_3_1_i2v_s_fast_ultra_fl_{res_name}", "veo_3_1_i2v_s_fast_ultra_fl", landscape),
            (f"veo_3_1_i2v_s_{res_name}", "veo_3_1_i2v_s_fl", landscape),
            (f"veo_3_1_i2v_s_portrait_{res_name}", "veo_3_1_i2v_s_portrait_fl", portrait),
        ):
            catalog[model_id] = _make_i2v(key, ratio, upsample=upsample)
        for model_id, key, ratio in (
            (f"veo_3_1_r2v_fast_portrait_ultra_{res_name}", "veo_3_1_r2v_fast_portrait_ultra", portrait),
            (f"veo_3_1_r2v_fast_ultra_{res_name}", "veo_3_1_r2v_fast_landscape_ultra", landscape),
        ):
            catalog[model_id] = _make_r2v(key, ratio, upsample=upsample)

    catalog["veo_3_1_extend_portrait"] = _make_extend(
        "veo_3_1_extend_portrait", portrait, requires_video_id=True
    )
    catalog["veo_3_1_extend"] = _make_extend(
        "veo_3_1_extend_landscape", landscape, requires_video_id=True
    )
    catalog["omni"] = _make_omni(
        "macaron_cookie", 8, landscape, reference_model_display_name="Omni 1.2 Flash"
    )
    catalog["omni_portrait"] = _make_omni(
        "macaron_cookie", 8, portrait, reference_model_display_name="Omni 1.2 Flash"
    )

    # Legacy 4s / 6s duration variants and upsample permutations.
    for seconds in (4, 6):
        s = f"{seconds}s"
        catalog[f"veo_3_1_t2v_fast_{s}"] = _make_t2v(f"veo_3_1_t2v_fast_{s}", landscape)
        catalog[f"veo_3_1_t2v_fast_portrait_{s}"] = _make_t2v(f"veo_3_1_t2v_fast_{s}", portrait)
        catalog[f"veo_3_1_t2v_{s}"] = _make_t2v(f"veo_3_1_t2v_quality_{s}", landscape)
        catalog[f"veo_3_1_t2v_portrait_{s}"] = _make_t2v(f"veo_3_1_t2v_quality_{s}", portrait)
        catalog[f"veo_3_1_i2v_s_fast_{s}_fl"] = _make_i2v(f"veo_3_1_i2v_s_fast_{s}_fl", landscape)
        catalog[f"veo_3_1_i2v_s_fast_portrait_{s}_fl"] = _make_i2v(f"veo_3_1_i2v_s_fast_{s}_fl", portrait)
        catalog[f"veo_3_1_i2v_s_{s}"] = _make_i2v(f"veo_3_1_i2v_s_quality_{s}_fl", landscape)
        catalog[f"veo_3_1_i2v_s_portrait_{s}"] = _make_i2v(f"veo_3_1_i2v_s_quality_{s}_fl", portrait)

        for orientation, ratio in VIDEO_ORIENTATIONS:
            catalog[f"veo_3_1_t2v_lite_{s}_{orientation}"] = _make_t2v(
                f"veo_3_1_t2v_lite_{s}", ratio, **lite_flags
            )
            catalog[f"veo_3_1_i2v_lite_{s}_{orientation}"] = _make_i2v(
                f"veo_3_1_i2v_s_lite_{s}", ratio, min_images=1, max_images=1, **lite_flags
            )
            catalog[f"veo_3_1_interpolation_lite_{s}_{orientation}"] = _make_i2v(
                f"veo_3_1_i2v_s_lite_{s}_fl", ratio, min_images=2, max_images=2, **lite_flags
            )

        for res_name, upsample in VIDEO_UPSAMPLES:
            catalog[f"veo_3_1_t2v_{s}_{res_name}"] = _make_t2v(f"veo_3_1_t2v_quality_{s}", landscape, upsample=upsample)
            catalog[f"veo_3_1_t2v_portrait_{s}_{res_name}"] = _make_t2v(f"veo_3_1_t2v_quality_{s}", portrait, upsample=upsample)
            catalog[f"veo_3_1_i2v_s_{s}_{res_name}"] = _make_i2v(f"veo_3_1_i2v_s_quality_{s}_fl", landscape, upsample=upsample)
            catalog[f"veo_3_1_i2v_s_portrait_{s}_{res_name}"] = _make_i2v(f"veo_3_1_i2v_s_quality_{s}_fl", portrait, upsample=upsample)
            add_alias(f"veo_3_1_t2v_landscape_{s}_{res_name}", f"veo_3_1_t2v_{s}_{res_name}")
            add_alias(f"veo_3_1_i2v_s_landscape_{s}_{res_name}", f"veo_3_1_i2v_s_{s}_{res_name}")

        add_alias(f"veo_3_1_t2v_fast_landscape_{s}", f"veo_3_1_t2v_fast_{s}")
        add_alias(f"veo_3_1_t2v_landscape_{s}", f"veo_3_1_t2v_{s}")
        add_alias(f"veo_3_1_i2v_s_fast_landscape_{s}_fl", f"veo_3_1_i2v_s_fast_{s}_fl")
        add_alias(f"veo_3_1_i2v_s_landscape_{s}", f"veo_3_1_i2v_s_{s}")
        for lite_base in ("veo_3_1_t2v_lite", "veo_3_1_i2v_lite", "veo_3_1_interpolation_lite"):
            add_alias(f"{lite_base}_landscape_{s}", f"{lite_base}_{s}_landscape")
            add_alias(f"{lite_base}_portrait_{s}", f"{lite_base}_{s}_portrait")

    # Explicit landscape and 8s aliases.
    for res_name, _ in VIDEO_UPSAMPLES:
        for base in ("veo_3_1_t2v", "veo_3_1_i2v_s"):
            add_alias(f"{base}_landscape_{res_name}", f"{base}_{res_name}")
            add_alias(f"{base}_8s_{res_name}", f"{base}_{res_name}")
            add_alias(f"{base}_portrait_8s_{res_name}", f"{base}_portrait_{res_name}")
            add_alias(f"{base}_landscape_8s_{res_name}", f"{base}_{res_name}")

    for suffix in ("", "_ultra", "_ultra_relaxed", "_ultra_4k", "_ultra_1080p"):
        add_alias(f"veo_3_1_r2v_fast_landscape{suffix}", f"veo_3_1_r2v_fast{suffix}")

    add_8s_aliases("veo_3_1_t2v_fast", "veo_3_1_t2v_fast_landscape", "veo_3_1_t2v_fast_portrait")
    add_8s_aliases("veo_3_1_t2v", "veo_3_1_t2v_landscape", "veo_3_1_t2v_portrait")
    add_8s_aliases("veo_3_1_i2v_s_fast", "veo_3_1_i2v_s_fast_fl", "veo_3_1_i2v_s_fast_portrait_fl", fl_suffix=True)
    add_8s_aliases("veo_3_1_i2v_s", "veo_3_1_i2v_s_landscape", "veo_3_1_i2v_s_portrait")
    add_8s_aliases("veo_3_1_r2v_fast", "veo_3_1_r2v_fast", "veo_3_1_r2v_fast_portrait")
    for variant in ("ultra", "ultra_relaxed"):
        add_alias(f"veo_3_1_r2v_fast_{variant}_8s", f"veo_3_1_r2v_fast_{variant}")
        add_alias(f"veo_3_1_r2v_fast_portrait_{variant}_8s", f"veo_3_1_r2v_fast_portrait_{variant}")
        add_alias(f"veo_3_1_r2v_fast_landscape_{variant}_8s", f"veo_3_1_r2v_fast_{variant}")

    for lite_base in ("veo_3_1_t2v_lite", "veo_3_1_i2v_lite", "veo_3_1_interpolation_lite"):
        add_alias(f"{lite_base}_8s_landscape", f"{lite_base}_landscape")
        add_alias(f"{lite_base}_8s_portrait", f"{lite_base}_portrait")
        add_alias(f"{lite_base}_landscape_8s", f"{lite_base}_landscape")
        add_alias(f"{lite_base}_portrait_8s", f"{lite_base}_portrait")


def build_model_catalog() -> Dict[str, Dict[str, Any]]:
    """Construct the complete Flow2API model configuration mapping."""
    catalog: Dict[str, Dict[str, Any]] = {}
    _register_image_models(catalog)
    _register_modern_video_models(catalog)
    _register_legacy_video_aliases(catalog)
    return catalog


def get_known_video_model_keys(
    catalog: Optional[Dict[str, Dict[str, Any]]] = None,
) -> set[str]:
    """Return every upstream video model_key present in the model catalog."""
    source = MODEL_CONFIG if catalog is None else catalog
    return {
        cfg["model_key"]
        for cfg in source.values()
        if cfg.get("type") == "video" and cfg.get("model_key")
    }


def list_public_model_ids(
    catalog: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Iterable[str]:
    """Return publicly listed model IDs in catalog declaration order."""
    source = MODEL_CONFIG if catalog is None else catalog
    return [model_id for model_id, cfg in source.items() if cfg.get("listed", True)]


MODEL_CONFIG: Dict[str, Dict[str, Any]] = build_model_catalog()
