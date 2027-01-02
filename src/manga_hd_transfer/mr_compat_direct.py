"""MR full-page replacement: local Koharu detections and binary donor overlay."""
from pathlib import Path
import os
import platform
import time
import hashlib
import gc
import cv2
import numpy as np
from .mr_compat_align import _DEFAULT_ALIGN_OPTS, _apply_top_sharpen, _clean_oob_pixels, _post_align_top
from .mr_compat_compose import MASK_COVERAGE_PLAIN_BUBBLE, UPSTREAM_COMMIT, _LAST_COMPOSE_STATS, _detect_oob_border, changed_lettering_prior, compose
from .mr_ctd_prior import open_local_ctd, predict_prob_map
from .mr_compat_lettering import (
    complete_matching_lettering, expand_open_lettering, preserve_open_colored_sfx, repair_background_conflicts,
)

COMMIT = UPSTREAM_COMMIT
MODEL_SIZE = 1152


def resolve_local_model(path=""):
    from . import roundtrip_service as service
    chosen = Path(path).expanduser() if path else None
    if chosen and chosen.is_file() and chosen.suffix.lower() == ".onnx":
        return str(chosen)
    if chosen and chosen.is_dir() and (chosen / "model.safetensors").is_file():
        return str(chosen)
    found = service.existing_model(None, remembered=str(path or ""))
    if found:
        return found
    from .model_use import resolve_model_for_use
    return str(resolve_model_for_use("koharu_layout", path or None))


def _cpu_threads():
    cores = max(1, int(os.cpu_count() or 2))
    if platform.system() == "Darwin":
        return max(2, min(cores, 8))
    return max(2, min(cores, 4))


def _coreml_cache_dir():
    configured = os.environ.get("FOLIRINA_COREML_CACHE", "").strip()
    root = Path(configured).expanduser() if configured else Path.home() / "Library" / "Caches" / "Folirina" / "mr-coreml"
    root.mkdir(parents=True, exist_ok=True)
    return str(root)


def inference_providers():
    """Prefer a GPU execution provider, then fall back to CPU.

    Apple Silicon uses CoreML.  Windows and Linux use CUDA when the installed
    ONNX Runtime exposes it, which is the same split comic-translate uses with
    onnxruntime-gpu.  DirectML is the Windows fallback used by BallonsTranslator
    forks and manga-translator-ui for AMD/Intel adapters.  CPU stays last.
    """
    try:
        from .windows_gpu_runtime import load_onnxruntime
        ort = load_onnxruntime()
        available = {str(item) for item in ort.get_available_providers()}
    except Exception:
        return ["CPUExecutionProvider"]
    apple = platform.system() == "Darwin" and platform.machine().lower() in {"arm64", "aarch64"}
    if apple and "CoreMLExecutionProvider" in available:
        return ["CoreMLExecutionProvider", "CPUExecutionProvider"]
    preferred = str(os.environ.get("MHD_VISION_DEVICE", "") or "").strip().lower()
    if preferred == "cpu":
        return ["CPUExecutionProvider"]
    if "CUDAExecutionProvider" in available:
        from .windows_gpu_runtime import preload_cuda_libraries
        preload_cuda_libraries()
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    if platform.system() == "Windows" and "DmlExecutionProvider" in available:
        return ["DmlExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def _open_onnx_session(path):
    from .windows_gpu_runtime import load_onnxruntime
    ort = load_onnxruntime()
    options = ort.SessionOptions()
    options.intra_op_num_threads = _cpu_threads()
    options.inter_op_num_threads = 1
    providers = inference_providers()
    if providers[0] == "CoreMLExecutionProvider":
        from .onnx_coreml import coreml_provider_options
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        provider_options = [
            coreml_provider_options(compute_units="gpu", cache_dir=_coreml_cache_dir(), static_shapes=True),
            {},
        ]
        try:
            return ort.InferenceSession(
                str(path), sess_options=options, providers=providers, provider_options=provider_options
            )
        except Exception:
            pass
    elif providers[0] in {"CUDAExecutionProvider", "DmlExecutionProvider"}:
        # DirectML rejects the memory-pattern planner used by the CPU session.
        options.enable_mem_pattern = False
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        try:
            return ort.InferenceSession(str(path), sess_options=options, providers=providers)
        except Exception:
            pass
    options.enable_cpu_mem_arena = False
    options.enable_mem_pattern = False
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


def model_session(path):
    path = Path(resolve_local_model(path))
    if path.is_dir():
        return {"kind": "native", "path": str(path)}
    if not path.is_file() or path.suffix.lower() != ".onnx":
        raise ValueError("MR 模式需要本机已安装的 Koharu 模型（1152 ONNX 或本机 HighRes/1152 目录）；不会下载模型，也不会回退旧 Direct。")
    session = _open_onnx_session(path)
    incoming = session.get_inputs()[0]
    if incoming.name != "input" or tuple(incoming.shape[-2:]) != (MODEL_SIZE, MODEL_SIZE) or not {"dets", "labels", "masks"}.issubset({x.name for x in session.get_outputs()}):
        raise ValueError("MR 模式的本机 ONNX 必须是已验证的 1152 Koharu 检测导出；不会改用下载模型。")
    return session


def detect_onnx(session, image):
    h, w = image.shape[:2]
    array = cv2.resize(image, (MODEL_SIZE, MODEL_SIZE), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255
    array = (array - np.float32([.485, .456, .406])) / np.float32([.229, .224, .225])
    boxes, logits, masks = session.run(["dets", "labels", "masks"], {"input": np.ascontiguousarray(array.transpose(2, 0, 1)[None])})
    logits = logits[0, :, :4]
    labels = logits.argmax(-1)
    scores = 1 / (1 + np.exp(-np.clip(logits.max(-1), -60, 60)))
    groups = [[] for _ in range(4)]
    for i in np.argsort(-scores):
        k = int(labels[i])
        if scores[i] < (.35, .40, .40, .50)[k]:
            continue
        mask = cv2.resize(masks[0, i].squeeze(), (w, h), interpolation=cv2.INTER_LINEAR) > 0
        if not mask.any():
            continue
        if k in (2, 3) and any(np.count_nonzero(mask & old) > .72 * np.count_nonzero(mask | old) for old in groups[k]):
            continue
        groups[k].append(mask)
    return groups


def detect_native(model_dir, image_rgb):
    from .koharu_mr_groups import decode_groups
    from .vision_runtime import run_koharu_mr_groups
    bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    payload = run_koharu_mr_groups(bgr, model_dir=str(model_dir), device="auto")
    return decode_groups(payload.get("groups"), image_rgb.shape[:2]), payload


def detect(session, image):
    if isinstance(session, dict) and session.get("kind") == "native":
        groups, _ = detect_native(session["path"], image)
        return groups
    return detect_onnx(session, image)


def render(base, top, model_path, *, coverage=None, stopped=lambda: False, session=None, prior=None,
           native_top=None, options=None, donor_out=None, matrix=None, replace_sfx=True):
    """Replace lettering on ``base`` with pixels from the translated page.

    ``top`` is the donor already registered onto ``base``. When ``native_top``
    (the unwarped donor) is given and RoMa V2 is available, the donor is warped
    once from its native pixels. Without RoMa, residual drift is corrected from
    matched artwork, again from the native pixels when ``matrix`` is given.
    ``donor_out`` receives the final aligned donor.
    """
    if base.shape != top.shape or base.ndim != 3 or base.shape[2] != 3:
        raise ValueError("已配准图像尺寸不一致")
    cov = None if coverage is None else np.asarray(coverage, dtype=bool)
    if cov is not None and cov.shape != base.shape[:2]:
        raise ValueError("配准范围无效")
    opts = dict(_DEFAULT_ALIGN_OPTS, **(options or {}))
    start = time.monotonic()
    if stopped():
        raise ValueError("已停止")
    from .mr_roma_refine import local_roma_available, maybe_refine
    use_native = native_top is not None and local_roma_available()
    source_top = native_top if use_native else top
    ctd, prior_audit = (None, {"prior_source": "caller"}) if prior is not None else open_local_ctd()
    prior_mask = None if prior is None else np.asarray(prior, np.uint8)
    top_prior = None
    if ctd is not None:
        prior_mask = predict_prob_map(ctd, base)
        top_prior = predict_prob_map(ctd, source_top)
    own = session is None
    model_path = resolve_local_model(model_path) if own or not session else model_path
    if own:
        session = model_session(model_path)
    native_meta = {}
    inference_provider = "native"
    try:
        if isinstance(session, dict) and session.get("kind") == "native":
            raw, native_meta = detect_native(session["path"], base)
            inference_provider = str((native_meta or {}).get("device") or "native")
        else:
            try:
                inference_provider = str(session.get_providers()[0])
            except Exception:
                inference_provider = "CPUExecutionProvider"
            raw = detect(session, base)
        if stopped():
            raise ValueError("已停止")
        refined, in_bounds, warped_prior, roma_audit = maybe_refine(
            base, source_top, raw, options=opts, top_prior=top_prior,
        )
        residual_audit = {}
        if in_bounds is None:
            refined = top
            base_gray, top_gray = (cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) for img in (base, top))
            in_bounds = ~_detect_oob_border(base_gray, top_gray) if cov is None else cov.copy()
            if top_prior is not None:
                warped_prior = predict_prob_map(ctd, top) if use_native else top_prior
            from .mr_compat_register import refine_registration
            refined, in_bounds, warped_prior, residual_audit = refine_registration(
                base, refined, in_bounds, raw, native=native_top, matrix=matrix, top_prior=warped_prior,
                resample_filter=opts["resample_filter"],
            )
            metrics = {}
        else:
            metrics = roma_audit["roma_metrics"]
            if not use_native and cov is not None:
                in_bounds = in_bounds & cov
        base_prior = prior_mask
        refined, in_bounds, tone_status, prior_mask = _post_align_top(
            base, refined, in_bounds, metrics, opts, prior_mask, warped_prior,
        )
        priors = None
        if ctd is not None and base_prior is not None and warped_prior is not None:
            priors = (base_prior, np.where(in_bounds, warped_prior, np.uint8(0)))
        if isinstance(session, dict) and session.get("kind") == "native":
            translated, translated_meta = detect_native(session["path"], refined)
            native_meta = {"base": native_meta, "donor": translated_meta}
        else:
            translated = detect(session, refined)
            from .koharu_mr_groups import encode_groups
            native_meta = {"base": {"groups": encode_groups(raw)}, "donor": {"groups": encode_groups(translated)}}
    finally:
        if own:
            del session
            gc.collect()
    if stopped():
        raise ValueError("已停止")
    # SFX switch off: Koharu EFFECT regions (both pages) become an
    # exclusion zone.  They must not seed compose/lettering, and no
    # later stage may write inside them, so the Japanese sound
    # effects survive pixel-exact while TEXT/bubbles still replace.
    # TEXT masks are protected from the zone so bubble text that
    # overlaps an effect is never cut.
    sfx_zone = None; sfx_counts = (0, 0)
    if not replace_sfx:
        from .mr_compat_compose import EFFECT as _EFFECT, TEXT as _TEXT, grow as _grow
        zone = np.zeros(base.shape[:2], bool)
        for grp in (raw, translated):
            for m in grp[_EFFECT]:
                zone |= np.asarray(m, dtype=bool)
        text_zone = np.zeros(base.shape[:2], bool)
        for grp in (raw, translated):
            for m in grp[_TEXT]:
                text_zone |= np.asarray(m, dtype=bool)
        sfx_zone = _grow(zone, 3) & ~_grow(text_zone, 2)
        raw = [list(g) for g in raw]; translated = [list(g) for g in translated]
        sfx_counts = (len(raw[_EFFECT]), len(translated[_EFFECT]))
        raw[_EFFECT] = []; translated[_EFFECT] = []
        if prior_mask is not None:
            prior_mask = np.where(sfx_zone, np.uint8(0), prior_mask)
    if prior_mask is None:
        prior_mask = changed_lettering_prior(base, refined, raw, translated)
        if sfx_zone is not None:
            prior_mask = np.where(sfx_zone, np.uint8(0), prior_mask)
    mask, txt = compose(base, refined, raw, translated, prior_mask, valid_bounds=in_bounds, mask_expand=opts["mask_expand"],
                        mask_coverage=opts["mask_coverage"])
    compose_stats = dict(_LAST_COMPOSE_STATS)
    mask = np.where(mask >= 128, 255, 0).astype(np.uint8)
    refined = _clean_oob_pixels(base, _apply_top_sharpen(refined, opts["sharpen_level"]), in_bounds, mask)
    if donor_out is not None:
        donor_out["aligned"] = refined
    cover = mask > 0
    limit = in_bounds | cover
    composed = cover
    cover, plate_audit = expand_open_lettering(base, refined, raw, translated, cover, in_bounds)
    cover, match_audit = complete_matching_lettering(base, refined, raw, translated, cover, in_bounds)
    if sfx_zone is not None:
        cover = cover & ~sfx_zone
    out, cover, repair_audit = repair_background_conflicts(
        base, refined, raw, translated, cover, limit, priors=priors, recovered=cover & ~composed,
        whole_bubbles=opts["mask_coverage"] == MASK_COVERAGE_PLAIN_BUBBLE, stroke_prior=prior_mask,
    )
    if sfx_zone is not None:
        # Final guarantee, whatever earlier stages decided.
        cover = cover & ~sfx_zone
        out = out.copy(); out[sfx_zone] = base[sfx_zone]
        txt = np.where(sfx_zone, np.uint8(0), txt)
    # Open coloured sound effects stay on the Japanese page. A CTD stroke
    # prior marks their fills, and a white donor fill then paints over the
    # Japanese colour. Bubble rooms are excluded, so dialogue replacement
    # is unchanged.
    cover, out, sfx_keep_audit = preserve_open_colored_sfx(
        base, refined, raw, translated, cover, out,
    )
    if sfx_keep_audit["open_sfx_preserved_pixels"]:
        txt = np.where(cover, txt, np.uint8(0))
    mask = cover.astype(np.uint8) * 255
    on = cover
    assert np.array_equal(out[~on], base[~on])
    model_file = Path(model_path) if model_path else None
    digest = None
    if own and model_file is not None:
        target = model_file / "model.safetensors" if model_file.is_dir() else model_file
        if target.is_file():
            digest = hashlib.sha256(target.read_bytes()).hexdigest()
    audit = {
        "mode": "mr_compat_direct",
        "upstream": COMMIT,
        "model": "local_koharu",
        "model_path": str(model_path),
        "full_replace": True,
        "replace_sfx": bool(replace_sfx),
        "sfx_zone_pixels": int(np.count_nonzero(sfx_zone)) if sfx_zone is not None else 0,
        "sfx_effect_counts": list(sfx_counts),
        "raw_counts": [len(x) for x in raw],
        "donor_counts": [len(x) for x in translated],
        "mask_pixels": int(on.sum()),
        "outside_mask_changed": 0,
        "exact_donor_pixels": int(np.count_nonzero(on & np.all(out == refined, axis=2))),
        **plate_audit,
        **match_audit,
        **repair_audit,
        **sfx_keep_audit,
        **prior_audit,
        "compose_stats": compose_stats,
        "align_options": opts,
        "native_top_used": bool((use_native and roma_audit.get("roma_used")) or (
            native_top is not None and matrix is not None
            and residual_audit.get("residual_align") in ("homography", "smooth"))),
        **residual_audit,
        "tone_status": tone_status,
        "rim_trim_px": int(metrics.get("rim_trim_px", 0)),
        "in_bounds_pct": float(metrics.get("in_bounds_pct", 100.0)),
        "elapsed_seconds": round(time.monotonic() - start, 3),
        "model_sha256": digest,
        "native": native_meta or None,
        "inference_provider": inference_provider,
        "inference_device": "gpu" if inference_provider in {"CoreMLExecutionProvider", "mps", "cuda"} else inference_provider,
        **roma_audit,
    }
    return out, mask, txt, audit


def preview(jp, cn, registered, meta, out, model_path, *, stopped=lambda: False):
    from . import roundtrip_service as service
    from .roundtrip_composite import read
    jp, cn = Path(jp), Path(cn)
    aligned = Path(registered["path"])

    def verified():
        return (service.sha(jp) == meta["source_sha256"] and service.sha(cn) == registered["return_sha256"]
                and service.sha(aligned) == registered["aligned_sha256"])

    if not verified() or registered.get("metrics", {}).get("origin") not in {"imported_project", "workspace_cache", "reverified_project_pair"}:
        raise ValueError("MR 直覆需要已核验的同页配准。")
    base, top = read(jp), read(aligned)
    result, mask, txt, audit = render(base, top, model_path, stopped=stopped)
    if not verified() or stopped():
        raise ValueError("处理中输入变化或已停止")
    prefix = jp.stem + "-mr-compat"
    paths = {k: service.workspace_path(out, Path("04_一键预览") / (prefix + suffix + ".png")) for k, suffix in [("output", ""), ("mask", "-mask"), ("text", "-text")]}
    if any(p.resolve() in {jp.resolve(), cn.resolve(), aligned.resolve()} for p in paths.values()):
        raise ValueError("预览不能覆盖输入")
    for k, image in [("output", result), ("mask", mask), ("text", txt)]:
        service.save_png(paths[k], image)
    audit.update(source_sha256=meta["source_sha256"], return_sha256=registered["return_sha256"], aligned_sha256=registered["aligned_sha256"],
                 output_sha256=service.sha(paths["output"]), mask_name=paths["mask"].name, mask_sha256=service.sha(paths["mask"]), pending={}, approved_for_publication=False)
    service.save_document(service.workspace_sidecar(out, paths["output"]), audit)
    return paths["output"], {}
