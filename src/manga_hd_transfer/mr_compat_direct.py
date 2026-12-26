"""MR full-page replacement: local Koharu detections and binary donor overlay."""
from pathlib import Path
import time
import hashlib
import gc
import cv2
import numpy as np
from .mr_compat_compose import compose

COMMIT = "manga-remake-ui-v1.0.5"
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
    raise ValueError("MR 模式需要本机已安装的 Koharu 模型（1152 ONNX 或本机 HighRes/1152 目录）；不会下载模型，也不会回退旧 Direct。")


def model_session(path):
    path = Path(resolve_local_model(path))
    if path.is_dir():
        return {"kind": "native", "path": str(path)}
    if not path.is_file() or path.suffix.lower() != ".onnx":
        raise ValueError("MR 模式需要本机已安装的 Koharu 模型（1152 ONNX 或本机 HighRes/1152 目录）；不会下载模型，也不会回退旧 Direct。")
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    options.enable_cpu_mem_arena = False
    options.enable_mem_pattern = False
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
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


def render(base, top, model_path, *, coverage=None, stopped=lambda: False, session=None, prior=None):
    if base.shape != top.shape or base.ndim != 3 or base.shape[2] != 3:
        raise ValueError("已配准图像尺寸不一致")
    start = time.monotonic()
    if stopped():
        raise ValueError("已停止")
    own = session is None
    model_path = resolve_local_model(model_path) if own or not session else model_path
    if own:
        session = model_session(model_path)
    native_meta = {}
    try:
        if isinstance(session, dict) and session.get("kind") == "native":
            raw, native_meta = detect_native(session["path"], base)
        else:
            raw = detect(session, base)
        if stopped():
            raise ValueError("已停止")
        from .mr_roma_refine import maybe_refine
        refined, roma_audit = maybe_refine(base, top, raw)
        if isinstance(session, dict) and session.get("kind") == "native":
            translated, translated_meta = detect_native(session["path"], refined)
            native_meta = {"base": native_meta, "donor": translated_meta}
        else:
            translated = detect(session, refined)
            translated_meta = {}
    finally:
        if own:
            del session
            gc.collect()
    if stopped():
        raise ValueError("已停止")
    prior_mask = np.zeros(base.shape[:2], np.uint8) if prior is None else np.asarray(prior, np.uint8)
    mask, txt = compose(base, refined, raw, translated, prior_mask)
    removed = 0
    if coverage is not None:
        cov = np.asarray(coverage, dtype=bool)
        if cov.shape != mask.shape:
            raise ValueError("配准范围无效")
        removed = int(np.count_nonzero((mask > 0) & ~cov))
        mask[~cov] = 0
    on = mask > 0
    out = np.where(on[..., None], refined, base)
    assert np.array_equal(out[~on], base[~on]) and np.array_equal(out[on], refined[on])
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
        "raw_counts": [len(x) for x in raw],
        "donor_counts": [len(x) for x in translated],
        "mask_pixels": int(on.sum()),
        "outside_mask_changed": 0,
        "exact_donor_pixels": int(on.sum()),
        "coverage_clipped_px": removed,
        "elapsed_seconds": round(time.monotonic() - start, 3),
        "model_sha256": digest,
        "native": native_meta or None,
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
