"""Reuse the local Novel Formatter ONNX assets without installing anything."""

import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

NOVEL_ROOT = Path.home() / "Desktop/Novel-formatter"
OCR_ROOT = NOVEL_ROOT / ".ocr-runtimes"
SHARED_PYTHON = NOVEL_ROOT / ".venv-ndlocr-lite/bin/python"
HAYAI_ROOT = OCR_ROOT / "hayai-supernova-onnx-int8"
NDL_SOURCE = OCR_ROOT / "ndlocr-lite/src"
HAYAI_FILES = (
    "inference_onnx.py", "hayai_onnx_config.json", "pos_embedding.npy",
    "tokenizer.json", "hayai_prefill_int8.onnx", "hayai_decode_int8.onnx",
)


def shared_hayai_ready() -> bool:
    return (sys.platform == "darwin" and os.access(SHARED_PYTHON, os.X_OK)
            and all((HAYAI_ROOT / name).is_file() for name in HAYAI_FILES))


def use_shared_hayai(backend: str) -> bool:
    return backend == "onnx_int8" or (backend == "auto" and shared_hayai_ready())


def shared_ndl_ready() -> bool:
    models = (
        "deim-s-1024x1024-261124.onnx",
        "parseq-ndl-24x256-30-tiny-499epoch-261124.onnx",
        "parseq-ndl-24x384-50-tiny-278epoch-261124.onnx",
        "parseq-ndl-24x768-100-tiny-153epoch-261124.onnx",
    )
    return (sys.platform == "darwin" and os.access(SHARED_PYTHON, os.X_OK)
            and (NDL_SOURCE / "ocr.py").is_file()
            and all((NDL_SOURCE / "model" / name).is_file() for name in models))


_HAYAI_RUNNER = """
import json, platform, sys
from pathlib import Path
from PIL import Image
root = Path(sys.argv[1])
sys.path.insert(0, str(root))
from inference_onnx import HayaiONNXPipeline

def _providers():
    cpu = ["CPUExecutionProvider"]
    try:
        import onnxruntime as ort
        apple = platform.system() == "Darwin" and platform.machine().lower() in {"arm64", "aarch64"}
        if apple and "CoreMLExecutionProvider" in set(ort.get_available_providers()):
            cache = Path.home() / "Library" / "Caches" / "Folirina" / "hayai-coreml"
            cache.mkdir(parents=True, exist_ok=True)
            return [
                ("CoreMLExecutionProvider", {
                    "ModelFormat": "MLProgram",
                    "MLComputeUnits": "ALL",
                    "RequireStaticInputShapes": "0",
                    "ModelCacheDirectory": str(cache),
                }),
                "CPUExecutionProvider",
            ]
    except Exception:
        pass
    return cpu

providers = _providers()
try:
    pipe = HayaiONNXPipeline(root, precision="int8", providers=providers, num_threads=4)
except Exception:
    pipe = HayaiONNXPipeline(root, precision="int8", providers=["CPUExecutionProvider"], num_threads=4)
images = []
for filename in sys.argv[4:]:
    with Image.open(filename) as image:
        images.append(image.convert("RGB"))
rows = pipe.ocr(images, max_patches=int(sys.argv[2]), batch_size=8)
Path(sys.argv[3]).write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
"""


def recognize_hayai_batch(images, max_patches: int) -> dict:
    from .io_utils import write_image

    if not shared_hayai_ready():
        raise RuntimeError("未找到 Novel Formatter 的 Hayai v2.7 ONNX INT8 运行环境。")
    if not images:
        return {"results": []}
    with TemporaryDirectory(prefix="folirina-hayai-onnx-") as directory:
        work = Path(directory)
        files = []
        for index, image in enumerate(images):
            path = work / f"{index}.png"
            write_image(path, image)
            files.append(str(path))
        output = work / "result.json"
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        env.pop("PYTHONHOME", None)
        env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1")
        process = subprocess.run(
            [str(SHARED_PYTHON), "-c", _HAYAI_RUNNER, str(HAYAI_ROOT),
             str(min(384, max(128, int(max_patches)))), str(output), *files],
            cwd=work, env=env, capture_output=True, text=True, timeout=300,
        )
        if process.returncode:
            raise RuntimeError(f"Hayai ONNX INT8 识别失败：{process.stderr[-4000:]}")
        texts = json.loads(output.read_text(encoding="utf-8"))
        if not isinstance(texts, list) or len(texts) != len(images) or not all(isinstance(text, str) for text in texts):
            raise RuntimeError("Hayai ONNX 返回的文字数量与输入不一致。")
    return {"results": [
        {"text": text.strip(), "device": "cpu", "precision": "int8", "engine_backend": "novel_formatter_onnx_int8",
         "confidence_source": "assumed", "batched": len(images) > 1}
        for text in texts
    ]}
