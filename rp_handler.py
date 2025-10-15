import os, json, traceback
import runpod

from app.model import I2VModel

model = I2VModel()

def _health():
    return {
        "status": "ok",
        "cuda": os.environ.get("CUDA_VISIBLE_DEVICES", "auto"),
        "model_id": os.getenv("MODEL_ID", "unset"),
        "lora_id": os.getenv("LORA_ID", ""),
        "fp8": os.getenv("USE_FP8", "0"),
        "aot": os.getenv("USE_AOT", "0"),
        "dtype": os.getenv("TORCH_DTYPE", "float16")
    }

def handler(event):
    try:
        payload = event.get("input", {}) if isinstance(event, dict) else {}
        action = payload.get("action", "i2v")

        if action == "health":
            return _health()

        if action == "dry-run":
            # Only attempt to load the model
            model.load()
            return {"status": "loaded", "details": _health()}

        if action == "i2v":
            prompt = payload.get("prompt", "")
            # other optional kwargs
            num_frames = int(payload.get("num_frames", 16))
            kwargs = {k: v for k, v in payload.items() if k not in {"action","prompt","num_frames"}}
            return model.i2v(prompt=prompt, num_frames=num_frames, **kwargs)

        return {"error": f"Unknown action '{action}'"}

    except Exception as e:
        return {"error": str(e), "traceback": traceback.format_exc()}

runpod.serverless.start({"handler": handler})
