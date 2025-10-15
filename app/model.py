import os
import torch
from typing import Optional
from diffusers import DiffusionPipeline
from .utils import ensure_dirs

MODEL_ID = os.getenv("MODEL_ID", "unset/MODEL_ID")
LORA_ID  = os.getenv("LORA_ID", "")
USE_FP8  = os.getenv("USE_FP8", "0") == "1"
USE_AOT  = os.getenv("USE_AOT", "0") == "1"
DTYPE    = os.getenv("TORCH_DTYPE", "float16")

DTYPE_MAP = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}
torch_dtype = DTYPE_MAP.get(DTYPE, torch.float16)

class I2VModel:
    _pipe: Optional[DiffusionPipeline] = None

    def __init__(self):
        ensure_dirs()

    def _maybe_fp8_cast(self, pipe):
        # Placeholder: True FP8 requires specialized kernels/wheels.
        if USE_FP8:
            # If unsupported, this is a no-op.
            try:
                # Some pipelines accept kwargs like 'weight_dtype' or internal casting.
                # We simply note the preference here.
                pass
            except Exception as e:
                print(f"[WARN] FP8 not available: {e}")
        return pipe

    def _maybe_aot(self, pipe):
        if USE_AOT:
            try:
                pipe = torch.compile(pipe, fullgraph=True, dynamic=False)
                print("[INFO] AoT compile attempted.")
            except Exception as e:
                print(f"[WARN] AoT compile not available: {e}")
        return pipe

    def load(self):
        if self._pipe is not None:
            return self._pipe

        if MODEL_ID.startswith("unset/"):
            raise RuntimeError("MODEL_ID is not set. Please provide a valid HF repo id.")

        print(f"[INFO] Loading pipeline: {MODEL_ID} dtype={torch_dtype}")
        pipe = DiffusionPipeline.from_pretrained(
            MODEL_ID,
            torch_dtype=torch_dtype,
            use_safetensors=True
        )

        if LORA_ID:
            try:
                print(f"[INFO] Loading/merging LoRA: {LORA_ID}")
                # Many diffusers pipelines support load_lora_weights
                pipe.load_lora_weights(LORA_ID)
                # Optional: fuse to speed up
                if hasattr(pipe, "fuse_lora"):
                    pipe.fuse_lora()
            except Exception as e:
                print(f"[WARN] Could not apply LoRA {LORA_ID}: {e}")

        pipe = pipe.to("cuda" if torch.cuda.is_available() else "cpu")
        pipe = self._maybe_fp8_cast(pipe)
        pipe = self._maybe_aot(pipe)
        self._pipe = pipe
        return self._pipe

    @torch.inference_mode()
    def i2v(self, prompt: str = "", num_frames: int = 16, **kwargs):
        pipe = self.load()
        # NOTE: Generic call since exact signature depends on the Wan I2V pipeline.
        # Common kwargs: guidance_scale, num_inference_steps, generator, strength, image/frames inputs, etc.
        steps = kwargs.get("num_inference_steps", 6)
        generator = torch.Generator(device=pipe.device).manual_seed(kwargs.get("seed", 0))

        print(f"[INFO] Running I2V: frames={num_frames}, steps={steps}, prompt='{prompt[:64]}'...")
        try:
            out = pipe(prompt=prompt, num_inference_steps=steps, generator=generator)
        except TypeError:
            # Some I2V pipelines are called with different arg names; fallback to kwargs only.
            out = pipe(**kwargs)

        # Expect output to have .frames or .videos; normalize to MP4 file path(s).
        paths = []
        try:
            videos = getattr(out, "videos", None) or getattr(out, "frames", None)
            if videos is None:
                # If pipeline returns PIL frames list; minimal mp4 mux using imageio
                from imageio import get_writer
                frames = out if isinstance(out, list) else []
                from .utils import unique_stem
                mp4_path = f"/workspace/outputs/{unique_stem('i2v')}.mp4"
                with get_writer(mp4_path, fps=8, codec="libx264") as w:
                    for fr in frames:
                        w.append_data(fr)
                paths.append(mp4_path)
            else:
                # If diffusers returns numpy tensor video(s) [B,T,H,W,C]
                import numpy as np
                from imageio import get_writer
                from .utils import unique_stem
                if isinstance(videos, torch.Tensor):
                    videos = videos.detach().cpu().numpy()
                if isinstance(videos, list):
                    arrs = [v if isinstance(v, np.ndarray) else v.detach().cpu().numpy() for v in videos]
                else:
                    arrs = [videos]
                for arr in arrs:
                    mp4_path = f"/workspace/outputs/{unique_stem('i2v')}.mp4"
                    with get_writer(mp4_path, fps=8, codec="libx264") as w:
                        for frame in arr[0]:  # assume [B,T,...], take batch 0
                            w.append_data(frame)
                    paths.append(mp4_path)
        except Exception as e:
            print(f"[WARN] Could not serialize video: {e}")
            paths = []

        return {"output_paths": paths}
