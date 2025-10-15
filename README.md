# Wan 2.2 I2V (14B) — Lightning LoRA, FP8, AoT — RunPod Serverless

Run **Wan 2.2 image-to-video (I2V)** with **Lightning LoRA**, **FP8 quantization**, and optional **AoT compilation** on **RunPod Serverless**.  
Designed to be **🧨 diffusers**-compatible and friendly with **ZeroGPU⚡️** constraints.

> ⚠️ This repo is a ready-to-deploy scaffold. You still need to set the **exact model repo IDs** for Wan 2.2 I2V + Lightning LoRA and ensure licenses/weights access. FP8 & AoT are optional and require compatible wheels/flags (see notes below).

---

## Features

- Minimal **RunPod Serverless** worker (`rp_handler.py`) — one function: `handler(event)`.
- Configurable **model IDs** via environment variables.
- Optional **Lightning LoRA** merge at load time.
- Optional **FP8** quantization flag (requires compatible dependencies).
- Optional **AoT** compilation (experimental).
- Built-in **health check** and **dry-run**.
- Saves output video(s) to `/workspace/outputs`.

---

## Quick Start (RunPod Serverless)

1. **Fork or push this repo to GitHub.**
2. In RunPod:
   - Create a **Serverless** endpoint and select your repo.
   - **Start Command:**  
     ```bash
     python -u rp_handler.py
     ```
   - **Container Ports:** none (serverless queue-based).
3. **Environment Variables** (recommended):
   - `MODEL_ID` — the base I2V pipeline (e.g., Wan 2.2 I2V).  
   - `LORA_ID` — Lightning LoRA repo (optional).  
   - `USE_FP8` — set `1` to attempt FP8 (needs compatible wheels).  
   - `USE_AOT` — set `1` to attempt AoT compile (experimental).  
   - `TORCH_DTYPE` — `float16` (default), `bfloat16`, etc.
   - `SAFETENSORS_FAST_GPU` — `1` (often helps on HF models).
4. **Test** using `sample_inputs.json` via RunPod API/console.

---

## Event Schema

### Health Check
```json
{ "input": { "action": "health" } }
```

### I2V Inference (basic)
```json
{
  "input": {
    "action": "i2v",
    "prompt": "a cinematic push-in shot of a neon-lit robot",
    "image_url": "https://example.com/start_frame.png",
    "num_frames": 16,
    "seed": 42
  }
}
```

### I2V Inference (video-to-video style)
```json
{
  "input": {
    "action": "i2v",
    "prompt": "slow dolly out, dreamy bokeh",
    "init_video_url": "https://example.com/input_clip.mp4",
    "strength": 0.6
  }
}
```

> **Outputs**: A path (or list of paths) under `/workspace/outputs/*.mp4`.

---

## Model Setup

Set these **env vars** on the endpoint:

- `MODEL_ID` — e.g. `org-or-user/wan2-2-i2v-14b`  
- `LORA_ID` — e.g. `org-or-user/wan2-2-i2v-14b-lightning-lora` (optional)

> **Note**: Replace with the *actual* Hugging Face model repo IDs you have access to.  
> If the Lightning LoRA is provided as standalone adapters, they are merged at load time.

---

## FP8 & AoT Notes

- **FP8**: Often requires specific CUDA/Torch builds, or vendor libs (e.g., Transformer Engine). Enable with `USE_FP8=1` and ensure compatible wheels are in `requirements.txt` / image. If unsupported at runtime, the worker will fall back to the selected `TORCH_DTYPE`.
- **AoT**: Experimental example uses `torch.compile(..., fullgraph=True, dynamic=False)` if available; on some environments compilation might be slow or unsupported. Set `USE_AOT=1` to try; fallback is automatic.

---

## Local Dev

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -u rp_handler.py  # starts the RunPod serverless loop; locally you can call handler() directly.
```

---

## Files

```
.
├── rp_handler.py
├── app/
│   ├── model.py
│   ├── utils.py
│   └── __init__.py
├── requirements.txt
├── Dockerfile
├── runpod.yaml
├── sample_inputs.json
└── README.md
```

---

## License

Apache-2.0 (adjust as needed).
