import os, hashlib, time, requests, pathlib, uuid

OUT_DIR = "/workspace/outputs"

def ensure_dirs():
    pathlib.Path(OUT_DIR).mkdir(parents=True, exist_ok=True)

def unique_stem(prefix="out"):
    ts = int(time.time())
    rid = uuid.uuid4().hex[:8]
    return f"{prefix}_{ts}_{rid}"

def download_to(path, url):
    r = requests.get(url, stream=True, timeout=60)
    r.raise_for_status()
    with open(path, "wb") as f:
        for chunk in r.iter_content(chunk_size=8192):
            f.write(chunk)
    return path
