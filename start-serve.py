#!/usr/bin/env python3
"""Platform custom-model-server entrypoint (SERVE mode) for Qwen4-35B-A3B (NVFP4).

Runs the official `vllm/vllm-openai:qwen4` vLLM as a plain model server for a platform v1.15
"Data Volume" deployment: vLLM on :8000 reading the weights from the read-only DV the platform
mounts at /data-volume (no copy), behind serve_shim on :8080 (the platform's traffic + health
port). No Jupyter.

Qwen4-35B-A3B arch == Qwen3.8-Flash-Next family (vLLM-supported). The ~20 GB PLE/n-gram table
is kept in pinned HOST memory by vLLM, so GPU footprint is far smaller than the on-disk size —
which is why a single mig-1g.67gb slice is viable.

Defaults are CONSERVATIVE for a tight MIG slice (TP=1, capped context, no speculative MTP).
Tune via the deployment's env_vars — all optional:
  MODEL (default /data-volume), SERVED_NAME, TP, GPU_UTIL, MAX_LEN, MAX_SEQS,
  KV_CACHE_DTYPE (default nvfp4), SERVE_ARGS (appended verbatim — add --speculative-config,
  --disable-flashinfer-autotune, --attention-config.indexer_kv_dtype fp8, etc. here once it loads).
Logs go to stdout (the platform workload logs).
"""
import os
import shlex
import subprocess
import threading
import time

import uvicorn

MODEL = os.environ.get("MODEL", "/data-volume")

cache = "/tmp/.cache"
for k, v in {"XDG_CACHE_HOME": cache, "VLLM_CACHE_ROOT": cache + "/vllm",
             "TRITON_CACHE_DIR": cache + "/triton", "FLASHINFER_WORKSPACE_BASE": cache}.items():
    os.environ.setdefault(k, v)


def serve():
    args = [
        "vllm", "serve", MODEL,
        "--host", "127.0.0.1", "--port", "8000",
        "--served-model-name", os.environ.get(
            "SERVED_NAME", "dealignai/Qwen4-35B-A3B-UNCENSORED-NVFP4"),
        "--tensor-parallel-size", os.environ.get("TP", "1"),
        "--max-model-len", os.environ.get("MAX_LEN", "32768"),
        "--gpu-memory-utilization", os.environ.get("GPU_UTIL", "0.9"),
        "--max-num-seqs", os.environ.get("MAX_SEQS", "16"),
        "--kv-cache-dtype", os.environ.get("KV_CACHE_DTYPE", "nvfp4"),
        "--enable-prefix-caching",
        "--trust-remote-code",
        "--enable-auto-tool-choice",
        "--tool-call-parser", "qwen4",
        "--reasoning-parser", "qwen4",
    ] + shlex.split(os.environ.get("SERVE_ARGS", ""))
    while True:
        print("[start-serve] launching: " + " ".join(args), flush=True)
        rc = subprocess.call(args)
        print(f"[start-serve] vllm exited {rc}; restarting in 15s", flush=True)
        time.sleep(15)


threading.Thread(target=serve, daemon=True).start()
uvicorn.run("serve_shim:app", host="0.0.0.0", port=8080, app_dir="/app", timeout_keep_alive=75)
