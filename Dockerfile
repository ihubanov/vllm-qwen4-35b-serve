# SERVE-MODE image for an OICM v1.15 "Data Volume" custom_model_server deployment of
# Qwen4-35B-A3B (NVFP4). Base = the official vLLM Qwen4 image (public on Docker Hub).
# The entrypoint runs a plain model server, not Jupyter:
#   serve_shim on :8080 (the platform traffic + health port) proxies to `vllm serve /data-volume`
#   on :8000. The platform mounts the weights DV read-only at /data-volume (no copy, no re-download).
FROM vllm/vllm-openai:qwen4

USER root
ENV DEBIAN_FRONTEND=noninteractive
RUN ln -sf "$(command -v python3)" /usr/local/bin/python \
 && apt-get update && apt-get install -y --no-install-recommends tini curl \
 && rm -rf /var/lib/apt/lists/*

RUN python -m pip install --no-cache-dir "fastapi>=0.110" "uvicorn[standard]>=0.29" "httpx>=0.27" \
 && python -c "import torch,vllm;print('torch',torch.__version__,'vllm',vllm.__version__)"
COPY serve_shim.py start-serve.py /app/
RUN chmod 755 /app/start-serve.py && (useradd --uid 10000 -M -d /tmp runner || true)

# the platform runs the container as a non-root uid with no passwd entry; only /tmp is writable.
ENV HOME=/tmp USER=runner LOGNAME=runner HF_HUB_OFFLINE=1 \
    VLLM_USE_FLASHINFER_MOE_FP4=1 VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 PYTHONUNBUFFERED=1
WORKDIR /app
USER 10000
EXPOSE 8080 8000
ENTRYPOINT ["tini", "-g", "--"]
CMD ["python3", "/app/start-serve.py"]
