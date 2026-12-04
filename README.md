# vllm-qwen4-35b-serve

Serve-mode image for an OICM v1.15 **Data Volume** `custom_model_server` deployment of
**Qwen4-35B-A3B** (NVFP4, from a weights DV), on the official `vllm/vllm-openai:qwen4` base.

- Entrypoint runs `vllm serve /data-volume` on `:8000` behind a FastAPI health shim on `:8080`
  (the platform traffic + health port) so the health probe stays green through the multi-minute load.
- The platform mounts the read-only weights DV at `/data-volume` (no copy, no re-download).
- Qwen4-35B-A3B shares the Qwen3.8-Flash-Next arch; the ~20 GB PLE/n-gram table is pinned in
  host RAM, so the GPU footprint fits a single `mig-1g.67gb` slice.

Tune via deployment `env_vars` (all optional): `MODEL` (default `/data-volume`), `SERVED_NAME`,
`TP` (default 1), `GPU_UTIL`, `MAX_LEN` (default 32768), `MAX_SEQS`, `KV_CACHE_DTYPE` (default
`nvfp4`), `SERVE_ARGS` (appended verbatim — add `--speculative-config` MTP,
`--disable-flashinfer-autotune`, etc. once it loads).

Image: `ghcr.io/ihubanov/vllm-qwen4-35b-serve:v1`
