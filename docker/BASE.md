# Base image: `vllm/vllm-tpu:v0.33.0` on `v5litepod-1` (us-west4-a)

| Component | Version / commit | Editable install |
|---|---|---|
| vllm | `7b77ed581d92fa14e34ab43344837bb1ca1b4257` | `/workspace/vllm` |
| tpu-inference | `a14edd7a4af7d7597638da5bf36b4e440a203bba` | `/workspace/tpu_inference` |
| jax / jaxlib | 0.11.2 | |
| libtpu | 0.0.48 | |
| tpu-info | 0.7.1 | |
| flywheel-tpu | 0.4.0 | |

Compile cache: `VLLM_XLA_CACHE_PATH` (default `~/.cache/vllm/xla_cache`), passed to JAX as `jax_compilation_cache_dir`.
