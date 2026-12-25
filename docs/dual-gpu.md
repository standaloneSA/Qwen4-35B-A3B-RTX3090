# Dual-GPU deployment (experimental)

Run two complete, independent copies of the tested single-card checkpoint on separate GPUs.
Shepherd Model Gateway (SMG) routes OpenAI-compatible HTTP requests across them. No tensor
parallelism, NCCL collectives, additional model downloads, or Kubernetes are required.

The original `docker-compose.yml` remains the single-GPU configuration. The new
`docker-compose.dual.yml` is a **standalone** Compose file, not an overlay. It uses a different
Compose project and private network; both GPU services share the model bind mount read-only,
have independent writable cache volumes and are assigned a specific GPU. The gateway has a
version-pinned image, a cache-aware routing policy, private admin listener, loopback-only
Prometheus port and a required API key shared with the engines.

## Prerequisites

- Two supported SM86 GPUs with enough memory to run the single-card configuration independently.
- A working NVIDIA Container Toolkit installation, compatible host driver and already-tested checkpoint.
- Docker Compose v2 (including service health dependency support).
- Sufficient host RAM; both engines allocate their own pinned host weights and runtime state.
  Start the first engine before the second (the health dependency does this automatically).
  A 64 GiB system is a reasonable test candidate, not a guarantee. Monitor available RAM and swap.
- The model filesystem must actually be mounted before starting containers.

## Launch

If you have an existing working single-GPU checkout, stop it before launching dual mode.
Run the following from the appropriate checkout (do not delete either cache volume):

```bash
# In the original single-GPU checkout:
docker compose down
# In the updated checkout:
cp .env.example .env  # only if .env does not already exist
```

Set `MODELS_DIR` to your checkpoint parent (e.g. `/mnt/data/models/qwen4-rtx3090`),
and set `VLLM_API_KEY` to a strong local secret. Keep `BIND=127.0.0.1` unless other
machines need access. Set `BIND=0.0.0.0` only on a trusted/firewalled network;
use TLS through a trusted reverse proxy if the connection crosses an untrusted network.
Never commit .env files or credentials.

The default GPU IDs are 0 and 1. Set `GPU0_ID` and `GPU1_ID` to different GPU indices
or UUIDs if needed. Both engines inherit the same single-GPU tuning settings from .env
(`LEN`, `KVMEM`, `KV`, `SPEC`, etc.). Do not set tensor/data parallel flags in `EXTRA_ARGS`.

```bash
# Validate without printing interpolated secrets
docker compose -f docker-compose.dual.yml config --quiet

# If the known-good patched image already exists locally, do NOT rebuild it.
docker image inspect qwen4-rtx3090:latest >/dev/null
# Only if missing (the upstream base tag is mutable):
# docker compose -f docker-compose.dual.yml build qwen4-gpu0

docker compose -f docker-compose.dual.yml up -d
docker compose -f docker-compose.dual.yml ps
docker compose -f docker-compose.dual.yml logs -f
```

First startup may take a while because the engines initialize in sequence and use fresh
compilation cache volumes. The gateway starts once both health checks pass. The only
published inference port is the gateway (same BIND/PORT as before); engine and admin
ports aren't published. Metrics are on localhost:29000 by default.

If memory pressure prevents both engines from loading, stop dual mode and return to single
mode. Do not disable swap safeguards or increase memory allocations to force a launch.

## Test the gateway

Export the same key from your environment (do not enter real secrets in command history).
Benchmarks accept VLLM_API_KEY, falling back to OPENAI_API_KEY. When neither is set,
unauthenticated single-GPU benchmarks still work.

```bash
read -rsp 'API key: ' VLLM_API_KEY; echo
export VLLM_API_KEY
curl -fsS http://localhost:8000/v1/models -H "Authorization: Bearer $VLLM_API_KEY"
python3 bench/api_checks.py
python3 bench/fresh_decode.py --out benchmark-dual-fresh.json
python3 bench/dual_throughput.py --users 1,2,4,8,16 --reps 3 --out benchmark-dual.json
curl -fsS http://127.0.0.1:29000/metrics
```

Run the same throughput command on the single-GPU deployment for comparison. It reports
total completion tokens / elapsed wall time (including prefill), not each request's
decode-only rate. The test uses distinct prompts and actual response usage counts.
Watch nvidia-smi during the concurrent test to confirm both cards are doing work.
The fresh benchmark's optional speculation counters and sustained.py are engine-specific;
gateway metrics are not identical to vLLM engine metrics. For those measurements use a direct
single-engine endpoint instead.

SMG's HTTP cache-aware policy estimates cache locality from previously routed prefixes;
it does not read actual cache contents or guarantee session affinity. Expect it to
spread sufficiently diverse concurrent requests and to prefer warm prefixes when possible.
A single request still runs on only one GPU and has the configured per-engine context limit.

The gateway exposes public read-only endpoints such as model listings, even with inference
authentication enabled. Admin routes use an unpublished internal listener. The default key
is shared by both workers and the gateway; this is a trusted single-user deployment, not
a multi-tenant security boundary.

## Stop / revert

```bash
docker compose -f docker-compose.dual.yml down
# In the original single-GPU checkout:
docker compose up -d
```

Use no `-v` flag to retain compilation caches.

## References

- [SMG 1.14.0 documentation](https://lightseek.org/smg/v1.14.0/getting-started)
- [Gateway configuration and authentication](https://lightseek.org/smg/v1.14.0/reference/configuration)
- [Cache-aware routing](https://lightseek.org/smg/v1.13.0/concepts/routing/cache-aware)

This deployment needs an on-hardware smoke test with the custom vLLM build before it can be
considered validated. In particular, validate tool calls, structured output, streaming,
both worker registrations, simultaneous GPU utilization, RAM pressure, and failed-worker behavior.
