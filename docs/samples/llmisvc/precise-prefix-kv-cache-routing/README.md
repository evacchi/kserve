# Precise Prefix KV Cache Routing

This directory contains an example configuration demonstrating advanced KV cache routing with precise prefix matching to optimize inference performance by routing requests to instances with matching cached content.

## Overview

This example showcases how to configure the scheduler to track KV cache blocks across inference endpoints and route requests to the endpoint with the highest cache hit rate. This significantly improves throughput and reduces latency by maximizing cache reuse.

## Prerequisites

- Kubernetes cluster with GPU nodes
- Model weights accessible via HuggingFace or PVC
- Understanding of vLLM's prefix caching mechanism

## Example

### KV Cache Routing with Qwen2.5-7B ([`llm-inference-service-qwen2-7b-gpu-kv-cache-routing.yaml`](llm-inference-service-qwen2-7b-gpu-kv-cache-routing.yaml))

This example demonstrates precise prefix cache routing with cache block tracking.

- Model: Qwen2.5-7B-Instruct
- Replicas: 2, one GPU each
- `baseRefs`: `kserve-config-llm-precise-prefix-cache`

For prefill/decode, use `kserve-config-llm-precise-prefix-cache-pd`.

## How It Works

1. **Cache Event Publishing**: Each vLLM instance publishes KV cache events via ZMQ whenever cache blocks are created or evicted
2. **Cache Tracking**: The scheduler maintains an index of which cache blocks are present on which endpoints
3. **Request Routing**: When a request arrives, the scheduler:
   - Tokenizes the prompt through the tokenizer Service and hashes it into blocks
   - Queries the cache index to find endpoints with matching blocks
   - Scores endpoints based on cache hit potential, load, and idle status
   - Routes to the endpoint with the highest combined score

## What the Preset Sets

- **vLLM**: `--kv-events-config`, through `VLLM_ADDITIONAL_ARGS`. Each pod publishes on port 5557.
- **Scheduler**: `token-producer`, `precise-prefix-cache-producer` and `prefix-cache-scorer` (weight 3), next to scorers for KV cache utilization (2), queue depth (2) and active requests (3).
- **Tokenizer**: KServe deploys it when the scheduler configuration has a `token-producer`. Scale it with `spec.router.scheduler.tokenizer.replicas`.

## Customizing

- Pass vLLM flags through the container `args`. Setting `VLLM_ADDITIONAL_ARGS` replaces the preset's value, so the events stop unless you repeat `--kv-events-config`.
- vLLM's `--block-size` and the producer's `tokenProcessorConfig.blockSizeTokens` (default 16) may differ, but one must divide the other.
- The scheduler does not use vLLM's block hashes, so `PYTHONHASHSEED` and `--prefix-caching-hash-algo` do not affect routing.
- Changing `spec.router.scheduler.config` replaces the preset's whole scheduler configuration.

The older shared endpoint, `tcp://{{ ChildName .ObjectMeta.Name `-epp-service` }}:5557`, is rejected by llm-d-router v1.1.0 unless `allowUntrustedPublishers` is explicitly set. If you are upgrading from that mode, update the workload publisher and scheduler together.

## Resource Requirements

Each replica requires:
- 1 NVIDIA GPU
- 4 CPU cores (limit), 2 cores (request)
- 32Gi memory (limit), 16Gi memory (request)

## Deployment

1. Deploy the LLMInferenceService:
   ```bash
   kubectl apply -f llm-inference-service-qwen2-7b-gpu-kv-cache-routing.yaml
   ```

2. Monitor cache routing effectiveness:
   ```bash
   # Check scheduler metrics for cache hit rates
   kubectl logs -l app.kubernetes.io/component=llminferenceservice-scheduler -f

   # View KV cache index metrics
   # Look for metrics like kv_block_index_size, cache_hit_rate, etc.
   ```

3. Test with repeated prompts to see cache routing in action:
   ```bash
   # Send requests with common prefixes
   # The scheduler should route similar requests to the same endpoint
   ```

## Benefits

- **Reduced Latency**: Cache hits eliminate the need to recompute attention for cached tokens
- **Higher Throughput**: More requests can be processed with the same GPU resources
- **Efficient Resource Usage**: Better distribution of workload based on cache state
- **Automatic Optimization**: No manual routing rules needed

## Monitoring

Key metrics to monitor:

- **Cache hit rate**: Percentage of tokens served from cache
- **KV block index size**: Number of tracked cache blocks
- **Endpoint scores**: How the scheduler scores each endpoint
- **Request distribution**: Whether similar requests are routed to the same endpoint

## Tuning Tips

1. **Adjust scorer weights** to prioritize cache hits over load balancing (or vice versa)
2. **Enable detailed metrics** during testing to understand routing behavior
3. **Monitor cache eviction** patterns to optimize cache size settings
