# SLO-driven prefill and decode scaling

Set `VLLM_ROUTER_SCALING_CONFIG` to a JSON file on a vLLM P/D router.
Each scope owns one homogeneous physical model pool. Its URL-safe `id` identifies
the admin endpoint. Set `binding.model` to the canonical served model, including
any organization prefix. A minimal observation-only configuration is
`{"scopes":[{"id":"chat","binding":{"model":"org/chat"}}]}`.

## Calibrate a reactive pool

Measure one deployment replica at its production DP width, prompt and output
lengths, cache reuse, hardware and latency objectives. Sweep concurrency and
record the highest sustainable throughput while TTFT and native ITL meet the
objectives. Set `prefill_tps_capacity` (P_cap) to locally computed prompt
tokens/s. Set `decode_tps_capacity` (D_cap) to output tokens/s and
`decode_conc_capacity` (C_cap) to concurrent decode requests per replica.
Choose `target_kv_util` below the measured KV occupancy at which ITL or queueing
starts to degrade. Recalibrate after changing the model or deployment unit.

The following values illustrate the config shape. Replace them with measurements.

```json
{
  "actuation_enabled": false,
  "interval_ms": 5000,
  "scopes": [{
    "id": "chat", "binding": {"model": "org/chat", "dp_size": {"prefill": 1, "decode": 1}},
    "slo": {"ttft_ms": 1000, "itl_ms": 100},
    "strategy": {"kind": "reactive", "capacity": {
      "prefill_tps_capacity": 8000, "decode_tps_capacity": 900,
      "decode_conc_capacity": 32, "target_kv_util": 0.75
    }},
    "bounds": {"min_units": {"prefill": 1, "decode": 1},
               "max_units": {"prefill": 8, "decode": 12}, "settle_ms": 60000}
  }]
}
```

In Kubernetes the router uses its P/D discovery watch. For static or ZMQ workers,
each worker base must identify one replica. Map each gRPC base to its HTTP metrics
base in `metrics_bases`, for example `{"grpc://d:50051":"http://d:8000"}`.
The controller counts complete reachable rank sets. Configured `--pd-pair` edges
block count changes because new or removed endpoints can change connectivity.

During shadow burn-in, compare targets with actual workloads over cache busts,
prompt surges and long decode tails. Authenticated `GET /scaling/v1/scopes/chat`
shows the recommendation, requested units (null without a platform reader),
observed inventory, last observed count change, and achieved SLO. The router
exports route-specific ingress outcomes, goodput, attainment and TTFT. Native
ITL, queue depth, KV occupancy and prefix hit/query ratios belong to each worker
pool and role. Ingress SLOs use inter-output gaps when a stream exposes output events.
Set `drain_supported` in `bounds` only if the deployment can
drain active work from any replica selected for removal.

## Use a recommendation with KEDA and HPA

Enable `actuation_enabled` after burn-in. Use one authoritative router instance
and one ScaledObject per role, with one Deployment replica per recommended unit.
Use this trigger alone, with a positive minimum, matching bounds and no fallback.
An empty query result becomes a scaler error, holding an in-bounds Deployment.
[KEDA Prometheus scaler](https://keda.sh/docs/2.21/scalers/prometheus/) and
[Kubernetes HPA algorithm](https://kubernetes.io/docs/concepts/workloads/autoscaling/horizontal-pod-autoscale/#algorithm-details).

```yaml
apiVersion: keda.sh/v1alpha1
kind: ScaledObject
metadata:
  name: chat-decode
spec:
  scaleTargetRef: {name: chat-decode}
  minReplicaCount: 1
  maxReplicaCount: 12
  triggers:
    - type: prometheus
      metricType: AverageValue
      metadata:
        serverAddress: http://prometheus:9090
        threshold: "1"
        ignoreNullValues: "false"
        query: |
          (vllm_router_scaling_recommended_units{job="router",instance="r:29000",scope="chat",model="org/chat",role="decode"} > 0)
          and on (job, instance, scope, model, role)
            (vllm_router_scaling_valid_until_timestamp_seconds{job="router",instance="r:29000",scope="chat",model="org/chat",role="decode"} > time())
```

Shadow, hold and withdrawal publish a zero deadline. A stopped collector's last
sample expires at the earlier of the intent TTL and its required evidence expiry.
The writer zeros the deadline before changing the target. Prometheus samples the
two gauges independently, so a scrape spanning the entire update can still pair
an old target with a new deadline. Readers requiring an atomic pair can use GET.
