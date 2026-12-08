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

The reactive strategy smooths prefill removal demand over 60 seconds and uses
a 10-second growth window once at least five (or `min_samples`) requests arrive
in that window (falling back to 60 seconds for sparse traffic; growing above
110% of current capacity and allowing removal at or below 80% of remaining
capacity). For decode, it measures streaming generation over 15 seconds, arrival
growth over 15 seconds once at least five (or `min_samples`) arrivals occur
(falling back to 60 seconds when sparse), removal demand over 60 seconds, native
decode ITL over 120 seconds, and mean output length over the shortest window
among 20, 60, and 300 seconds with at least five (or `min_samples`) completions.
Decode grows above 85% of calibrated throughput or concurrency capacity (or on
sustained capacity waits or rejections) and allows removal only when remaining
capacity stays within 68% throughput/concurrency, 75% of `target_kv_util` (both
projected mean and hottest engine), and 70% of live ITL SLO.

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

## Phase 1 deployment scope

Each Deployment replica must own one complete P or D rank set in an exclusive
pool for the canonical model. Static workers need explicit model identities.
Shared multi-model workers, shared Regular/P/D workers, wildcard or `unknown`
registrations, and ZMQ registrations without a model identity provide
observations only. Mixed IGW routers also run in observation-only mode when the
controller cannot establish exclusivity. Program routing can select a different
model's workers. A mismatched request or a pair spanning two pools withdraws
both growth and shrink recommendations for the affected scopes. Configured
`--pd-pair` edges also withhold replica changes because changing endpoints
can change reachability.

With Kubernetes P/D discovery enabled, scaling independently lists Pods in the
discovery namespace and applies its P/D selectors. The service account needs
Pod list access. Incomplete, failed or stale lists withhold recommendations
until a complete fresh list can be joined to the discovery ledger and live
worker identities. Pending Pods and terminating replicas remain visible. A
Ready replacement at a reused address needs a proven worker incarnation.
For static workers, each base must identify one replica. Map each gRPC base to
its HTTP metrics base in `metrics_bases`, for example
`{"grpc://d:50051":"http://d:8000"}`.

During shadow burn-in, compare targets with actual workloads over cache busts,
prompt surges and long decode tails. Authenticated `GET /scaling/v1/scopes/chat`
shows the recommendation, requested units (null without a platform reader),
observed inventory, last observed count change, and achieved SLO. The router
exports route-specific ingress outcomes, goodput, attainment and TTFT. Native
ITL, queue depth, KV occupancy and prefix hit/query ratios belong to each worker
pool and role. Ingress SLOs use inter-output gaps when a stream exposes output events.
Set `drain_supported` in `bounds` only if the deployment can
drain active work from any replica selected for removal.

## Apply a decision through the Deployment scale subresource

`actuation_enabled` defaults to `false`. After shadow burn-in, use one
authoritative router and one external writer per Deployment. Bind its namespace,
Deployment, role, scope and canonical model explicitly. A writer can use the
following conditional update protocol.

1. Read the live Deployment `/scale` subresource, including `spec.replicas`
   and `metadata.resourceVersion`.
2. Fetch authenticated `GET /scaling/v1/scopes/{id}` from the authoritative
   router. Require `actuation_enabled: true`, the expected scope, model and
   role, and a current recommendation with `target_units`, `base_routable`,
   `router_epoch`, `sequence` and a future Unix `expires_at_ms`. Treat the
   epoch and sequence together as the decision identity. Discard superseded
   decisions and re-read after a router restart.
3. Require live `spec.replicas == base_routable`. The router captures that
   baseline in the same decision as its absolute target. For example, if four
   replicas are routable and the router recommends five while the Deployment
   already requests six, hold at six.
4. While the decision is current, update `/scale` to the target with the
   `resourceVersion` from step 1. Hold on a mismatch, expiry, withdrawal,
   missing authorization or update conflict. Start over with a fresh read of
   both resources before retrying. The router never writes Kubernetes scale.

## Observe the Prometheus signal for KEDA and HPA

The target and deadline gauges are independently sampled. A scrape can combine
values from different decisions, and neither gauge verifies the live desired
replica count. The following trigger illustrates the signal for observation.
Connecting it directly to a production scaler bypasses the conditional-update
contract above. Use an external writer that enforces all four steps for
actuation.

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
sample expires at the earlier of its intent TTL and its required evidence expiry.
