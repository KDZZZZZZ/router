use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::Duration;

use serde_json::Value;

use super::{
    CapabilityStatus, EngineLimits, EngineTarget, EngineTelemetry, Limit, LimitSource,
    ProbeReceipt, ProbeStatus,
};
use crate::backend::{control, is_grpc_url};
use crate::scaling::contract::Clock;

pub(super) struct Transport {
    pub client: reqwest::Client,
    pub api_key: Option<String>,
    pub timeout: Duration,
    pub clock: Arc<dyn Clock>,
}

impl Transport {
    /// Read only successful, bounded bodies. The timeout includes response body IO.
    pub async fn get(&self, url: &str, limit: usize) -> Result<(Vec<u8>, u64), ProbeStatus> {
        let mut request = self.client.get(url).timeout(self.timeout);
        if let Some(key) = &self.api_key {
            request = request.bearer_auth(key);
        }
        let mut response = request.send().await.map_err(|_| ProbeStatus::Unavailable)?;
        if matches!(response.status().as_u16(), 404 | 405 | 501) {
            return Err(ProbeStatus::Unsupported);
        }
        if !response.status().is_success() {
            return Err(ProbeStatus::Unavailable);
        }
        if response
            .content_length()
            .is_some_and(|len| len > limit as u64)
        {
            return Err(ProbeStatus::InvalidResponse);
        }
        let mut bytes = Vec::new();
        while let Some(chunk) = response
            .chunk()
            .await
            .map_err(|_| ProbeStatus::Unavailable)?
        {
            if chunk.len() > limit - bytes.len() {
                return Err(ProbeStatus::InvalidResponse);
            }
            bytes.extend_from_slice(&chunk);
        }
        Ok((bytes, self.clock.now_ms()))
    }

    async fn json(&self, base: &str, path: &str) -> Result<(Value, u64), ProbeStatus> {
        let (bytes, received) = self.get(&format!("{base}/{path}"), 512 * 1024).await?;
        let json = serde_json::from_slice(&bytes).map_err(|_| ProbeStatus::InvalidResponse)?;
        Ok((json, received))
    }
}

#[derive(Debug, Default)]
pub(super) struct Capabilities {
    models: Option<BTreeSet<String>>,
    engine_version: Option<String>,
    server_instance_id: Option<String>,
    // gRPC reports the scheduler configuration of its representative engine.
    grpc_limit_rank: Option<usize>,
    limits: EngineLimits,
    layout: Option<(u64, BTreeMap<usize, String>)>,
    status: CapabilityStatus,
}

impl Capabilities {
    pub fn project(&self, target: &EngineTarget) -> EngineTelemetry {
        let model_eligible = self
            .models
            .as_ref()
            .map(|models| models.contains(&target.model));
        let schema = self.layout.as_ref().and_then(|(version, ranks)| {
            ranks
                .get(&target.rank)
                .filter(|name| name.is_empty() || **name == target.model)
                .map(|_| *version)
        });
        let limits = match self.grpc_limit_rank {
            Some(rank) if rank != target.rank => EngineLimits::default(),
            _ => self.limits.clone(),
        };
        EngineTelemetry {
            model_eligible,
            engine_version: self.engine_version.clone(),
            server_instance_id: self.server_instance_id.clone(),
            limits,
            kv_layout_schema: schema,
            capability_status: self.status.clone(),
            ..Default::default()
        }
    }

    pub(super) fn grpc_server(&mut self, server: crate::backend::pb::ServerInfo, received: u64) {
        self.engine_version = nonempty(&server.engine_version);
        self.status.server_info = ProbeReceipt::observed(received);
        self.status.version = if self.engine_version.is_some() {
            ProbeReceipt::observed(received)
        } else {
            ProbeReceipt::missing(ProbeStatus::InvalidResponse)
        };
        self.server_instance_id = nonempty(&server.instance_id);
        let Some(parallelism) = server.parallelism.filter(|p| p.data_parallel_size != 0) else {
            return;
        };
        self.grpc_limit_rank = Some(parallelism.data_parallel_rank as usize);
        // vLLM's total_num_gpu_blocks() sums *all* engines connected to this
        // frontend. A rank-local KV capacity is identifiable only at width one.
        if parallelism.data_parallel_size == 1 {
            self.limits.max_kv_tokens = server
                .total_kv_blocks
                .checked_mul(server.kv_block_size.into())
                .and_then(|n| Limit::new(n, LimitSource::GrpcControl))
                .map(|limit| limit.received(received));
        }
        self.limits.max_num_batched_tokens =
            Limit::new(server.max_batched_tokens, LimitSource::GrpcControl)
                .map(|limit| limit.received(received));
    }
}

fn nonempty(value: &str) -> Option<String> {
    (!value.trim().is_empty()).then(|| value.to_owned())
}

type JsonReceipt = Result<(Value, u64), ProbeStatus>;

fn extract<T>(
    receipt: JsonReceipt,
    decode: impl FnOnce(Value) -> Option<T>,
) -> Result<(T, u64), ProbeStatus> {
    let (body, received) = receipt?;
    Ok((decode(body).ok_or(ProbeStatus::InvalidResponse)?, received))
}

fn models(body: Value) -> Option<BTreeSet<String>> {
    body.get("data")?
        .as_array()?
        .iter()
        .map(|entry| nonempty(entry.get("id")?.as_str()?))
        .collect()
}

fn layout(body: Value) -> Option<(u64, BTreeMap<usize, String>)> {
    let schema = body["schema_version"].as_u64()?;
    let mut ranks = BTreeMap::new();
    for record in body["ranks"].as_array()? {
        let rank = usize::try_from(record["rank"].as_u64()?).ok()?;
        let model = record.get("model").map(Value::as_str).unwrap_or(Some(""))?;
        if ranks.insert(rank, model.to_owned()).is_some() {
            return None;
        }
    }
    (!ranks.is_empty()).then_some((schema, ranks))
}

async fn http_capabilities(transport: &Transport, base: &str) -> Capabilities {
    let (model, version, kv, server) = tokio::join!(
        transport.json(base, "v1/models"),
        transport.json(base, "version"),
        transport.json(base, "kv_routing_capabilities"),
        transport.json(base, "server_info?config_format=json"),
    );
    let mut facts = Capabilities::default();
    facts.status.models = match extract(model, models) {
        Ok((ids, ms)) => {
            facts.models = Some(ids);
            ProbeReceipt::observed(ms)
        }
        Err(status) => ProbeReceipt::missing(status),
    };
    facts.status.version = match extract(version, |v| nonempty(v["version"].as_str()?)) {
        Ok((version, ms)) => {
            facts.engine_version = Some(version);
            ProbeReceipt::observed(ms)
        }
        Err(status) => ProbeReceipt::missing(status),
    };
    facts.status.kv_layout = match extract(kv, layout) {
        Ok((ranks, ms)) => {
            facts.layout = Some(ranks);
            ProbeReceipt::observed(ms)
        }
        Err(status) => ProbeReceipt::missing(status),
    };
    facts.status.server_info = match extract(server, |v| {
        let config = v.get("vllm_config")?.as_object()?;
        let id = config
            .get("instance_id")
            .and_then(Value::as_str)
            .and_then(nonempty);
        let batch = config
            .get("scheduler_config")
            .and_then(|s| s["max_num_batched_tokens"].as_u64())
            .and_then(|n| Limit::new(n, LimitSource::ServerInfo));
        Some((id, batch))
    }) {
        Ok(((id, batch), ms)) => {
            facts.server_instance_id = id;
            facts.limits.max_num_batched_tokens = batch.map(|limit| limit.received(ms));
            ProbeReceipt::observed(ms)
        }
        Err(status) => ProbeReceipt::missing(status),
    };
    facts
}

pub(super) async fn capabilities(transport: &Transport, base: &str) -> Capabilities {
    if !is_grpc_url(base) {
        return http_capabilities(transport, base).await;
    }
    let (models, server) = tokio::join!(
        async {
            let result = control::get_grpc_model_info(base, transport.timeout).await;
            (result, transport.clock.now_ms())
        },
        async {
            let result = control::get_grpc_server_info(base, transport.timeout).await;
            (result, transport.clock.now_ms())
        },
    );
    let mut facts = Capabilities::default();
    if let (Ok(info), ms) = models {
        let ids: BTreeSet<_> = std::iter::once(if info.served_model_name.is_empty() {
            info.model_id
        } else {
            info.served_model_name
        })
        .chain(info.served_model_aliases)
        .filter(|s| !s.is_empty())
        .collect();
        if ids.is_empty() {
            facts.status.models = ProbeReceipt::missing(ProbeStatus::InvalidResponse);
        } else {
            facts.models = Some(ids);
            facts.status.models = ProbeReceipt::observed(ms);
        }
    } else {
        facts.status.models = ProbeReceipt::missing(ProbeStatus::Unavailable);
    }
    if let (Ok(info), ms) = server {
        facts.grpc_server(info, ms);
    } else {
        facts.status.server_info = ProbeReceipt::missing(ProbeStatus::Unavailable);
        facts.status.version = ProbeReceipt::missing(ProbeStatus::Unavailable);
    }
    facts
}
