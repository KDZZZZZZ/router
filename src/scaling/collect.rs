//! Background observation of worker endpoints. A failed or absent sample
//! breaks its counter interval. The next valid scrape establishes a baseline.
mod metrics;
mod probes;

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::Duration;

use futures_util::stream::{self, StreamExt};

use super::contract::Clock;
pub use super::contract::{
    CapabilityStatus, EngineLimits, EngineTelemetry, IntervalStatus, Limit, LimitSource,
    MetricsStatus, NativeHistogram, ProbeReceipt, ProbeStatus, TokenDeltas,
};
use metrics::{Sample, Scrape};
use probes::Transport;

const MAX_METRICS_BYTES: usize = 4 * 1024 * 1024;
const MAX_CONCURRENT_ENDPOINTS: usize = 8;

#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub struct EngineTarget {
    /// Worker address without its Router `@rank` suffix.
    pub base_url: String,
    pub rank: usize,
    pub model: String,
    /// Membership-provided identity, including a Pod's UID and restart count.
    pub incarnation: String,
}

struct Baseline {
    received_ms: u64,
    metrics_base: String,
    server_instance_id: Option<String>,
    process_started: Option<String>,
    sample: Sample,
}

pub struct WorkerCollector {
    transport: Transport,
    previous: BTreeMap<EngineTarget, Baseline>,
}

fn metrics_base<'a>(base: &'a str, mappings: &'a BTreeMap<String, String>) -> Option<&'a str> {
    let address = mappings
        .get(base)
        .map_or(base, String::as_str)
        .trim_end_matches('/');
    (address.starts_with("http://") || address.starts_with("https://")).then_some(address)
}

impl WorkerCollector {
    pub fn new(client: reqwest::Client, api_key: Option<String>, clock: Arc<dyn Clock>) -> Self {
        Self {
            transport: Transport {
                client,
                api_key,
                clock,
                timeout: Duration::from_secs(2),
            },
            previous: BTreeMap::new(),
        }
    }

    /// Return one result per expected target, in input order. A shared worker
    /// control endpoint and a shared metrics address are each fetched once.
    pub async fn collect(
        &mut self,
        targets: &[EngineTarget],
        metrics_bases: &BTreeMap<String, String>,
        profile: Option<&EngineLimits>,
    ) -> Vec<EngineTelemetry> {
        let workers: BTreeSet<_> = targets
            .iter()
            .map(|t| t.base_url.trim_end_matches('/').to_owned())
            .collect();
        let endpoints: BTreeSet<_> = workers
            .iter()
            .filter_map(|b| metrics_base(b, metrics_bases).map(str::to_owned))
            .collect();
        let transport = &self.transport;
        let scrapes = stream::iter(endpoints)
            .map(|endpoint| async move {
                let url = format!("{endpoint}/metrics");
                let result = match transport.get(&url, MAX_METRICS_BYTES).await {
                    Ok((bytes, ms)) => std::str::from_utf8(&bytes)
                        .map(|text| (metrics::parse(text), ms))
                        .map_err(|_| MetricsStatus::InvalidSample),
                    Err(ProbeStatus::InvalidResponse) => Err(MetricsStatus::InvalidSample),
                    Err(_) => Err(MetricsStatus::Unavailable),
                };
                (endpoint, result)
            })
            .buffer_unordered(MAX_CONCURRENT_ENDPOINTS)
            .collect::<BTreeMap<_, _>>();
        let probes = stream::iter(workers)
            .map(|base| async move {
                let capabilities = probes::capabilities(transport, &base).await;
                (base, capabilities)
            })
            .buffer_unordered(MAX_CONCURRENT_ENDPOINTS)
            .collect::<BTreeMap<_, _>>();
        let (scrapes, probes) = tokio::join!(scrapes, probes);
        // An exporter can represent multiple ranks. One labeled series cannot
        // stand for two different workers or incarnations, even if both
        // mappings point at that exporter. Multiple scopes can share one target.
        let mut owners = BTreeMap::new();
        for target in targets {
            let worker = target.base_url.trim_end_matches('/');
            if let Some(endpoint) = metrics_base(worker, metrics_bases) {
                let key = (endpoint, target.rank, target.model.as_str());
                let owner = Some((worker, target.incarnation.as_str()));
                let prior = owners.entry(key).or_insert(owner);
                if *prior != owner {
                    *prior = None;
                }
            }
        }
        let previous = std::mem::take(&mut self.previous);
        targets
            .iter()
            .map(|target| {
                let base = target.base_url.trim_end_matches('/');
                let mut facts = probes[base].project(target);
                let endpoint = metrics_base(base, metrics_bases);
                facts.metrics_status = match endpoint
                    .and_then(|ep| scrapes.get(ep).map(|r| (ep, r)))
                {
                    None => MetricsStatus::NoMetricsMapping,
                    Some((_, Err(error))) => *error,
                    Some((ep, Ok(_)))
                        if owners[&(ep, target.rank, target.model.as_str())].is_none() =>
                    {
                        MetricsStatus::AmbiguousTarget
                    }
                    Some((ep, Ok((scrape, ms)))) => {
                        match Self::engine_sample(target, scrape, *ms, &mut facts) {
                            Err(status) => status,
                            Ok(sample) => {
                                facts.observed_at_ms = Some(*ms);
                                facts.interval_status = IntervalStatus::Baseline;
                                facts.running = sample.running;
                                facts.waiting_total = sample.waiting;
                                facts.waiting_capacity = sample.capacity;
                                facts.kv_used_fraction = sample.kv_usage;
                                if let Some(prev) = previous.get(target).filter(|prev| {
                                    prev.received_ms < *ms
                                        && prev.metrics_base == ep
                                        && prev.server_instance_id == facts.server_instance_id
                                        && prev.process_started == scrape.process_started
                                }) {
                                    // A reset or inconsistent delta invalidates every aligned counter.
                                    if sample
                                        .interval(&prev.sample, &mut facts, prev.received_ms)
                                        .is_err()
                                    {
                                        facts.interval_status = IntervalStatus::ResetOrInconsistent;
                                    }
                                }
                                self.previous.insert(
                                    target.clone(),
                                    Baseline {
                                        received_ms: *ms,
                                        metrics_base: ep.to_owned(),
                                        server_instance_id: facts.server_instance_id.clone(),
                                        process_started: scrape.process_started.clone(),
                                        sample: sample.clone(),
                                    },
                                );
                                MetricsStatus::Observed
                            }
                        }
                    }
                };
                if let Some(profile) = profile {
                    facts.apply_profile(profile);
                } else {
                    facts.refresh_revision();
                }
                facts
            })
            .collect()
    }

    fn engine_sample<'a>(
        target: &EngineTarget,
        scrape: &'a Scrape,
        receipt_ms: u64,
        facts: &mut EngineTelemetry,
    ) -> Result<&'a Sample, MetricsStatus> {
        if facts.model_eligible == Some(false) {
            return Err(MetricsStatus::MissingRankOrModel);
        }
        let sample = scrape
            .samples
            .get(&target.rank)
            .and_then(|models| models.get(&target.model));
        // CacheConfig has no model label. Bind it only if independent evidence
        // ties this address to the requested model.
        if (facts.model_eligible == Some(true) || sample.is_some())
            && facts.limits.max_kv_tokens.is_none()
        {
            facts.limits.max_kv_tokens = scrape
                .cache_limit(target.rank, &target.model)
                .map(|v| v.received(receipt_ms));
        }
        sample
            .ok_or(MetricsStatus::MissingRankOrModel)?
            .as_ref()
            .map_err(|_| MetricsStatus::InvalidSample)
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests;
