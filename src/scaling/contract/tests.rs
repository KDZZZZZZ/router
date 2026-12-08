use super::*;
use serde_json::json;

#[test]
fn scopes_bind_one_slug_to_one_canonical_pool() {
    let scope = |id, model| json!({"id":id,"binding":{"model":model}});
    let config =
        |scopes| serde_json::from_value::<ScalingConfig>(json!({"scopes":scopes})).unwrap();
    let a = scope("chat", "deepseek-ai/DeepSeek-V2-Lite");
    let b = scope("code", "deepseek-ai/DeepSeek-Code");
    let cfg = config(vec![a.clone(), b]);
    assert!(cfg.validate().is_ok());
    assert!(!cfg.actuation_enabled);
    for invalid in [
        scope("chat", "m"),
        scope("other", "deepseek-ai/DeepSeek-V2-Lite"),
        scope("a/b", "m"),
        scope("..", "m"),
        scope("a", " m"),
    ] {
        assert!(config(vec![a.clone(), invalid]).validate().is_err());
    }
}

#[test]
fn reactive_requires_positive_calibrated_capacities() {
    let mut cfg: ScalingConfig = serde_json::from_value(json!({"scopes":[{
        "id":"a","binding":{"model":"m"},"strategy":{"kind":"reactive","capacity":{
        "prefill_tps_capacity":40.0,"decode_tps_capacity":20.0,"decode_conc_capacity":4.0,
        "target_kv_util":0.8}}}]}))
    .unwrap();
    assert!(cfg.validate().is_ok());
    let StrategySpec::Reactive(params) = &mut cfg.scopes[0].strategy else {
        panic!()
    };
    params.capacity.target_kv_util = 1.01;
    assert!(cfg.validate().is_err());
}

#[test]
fn histograms_have_an_exact_slo_edge_and_a_real_overflow_bin() {
    let mut h = HistogramBins::new(17);
    for n in [0, 17, 18, 65_000] {
        h.record(n);
    }
    assert_eq!((h.within(), h.over(), h.sample_count()), (2, 2, 4));
    assert_eq!(h.quantile_seconds(0.5, 1), Some(0.017));
    assert_eq!(h.quantile_seconds(1.0, 1), None);
    assert_eq!(h.quantile_seconds(f64::NAN, 1), None);
    assert_eq!(HistogramBins::new(17).quantile_seconds(1.0, 1), None);
}
