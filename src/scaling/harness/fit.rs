use crate::scaling::contract::{BlockReason, ByRole, ControllerBounds, Role};

/// Fit only along the requested directions. Each eligible role may advance
/// between its baseline and proposal, inside its own bounds and step limit.
pub(super) fn fit(
    base: ByRole<u32>,
    wanted: ByRole<u32>,
    exact: bool,
    bounds: &ControllerBounds,
) -> Result<ByRole<u32>, BlockReason> {
    let mut low = bounds.min_units;
    let mut high = bounds.max_units;
    for role in [Role::Prefill, Role::Decode] {
        let from = *base.get(role);
        let to = *wanted.get(role);
        let min = low.get_mut(role);
        let max = high.get_mut(role);
        if exact && !(*min..=*max).contains(&to) {
            return Err(BlockReason::UnitBounds);
        }
        *min = (*min).max(from.min(to));
        *max = (*max).min(from.max(to));
        if *min > *max {
            return Err(BlockReason::UnitBounds);
        }
        *min = (*min).max(from.saturating_sub(bounds.max_step_down));
        *max = (*max).min(from.saturating_add(bounds.max_step_up));
        if *min > *max || (exact && !(*min..=*max).contains(&to)) {
            return Err(BlockReason::StepLimit);
        }
    }
    let budget = bounds.gpu_budget.as_ref();
    if exact {
        if !bounds.topology.admits(wanted) {
            return Err(BlockReason::Topology);
        }
        if budget.is_some_and(|b| !b.admits(wanted)) {
            return Err(BlockReason::GpuBudget);
        }
        return Ok(wanted);
    }
    if low == high && low == base && wanted != base {
        return Err(BlockReason::UnitBounds);
    }

    let prefer_high = ByRole {
        prefill: wanted.prefill > base.prefill,
        decode: wanted.decode > base.decode,
    };
    let receiver = if prefer_high.prefill && wanted.decode < base.decode {
        Some(Role::Prefill)
    } else if prefer_high.decode && wanted.prefill < base.prefill {
        Some(Role::Decode)
    } else {
        None
    };
    if let Some(receiver) = receiver {
        // A rebalance needs at least one whole receiver unit before the donor can shrink.
        let min = low.get_mut(receiver);
        *min = (*min).max(*base.get(receiver) + 1);
        if *min > *high.get(receiver) {
            return Err(BlockReason::UnitBounds);
        }
    }
    // With equal direction, prefill breaks ties between independently
    // proposed targets. An immutable JointExact target never uses this fit.
    let primary = receiver.unwrap_or(Role::Prefill);
    let selected = bounds
        .topology
        .select(low, high, budget, primary, prefer_high);
    if let Some(target) = selected {
        if target != base || wanted == base {
            return Ok(target);
        }
    }
    let without_budget = bounds
        .topology
        .select(low, high, None, primary, prefer_high);
    if without_budget.is_some_and(|target| target != base || wanted == base) {
        Err(BlockReason::GpuBudget)
    } else {
        Err(BlockReason::Topology)
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::scaling::contract::{GpuBudgetBounds, Topology};
    use std::num::NonZeroU32;

    fn pair(prefill: u32, decode: u32) -> ByRole<u32> {
        ByRole { prefill, decode }
    }

    fn widths(p: u32, d: u32) -> ByRole<NonZeroU32> {
        ByRole {
            prefill: p.try_into().unwrap(),
            decode: d.try_into().unwrap(),
        }
    }

    fn budget(p: u32, d: u32, min: u64, max: u64) -> ControllerBounds {
        ControllerBounds {
            max_step_up: u32::MAX,
            max_step_down: u32::MAX,
            gpu_budget: Some(GpuBudgetBounds {
                gpus_per_unit: widths(p, d),
                min_total_gpus: min,
                max_total_gpus: max,
            }),
            ..Default::default()
        }
    }

    #[test]
    fn elastic_budget_honors_both_legs_of_opposing_proposals() {
        let base = pair(4, 4);
        let bounds = budget(4, 4, 8, 64);
        for wanted in [pair(5, 3), pair(3, 5)] {
            assert_eq!(fit(base, wanted, false, &bounds), Ok(wanted));
        }
    }

    #[test]
    fn asymmetric_budget_requires_a_whole_receiver_unit() {
        let base = pair(4, 4);
        let b = budget(4, 2, 12, 24);
        assert_eq!(
            fit(base, pair(5, 3), false, &b),
            Err(BlockReason::GpuBudget)
        );
        assert_eq!(fit(base, pair(5, 1), false, &b), Ok(pair(5, 1)));
        assert_eq!(fit(base, pair(5, 1), true, &b), Ok(pair(5, 1)));
        assert_eq!(fit(base, pair(3, 6), false, &b), Ok(pair(3, 6)));
        assert_eq!(fit(base, pair(5, 3), true, &b), Err(BlockReason::GpuBudget));
        let headroom = budget(4, 2, 12, 28);
        assert_eq!(fit(base, pair(5, 1), false, &headroom), Ok(pair(5, 1)));
    }

    #[test]
    fn fixed_gpu_pool_clamps_donor_removal_at_the_floor() {
        let bounds = budget(4, 2, 24, 24);
        let base = pair(4, 4);
        let wanted = pair(5, 1);
        assert_eq!(fit(base, wanted, false, &bounds), Ok(pair(5, 2)));
        assert_eq!(
            fit(base, wanted, true, &bounds),
            Err(BlockReason::GpuBudget)
        );
    }

    #[test]
    fn bounds_and_steps_cannot_manufacture_an_unrequested_leg() {
        let b = ControllerBounds {
            max_units: pair(4, 8),
            ..Default::default()
        };
        let base = pair(4, 4);
        assert_eq!(
            fit(base, pair(6, 2), false, &b),
            Err(BlockReason::UnitBounds)
        );
        assert_eq!(fit(base, pair(4, 7), false, &b), Ok(pair(4, 5)));
        assert_eq!(fit(base, pair(4, 7), true, &b), Err(BlockReason::StepLimit));
        assert_eq!(
            fit(base, pair(7, 4), true, &b),
            Err(BlockReason::UnitBounds)
        );
    }

    #[test]
    fn budget_floor_and_hard_topology_apply_to_every_published_pair() {
        let base = pair(4, 4);
        let mut b = budget(2, 1, 11, 20);
        assert_eq!(fit(base, pair(3, 1), false, &b), Ok(pair(4, 3)));
        assert_eq!(fit(base, pair(3, 1), true, &b), Err(BlockReason::GpuBudget));
        b.topology = Topology::FixedRatio {
            ratio: widths(2, 2),
        };
        assert_eq!(fit(base, pair(5, 3), false, &b), Err(BlockReason::Topology));
        assert_eq!(fit(base, pair(6, 5), false, &b), Ok(pair(5, 5)));
        b.topology = Topology::AllowedPairs {
            pairs: vec![base, pair(5, 3), pair(5, 5)],
        };
        assert_eq!(fit(base, pair(5, 1), false, &b), Ok(pair(5, 3)));
        assert_eq!(fit(base, pair(5, 4), true, &b), Err(BlockReason::Topology));
    }

    #[test]
    fn exact_gpu_interval_handles_lattice_holes_and_extreme_unit_counts() {
        let base = pair(4, 4);
        // Widths 3 and 2 require an even number of additional prefill units
        // to maintain this exact total. The best two-unit move skips P=7.
        let b = budget(3, 2, 20, 20);
        assert_eq!(fit(base, pair(7, 1), false, &b), Ok(pair(6, 1)));
        let max = u32::MAX;
        let huge = budget(max, max, u64::MAX, u64::MAX);
        assert_eq!(
            fit(pair(1, 1), pair(max, max), false, &huge),
            Ok(pair(max, 2))
        );
        assert_eq!(
            fit(pair(1, 1), pair(max, max), true, &huge),
            Err(BlockReason::GpuBudget)
        );
    }

    #[test]
    fn bounded_integer_solver_agrees_with_exhaustive_small_rectangles() {
        let low = pair(1, 1);
        let high = pair(6, 5);
        for (p, d) in [(1, 1), (2, 3), (4, 2), (5, 7)] {
            for min in 0..=28 {
                for max in [min, min + 1, min + 6] {
                    let bounds = budget(p, d, min, max);
                    let b = bounds.gpu_budget.as_ref().unwrap();
                    for primary in [Role::Prefill, Role::Decode] {
                        for mask in 0..4 {
                            let high_first = ByRole {
                                prefill: mask & 1 != 0,
                                decode: mask & 2 != 0,
                            };
                            let mut choices = Vec::new();
                            for prefill in low.prefill..=high.prefill {
                                for decode in low.decode..=high.decode {
                                    let units = pair(prefill, decode);
                                    if b.admits(units) {
                                        choices.push(units);
                                    }
                                }
                            }
                            let expected = choices.into_iter().max_by_key(|units| {
                                let p = if high_first.prefill {
                                    units.prefill
                                } else {
                                    u32::MAX - units.prefill
                                };
                                let d = if high_first.decode {
                                    units.decode
                                } else {
                                    u32::MAX - units.decode
                                };
                                if primary == Role::Prefill {
                                    (p, d)
                                } else {
                                    (d, p)
                                }
                            });
                            assert_eq!(
                                Topology::Unrestricted.select(
                                    low,
                                    high,
                                    Some(b),
                                    primary,
                                    high_first
                                ),
                                expected
                            );
                        }
                    }
                }
            }
        }
    }
}
