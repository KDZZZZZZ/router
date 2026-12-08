use std::{collections::BTreeSet, num::NonZeroU32};

use serde::{Deserialize, Serialize};

use super::{ByRole, ControllerBounds, GpuBudgetBounds, Role};

/// Hard constraints on platform unit counts. For example,
/// `{"kind":"fixed_ratio","ratio":{"prefill":1,"decode":2}}` permits
/// `(1, 2)`, `(2, 4)`, and other integer multiples within the unit bounds.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Topology {
    #[default]
    Unrestricted,
    FixedRatio {
        ratio: ByRole<NonZeroU32>,
    },
    AllowedPairs {
        pairs: Vec<ByRole<u32>>,
    },
}

impl GpuBudgetBounds {
    pub(in crate::scaling) fn admits(&self, units: ByRole<u32>) -> bool {
        let total = self.total(units);
        (u128::from(self.min_total_gpus)..=u128::from(self.max_total_gpus)).contains(&total)
    }

    fn total(&self, units: ByRole<u32>) -> u128 {
        u128::from(self.gpus_per_unit.prefill.get()) * u128::from(units.prefill)
            + u128::from(self.gpus_per_unit.decode.get()) * u128::from(units.decode)
    }
}

impl Topology {
    pub(super) fn validate(&self, bounds: &ControllerBounds) -> Result<(), String> {
        if let Self::AllowedPairs { pairs } = self {
            let mut unique = BTreeSet::new();
            for pair in pairs {
                if pair.prefill == 0
                    || pair.decode == 0
                    || !unique.insert((pair.prefill, pair.decode))
                {
                    return Err("topology pairs must be positive and unique".into());
                }
            }
        }
        self.select(
            bounds.min_units,
            bounds.max_units,
            bounds.gpu_budget.as_ref(),
            Role::Prefill,
            ByRole::default(),
        )
        .ok_or_else(|| "no integer unit pair satisfies the topology and GPU bounds".to_owned())?;
        Ok(())
    }

    pub(in crate::scaling) fn admits(&self, units: ByRole<u32>) -> bool {
        match self {
            Self::Unrestricted => true,
            Self::FixedRatio { ratio } => {
                u64::from(units.prefill) * u64::from(ratio.decode.get())
                    == u64::from(units.decode) * u64::from(ratio.prefill.get())
            }
            Self::AllowedPairs { pairs } => pairs.contains(&units),
        }
    }

    /// Select an integer point in the closed rectangle. Maximize or minimize
    /// the primary coordinate first, then the other coordinate. The caller's
    /// rectangle encodes the permitted directions and steps for this decision.
    pub(in crate::scaling) fn select(
        &self,
        low: ByRole<u32>,
        high: ByRole<u32>,
        budget: Option<&GpuBudgetBounds>,
        primary: Role,
        prefer_high: ByRole<bool>,
    ) -> Option<ByRole<u32>> {
        if low.prefill > high.prefill || low.decode > high.decode {
            return None;
        }
        let desired = ByRole {
            prefill: if prefer_high.prefill {
                high.prefill
            } else {
                low.prefill
            },
            decode: if prefer_high.decode {
                high.decode
            } else {
                low.decode
            },
        };
        if self.admits(desired) && budget.is_none_or(|b| b.admits(desired)) {
            return Some(desired);
        }
        match self {
            Self::Unrestricted => budget?.select(low, high, primary, prefer_high),
            Self::FixedRatio { ratio } => {
                let (mut a, mut b) = (ratio.prefill.get(), ratio.decode.get());
                while b != 0 {
                    (a, b) = (b, a % b);
                }
                let p = ratio.prefill.get() / a;
                let d = ratio.decode.get() / a;
                let mut first = u128::from(low.prefill.div_ceil(p).max(low.decode.div_ceil(d)));
                let mut last = u128::from((high.prefill / p).min(high.decode / d));
                if let Some(budget) = budget {
                    let width = budget.total(ByRole {
                        prefill: p,
                        decode: d,
                    });
                    first = first.max(u128::from(budget.min_total_gpus).div_ceil(width));
                    last = last.min(u128::from(budget.max_total_gpus) / width);
                }
                if first > last {
                    return None;
                }
                let multiplier = if *prefer_high.get(primary) {
                    last
                } else {
                    first
                } as u32;
                Some(ByRole {
                    prefill: multiplier * p,
                    decode: multiplier * d,
                })
            }
            Self::AllowedPairs { pairs } => pairs
                .iter()
                .copied()
                .filter(|units| {
                    (low.prefill..=high.prefill).contains(&units.prefill)
                        && (low.decode..=high.decode).contains(&units.decode)
                        && budget.is_none_or(|b| b.admits(*units))
                })
                .max_by_key(|units| {
                    let key = |role| {
                        let n = *units.get(role);
                        if *prefer_high.get(role) {
                            n
                        } else {
                            u32::MAX - n
                        }
                    };
                    (key(primary), key(other(primary)))
                }),
        }
    }
}

fn other(role: Role) -> Role {
    match role {
        Role::Prefill => Role::Decode,
        Role::Decode => Role::Prefill,
    }
}

impl GpuBudgetBounds {
    fn select(
        &self,
        mut low: ByRole<u32>,
        mut high: ByRole<u32>,
        primary: Role,
        prefer_high: ByRole<bool>,
    ) -> Option<ByRole<u32>> {
        let feasible = |low, high| {
            let under_min = self
                .min_total_gpus
                .checked_sub(1)
                .map_or(0, |cap| self.points_at_most(low, high, cap));
            self.points_at_most(low, high, self.max_total_gpus) > under_min
        };
        if !feasible(low, high) {
            return None;
        }
        // A narrow GPU interval can have holes between legal primary unit
        // counts. Bisect by feasibility of whole rectangles, not endpoints.
        while low.get(primary) < high.get(primary) {
            let left = *low.get(primary);
            let mid = left + (*high.get(primary) - left) / 2;
            let mut lower_half = high;
            *lower_half.get_mut(primary) = mid;
            let mut upper_half = low;
            *upper_half.get_mut(primary) = mid + 1;
            let take_upper = if *prefer_high.get(primary) {
                feasible(upper_half, high)
            } else {
                !feasible(low, lower_half)
            };
            if take_upper {
                low = upper_half;
            } else {
                high = lower_half;
            }
        }
        let secondary = other(primary);
        let spent =
            u128::from(*low.get(primary)) * u128::from(self.gpus_per_unit.get(primary).get());
        let width = u128::from(self.gpus_per_unit.get(secondary).get());
        let n = if *prefer_high.get(secondary) {
            u128::from(*high.get(secondary)).min((u128::from(self.max_total_gpus) - spent) / width)
        } else {
            u128::from(*low.get(secondary)).max(
                u128::from(self.min_total_gpus)
                    .saturating_sub(spent)
                    .div_ceil(width),
            )
        };
        *low.get_mut(secondary) = n as u32;
        Some(low)
    }

    /// Integer lattice points in the rectangle whose total GPU width is at
    /// most `cap`. Fully covered columns form a rectangle; the remaining
    /// columns have a linearly decreasing upper edge.
    fn points_at_most(&self, low: ByRole<u32>, high: ByRole<u32>, cap: u64) -> u128 {
        let Some(room) = u128::from(cap).checked_sub(self.total(low)) else {
            return 0;
        };
        let p = u128::from(self.gpus_per_unit.prefill.get());
        let d = u128::from(self.gpus_per_unit.decode.get());
        let last_col = u128::from(high.prefill - low.prefill).min(room / p);
        let last_row = u128::from(high.decode - low.decode);
        let columns = last_col + 1;
        let full = room
            .checked_sub(d * last_row)
            .map_or(0, |excess| columns.min(excess / p + 1));
        let partial = columns - full;
        full * (last_row + 1) + partial + floor_sum(partial, d, p, room - p * last_col)
    }
}

/// Sum floor((a*i + b)/m) for i in 0..n by Euclidean division. All inputs
/// arise from two u32 unit widths and counts and a u64 GPU budget.
fn floor_sum(mut n: u128, mut m: u128, mut a: u128, mut b: u128) -> u128 {
    let mut sum = 0;
    while n > 0 {
        sum += n * (n - 1) / 2 * (a / m) + n * (b / m);
        a %= m;
        b %= m;
        let end = a * n + b;
        if end < m {
            break;
        }
        n = end / m;
        b = end % m;
        (m, a) = (a, m);
    }
    sum
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;

    #[test]
    fn policy_validation_detects_empty_topologies_and_unreachable_gpu_totals() {
        let pair = ByRole {
            prefill: 2,
            decode: 1,
        };
        let b = ControllerBounds::default();
        for pairs in [vec![], vec![pair, pair]] {
            assert!(Topology::AllowedPairs { pairs }.validate(&b).is_err());
        }
        let mut bounds = ControllerBounds {
            max_units: ByRole {
                prefill: 4,
                decode: 4,
            },
            gpu_budget: Some(GpuBudgetBounds {
                gpus_per_unit: ByRole {
                    prefill: NonZeroU32::new(2).unwrap(),
                    decode: NonZeroU32::new(4).unwrap(),
                },
                min_total_gpus: 7,
                max_total_gpus: 7,
            }),
            ..Default::default()
        };
        assert!(Topology::Unrestricted.validate(&bounds).is_err());
        bounds.gpu_budget.as_mut().unwrap().max_total_gpus = 8;
        assert!(Topology::AllowedPairs { pairs: vec![pair] }
            .validate(&bounds)
            .is_ok());
        let balanced = Topology::FixedRatio {
            ratio: ByRole {
                prefill: NonZeroU32::MIN,
                decode: NonZeroU32::MIN,
            },
        };
        assert!(balanced.validate(&bounds).is_err());
        bounds.gpu_budget.as_mut().unwrap().max_total_gpus = 12;
        assert!(balanced.validate(&bounds).is_ok());
    }
}
