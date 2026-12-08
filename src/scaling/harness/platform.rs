use super::ROLES;
use crate::scaling::contract::{BlockReason, ByRole, PlatformObservation, Role};

#[derive(Clone, Copy)]
struct Desired {
    units: u32,
    observed_at_ms: u64,
}

impl Desired {
    fn deadline(self, max_age: u64) -> u64 {
        self.observed_at_ms
            .saturating_add(max_age)
            .saturating_add(1)
    }
}

/// Each role retains its last known platform target through partial reports and
/// telemetry outages. Its original receipt determines when decisions must wait.
#[derive(Default, Clone, Copy)]
pub(super) struct PlatformState(ByRole<Option<Desired>>);

impl PlatformState {
    pub(super) fn update(
        &mut self,
        report: Option<&PlatformObservation>,
        now: u64,
    ) -> Result<(), BlockReason> {
        let Some(report) = report else {
            return Ok(());
        };
        self.apply(report, now, false)
    }

    // Increasing writer sequences disambiguate two changes in the same millisecond.
    pub(super) fn apply(
        &mut self,
        report: &PlatformObservation,
        now: u64,
        ordered: bool,
    ) -> Result<(), BlockReason> {
        let mut next = self.0;
        for role in ROLES {
            let Some(units) = *report.desired_units.get(role) else {
                continue;
            };
            let seen = report.observed_at_ms;
            if seen > now
                || self.0.get(role).is_some_and(|prior| {
                    seen < prior.observed_at_ms
                        || (!ordered && seen == prior.observed_at_ms && units != prior.units)
                })
            {
                return Err(BlockReason::StalePlatform(role));
            }
            *next.get_mut(role) = Some(Desired {
                units,
                observed_at_ms: seen,
            });
        }
        self.0 = next;
        Ok(())
    }

    pub(super) fn desired(&self) -> ByRole<Option<u32>> {
        ByRole {
            prefill: self.0.prefill.map(|d| d.units),
            decode: self.0.decode.map(|d| d.units),
        }
    }

    pub(super) fn fresh(&self, role: Role, now: u64, max_age: u64) -> bool {
        self.0
            .get(role)
            .is_none_or(|d| d.observed_at_ms <= now && now < d.deadline(max_age))
    }

    pub(super) fn deadline(&self, role: Role, max_age: u64) -> Option<u64> {
        self.0.get(role).map(|d| d.deadline(max_age))
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;

    fn report(at: u64, prefill: Option<u32>, decode: Option<u32>) -> PlatformObservation {
        PlatformObservation {
            desired_units: ByRole { prefill, decode },
            observed_at_ms: at,
        }
    }

    #[test]
    fn omitted_roles_retain_their_own_desire_and_expiry() {
        let mut state = PlatformState::default();
        assert!(state.fresh(Role::Decode, 100, 10));
        assert_eq!(state.deadline(Role::Decode, 10), None);
        state
            .update(Some(&report(100, Some(6), None)), 100)
            .unwrap();
        state
            .update(Some(&report(110, None, Some(4))), 110)
            .unwrap();
        state.update(None, 111).unwrap();
        state.update(Some(&report(112, None, None)), 112).unwrap();
        assert_eq!(state.desired(), report(0, Some(6), Some(4)).desired_units);
        assert_eq!(state.deadline(Role::Prefill, 10), Some(111));
        assert_eq!(state.deadline(Role::Decode, 10), Some(121));
        assert!(state.fresh(Role::Prefill, 110, 10));
        assert!(!state.fresh(Role::Prefill, 111, 10));
        assert!(!state.fresh(Role::Decode, 109, 10));
        assert!(state.fresh(Role::Decode, 111, 10));
    }

    #[test]
    fn out_of_order_conflicting_and_future_updates_cannot_replace_either_target() {
        let mut state = PlatformState::default();
        state.update(Some(&report(5, Some(6), None)), 12).unwrap();
        let decode = report(10, None, Some(4));
        state.update(Some(&decode), 12).unwrap();
        state.update(Some(&decode), 12).unwrap();

        for (incoming, role) in [
            (report(9, Some(4), Some(4)), Role::Decode),
            (report(10, Some(4), Some(5)), Role::Decode),
            (report(13, Some(4), None), Role::Prefill),
        ] {
            assert_eq!(
                state.update(Some(&incoming), 12),
                Err(BlockReason::StalePlatform(role))
            );
            assert_eq!(state.desired(), report(0, Some(6), Some(4)).desired_units);
            assert_eq!(state.deadline(Role::Prefill, 10), Some(16));
            assert_eq!(state.deadline(Role::Decode, 10), Some(21));
        }
        // A genuinely newer prefill desire can precede decode's last receipt.
        state.update(Some(&report(8, Some(5), None)), 12).unwrap();
        assert_eq!(state.desired(), report(0, Some(5), Some(4)).desired_units);
    }
}
