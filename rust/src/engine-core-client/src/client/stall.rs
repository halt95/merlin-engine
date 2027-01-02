// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Engine-progress watchdog behind `/health` (`VLLM_MERLIN_HEALTH_STALL_S`).
//!
//! Mirrors `vllm/v1/engine/health_stall.py`: when stats logging is on for a
//! single engine, the engine sends an `EngineCoreOutputs` batch after every
//! step. If requests are in flight and no batch has arrived for longer than
//! `timeout`, `/health` sends a single `is_sleeping` utility probe shared
//! across concurrent callers without cancelling the probe on timeout. A probe
//! answer (even arriving late) or any new output batch clears the stall.

use std::future::Future;
use std::sync::Arc;
use std::time::{Duration, Instant};

use parking_lot::Mutex;
use tokio::sync::watch;
use tracing::error;

use crate::error::Result;

/// Default stall timeout in seconds (`VLLM_MERLIN_HEALTH_STALL_S`).
pub const DEFAULT_HEALTH_STALL_TIMEOUT_S: u64 = 120;

/// How long `/health` waits for the utility probe before reporting 503.
const HOLD_PROBE: Duration = Duration::from_secs(5);

struct StallState {
    last_progress: Instant,
    episode: u64,
    reported: bool,
    probe: Option<watch::Receiver<Option<bool>>>,
}

/// Tracks monotonic time since the engine's last sign of step progress.
pub(crate) struct StallWatch {
    timeout: Duration,
    hold_probe: Duration,
    state: Mutex<StallState>,
}

impl StallWatch {
    pub(crate) fn new(timeout: Duration) -> Self {
        Self::with_hold_probe(timeout, HOLD_PROBE)
    }

    pub(crate) fn with_hold_probe(timeout: Duration, hold_probe: Duration) -> Self {
        Self {
            timeout,
            hold_probe,
            state: Mutex::new(StallState {
                last_progress: Instant::now(),
                episode: 0,
                reported: false,
                probe: None,
            }),
        }
    }

    /// Record that an output arrived from EngineCore (or a probe answered).
    pub(crate) fn progress(&self) {
        let mut state = self.state.lock();
        state.last_progress = Instant::now();
        state.episode = state.episode.wrapping_add(1);
        state.reported = false;
        state.probe = None;
    }

    /// Record a request admission. Work starting after an idle spell is timed
    /// from admission rather than the last output before the idle spell.
    pub(crate) fn admit(&self, was_idle: bool) {
        if was_idle {
            self.progress();
        }
    }

    fn probe_answered(&self, episode: u64, ok: bool) {
        let mut state = self.state.lock();
        if state.episode != episode {
            return;
        }
        if ok {
            state.last_progress = Instant::now();
            state.episode = state.episode.wrapping_add(1);
            state.reported = false;
            state.probe = None;
        } else {
            state.probe = None;
        }
    }

    /// Return `true` when the engine is healthy, or `false` when requests are
    /// in flight, the engine has been silent past `timeout`, and the utility
    /// probe did not answer within `hold_probe`.
    pub(crate) async fn check<F, Fut>(self: &Arc<Self>, busy: bool, probe_fn: F) -> bool
    where
        F: FnOnce() -> Fut,
        Fut: Future<Output = Result<()>> + Send + 'static,
    {
        if self.timeout.is_zero() {
            return true;
        }
        if !busy {
            self.progress();
            return true;
        }

        let (episode, stalled_s, mut rx) = {
            let mut state = self.state.lock();
            let elapsed = state.last_progress.elapsed();
            if elapsed <= self.timeout {
                return true;
            }
            if state.reported {
                return false;
            }
            let episode = state.episode;
            let rx = match &state.probe {
                Some(existing) => existing.clone(),
                None => {
                    let (tx, rx) = watch::channel(None);
                    state.probe = Some(rx.clone());
                    let watch_ref = Arc::clone(self);
                    let fut = probe_fn();
                    tokio::spawn(async move {
                        let ok = fut.await.is_ok();
                        watch_ref.probe_answered(episode, ok);
                        let _ = tx.send(Some(ok));
                    });
                    rx
                }
            };
            (episode, elapsed.as_secs_f64(), rx)
        };

        // Waiting under timeout never cancels the spawned probe task, so a late
        // answer still reaches `probe_answered` and clears the stall.
        let _ = tokio::time::timeout(self.hold_probe, rx.wait_for(|v| v.is_some())).await;

        let mut state = self.state.lock();
        if state.episode != episode {
            return true;
        }
        if !state.reported {
            state.reported = true;
            error!(
                stalled_s = stalled_s.round() as u64,
                timeout_s = self.timeout.as_secs_f64(),
                "EngineCore stalled: no step completed with requests in flight; /health answers 503 until it makes progress"
            );
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    use tokio::sync::oneshot;

    use super::StallWatch;
    use crate::error::Error;

    fn make_watch(timeout_ms: u64, hold_ms: u64) -> Arc<StallWatch> {
        Arc::new(StallWatch::with_hold_probe(
            Duration::from_millis(timeout_ms),
            Duration::from_millis(hold_ms),
        ))
    }

    #[tokio::test]
    async fn idle_engine_is_healthy_and_never_probed() {
        let watch = make_watch(10, 20);
        let probes = Arc::new(AtomicUsize::new(0));
        tokio::time::sleep(Duration::from_millis(30)).await;
        let p = Arc::clone(&probes);
        assert!(
            watch
                .check(false, move || {
                    p.fetch_add(1, Ordering::SeqCst);
                    async { Ok(()) }
                })
                .await
        );
        assert_eq!(probes.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn admit_from_idle_resets_clock() {
        let watch = make_watch(50, 20);
        tokio::time::sleep(Duration::from_millis(70)).await;
        watch.admit(true);
        let probes = Arc::new(AtomicUsize::new(0));
        let p = Arc::clone(&probes);
        assert!(
            watch
                .check(true, move || {
                    p.fetch_add(1, Ordering::SeqCst);
                    async { Ok(()) }
                })
                .await
        );
        assert_eq!(probes.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn busy_with_progress_stays_healthy_without_probe() {
        let watch = make_watch(40, 20);
        let probes = Arc::new(AtomicUsize::new(0));
        tokio::time::sleep(Duration::from_millis(20)).await;
        watch.progress();
        tokio::time::sleep(Duration::from_millis(20)).await;
        let p = Arc::clone(&probes);
        assert!(
            watch
                .check(true, move || {
                    p.fetch_add(1, Ordering::SeqCst);
                    async { Ok(()) }
                })
                .await
        );
        assert_eq!(probes.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn silent_busy_engine_stays_healthy_when_probe_answers() {
        let watch = make_watch(10, 50);
        let probes = Arc::new(AtomicUsize::new(0));
        tokio::time::sleep(Duration::from_millis(25)).await;
        let p = Arc::clone(&probes);
        assert!(
            watch
                .check(true, move || {
                    p.fetch_add(1, Ordering::SeqCst);
                    async { Ok(()) }
                })
                .await
        );
        assert_eq!(probes.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn hanging_probe_reports_unhealthy_and_shares_single_probe() {
        let watch = make_watch(10, 30);
        let probes = Arc::new(AtomicUsize::new(0));
        let (release_tx, release_rx) = oneshot::channel::<()>();
        tokio::time::sleep(Duration::from_millis(25)).await;

        let w1 = Arc::clone(&watch);
        let p1 = Arc::clone(&probes);
        let t1 = tokio::spawn(async move {
            w1.check(true, move || {
                p1.fetch_add(1, Ordering::SeqCst);
                async move {
                    let _ = release_rx.await;
                    Ok(())
                }
            })
            .await
        });

        let w2 = Arc::clone(&watch);
        let p2 = Arc::clone(&probes);
        let t2 = tokio::spawn(async move {
            w2.check(true, move || {
                p2.fetch_add(1, Ordering::SeqCst);
                async { Ok(()) }
            })
            .await
        });

        assert!(!t1.await.unwrap());
        assert!(!t2.await.unwrap());
        assert_eq!(probes.load(Ordering::SeqCst), 1);

        // Once reported, further /health checks return false without probing again.
        let p3 = Arc::clone(&probes);
        assert!(
            !watch
                .check(true, move || {
                    p3.fetch_add(1, Ordering::SeqCst);
                    async { Ok(()) }
                })
                .await
        );
        assert_eq!(probes.load(Ordering::SeqCst), 1);

        // A late reply to the still-running probe clears the stall!
        release_tx.send(()).unwrap();
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert!(watch.check(true, || async { Ok(()) }).await);
    }

    #[tokio::test]
    async fn output_progress_recovers_after_probe_error() {
        let watch = make_watch(10, 30);
        tokio::time::sleep(Duration::from_millis(25)).await;
        assert!(
            !watch
                .check(true, || async {
                    Err(Error::InvalidClientConfig {
                        message: "probe failed".to_string(),
                    })
                })
                .await
        );
        assert!(!watch.check(true, || async { Ok(()) }).await);
        watch.progress();
        assert!(watch.check(true, || async { Ok(()) }).await);
    }

    #[tokio::test]
    async fn zero_timeout_disables_watchdog() {
        let watch = make_watch(0, 10);
        let probes = Arc::new(AtomicUsize::new(0));
        let p = Arc::clone(&probes);
        assert!(
            watch
                .check(true, move || {
                    p.fetch_add(1, Ordering::SeqCst);
                    async { Ok(()) }
                })
                .await
        );
        assert_eq!(probes.load(Ordering::SeqCst), 0);
    }
}
