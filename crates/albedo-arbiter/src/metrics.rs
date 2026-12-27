//! Bounded ring-buffer request latency tracker for p50/p95/max telemetry.

use std::collections::VecDeque;

use albedo_proto::LatencyStats;

const DEFAULT_WINDOW: usize = 1024;

/// Tracks recent request latencies in milliseconds with bounded memory usage.
#[derive(Debug, Clone)]
pub struct LatencyTracker {
    samples: VecDeque<f64>,
    capacity: usize,
    total_count: u64,
}

impl Default for LatencyTracker {
    fn default() -> Self {
        Self::with_capacity(DEFAULT_WINDOW)
    }
}

impl LatencyTracker {
    pub fn with_capacity(capacity: usize) -> Self {
        let cap = capacity.max(1);
        Self {
            samples: VecDeque::with_capacity(cap),
            capacity: cap,
            total_count: 0,
        }
    }

    pub fn record_ms(&mut self, duration_ms: f64) {
        if !duration_ms.is_finite() || duration_ms < 0.0 {
            return;
        }
        if self.samples.len() == self.capacity {
            self.samples.pop_front();
        }
        self.samples.push_back(duration_ms);
        self.total_count = self.total_count.saturating_add(1);
    }

    pub fn snapshot(&self) -> LatencyStats {
        if self.samples.is_empty() {
            return LatencyStats {
                count: self.total_count,
                p50_ms: 0.0,
                p95_ms: 0.0,
                max_ms: 0.0,
            };
        }

        let mut sorted: Vec<f64> = self.samples.iter().copied().collect();
        sorted.sort_by(f64::total_cmp);

        LatencyStats {
            count: self.total_count,
            p50_ms: percentile(&sorted, 0.50),
            p95_ms: percentile(&sorted, 0.95),
            max_ms: *sorted.last().unwrap_or(&0.0),
        }
    }
}

fn percentile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let rank = ((sorted.len() as f64) * q).ceil() as usize;
    let idx = rank.saturating_sub(1).min(sorted.len() - 1);
    sorted[idx]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percentiles_computed_accurately() {
        let mut tracker = LatencyTracker::with_capacity(100);
        for v in 1..=100 {
            tracker.record_ms(v as f64);
        }
        let stats = tracker.snapshot();
        assert_eq!(stats.count, 100);
        assert_eq!(stats.p50_ms, 50.0);
        assert_eq!(stats.p95_ms, 95.0);
        assert_eq!(stats.max_ms, 100.0);
    }
}
