//! Deterministic hash-mixed PRNG and seed derivation.

use serde::{Deserialize, Serialize};

/// Deterministic SplitMix64-based PRNG for reproducible prime probing,
/// random operator checks, and Lanczos starting vectors.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DetRng {
    state: u64,
}

impl DetRng {
    pub const fn from_u64(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Deterministically derive a child RNG stream from a domain label.
    pub fn derive(&self, label: &str) -> Self {
        // FNV-1a 64-bit mixing into SplitMix64 avalanche
        let mut h = 0xcbf2_9ce4_8422_2325u64 ^ self.state;
        for &b in label.as_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        Self {
            state: splitmix64(h),
        }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        splitmix64(self.state)
    }

    /// Uniform value in `[0, upper)` (returns 0 if `upper == 0`).
    pub fn gen_range(&mut self, upper: u64) -> u64 {
        if upper <= 1 {
            return 0;
        }
        // Unbiased Lemire rejection sampling
        let zone = u64::MAX - (u64::MAX % upper);
        loop {
            let v = self.next_u64();
            if v < zone {
                return v % upper;
            }
        }
    }

    /// Uniform `f64` in `[0.0, 1.0)`.
    pub fn next_f64(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        (bits as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

const fn splitmix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}
