//! Token sampling (greedy argmax, temperature, top-k, top-p nucleus, repetition penalty)
//! with deterministic xorshift64* PRNG.

#[derive(Debug, Clone)]
pub struct SamplerConfig {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub repeat_penalty: f32,
    pub seed: u64,
}

impl Default for SamplerConfig {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_k: 40,
            top_p: 0.9,
            repeat_penalty: 1.1,
            seed: 42,
        }
    }
}

pub struct Sampler {
    cfg: SamplerConfig,
    rng_state: u64,
}

impl Sampler {
    pub fn new(cfg: SamplerConfig) -> Self {
        let seed = if cfg.seed == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            cfg.seed
        };
        Self {
            cfg,
            rng_state: seed,
        }
    }

    fn next_f32(&mut self) -> f32 {
        let mut x = self.rng_state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng_state = x;
        let bits = x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40; // 24 bits
        (bits as f32) / ((1u32 << 24) as f32)
    }

    pub fn sample(&mut self, logits: &mut [f32], recent_tokens: &[u32]) -> u32 {
        if self.cfg.repeat_penalty > 1.0 && !recent_tokens.is_empty() {
            // Apply repetition penalty ONCE per unique recent token (Keskar et al. / llama.cpp),
            // never exponentially per occurrence (which would crush JSON punctuation and digits).
            let p = self.cfg.repeat_penalty;
            let mut unique: Vec<u32> = recent_tokens.to_vec();
            unique.sort_unstable();
            unique.dedup();
            for tok in unique {
                let idx = tok as usize;
                if idx < logits.len() {
                    if logits[idx] > 0.0 {
                        logits[idx] /= p;
                    } else {
                        logits[idx] *= p;
                    }
                }
            }
        }

        // Greedy decoding when temperature <= 0
        if self.cfg.temperature <= 1e-5 {
            let mut best_idx = 0usize;
            let mut best_val = f32::NEG_INFINITY;
            for (i, &v) in logits.iter().enumerate() {
                if v > best_val {
                    best_val = v;
                    best_idx = i;
                }
            }
            return best_idx as u32;
        }

        let inv_temp = 1.0 / self.cfg.temperature;
        let mut candidates: Vec<(u32, f32)> = logits
            .iter()
            .enumerate()
            .map(|(i, &v)| (i as u32, v * inv_temp))
            .collect();

        let top_k = if self.cfg.top_k > 0 && self.cfg.top_k < candidates.len() {
            self.cfg.top_k
        } else {
            candidates.len()
        };

        if top_k < candidates.len() {
            candidates.select_nth_unstable_by(top_k, |a, b| b.1.total_cmp(&a.1));
            candidates.truncate(top_k);
        }
        candidates.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));

        let max_logit = candidates[0].1;
        let mut sum = 0.0f32;
        for (_, score) in &mut candidates {
            *score = (*score - max_logit).exp();
            sum += *score;
        }

        if sum <= 0.0 || !sum.is_finite() {
            return candidates[0].0;
        }
        for (_, prob) in &mut candidates {
            *prob /= sum;
        }

        // Top-p nucleus truncation
        let mut cutoff = candidates.len();
        if self.cfg.top_p < 1.0 && self.cfg.top_p > 0.0 {
            let mut cum = 0.0f32;
            for (i, &(_, prob)) in candidates.iter().enumerate() {
                cum += prob;
                if cum >= self.cfg.top_p {
                    cutoff = i + 1;
                    break;
                }
            }
        }
        candidates.truncate(cutoff.max(1));

        let renorm: f32 = candidates.iter().map(|(_, p)| *p).sum();
        let target = self.next_f32() * renorm;
        let mut acc = 0.0f32;
        for &(id, prob) in &candidates {
            acc += prob;
            if acc >= target {
                return id;
            }
        }
        candidates.last().map(|&(id, _)| id).unwrap_or(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeat_penalty_applies_once_per_unique_token() {
        let mut s = Sampler::new(SamplerConfig {
            temperature: 0.0,
            repeat_penalty: 1.1,
            ..Default::default()
        });
        let mut logits = vec![10.0f32, 9.5f32];
        // Token 0 appears 20 times in recent_tokens; it must only be divided once (10.0 / 1.1 = 9.09),
        // not 1.1^20 = 6.73x!
        let recent = vec![0u32; 20];
        let _ = s.sample(&mut logits, &recent);
        assert!((logits[0] - (10.0 / 1.1)).abs() < 1e-5);
        assert!((logits[1] - 9.5).abs() < 1e-5);
    }
}
