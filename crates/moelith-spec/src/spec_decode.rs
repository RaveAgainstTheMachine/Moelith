//! End-to-end Expert-Coalesced Speculative Decoding Loop (RFC-0004).

use moelith_core::{MoelithError, Result};

use crate::SpecDepthController;
use crate::coalesce::verify_greedy_draft_sequence;
use crate::forward::{MoeForwardEngine, argmax_token};
use crate::grammar::{TokenConstraint, apply_logit_mask, prune_draft_tokens};

/// Pluggable VRAM-resident or heuristic draft token generator.
pub trait DraftModel {
    /// Proposes up to `k` candidate next token IDs given the accepted `history`.
    fn draft(&mut self, history: &[u32], k: usize) -> Vec<u32>;
}

/// Zero-weight suffix-matching N-gram draft generator (fast baseline for repetitive/code text).
#[derive(Debug, Clone, Copy)]
pub struct NgramDraftModel {
    pub vocab_size: u32,
    pub max_ngram: usize,
}

impl NgramDraftModel {
    pub const fn new(vocab_size: u32) -> Self {
        Self {
            vocab_size: if vocab_size == 0 { 1 } else { vocab_size },
            max_ngram: 4,
        }
    }
}

impl DraftModel for NgramDraftModel {
    fn draft(&mut self, history: &[u32], k: usize) -> Vec<u32> {
        if k == 0 || history.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(k);
        // Try longest suffix match in history to predict continuation.
        for n in (1..=self.max_ngram.min(history.len())).rev() {
            let needle = &history[history.len() - n..];
            if history.len() > n {
                for start in (0..history.len() - n).rev() {
                    if &history[start..start + n] == needle {
                        let mut idx = start + n;
                        while out.len() < k && idx < history.len() {
                            out.push(history[idx]);
                            idx += 1;
                        }
                        if !out.is_empty() {
                            return out;
                        }
                    }
                }
            }
        }
        // Fallback: repeat last token modulo vocab.
        let last = *history.last().unwrap_or(&0) % self.vocab_size;
        while out.len() < k {
            out.push(last);
        }
        out
    }
}

/// Configuration for [`SpeculativeDecoder::generate`].
#[derive(Debug, Clone, Copy)]
pub struct SpecDecodeConfig {
    pub min_depth: usize,
    pub max_depth: usize,
    pub target_max_cold_experts: usize,
    pub cache_bias_eps: f32,
    pub b_pcie: usize,
}

impl Default for SpecDecodeConfig {
    fn default() -> Self {
        Self {
            min_depth: 2,
            max_depth: 8,
            target_max_cold_experts: 16,
            cache_bias_eps: 0.0,
            b_pcie: 4,
        }
    }
}

/// Telemetry and generated token sequence returned by [`SpeculativeDecoder::generate`].
#[derive(Debug, Clone)]
pub struct SpecDecodeResult {
    pub generated_tokens: Vec<u32>,
    pub verify_passes: usize,
    pub accepted_draft_tokens: usize,
    pub total_naive_expert_evals: usize,
    pub total_unique_experts: usize,
    pub final_depth: usize,
}

impl SpecDecodeResult {
    /// Average authoritative tokens emitted per target-model verification pass (`K_eff`).
    pub fn mean_tokens_per_pass(&self) -> f64 {
        if self.verify_passes == 0 {
            return 0.0;
        }
        (self.generated_tokens.len() as f64) / (self.verify_passes as f64)
    }

    pub fn io_reduction_factor(&self) -> f64 {
        if self.total_unique_experts == 0 {
            return 1.0;
        }
        (self.total_naive_expert_evals as f64) / (self.total_unique_experts as f64)
    }
}

/// Orchestrates lossless greedy speculative decoding over [`MoeForwardEngine`].
#[derive(Debug)]
pub struct SpeculativeDecoder;

impl SpeculativeDecoder {
    /// Generates `max_new_tokens` using expert-coalesced speculative verification with exact
    /// KV rewind on draft rejection (100% bit-identical to sequential greedy decoding at `eps=0`).
    pub fn generate<D: DraftModel>(
        engine: &mut MoeForwardEngine,
        draft: &mut D,
        prompt: &[u32],
        max_new_tokens: usize,
        cfg: SpecDecodeConfig,
    ) -> Result<SpecDecodeResult> {
        if prompt.is_empty() {
            return Err(MoelithError::InvalidArg("prompt must be non-empty".into()));
        }
        if max_new_tokens == 0 {
            return Ok(SpecDecodeResult {
                generated_tokens: Vec::new(),
                verify_passes: 0,
                accepted_draft_tokens: 0,
                total_naive_expert_evals: 0,
                total_unique_experts: 0,
                final_depth: cfg.min_depth,
            });
        }

        engine.reset_kv();
        let mut history = prompt.to_vec();
        let mut generated = Vec::with_capacity(max_new_tokens);

        // 1. Prefill prompt (coalesced batch!) to obtain the first authoritative token.
        let prefill = engine.forward_batch_coalesced(prompt, 0, cfg.cache_bias_eps, cfg.b_pcie)?;
        let first_tok = prefill
            .logits
            .last()
            .and_then(|l| argmax_token(l))
            .unwrap_or(0);
        generated.push(first_tok);
        history.push(first_tok);

        let mut controller = SpecDepthController::new(
            cfg.min_depth.max(1),
            cfg.max_depth.max(cfg.min_depth.max(1)),
            cfg.target_max_cold_experts,
        );
        let mut verify_passes = 0usize;
        let mut accepted_draft_tokens = 0usize;
        let mut total_naive_expert_evals = prefill.total_naive_expert_evals;
        let mut total_unique_experts = prefill.total_unique_experts;

        // 2. Speculative draft -> coalesced verify -> KV rewind loop.
        while generated.len() < max_new_tokens {
            let remaining = max_new_tokens - generated.len();
            let draft_k = controller.current_depth.min(remaining);
            let draft_tokens = draft.draft(&history, draft_k);

            // Feed `[last_accepted_tok, draft_0, ..., draft_{k-1}]` at `start_pos = history.len() - 1`.
            // `logits[0]` predicts `draft_0`, ..., `logits[k-1]` predicts `draft_{k-1}`,
            // and `logits[k]` is the bonus token if all `k` drafts are accepted!
            let start_pos = history.len() - 1;
            let mut verify_input = Vec::with_capacity(1 + draft_tokens.len());
            verify_input.push(*history.last().unwrap_or(&0));
            verify_input.extend_from_slice(&draft_tokens);

            let batch_out = engine.forward_batch_coalesced(
                &verify_input,
                start_pos,
                cfg.cache_bias_eps,
                cfg.b_pcie,
            )?;
            verify_passes += 1;
            total_naive_expert_evals += batch_out.total_naive_expert_evals;
            total_unique_experts += batch_out.total_unique_experts;

            let outcome = verify_greedy_draft_sequence(
                &draft_tokens,
                &batch_out.logits,
                batch_out.total_unique_cold_experts,
                &mut controller,
            );
            accepted_draft_tokens += outcome.accepted_draft_count;

            // Rewind KV cache to discard any rejected draft positions beyond `start_pos + accepted + 1`.
            // Notice `verify_input[0..=accepted]` are the exact accepted input tokens whose KV entries stay valid!
            engine.truncate_kv(start_pos + outcome.accepted_draft_count + 1);

            for tok in outcome.emitted_tokens {
                if generated.len() >= max_new_tokens {
                    break;
                }
                generated.push(tok);
                history.push(tok);
            }
        }

        Ok(SpecDecodeResult {
            generated_tokens: generated,
            verify_passes,
            accepted_draft_tokens,
            total_naive_expert_evals,
            total_unique_experts,
            final_depth: controller.current_depth,
        })
    }

    /// Generates `max_new_tokens` under a grammar/AST [`TokenConstraint`] (RFC-0006 §2.3),
    /// pruning invalid draft tokens before target-model verification and masking logits
    /// so every emitted token is guaranteed grammatically valid.
    pub fn generate_constrained<D: DraftModel, C: TokenConstraint>(
        engine: &mut MoeForwardEngine,
        draft: &mut D,
        constraint: &C,
        prompt: &[u32],
        max_new_tokens: usize,
        cfg: SpecDecodeConfig,
    ) -> Result<SpecDecodeResult> {
        if prompt.is_empty() {
            return Err(MoelithError::InvalidArg("prompt must be non-empty".into()));
        }
        if max_new_tokens == 0 {
            return Ok(SpecDecodeResult {
                generated_tokens: Vec::new(),
                verify_passes: 0,
                accepted_draft_tokens: 0,
                total_naive_expert_evals: 0,
                total_unique_experts: 0,
                final_depth: cfg.min_depth,
            });
        }

        engine.reset_kv();
        let mut history = prompt.to_vec();
        let mut generated = Vec::with_capacity(max_new_tokens);

        let mut prefill =
            engine.forward_batch_coalesced(prompt, 0, cfg.cache_bias_eps, cfg.b_pcie)?;
        let first_tok = if let Some(last_logits) = prefill.logits.last_mut() {
            let _ = apply_logit_mask(last_logits, &history, constraint);
            argmax_token(last_logits).unwrap_or(0)
        } else {
            0
        };
        generated.push(first_tok);
        history.push(first_tok);

        let mut controller = SpecDepthController::new(
            cfg.min_depth.max(1),
            cfg.max_depth.max(cfg.min_depth.max(1)),
            cfg.target_max_cold_experts,
        );
        let mut verify_passes = 0usize;
        let mut accepted_draft_tokens = 0usize;
        let mut total_naive_expert_evals = prefill.total_naive_expert_evals;
        let mut total_unique_experts = prefill.total_unique_experts;

        while generated.len() < max_new_tokens {
            let remaining = max_new_tokens - generated.len();
            let draft_k = controller.current_depth.min(remaining);
            let raw_draft = draft.draft(&history, draft_k);
            let draft_tokens = prune_draft_tokens(&raw_draft, &history, constraint);

            let start_pos = history.len() - 1;
            let mut verify_input = Vec::with_capacity(1 + draft_tokens.len());
            verify_input.push(*history.last().unwrap_or(&0));
            verify_input.extend_from_slice(&draft_tokens);

            let mut batch_out = engine.forward_batch_coalesced(
                &verify_input,
                start_pos,
                cfg.cache_bias_eps,
                cfg.b_pcie,
            )?;
            verify_passes += 1;
            total_naive_expert_evals += batch_out.total_naive_expert_evals;
            total_unique_experts += batch_out.total_unique_experts;

            // Mask every position's logits against the corresponding prefix before verification.
            let mut prefix = history.clone();
            for (i, logits) in batch_out.logits.iter_mut().enumerate() {
                let _ = apply_logit_mask(logits, &prefix, constraint);
                if let Some(&d_tok) = draft_tokens.get(i) {
                    prefix.push(d_tok);
                }
            }

            let outcome = verify_greedy_draft_sequence(
                &draft_tokens,
                &batch_out.logits,
                batch_out.total_unique_cold_experts,
                &mut controller,
            );
            accepted_draft_tokens += outcome.accepted_draft_count;
            engine.truncate_kv(start_pos + outcome.accepted_draft_count + 1);

            for tok in outcome.emitted_tokens {
                if generated.len() >= max_new_tokens {
                    break;
                }
                generated.push(tok);
                history.push(tok);
            }
        }

        Ok(SpecDecodeResult {
            generated_tokens: generated,
            verify_passes,
            accepted_draft_tokens,
            total_naive_expert_evals,
            total_unique_experts,
            final_depth: controller.current_depth,
        })
    }
}
