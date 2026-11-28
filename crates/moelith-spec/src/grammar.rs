//! RFC-0006 Grammar / AST-Constrained Speculative Tree Pruning & Logit Masking.

use std::collections::HashSet;

/// Constraint oracle used to mask target logits and prune invalid speculative draft branches
/// before dispatching expensive `NVMe` or mesh expert batches.
pub trait TokenConstraint {
    /// Returns `true` iff `token_id` is grammatically valid immediately following `history`.
    fn is_allowed(&self, history: &[u32], token_id: u32) -> bool;
}

/// Static allowlist constraint (e.g., restricted JSON/AST token vocabulary subset).
#[derive(Debug, Clone)]
pub struct AllowedTokenSet {
    allowed: HashSet<u32>,
}

impl AllowedTokenSet {
    pub fn new(tokens: impl IntoIterator<Item = u32>) -> Self {
        Self {
            allowed: tokens.into_iter().collect(),
        }
    }
}

impl TokenConstraint for AllowedTokenSet {
    fn is_allowed(&self, _history: &[u32], token_id: u32) -> bool {
        self.allowed.contains(&token_id)
    }
}

/// Masks every disallowed token in `logits` to `f32::NEG_INFINITY` in-place.
/// Returns the number of masked tokens.
pub fn apply_logit_mask<C: TokenConstraint>(
    logits: &mut [f32],
    history: &[u32],
    constraint: &C,
) -> usize {
    let mut masked = 0usize;
    for (idx, val) in logits.iter_mut().enumerate() {
        if !constraint.is_allowed(history, idx as u32) {
            *val = f32::NEG_INFINITY;
            masked += 1;
        }
    }
    masked
}

/// Prunes a proposed speculative draft sequence at the first grammatically disallowed token,
/// preventing wasted target-model `NVMe`/mesh expert fetches on guaranteed rejections.
pub fn prune_draft_tokens<C: TokenConstraint>(
    draft_tokens: &[u32],
    history: &[u32],
    constraint: &C,
) -> Vec<u32> {
    let mut prefix = history.to_vec();
    let mut valid = Vec::with_capacity(draft_tokens.len());
    for &tok in draft_tokens {
        if constraint.is_allowed(&prefix, tok) {
            valid.push(tok);
            prefix.push(tok);
        } else {
            break;
        }
    }
    valid
}
