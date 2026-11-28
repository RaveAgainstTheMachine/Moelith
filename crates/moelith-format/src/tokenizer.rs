//! Native Rust Byte-Level BPE Tokenizer, `MLTTOK01` Tile Codec, and Model Chat Template Engine.

use std::collections::{HashMap, HashSet};

use fancy_regex::Regex;
use minijinja::{Environment, context};
use moelith_core::{MoelithError, Result};
use serde::{Deserialize, Serialize};

/// 8-byte magic prefix for RFC-0001 §2.4 `SliceKind::Tokenizer` tile payloads.
pub const TOKENIZER_TILE_MAGIC: [u8; 8] = *b"MLTTOK01";

/// Qwen2 / Qwen3 GPT-2 byte-level BPE pre-tokenizer pattern (matches `llama.cpp` `LLAMA_VOCAB_PRE_TYPE_QWEN2`).
const QWEN2_PRE_REGEX: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Default GPT-2 / Llama-3 style pre-tokenizer pattern.
const DEFAULT_BPE_PRE_REGEX: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Serializable tokenizer metadata extracted from GGUF and persisted inside `SliceKind::Tokenizer`.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct TokenizerData {
    #[serde(default)]
    pub model: String,
    #[serde(default)]
    pub pre: String,
    #[serde(default)]
    pub tokens: Vec<String>,
    #[serde(default)]
    pub merges: Vec<String>,
    #[serde(default)]
    pub scores: Vec<f32>,
    #[serde(default)]
    pub token_type: Vec<i32>,
    #[serde(default)]
    pub bos_token_id: Option<u32>,
    #[serde(default)]
    pub eos_token_id: Option<u32>,
    #[serde(default)]
    pub pad_token_id: Option<u32>,
    #[serde(default)]
    pub add_bos_token: Option<bool>,
    #[serde(default)]
    pub add_eos_token: Option<bool>,
    #[serde(default)]
    pub chat_template: Option<String>,
}

impl TokenizerData {
    /// Encodes `TokenizerData` into the RFC-0001 §2.4 `MLTTOK01` byte payload.
    pub fn to_tile_bytes(&self) -> Result<Vec<u8>> {
        let json = serde_json::to_vec(self)
            .map_err(|e| MoelithError::InvalidFormat(format!("tokenizer json encode: {e}")))?;
        let mut out = Vec::with_capacity(TOKENIZER_TILE_MAGIC.len() + json.len());
        out.extend_from_slice(&TOKENIZER_TILE_MAGIC);
        out.extend_from_slice(&json);
        Ok(out)
    }

    /// Decodes an RFC-0001 §2.4 `MLTTOK01` byte payload back into `TokenizerData`.
    pub fn from_tile_bytes(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < TOKENIZER_TILE_MAGIC.len()
            || bytes[..TOKENIZER_TILE_MAGIC.len()] != TOKENIZER_TILE_MAGIC
        {
            return Err(MoelithError::InvalidFormat(
                "invalid MLTTOK01 tokenizer tile magic".into(),
            ));
        }
        serde_json::from_slice(&bytes[TOKENIZER_TILE_MAGIC.len()..])
            .map_err(|e| MoelithError::InvalidFormat(format!("tokenizer json decode: {e}")))
    }
}

/// Chat message input for template rendering.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ChatMessageInput {
    pub role: String,
    pub content: String,
}

/// Runtime Byte-Level BPE tokenizer + Jinja2 chat template renderer.
pub struct BpeTokenizer {
    data: TokenizerData,
    token_to_id: HashMap<String, u32>,
    merge_ranks: HashMap<(String, String), usize>,
    special_tokens: Vec<(String, u32)>,
    special_ids: HashSet<u32>,
    eog_ids: HashSet<u32>,
    byte_encoder: [char; 256],
    byte_decoder: HashMap<char, u8>,
    pre_regex: Regex,
}

impl std::fmt::Debug for BpeTokenizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BpeTokenizer")
            .field("model", &self.data.model)
            .field("pre", &self.data.pre)
            .field("vocab_size", &self.data.tokens.len())
            .field("merges", &self.data.merges.len())
            .field("has_chat_template", &self.data.chat_template.is_some())
            .finish_non_exhaustive()
    }
}

/// Builds the canonical GPT-2 byte-to-unicode reversible mapping table.
fn build_gpt2_byte_tables() -> ([char; 256], HashMap<char, u8>) {
    let mut is_direct = [false; 256];
    for b in b'!'..=b'~' {
        is_direct[usize::from(b)] = true;
    }
    for b in 0xA1u8..=0xACu8 {
        is_direct[usize::from(b)] = true;
    }
    for b in 0xAEu8..=0xFFu8 {
        is_direct[usize::from(b)] = true;
    }

    let mut encoder = ['\0'; 256];
    let mut decoder = HashMap::with_capacity(256);
    let mut next_cp = 256u32;
    for b in 0u16..=255 {
        let ch = if is_direct[usize::from(b)] {
            char::from(b as u8)
        } else {
            let c = char::from_u32(next_cp).expect("valid unicode scalar");
            next_cp += 1;
            c
        };
        encoder[usize::from(b)] = ch;
        decoder.insert(ch, b as u8);
    }
    (encoder, decoder)
}

impl BpeTokenizer {
    /// Constructs a [`BpeTokenizer`] from extracted [`TokenizerData`].
    pub fn from_data(data: TokenizerData) -> Result<Self> {
        if data.tokens.is_empty() {
            return Err(MoelithError::InvalidFormat(
                "tokenizer vocabulary is empty".into(),
            ));
        }

        let mut token_to_id = HashMap::with_capacity(data.tokens.len());
        let mut special_tokens = Vec::new();
        let mut special_ids = HashSet::new();
        let mut eog_ids = HashSet::new();

        for (idx, tok) in data.tokens.iter().enumerate() {
            let id = idx as u32;
            token_to_id.insert(tok.clone(), id);
            // GGUF token_type: 1=Normal, 2=Unknown, 3=Control, 4=UserDefined, 5=Unused, 6=Byte
            let ttype = data.token_type.get(idx).copied().unwrap_or(1);
            if ttype == 3 || ttype == 4 {
                if !tok.is_empty() {
                    special_tokens.push((tok.clone(), id));
                }
                special_ids.insert(id);
            }
        }
        // Longest special token first for greedy matching.
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.1.cmp(&b.1)));

        if let Some(eos) = data.eos_token_id {
            eog_ids.insert(eos);
        }
        for name in ["<|im_end|>", "<|endoftext|>", "<|eot_id|>", "</s>"] {
            if let Some(&id) = token_to_id.get(name) {
                eog_ids.insert(id);
            }
        }

        let mut merge_ranks = HashMap::with_capacity(data.merges.len());
        for (rank, line) in data.merges.iter().enumerate() {
            if let Some((a, b)) = line.split_once(' ') {
                merge_ranks.insert((a.to_owned(), b.to_owned()), rank);
            }
        }

        let pattern = match data.pre.as_str() {
            "qwen2" | "qwen3" | "smaug-bpe" => QWEN2_PRE_REGEX,
            _ => DEFAULT_BPE_PRE_REGEX,
        };
        let pre_regex = Regex::new(pattern).map_err(|e| {
            MoelithError::InvalidFormat(format!("invalid pre-tokenizer regex: {e}"))
        })?;
        let (byte_encoder, byte_decoder) = build_gpt2_byte_tables();

        Ok(Self {
            data,
            token_to_id,
            merge_ranks,
            special_tokens,
            special_ids,
            eog_ids,
            byte_encoder,
            byte_decoder,
            pre_regex,
        })
    }

    pub const fn data(&self) -> &TokenizerData {
        &self.data
    }

    pub fn vocab_size(&self) -> usize {
        self.data.tokens.len()
    }

    pub fn is_eog(&self, token_id: u32) -> bool {
        self.eog_ids.contains(&token_id)
    }

    pub const fn bos_token_id(&self) -> Option<u32> {
        self.data.bos_token_id
    }

    pub const fn eos_token_id(&self) -> Option<u32> {
        self.data.eos_token_id
    }

    /// Encodes `text` into token IDs, matching special/control tokens before applying
    /// pre-tokenization and rank-ordered byte-level BPE merges.
    pub fn encode(&self, text: &str, add_special: bool) -> Vec<u32> {
        let mut out = Vec::new();
        if add_special
            && self.data.add_bos_token.unwrap_or(false)
            && let Some(bos) = self.data.bos_token_id
        {
            out.push(bos);
        }

        let mut cursor = 0usize;
        while cursor < text.len() {
            // Find earliest special token match starting at or after `cursor`.
            let rem = &text[cursor..];
            if let Some((tok_str, tok_id)) = self
                .special_tokens
                .iter()
                .find(|(s, _)| rem.starts_with(s.as_str()))
            {
                out.push(*tok_id);
                cursor += tok_str.len();
                continue;
            }

            // Advance until next possible special-token start or end of string.
            let mut next_special = text.len();
            for (s, _) in &self.special_tokens {
                if let Some(rel) = rem.find(s.as_str()) {
                    let abs = cursor + rel;
                    if abs < next_special {
                        next_special = abs;
                    }
                }
            }
            let plain = &text[cursor..next_special];
            self.encode_plain_segment(plain, &mut out);
            cursor = next_special;
        }

        if add_special
            && self.data.add_eos_token.unwrap_or(false)
            && let Some(eos) = self.data.eos_token_id
        {
            out.push(eos);
        }
        out
    }

    fn encode_plain_segment(&self, segment: &str, out: &mut Vec<u32>) {
        for m in self.pre_regex.find_iter(segment).flatten() {
            let piece = m.as_str();
            if piece.is_empty() {
                continue;
            }
            let encoded: String = piece
                .as_bytes()
                .iter()
                .map(|&b| self.byte_encoder[usize::from(b)])
                .collect();

            if let Some(&id) = self.token_to_id.get(&encoded) {
                out.push(id);
                continue;
            }

            let mut symbols: Vec<String> = encoded.chars().map(|c| c.to_string()).collect();
            while symbols.len() >= 2 {
                let mut best_rank = usize::MAX;
                let mut best_idx = None;
                for i in 0..symbols.len() - 1 {
                    if let Some(&rank) = self
                        .merge_ranks
                        .get(&(symbols[i].clone(), symbols[i + 1].clone()))
                        && rank < best_rank
                    {
                        best_rank = rank;
                        best_idx = Some(i);
                    }
                }
                let Some(idx) = best_idx else {
                    break;
                };
                let merged = format!("{}{}", symbols[idx], symbols[idx + 1]);
                symbols[idx] = merged;
                symbols.remove(idx + 1);
            }

            for sym in symbols {
                if let Some(&id) = self.token_to_id.get(&sym) {
                    out.push(id);
                } else {
                    for b in sym.as_bytes() {
                        let ch = self.byte_encoder[usize::from(*b)].to_string();
                        if let Some(&bid) = self.token_to_id.get(&ch) {
                            out.push(bid);
                        }
                    }
                }
            }
        }
    }

    /// Decodes a single token into raw UTF-8 bytes (or empty for skipped control tokens when `skip_special` is true).
    fn token_to_bytes(&self, token_id: u32, skip_special: bool, out: &mut Vec<u8>) {
        let Some(tok) = self.data.tokens.get(token_id as usize) else {
            return;
        };
        if self.special_ids.contains(&token_id) {
            if !skip_special {
                out.extend_from_slice(tok.as_bytes());
            }
            return;
        }
        for ch in tok.chars() {
            if let Some(&b) = self.byte_decoder.get(&ch) {
                out.push(b);
            } else {
                let mut tmp = [0u8; 4];
                out.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
            }
        }
    }

    /// Decodes a sequence of token IDs into a UTF-8 string.
    pub fn decode(&self, tokens: &[u32], skip_special: bool) -> String {
        let mut bytes = Vec::with_capacity(tokens.len() * 4);
        for &tid in tokens {
            self.token_to_bytes(tid, skip_special, &mut bytes);
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// Incremental streaming decoder that buffers incomplete multi-byte UTF-8 sequences
    /// in `pending_bytes` until a valid UTF-8 prefix can be emitted cleanly.
    pub fn decode_token_streaming(
        &self,
        token_id: u32,
        skip_special: bool,
        pending_bytes: &mut Vec<u8>,
    ) -> String {
        self.token_to_bytes(token_id, skip_special, pending_bytes);
        match std::str::from_utf8(pending_bytes) {
            Ok(valid) => {
                let out = valid.to_owned();
                pending_bytes.clear();
                out
            }
            Err(err) => {
                let valid_up_to = err.valid_up_to();
                if err.error_len().is_none() {
                    // Incomplete trailing UTF-8 sequence — emit valid prefix, keep trailing bytes.
                    let out = String::from_utf8_lossy(&pending_bytes[..valid_up_to]).into_owned();
                    pending_bytes.drain(..valid_up_to);
                    out
                } else {
                    // Truly invalid byte sequence — emit lossily and clear.
                    let out = String::from_utf8_lossy(pending_bytes).into_owned();
                    pending_bytes.clear();
                    out
                }
            }
        }
    }

    /// Renders `messages` using the model-provided `tokenizer.chat_template` via `minijinja`
    /// (`pycompat` enabled for `.startswith`/`.split`/`tojson`), with a clean `ChatML` fallback.
    pub fn apply_chat_template(
        &self,
        messages: &[ChatMessageInput],
        add_generation_prompt: bool,
        enable_thinking: bool,
    ) -> Result<String> {
        let Some(template_src) = self.data.chat_template.as_deref() else {
            return Ok(render_chatml_fallback(messages, add_generation_prompt));
        };

        let mut env = Environment::new();
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_template("chat", template_src).map_err(|e| {
            MoelithError::InvalidFormat(format!("invalid model chat_template: {e}"))
        })?;
        let tmpl = env
            .get_template("chat")
            .map_err(|e| MoelithError::InvalidFormat(format!("chat_template lookup: {e}")))?;

        let bos_token = self
            .data
            .bos_token_id
            .and_then(|id| self.data.tokens.get(id as usize))
            .map_or("", String::as_str);
        let eos_token = self
            .data
            .eos_token_id
            .and_then(|id| self.data.tokens.get(id as usize))
            .map_or("", String::as_str);

        tmpl.render(context! {
            messages => messages,
            add_generation_prompt => add_generation_prompt,
            enable_thinking => enable_thinking,
            bos_token => bos_token,
            eos_token => eos_token,
        })
        .map_err(|e| MoelithError::InvalidFormat(format!("chat_template render failed: {e}")))
    }
}

fn render_chatml_fallback(messages: &[ChatMessageInput], add_generation_prompt: bool) -> String {
    let mut out = String::new();
    for m in messages {
        out.push_str("<|im_start|>");
        out.push_str(&m.role);
        out.push('\n');
        out.push_str(&m.content);
        out.push_str("<|im_end|>\n");
    }
    if add_generation_prompt {
        out.push_str("<|im_start|>assistant\n");
    }
    out
}
