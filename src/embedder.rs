//! Text embedding generation and vector similarity math.
//!
//! # How Embeddings Work Here
//!
//! A vector database represents text as a fixed-length list of numbers
//! (`Vec<f32>`). Semantically similar texts point in similar directions in that
//! vector space, so we can measure relevance with **cosine similarity**.
//!
//! This module defines the [`Embedder`] trait so you can swap embedding models
//! cleanly:
//! - [`HashEmbedder`] (built-in default): zero external APIs, zero GPU
//!   requirements, deterministic, and fast. It converts text into weighted
//!   word unigrams, lightly stemmed tokens, word bigrams, and character
//!   4-grams, then projects them into a fixed-size vector via the **signed
//!   hashing trick** and L2-normalizes the result.
//! - External LLM embeddings (OpenAI, Gemini, Ollama, etc.): pass your own
//!   `embedding` array in `POST /documents` and `POST /search`, or implement
//!   [`Embedder`] yourself!

use std::collections::{BTreeMap, BTreeSet};

/// Common interface for turning text into a fixed-dimension L2-normalized vector.
///
/// The `Send + Sync` supertraits tell Rust's compiler that any `Embedder` can
/// safely be shared across async HTTP handler tasks inside an `Arc<dyn Embedder>`.
pub trait Embedder: Send + Sync {
    /// Returns the fixed length of every vector produced by [`Embedder::embed`].
    fn dimensions(&self) -> usize;

    /// Converts input text into an L2-normalized `Vec<f32>` of length [`Embedder::dimensions`].
    fn embed(&self, text: &str) -> Vec<f32>;
}

/// Deterministic, offline, zero-dependency local embedder using signed feature hashing.
///
/// # Example
/// ```
/// use rustdemovectordb::embedder::{cosine_similarity, Embedder, HashEmbedder};
///
/// let embedder = HashEmbedder::new(384);
/// let v1 = embedder.embed("Rust guarantees memory safety through ownership.");
/// let v2 = embedder.embed("How does Rust ownership provide memory safety?");
/// let v3 = embedder.embed("Bake sourdough bread at 450 degrees Fahrenheit.");
///
/// assert!(cosine_similarity(&v1, &v2) > cosine_similarity(&v1, &v3));
/// ```
#[derive(Debug, Clone)]
pub struct HashEmbedder {
    dimensions: usize,
}

impl HashEmbedder {
    /// Creates a new [`HashEmbedder`] producing vectors of length `dimensions`.
    ///
    /// # Panics
    /// Panics if `dimensions == 0`.
    pub fn new(dimensions: usize) -> Self {
        assert!(
            dimensions > 0,
            "embedding dimensions must be greater than 0"
        );
        Self { dimensions }
    }
}

impl Embedder for HashEmbedder {
    fn dimensions(&self) -> usize {
        self.dimensions
    }

    fn embed(&self, text: &str) -> Vec<f32> {
        let mut vector = vec![0.0_f32; self.dimensions];
        let tokens = extract_keywords(text);

        if tokens.is_empty() {
            return vector;
        }

        // Count feature occurrences in a `BTreeMap` (deterministic key order)
        // so floating-point accumulation is bit-for-bit identical across runs.
        // We apply sublinear TF scaling (`weight * (1 + ln(count))`) so a single
        // repeated word cannot dominate the whole document vector.
        let mut feature_counts: BTreeMap<String, (f32, u32)> = BTreeMap::new();

        let mut add_feature = |feature: String, base_weight: f32| {
            feature_counts
                .entry(feature)
                .and_modify(|(_, count)| *count += 1)
                .or_insert((base_weight, 1));
        };

        for token in &tokens {
            // 1. Exact lowercase token (strongest signal).
            add_feature(format!("w:{token}"), 2.5);

            // 2. Always emit the lightly stemmed token so base words ("refund")
            //    and inflected forms ("refunds", "refunded", "refunding") share
            //    the exact same `s:refund` feature.
            let stem = light_stem(token);
            add_feature(format!("s:{stem}"), 2.0);

            // 3. Character 4-grams (for tokens with >= 4 chars) provide subword
            //    overlap for related forms ("authenticate" vs "authentication")
            //    and typos while avoiding noisy short 3-gram collisions across
            //    unrelated English words.
            let chars: Vec<char> = token.chars().collect();
            if chars.len() >= 4 {
                for window in chars.windows(4) {
                    let ngram: String = window.iter().collect();
                    add_feature(format!("c:{ngram}"), 0.45);
                }
            }
        }

        // 4. Adjacent word bigrams capture multi-word concepts like
        //    "memory_safety", "refund_policy", or "vector_database".
        for pair in tokens.windows(2) {
            let s0 = light_stem(&pair[0]);
            let s1 = light_stem(&pair[1]);
            add_feature(format!("b:{s0}_{s1}"), 1.8);
        }

        // Project every feature into the fixed-size vector using a 2-slot
        // sparse Johnson-Lindenstrauss / signed hashing projection:
        // each feature writes `sign * weight / sqrt(2)` into two independent
        // buckets. True feature matches reinforce across both buckets (full
        // weight^2 inner product), while accidental collisions between
        // unrelated features are cut in half and cancel out in expectation.
        const PROJECTIONS: [(u64, u64); 2] = [
            (0xcbf2_9ce4_8422_2325, 0x9e37_79b9_7f4a_7c15),
            (0x8422_2325_cbf2_9ce4, 0x517c_c1b7_2722_0a95),
        ];
        let proj_scale = std::f32::consts::FRAC_1_SQRT_2;

        for (feature, (base_weight, count)) in feature_counts {
            let tf = 1.0 + (count as f32).ln();
            let weight = base_weight * tf * proj_scale;
            let bytes = feature.as_bytes();

            for (bucket_seed, sign_seed) in PROJECTIONS {
                let bucket_hash = fnv1a_64_seeded(bytes, bucket_seed);
                let sign_hash = fnv1a_64_seeded(bytes, sign_seed);

                let idx = (bucket_hash as usize) % self.dimensions;
                let sign = if (sign_hash & 1) == 0 { 1.0 } else { -1.0 };
                vector[idx] += sign * weight;
            }
        }

        normalize(&mut vector);
        vector
    }
}

/// Computes the L2 (Euclidean) norm of a vector: `sqrt(sum(x_i^2))`.
pub fn l2_norm(v: &[f32]) -> f32 {
    v.iter().map(|x| x * x).sum::<f32>().sqrt()
}

/// Normalizes a vector in place so its L2 norm becomes `1.0` (unit vector).
///
/// Zero vectors are left unchanged to avoid dividing by zero (`NaN`).
pub fn normalize(v: &mut [f32]) {
    let norm = l2_norm(v);
    if norm > f32::EPSILON {
        for x in v.iter_mut() {
            *x /= norm;
        }
    }
}

/// Computes cosine similarity between two equal-length vectors.
///
/// Cosine similarity measures the cosine of the angle between two vectors:
/// `dot(a, b) / (||a|| * ||b||)`.
///
/// - `1.0` means identical direction (exact match)
/// - `0.0` means orthogonal (unrelated)
/// - `-1.0` means opposite direction
///
/// # Example
/// ```
/// use rustdemovectordb::embedder::cosine_similarity;
///
/// let a = [1.0, 0.0, 0.0];
/// let b = [1.0, 0.0, 0.0];
/// let c = [0.0, 1.0, 0.0];
///
/// assert!((cosine_similarity(&a, &b) - 1.0).abs() < 1e-6);
/// assert!(cosine_similarity(&a, &c).abs() < 1e-6);
/// ```
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }

    let mut dot = 0.0_f32;
    let mut norm_a = 0.0_f32;
    let mut norm_b = 0.0_f32;

    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x * y;
        norm_a += x * x;
        norm_b += y * y;
    }

    let denom = norm_a.sqrt() * norm_b.sqrt();
    if denom <= f32::EPSILON {
        0.0
    } else {
        (dot / denom).clamp(-1.0, 1.0)
    }
}

/// Extracts meaningful lowercase tokens from text, removing common English stop words.
///
/// If a string consists *only* of stop words (e.g. `"what is it"`), the raw
/// tokens are kept so we still produce a non-empty feature set.
pub fn extract_keywords(text: &str) -> Vec<String> {
    let raw_tokens: Vec<String> = text
        .to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|tok| !tok.is_empty())
        .map(ToString::to_string)
        .collect();

    let filtered: Vec<String> = raw_tokens
        .iter()
        .filter(|tok| tok.len() >= 2 && !is_stop_word(tok))
        .cloned()
        .collect();

    if filtered.is_empty() {
        raw_tokens
    } else {
        filtered
    }
}

/// Finds shared meaningful terms between a query and a document for transparent search explanations.
pub fn matched_terms(query: &str, document: &str) -> Vec<String> {
    let query_stems: BTreeSet<String> = extract_keywords(query)
        .into_iter()
        .map(|t| light_stem(&t))
        .collect();

    let mut matched = BTreeSet::new();
    for token in extract_keywords(document) {
        let stem = light_stem(&token);
        if query_stems.contains(&stem) {
            matched.insert(token);
        }
    }

    matched.into_iter().collect()
}

/// Lightweight suffix stripper that normalizes common English inflections
/// without requiring a full NLP stemming library.
pub fn light_stem(word: &str) -> String {
    if word.len() <= 3 {
        return word.to_string();
    }

    let suffixes = [
        "ation", "ition", "ment", "ness", "able", "ible", "ings", "ing", "ies", "ied", "ers",
        "est", "ed", "es", "ly", "s",
    ];

    for suffix in suffixes {
        if let Some(stem) = word.strip_suffix(suffix)
            && stem.len() >= 3
        {
            return stem.to_string();
        }
    }

    word.to_string()
}

/// Deterministic 64-bit FNV-1a hash with an explicit seed (stable across Rust
/// versions, CPUs, and server restarts).
fn fnv1a_64_seeded(bytes: &[u8], seed: u64) -> u64 {
    const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
    let mut hash = seed;
    for &byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

/// Common English function words that add noise rather than topical meaning.
fn is_stop_word(word: &str) -> bool {
    matches!(
        word,
        "a" | "about"
            | "above"
            | "after"
            | "again"
            | "all"
            | "also"
            | "am"
            | "an"
            | "and"
            | "any"
            | "are"
            | "as"
            | "at"
            | "be"
            | "because"
            | "been"
            | "before"
            | "being"
            | "between"
            | "both"
            | "but"
            | "by"
            | "can"
            | "could"
            | "did"
            | "do"
            | "does"
            | "doing"
            | "down"
            | "during"
            | "each"
            | "few"
            | "for"
            | "from"
            | "further"
            | "get"
            | "got"
            | "had"
            | "has"
            | "have"
            | "having"
            | "he"
            | "her"
            | "here"
            | "hers"
            | "him"
            | "his"
            | "how"
            | "if"
            | "in"
            | "into"
            | "is"
            | "it"
            | "its"
            | "just"
            | "may"
            | "me"
            | "might"
            | "more"
            | "most"
            | "much"
            | "my"
            | "no"
            | "nor"
            | "not"
            | "now"
            | "of"
            | "off"
            | "on"
            | "once"
            | "only"
            | "or"
            | "other"
            | "our"
            | "out"
            | "over"
            | "own"
            | "please"
            | "same"
            | "she"
            | "should"
            | "so"
            | "some"
            | "such"
            | "tell"
            | "than"
            | "that"
            | "the"
            | "their"
            | "them"
            | "then"
            | "there"
            | "these"
            | "they"
            | "this"
            | "those"
            | "through"
            | "to"
            | "too"
            | "under"
            | "until"
            | "up"
            | "very"
            | "was"
            | "we"
            | "were"
            | "what"
            | "when"
            | "where"
            | "which"
            | "while"
            | "who"
            | "whom"
            | "why"
            | "will"
            | "with"
            | "would"
            | "you"
            | "your"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn similar_texts_score_higher_than_unrelated_texts() {
        let embedder = HashEmbedder::new(384);
        let doc_rust = embedder.embed(
            "Rust achieves memory safety at compile time through ownership and borrowing rules.",
        );
        let doc_cooking = embedder.embed(
            "Simmer tomato sauce with fresh basil, garlic, and olive oil for twenty minutes.",
        );
        let query = embedder.embed("How does Rust enforce memory safety with ownership?");

        let sim_rust = cosine_similarity(&query, &doc_rust);
        let sim_cooking = cosine_similarity(&query, &doc_cooking);

        assert!(
            sim_rust > 0.35,
            "expected strong similarity with Rust doc, got {sim_rust}"
        );
        assert!(
            sim_rust > sim_cooking + 0.25,
            "expected Rust doc ({sim_rust}) to beat cooking doc ({sim_cooking})"
        );
    }

    #[test]
    fn embeddings_are_unit_normalized_and_deterministic() {
        let embedder = HashEmbedder::new(256);
        let v1 = embedder.embed("Vector databases power LLM retrieval augmented generation.");
        let v2 = embedder.embed("Vector databases power LLM retrieval augmented generation.");

        assert_eq!(v1, v2);
        assert!((l2_norm(&v1) - 1.0).abs() < 1e-5);
    }

    #[test]
    fn empty_text_produces_zero_vector_safely() {
        let embedder = HashEmbedder::new(64);
        let v = embedder.embed("   !!!   ");
        assert_eq!(v.len(), 64);
        assert_eq!(l2_norm(&v), 0.0);
        assert_eq!(cosine_similarity(&v, &v), 0.0);
    }
}
