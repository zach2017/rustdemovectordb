//! High-level LLM & chatbot workflows built on top of [`VectorStore`].
//!
//! This module implements three practical patterns used in real AI applications:
//! 1. **Request Checking (`check_request`)**: Verify whether an incoming prompt
//!    or support request matches known policies, FAQs, or cached intents before
//!    invoking a costly LLM.
//! 2. **Grounded Q&A (`answer_question`)**: Retrieve top-K documents, score
//!    individual sentences to synthesize an extractive answer right out of the
//!    box, cite sources, refuse gracefully when no document meets `min_score`,
//!    and assemble a ready-to-send `rag_prompt` for external LLMs.
//! 3. **Multi-Turn Chatbot (`chat`)**: Maintain lightweight session history and
//!    expand short follow-up questions (like *"How much does it cost?"*) using
//!    the prior user turn before querying the vector database.

use std::collections::{BTreeSet, HashMap};

use uuid::Uuid;

use crate::embedder::{cosine_similarity, extract_keywords, light_stem};
use crate::error::AppError;
use crate::models::{
    AskRequest, AskResponse, ChatMessage, ChatRequest, ChatResponse, ChatRole, CheckRequest,
    CheckResponse, CheckStatus, Confidence, SearchHit, SearchRequest, SourceCitation,
};
use crate::store::VectorStore;

/// Maximum number of messages kept per in-memory chat session.
const MAX_SESSION_MESSAGES: usize = 20;

/// Maps a cosine similarity score into a human-friendly [`Confidence`] tier.
pub fn classify_confidence(score: f32) -> Confidence {
    if score >= 0.38 {
        Confidence::High
    } else if score >= 0.20 {
        Confidence::Medium
    } else if score >= 0.12 {
        Confidence::Low
    } else {
        Confidence::None
    }
}

/// Evaluates an incoming request against the loaded knowledge base.
///
/// Ideal for:
/// - **Guardrail / policy checking**: Check user requests against loaded policy documents.
/// - **Semantic caching / FAQ routing**: Detect whether a request is already covered
///   by known answers before sending it to an external LLM.
pub fn check_request(
    store: &VectorStore,
    req: CheckRequest,
    default_threshold: f32,
) -> Result<CheckResponse, AppError> {
    let request_text = req.request.trim();
    if request_text.is_empty() {
        return Err(AppError::BadRequest(
            "'request' must not be empty".to_string(),
        ));
    }

    let threshold = req.threshold.unwrap_or(default_threshold).clamp(0.0, 1.0);
    let top_k = req.top_k.unwrap_or(3).clamp(1, 20);

    let search_res = store.search(
        &SearchRequest {
            query: Some(request_text.to_string()),
            embedding: None,
            top_k: Some(top_k),
            min_score: Some(0.0),
            filter: req.filter,
        },
        0.0,
    )?;

    let best_score = search_res.hits.first().map_or(0.0, |h| h.score);
    let uncertain_floor = (threshold * 0.65).max(0.08);
    let display_floor = (threshold * 0.5).max(0.05);

    let matches: Vec<SearchHit> = search_res
        .hits
        .into_iter()
        .filter(|h| h.score >= display_floor)
        .collect();

    let (matched, status, recommendation) = if best_score >= threshold {
        (
            true,
            CheckStatus::Matched,
            "Request matches loaded knowledge base entries. Safe to answer directly from these sources or serve a cached response.".to_string(),
        )
    } else if best_score >= uncertain_floor {
        (
            false,
            CheckStatus::Uncertain,
            "Borderline match found below the strict threshold. Review the candidate sources or forward with retrieved context to an LLM.".to_string(),
        )
    } else {
        (
            false,
            CheckStatus::Unmatched,
            "No sufficiently similar documents found in the database. Load relevant knowledge or return an out-of-scope reply.".to_string(),
        )
    };

    Ok(CheckResponse {
        request: request_text.to_string(),
        matched,
        status,
        confidence: classify_confidence(best_score),
        recommendation,
        best_score,
        threshold,
        matches,
    })
}

/// Answers a natural-language question using only documents stored in `store`.
pub fn answer_question(
    store: &VectorStore,
    req: AskRequest,
    default_min_score: f32,
) -> Result<AskResponse, AppError> {
    answer_question_with_focus(store, req, default_min_score, None)
}

/// Internal RAG pipeline that optionally separates the retrieval query
/// (`req.question`) from the sentence-scoring focus (`focus_query`) so
/// multi-turn follow-ups retrieve the right document while prioritizing the
/// latest turn's specific question (e.g. *"How much does it cost?"*).
fn answer_question_with_focus(
    store: &VectorStore,
    req: AskRequest,
    default_min_score: f32,
    focus_query: Option<&str>,
) -> Result<AskResponse, AppError> {
    let question = req.question.trim();
    if question.is_empty() {
        return Err(AppError::BadRequest(
            "'question' must not be empty".to_string(),
        ));
    }

    let min_score = req.min_score.unwrap_or(default_min_score);
    let top_k = req.top_k.unwrap_or(3).clamp(1, 10);
    let include_rag_prompt = req.include_rag_prompt.unwrap_or(true);

    let search_res = store.search(
        &SearchRequest {
            query: Some(question.to_string()),
            embedding: None,
            top_k: Some(top_k),
            min_score: Some(min_score),
            filter: req.filter,
        },
        min_score,
    )?;

    if search_res.hits.is_empty() {
        let rag_prompt = include_rag_prompt.then(|| build_rag_prompt(question, &[]));
        return Ok(AskResponse {
            question: question.to_string(),
            answer: "I do not have enough information in the loaded documents to answer that question reliably.".to_string(),
            grounded: false,
            confidence: Confidence::None,
            best_score: 0.0,
            sources: Vec::new(),
            rag_prompt,
        });
    }

    let best_score = search_res.hits[0].score;
    let sentence_query = focus_query
        .map(str::trim)
        .filter(|s| !s.is_empty() && !extract_keywords(s).is_empty())
        .unwrap_or(question);

    let query_vec = store.embedder().embed(sentence_query);
    let query_stems: BTreeSet<String> = extract_keywords(sentence_query)
        .into_iter()
        .map(|k| light_stem(&k))
        .collect();

    // Score every sentence inside the retrieved hits so we can build both a
    // focused extractive answer and clean per-source excerpts.
    let mut ranked_sentences: Vec<ScoredSentence> = Vec::new();
    let mut sources: Vec<SourceCitation> = Vec::with_capacity(search_res.hits.len());

    for (hit_rank, hit) in search_res.hits.iter().enumerate() {
        let sentences = split_sentences(&hit.document.content);
        let mut best_excerpt_for_doc: Option<(f32, String)> = None;

        for sentence in sentences {
            let s_vec = store.embedder().embed(&sentence);
            let vec_sim = cosine_similarity(&query_vec, &s_vec);
            let overlap = stem_overlap_ratio(&query_stems, &sentence);
            let rank_bonus = if hit_rank == 0 { 0.05 } else { 0.0 };

            let combined = (0.50 * vec_sim) + (0.30 * overlap) + (0.20 * hit.score) + rank_bonus;

            if best_excerpt_for_doc
                .as_ref()
                .is_none_or(|(prev, _)| combined > *prev)
            {
                best_excerpt_for_doc = Some((combined, sentence.clone()));
            }

            ranked_sentences.push(ScoredSentence {
                score: combined,
                text: sentence,
                doc_rank: hit_rank,
            });
        }

        let excerpt = best_excerpt_for_doc
            .map(|(_, s)| s)
            .unwrap_or_else(|| truncate_chars(&hit.document.content, 240));

        sources.push(SourceCitation {
            id: hit.document.id.clone(),
            title: hit.document.title.clone(),
            score: hit.score,
            excerpt,
            metadata: hit.document.metadata.clone(),
        });
    }

    ranked_sentences.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.doc_rank.cmp(&b.doc_rank))
    });

    let answer = synthesize_extractive_answer(&ranked_sentences, &search_res.hits[0]);
    let rag_prompt = include_rag_prompt.then(|| build_rag_prompt(question, &sources));

    Ok(AskResponse {
        question: question.to_string(),
        answer,
        grounded: true,
        confidence: classify_confidence(best_score),
        best_score,
        sources,
        rag_prompt,
    })
}

/// Handles a conversational chatbot turn with follow-up context resolution.
pub fn chat(
    store: &VectorStore,
    sessions: &mut HashMap<String, Vec<ChatMessage>>,
    req: ChatRequest,
    default_min_score: f32,
) -> Result<ChatResponse, AppError> {
    let user_msg = req.message.trim();
    if user_msg.is_empty() {
        return Err(AppError::BadRequest(
            "'message' must not be empty".to_string(),
        ));
    }

    let session_id = req
        .session_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
        .unwrap_or_else(|| Uuid::new_v4().to_string());

    // Prefer caller-supplied history when present; otherwise use server memory.
    let prior_history: Vec<ChatMessage> = match req.history {
        Some(client_history) => client_history,
        None => sessions.get(&session_id).cloned().unwrap_or_default(),
    };

    let effective_query = resolve_followup_query(user_msg, &prior_history);
    let focus_override = (effective_query != user_msg).then_some(user_msg);

    let qa_res = answer_question_with_focus(
        store,
        AskRequest {
            question: effective_query.clone(),
            top_k: req.top_k,
            min_score: req.min_score,
            filter: req.filter,
            include_rag_prompt: Some(false),
        },
        default_min_score,
        focus_override,
    )?;

    let history_entry = sessions.entry(session_id.clone()).or_default();
    if history_entry.is_empty() && !prior_history.is_empty() {
        history_entry.extend(prior_history);
    }

    history_entry.push(ChatMessage {
        role: ChatRole::User,
        content: user_msg.to_string(),
    });
    history_entry.push(ChatMessage {
        role: ChatRole::Assistant,
        content: qa_res.answer.clone(),
    });

    if history_entry.len() > MAX_SESSION_MESSAGES {
        let excess = history_entry.len() - MAX_SESSION_MESSAGES;
        history_entry.drain(0..excess);
    }

    let history_length = history_entry.len();

    Ok(ChatResponse {
        session_id,
        reply: qa_res.answer,
        grounded: qa_res.grounded,
        confidence: qa_res.confidence,
        effective_query,
        sources: qa_res.sources,
        history_length,
    })
}

/// Expands short or pronoun-heavy follow-up questions using the previous user turn.
///
/// For example:
/// - Turn 1: `"Tell me about the Pro subscription plan"`
/// - Turn 2: `"How much does it cost?"`
/// - Effective query: `"Tell me about the Pro subscription plan How much does it cost?"`
pub fn resolve_followup_query(current: &str, history: &[ChatMessage]) -> String {
    let previous_user_turn = history
        .iter()
        .rev()
        .find(|m| m.role == ChatRole::User)
        .map(|m| m.content.trim())
        .filter(|s| !s.is_empty());

    let Some(prev) = previous_user_turn else {
        return current.to_string();
    };

    let current_keywords = extract_keywords(current);
    let lower = current.to_lowercase();
    let has_followup_cue = lower.split(|c: char| !c.is_alphanumeric()).any(|w| {
        matches!(
            w,
            "it" | "its" | "they" | "them" | "that" | "this" | "those" | "more" | "else" | "also"
        )
    });

    if current_keywords.len() <= 3 || has_followup_cue {
        format!("{prev} {current}")
    } else {
        current.to_string()
    }
}

/// Builds a clean Retrieval-Augmented Generation (RAG) prompt ready to send to
/// an external LLM such as Gemini, OpenAI, Claude, or a local Ollama model.
pub fn build_rag_prompt(question: &str, sources: &[SourceCitation]) -> String {
    let mut prompt = String::from(
        "System: Answer the user's question using ONLY the provided knowledge base context. \
         Cite source numbers like [Source 1]. If the context does not contain the answer, say so honestly.\n\n",
    );

    if sources.is_empty() {
        prompt.push_str("Context:\n(No relevant documents found in the vector database.)\n\n");
    } else {
        prompt.push_str("Context:\n");
        for (idx, src) in sources.iter().enumerate() {
            let label = src.title.as_deref().unwrap_or(&src.id);
            prompt.push_str(&format!(
                "[Source {}] {} (id={}, score={:.3}): {}\n",
                idx + 1,
                label,
                src.id,
                src.score,
                src.excerpt
            ));
        }
        prompt.push('\n');
    }

    prompt.push_str(&format!("Question: {question}\nAnswer:"));
    prompt
}

#[derive(Debug)]
struct ScoredSentence {
    score: f32,
    text: String,
    doc_rank: usize,
}

fn synthesize_extractive_answer(ranked: &[ScoredSentence], top_hit: &SearchHit) -> String {
    if ranked.is_empty() {
        return top_hit.document.content.clone();
    }

    let best_score = ranked[0].score;
    let cutoff = best_score * 0.72;

    let mut chosen: Vec<&str> = Vec::new();
    let mut seen: BTreeSet<String> = BTreeSet::new();

    for candidate in ranked {
        if chosen.len() >= 3 {
            break;
        }
        if !chosen.is_empty() && candidate.score < cutoff {
            break;
        }
        let fingerprint = candidate.text.to_lowercase();
        if seen.insert(fingerprint) {
            chosen.push(&candidate.text);
        }
    }

    chosen.join(" ")
}

fn stem_overlap_ratio(query_stems: &BTreeSet<String>, sentence: &str) -> f32 {
    if query_stems.is_empty() {
        return 0.0;
    }

    let sentence_stems: BTreeSet<String> = extract_keywords(sentence)
        .into_iter()
        .map(|k| light_stem(&k))
        .collect();

    let matches = query_stems.intersection(&sentence_stems).count();
    (matches as f32) / (query_stems.len() as f32)
}

/// Splits text into readable sentences while keeping punctuation intact.
fn split_sentences(text: &str) -> Vec<String> {
    let mut sentences = Vec::new();
    let mut current = String::new();

    let chars: Vec<char> = text.chars().collect();
    for (i, &ch) in chars.iter().enumerate() {
        if ch == '\n' {
            let trimmed = current.trim();
            if !trimmed.is_empty() {
                sentences.push(trimmed.to_string());
            }
            current.clear();
            continue;
        }

        current.push(ch);

        let is_terminator = matches!(ch, '.' | '!' | '?');
        let followed_by_space_or_end = chars
            .get(i + 1)
            .is_none_or(|next| next.is_whitespace() || *next == '"' || *next == ')');

        if is_terminator && followed_by_space_or_end && current.trim().len() >= 15 {
            sentences.push(current.trim().to_string());
            current.clear();
        }
    }

    let remaining = current.trim();
    if !remaining.is_empty() {
        sentences.push(remaining.to_string());
    }

    sentences
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    let count = text.chars().count();
    if count <= max_chars {
        text.to_string()
    } else {
        let prefix: String = text.chars().take(max_chars).collect();
        format!("{prefix}...")
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::Arc;

    use serde_json::json;

    use super::*;
    use crate::embedder::HashEmbedder;
    use crate::models::UpsertDocumentRequest;

    fn seeded_store() -> VectorStore {
        let embedder = Arc::new(HashEmbedder::new(384));
        let mut store = VectorStore::new(384, None, embedder).unwrap();

        let mut billing_meta = BTreeMap::new();
        billing_meta.insert("category".to_string(), json!("billing"));

        store
            .upsert(UpsertDocumentRequest {
                id: Some("plan-pro".to_string()),
                title: Some("Pro Plan Pricing".to_string()),
                content: "The Pro plan costs $29 per month per seat. It includes unlimited vector collections, SSO login, and priority email support.".to_string(),
                metadata: billing_meta,
                embedding: None,
            })
            .unwrap();

        let mut policy_meta = BTreeMap::new();
        policy_meta.insert("category".to_string(), json!("policy"));

        store
            .upsert(UpsertDocumentRequest {
                id: Some("policy-refund".to_string()),
                title: Some("Refund Policy".to_string()),
                content: "Customers may request a full refund within 30 days of purchase by emailing billing@example.com.".to_string(),
                metadata: policy_meta,
                embedding: None,
            })
            .unwrap();

        store
    }

    #[test]
    fn check_request_matches_known_policy_and_rejects_unrelated() {
        let store = seeded_store();

        let matched = check_request(
            &store,
            CheckRequest {
                request: "Can I get a refund within 30 days?".to_string(),
                threshold: Some(0.22),
                top_k: Some(3),
                filter: BTreeMap::new(),
            },
            0.22,
        )
        .unwrap();

        assert!(matched.matched);
        assert_eq!(matched.status, CheckStatus::Matched);
        assert_eq!(matched.matches[0].document.id, "policy-refund");

        let unmatched = check_request(
            &store,
            CheckRequest {
                request: "How do I change the oil on a motorcycle?".to_string(),
                threshold: Some(0.22),
                top_k: Some(3),
                filter: BTreeMap::new(),
            },
            0.22,
        )
        .unwrap();

        assert!(!unmatched.matched);
        assert_eq!(unmatched.status, CheckStatus::Unmatched);
    }

    #[test]
    fn ask_answers_grounded_question_with_citations_and_rag_prompt() {
        let store = seeded_store();

        let res = answer_question(
            &store,
            AskRequest {
                question: "How much does the Pro plan cost?".to_string(),
                top_k: Some(2),
                min_score: Some(0.15),
                filter: BTreeMap::new(),
                include_rag_prompt: Some(true),
            },
            0.15,
        )
        .unwrap();

        assert!(res.grounded);
        assert!(res.answer.contains("$29"));
        assert_eq!(res.sources[0].id, "plan-pro");
        assert!(res.rag_prompt.as_deref().unwrap().contains("[Source 1]"));
    }

    #[test]
    fn chat_resolves_short_followup_question() {
        let store = seeded_store();
        let mut sessions = HashMap::new();

        let turn1 = chat(
            &store,
            &mut sessions,
            ChatRequest {
                message: "Tell me about the Pro plan.".to_string(),
                session_id: None,
                history: None,
                top_k: Some(2),
                min_score: Some(0.12),
                filter: BTreeMap::new(),
            },
            0.12,
        )
        .unwrap();

        assert!(turn1.grounded);

        let turn2 = chat(
            &store,
            &mut sessions,
            ChatRequest {
                message: "How much does it cost?".to_string(),
                session_id: Some(turn1.session_id.clone()),
                history: None,
                top_k: Some(2),
                min_score: Some(0.12),
                filter: BTreeMap::new(),
            },
            0.12,
        )
        .unwrap();

        assert!(turn2.grounded);
        assert!(turn2.effective_query.contains("Pro plan"));
        assert!(turn2.reply.contains("$29"));
        assert_eq!(turn2.history_length, 4);
    }
}
