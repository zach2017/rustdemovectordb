//! Data models for stored documents and HTTP API requests/responses.
//!
//! All types derive [`Serialize`] and [`Deserialize`] from `serde`, which
//! automatically generates fast, type-safe JSON encoding and decoding at
//! compile time.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// A single document (or document chunk) stored inside the vector database.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Document {
    /// Unique identifier for this document (auto-generated UUID if omitted on insert).
    pub id: String,
    /// Optional human-readable title, included during embedding for better recall.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    /// Raw text content stored in the knowledge base.
    pub content: String,
    /// Arbitrary key-value metadata (e.g. `category`, `source`, `tags`, `version`).
    ///
    /// We use `BTreeMap` instead of `HashMap` so JSON keys are always serialized
    /// in a deterministic alphabetical order.
    #[serde(default)]
    pub metadata: BTreeMap<String, Value>,
    /// L2-normalized dense vector representing this document.
    pub embedding: Vec<f32>,
    /// Unix timestamp (seconds since epoch) when the document was first inserted.
    pub created_at: u64,
    /// Unix timestamp (seconds since epoch) when the document was last updated.
    pub updated_at: u64,
}

/// Lightweight view of a [`Document`] that omits the raw embedding vector by default.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DocumentSummary {
    /// Unique document ID.
    pub id: String,
    /// Optional document title.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    /// Stored text content.
    pub content: String,
    /// Associated metadata fields.
    pub metadata: BTreeMap<String, Value>,
    /// Number of dimensions in the document's embedding vector.
    pub dimensions: usize,
    /// Creation timestamp (Unix epoch seconds).
    pub created_at: u64,
    /// Last update timestamp (Unix epoch seconds).
    pub updated_at: u64,
}

impl From<&Document> for DocumentSummary {
    fn from(doc: &Document) -> Self {
        Self {
            id: doc.id.clone(),
            title: doc.title.clone(),
            content: doc.content.clone(),
            metadata: doc.metadata.clone(),
            dimensions: doc.embedding.len(),
            created_at: doc.created_at,
            updated_at: doc.updated_at,
        }
    }
}

/// Request payload for `POST /documents` (insert or overwrite by ID).
#[derive(Debug, Clone, Deserialize)]
pub struct UpsertDocumentRequest {
    /// Optional custom ID. If omitted, a random UUID v4 is generated.
    #[serde(default)]
    pub id: Option<String>,
    /// Optional short title (e.g. `"Refund Policy"`).
    #[serde(default)]
    pub title: Option<String>,
    /// Text content to index and store.
    pub content: String,
    /// Optional structured metadata for filtering and citations.
    #[serde(default)]
    pub metadata: BTreeMap<String, Value>,
    /// Optional pre-computed embedding vector (e.g. from OpenAI, Gemini, or Ollama).
    ///
    /// When omitted, the server computes an embedding locally with its built-in embedder.
    #[serde(default)]
    pub embedding: Option<Vec<f32>>,
}

/// Response payload for `POST /documents`.
#[derive(Debug, Serialize)]
pub struct UpsertDocumentResponse {
    /// Whether an existing document with the same ID was overwritten (`true`) or newly created (`false`).
    pub updated: bool,
    /// Summary of the stored document.
    pub document: DocumentSummary,
}

/// Request payload for `POST /documents/batch`.
#[derive(Debug, Deserialize)]
pub struct BatchUpsertRequest {
    /// List of documents to insert or update in a single atomic disk save.
    pub documents: Vec<UpsertDocumentRequest>,
}

/// Response payload for `POST /documents/batch`.
#[derive(Debug, Serialize)]
pub struct BatchUpsertResponse {
    /// Number of newly created documents.
    pub inserted: usize,
    /// Number of existing documents overwritten.
    pub updated: usize,
    /// IDs of all processed documents in request order.
    pub ids: Vec<String>,
}

/// Request payload for `POST /documents/ingest` (automatic overlapping chunking).
#[derive(Debug, Deserialize)]
pub struct IngestDocumentRequest {
    /// Optional parent document ID prefix (e.g. `"handbook"` produces `"handbook#chunk-0"`, ...).
    #[serde(default)]
    pub id_prefix: Option<String>,
    /// Optional document title attached to every generated chunk.
    #[serde(default)]
    pub title: Option<String>,
    /// Full document text to split into overlapping chunks and index.
    pub content: String,
    /// Base metadata copied onto every generated chunk.
    #[serde(default)]
    pub metadata: BTreeMap<String, Value>,
    /// Target maximum character length per chunk (default: `400`).
    #[serde(default)]
    pub chunk_size: Option<usize>,
    /// Character overlap between adjacent chunks to preserve context across boundaries (default: `80`).
    #[serde(default)]
    pub chunk_overlap: Option<usize>,
}

/// Response payload for `POST /documents/ingest`.
#[derive(Debug, Serialize)]
pub struct IngestDocumentResponse {
    /// Shared parent document identifier stored in each chunk's `metadata.parent_id`.
    pub parent_id: String,
    /// Total number of chunks stored.
    pub chunks_created: usize,
    /// Generated chunk IDs in document order.
    pub chunk_ids: Vec<String>,
}

/// A single similarity search hit returned by `/search` and `/check`.
#[derive(Debug, Clone, Serialize)]
pub struct SearchHit {
    /// Matched document summary.
    pub document: DocumentSummary,
    /// Cosine similarity score (for text embeddings typically `0.0` to `1.0`).
    pub score: f32,
    /// Content keywords shared between the query and this document (for transparency).
    pub matched_terms: Vec<String>,
}

/// Request payload for `POST /search`.
#[derive(Debug, Clone, Deserialize)]
pub struct SearchRequest {
    /// Natural-language search query (embedded automatically if `embedding` is omitted).
    #[serde(default)]
    pub query: Option<String>,
    /// Pre-computed query vector for callers bringing external LLM embeddings.
    #[serde(default)]
    pub embedding: Option<Vec<f32>>,
    /// Maximum number of results to return (default: `5`).
    #[serde(default)]
    pub top_k: Option<usize>,
    /// Minimum cosine similarity threshold (default: server's `DEFAULT_MIN_SCORE`).
    #[serde(default)]
    pub min_score: Option<f32>,
    /// Optional metadata equality filter (e.g. `{"category": "policy"}`).
    ///
    /// If a document's metadata field is a JSON array (such as `"tags": ["rust", "api"]`),
    /// providing `{"tags": "rust"}` matches when the array contains that value.
    #[serde(default)]
    pub filter: BTreeMap<String, Value>,
}

/// Response payload for `POST /search`.
#[derive(Debug, Serialize)]
pub struct SearchResponse {
    /// Original text query if one was provided.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub query: Option<String>,
    /// Number of candidate documents evaluated after metadata filtering.
    pub total_searched: usize,
    /// Ranked similarity hits (highest score first).
    pub hits: Vec<SearchHit>,
}

/// Qualitative confidence band derived from the top cosine similarity score.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Confidence {
    /// Strong semantic match (`score >= 0.38`).
    High,
    /// Solid relevant match (`0.20 <= score < 0.38`).
    Medium,
    /// Weak or partial match (`0.12 <= score < 0.20`).
    Low,
    /// Below minimum threshold — no reliable match found.
    None,
}

/// Classification status returned by `POST /check`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CheckStatus {
    /// Top match met or exceeded the configured similarity threshold.
    Matched,
    /// Top match was close to the threshold (borderline / needs review).
    Uncertain,
    /// No relevant knowledge base entry matched the incoming request.
    Unmatched,
}

/// Request payload for `POST /check` (verify an incoming request against stored docs/policies/FAQs).
#[derive(Debug, Clone, Deserialize)]
pub struct CheckRequest {
    /// Incoming user prompt, support ticket, or request text to evaluate.
    pub request: String,
    /// Similarity score required to count as `matched` (default: server's `CHECK_THRESHOLD`).
    #[serde(default)]
    pub threshold: Option<f32>,
    /// Maximum number of supporting matches to include (default: `3`).
    #[serde(default)]
    pub top_k: Option<usize>,
    /// Optional metadata filter (e.g. `{"category": "policy"}` to check against policies only).
    #[serde(default)]
    pub filter: BTreeMap<String, Value>,
}

/// Response payload for `POST /check`.
#[derive(Debug, Serialize)]
pub struct CheckResponse {
    /// Original request text checked.
    pub request: String,
    /// `true` when `best_score >= threshold`.
    pub matched: bool,
    /// Three-way classification: `matched`, `uncertain`, or `unmatched`.
    pub status: CheckStatus,
    /// Qualitative confidence level of the top match.
    pub confidence: Confidence,
    /// Human- and agent-readable routing recommendation.
    pub recommendation: String,
    /// Highest cosine similarity score found (`0.0` if no candidates).
    pub best_score: f32,
    /// Threshold used for this check.
    pub threshold: f32,
    /// Top matching documents/policies that explain the result.
    pub matches: Vec<SearchHit>,
}

/// Request payload for `POST /ask` (grounded Q&A + RAG prompt assembly).
#[derive(Debug, Clone, Deserialize)]
pub struct AskRequest {
    /// Natural-language question to answer from the loaded knowledge base.
    pub question: String,
    /// Number of top documents/chunks to retrieve (default: `3`).
    #[serde(default)]
    pub top_k: Option<usize>,
    /// Minimum similarity score required to ground an answer (default: server's `DEFAULT_MIN_SCORE`).
    #[serde(default)]
    pub min_score: Option<f32>,
    /// Optional metadata filter to restrict the knowledge scope.
    #[serde(default)]
    pub filter: BTreeMap<String, Value>,
    /// Whether to include a ready-to-send `rag_prompt` for downstream LLMs (default: `true`).
    #[serde(default)]
    pub include_rag_prompt: Option<bool>,
}

/// A cited source passage backing a generated answer.
#[derive(Debug, Clone, Serialize)]
pub struct SourceCitation {
    /// Document ID of the cited source.
    pub id: String,
    /// Optional title of the cited document.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    /// Cosine similarity score for this document.
    pub score: f32,
    /// Most relevant excerpt extracted from the document.
    pub excerpt: String,
    /// Document metadata (e.g. category, url, source file).
    pub metadata: BTreeMap<String, Value>,
}

/// Response payload for `POST /ask`.
#[derive(Debug, Serialize)]
pub struct AskResponse {
    /// Original question asked.
    pub question: String,
    /// Grounded answer synthesized from matching passages (or a safe fallback if ungrounded).
    pub answer: String,
    /// `true` if at least one document exceeded `min_score` and grounded the answer.
    pub grounded: bool,
    /// Confidence level based on the strongest source match.
    pub confidence: Confidence,
    /// Similarity score of the top retrieved document (`0.0` if ungrounded).
    pub best_score: f32,
    /// Cited source documents supporting the answer.
    pub sources: Vec<SourceCitation>,
    /// Ready-to-use Retrieval-Augmented Generation (RAG) prompt for external LLMs (OpenAI, Gemini, Ollama, etc.).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rag_prompt: Option<String>,
}

/// Role of a participant in a multi-turn chatbot conversation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ChatRole {
    /// End user asking a question.
    User,
    /// Chatbot assistant reply.
    Assistant,
    /// System instruction message.
    System,
}

/// A single turn in a chatbot conversation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    /// Speaker role (`user`, `assistant`, or `system`).
    pub role: ChatRole,
    /// Message text.
    pub content: String,
}

/// Request payload for `POST /chat` (multi-turn chatbot over the vector DB).
#[derive(Debug, Clone, Deserialize)]
pub struct ChatRequest {
    /// Latest user message.
    pub message: String,
    /// Optional conversation session ID. Omit on the first turn to create a new session.
    #[serde(default)]
    pub session_id: Option<String>,
    /// Optional stateless message history supplied by the client (overrides server-side session lookup for context).
    #[serde(default)]
    pub history: Option<Vec<ChatMessage>>,
    /// Number of top documents to retrieve (default: `3`).
    #[serde(default)]
    pub top_k: Option<usize>,
    /// Minimum similarity score required to answer (default: server's `DEFAULT_MIN_SCORE`).
    #[serde(default)]
    pub min_score: Option<f32>,
    /// Optional metadata filter to scope the chatbot's knowledge.
    #[serde(default)]
    pub filter: BTreeMap<String, Value>,
}

/// Response payload for `POST /chat`.
#[derive(Debug, Serialize)]
pub struct ChatResponse {
    /// Session ID to pass on subsequent turns for conversation continuity.
    pub session_id: String,
    /// Assistant reply grounded in the loaded documents.
    pub reply: String,
    /// Whether the reply was grounded in retrieved knowledge base documents.
    pub grounded: bool,
    /// Confidence band for the retrieval match.
    pub confidence: Confidence,
    /// Actual search query executed after resolving short follow-up context.
    pub effective_query: String,
    /// Cited sources backing this reply.
    pub sources: Vec<SourceCitation>,
    /// Total number of messages currently stored in this session.
    pub history_length: usize,
}

/// Response payload for `GET /health`.
#[derive(Debug, Serialize)]
pub struct HealthResponse {
    /// Always `"ok"` when the server is ready to accept traffic.
    pub status: &'static str,
    /// Service name.
    pub service: &'static str,
    /// Crate version from `Cargo.toml`.
    pub version: &'static str,
    /// Total number of documents currently indexed.
    pub document_count: usize,
    /// Vector dimensionality configured for this instance.
    pub dimensions: usize,
    /// Storage mode (`"file:<path>"` or `"in-memory"`).
    pub storage: String,
}

/// Response payload for `GET /stats`.
#[derive(Debug, Serialize)]
pub struct StatsResponse {
    /// Total number of indexed documents/chunks.
    pub document_count: usize,
    /// Vector dimensionality.
    pub dimensions: usize,
    /// Estimated memory used solely by stored `f32` embedding vectors (in bytes).
    pub vector_memory_bytes: usize,
    /// Distribution of documents by `metadata.category` (or `"uncategorized"`).
    pub categories: BTreeMap<String, usize>,
    /// Number of active in-memory chat sessions.
    pub active_chat_sessions: usize,
    /// Persistence backend description.
    pub storage: String,
}

/// Query string parameters for `GET /documents`.
#[derive(Debug, Default, Deserialize)]
pub struct ListDocumentsQuery {
    /// Optional filter matching `metadata.category`.
    #[serde(default)]
    pub category: Option<String>,
    /// Pagination offset (default: `0`).
    #[serde(default)]
    pub offset: Option<usize>,
    /// Maximum documents to return (default: `50`, max: `500`).
    #[serde(default)]
    pub limit: Option<usize>,
}

/// Response payload for `GET /documents`.
#[derive(Debug, Serialize)]
pub struct ListDocumentsResponse {
    /// Total matching documents before pagination.
    pub total: usize,
    /// Offset applied.
    pub offset: usize,
    /// Limit applied.
    pub limit: usize,
    /// Page of document summaries.
    pub documents: Vec<DocumentSummary>,
}

/// Query string parameters for `GET /documents/{id}`.
#[derive(Debug, Default, Deserialize)]
pub struct GetDocumentQuery {
    /// Set `?include_embedding=true` to return the full `Vec<f32>` vector.
    #[serde(default)]
    pub include_embedding: bool,
}
