//! Axum HTTP router, shared application state, and REST API handlers.
//!
//! Notice how [`build_router`] is decoupled from opening a TCP socket. That lets
//! integration tests pass HTTP requests directly into the router in memory via
//! `tower::ServiceExt::oneshot`, without binding ports or spawning subprocesses.

use std::collections::HashMap;
use std::sync::Arc;

use axum::extract::{Path, Query, State};
use axum::http::{StatusCode, header};
use axum::response::{Html, IntoResponse};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use serde_json::{Value, json};
use tokio::sync::RwLock;
use tower_http::cors::CorsLayer;
use tower_http::trace::TraceLayer;

use crate::error::AppError;
use crate::models::{
    AskRequest, AskResponse, BatchUpsertRequest, BatchUpsertResponse, ChatMessage, ChatRequest,
    ChatResponse, CheckRequest, CheckResponse, DocumentSummary, GetDocumentQuery, HealthResponse,
    IngestDocumentRequest, IngestDocumentResponse, ListDocumentsQuery, ListDocumentsResponse,
    SearchRequest, SearchResponse, StatsResponse, UpsertDocumentRequest, UpsertDocumentResponse,
};
use crate::qa;
use crate::store::VectorStore;

/// Self-contained single-file HTML + Tailwind + JS + SVG client served at `GET /ui` and `GET /client`.
const PLAYGROUND_HTML: &str = include_str!("../static/index.html");
/// Embedded Markdown reference docs served as readable HTML at `GET /docs/{slug}`.
const DOC_README: &str = include_str!("../README.md");
const DOC_HOW_IT_WORKS: &str = include_str!("../docs/HOW_IT_WORKS.md");
const DOC_API_REFERENCE: &str = include_str!("../docs/API_REFERENCE.md");
const DOC_RUST_GUIDE: &str = include_str!("../docs/RUST_DEVELOPER_GUIDE.md");
/// Embedded Microsoft Word Complete Guide served at `GET /docs/complete-guide.docx`.
const DOC_COMPLETE_WORD: &[u8] = include_bytes!("../docs/RustDemoVectorDB_Complete_Guide.docx");

/// Shared thread-safe state cloned cheaply into every Axum handler via `Arc`.
#[derive(Clone)]
pub struct AppState {
    /// Core vector store protected by an async reader-writer lock.
    pub store: Arc<RwLock<VectorStore>>,
    /// In-memory multi-turn chat sessions keyed by `session_id`.
    pub sessions: Arc<RwLock<HashMap<String, Vec<ChatMessage>>>>,
    /// Default minimum cosine similarity score for `/search`, `/ask`, and `/chat`.
    pub default_min_score: f32,
    /// Default threshold used by `/check`.
    pub check_threshold: f32,
}

impl AppState {
    /// Wraps a [`VectorStore`] in `AppState` ready to attach to an Axum router.
    pub fn new(store: VectorStore, default_min_score: f32, check_threshold: f32) -> Self {
        Self {
            store: Arc::new(RwLock::new(store)),
            sessions: Arc::new(RwLock::new(HashMap::new())),
            default_min_score,
            check_threshold,
        }
    }
}

/// Constructs the full HTTP [`Router`] with CORS and request tracing middleware.
pub fn build_router(state: AppState) -> Router {
    Router::new()
        .route("/", get(index_handler))
        .route("/ui", get(ui_handler))
        .route("/client", get(ui_handler))
        .route("/docs/complete-guide.docx", get(word_guide_handler))
        .route("/docs/{slug}", get(docs_handler))
        .route("/health", get(health_handler))
        .route("/stats", get(stats_handler))
        .route(
            "/documents",
            get(list_documents_handler).post(upsert_document_handler),
        )
        .route("/documents/batch", post(batch_upsert_handler))
        .route("/documents/ingest", post(ingest_document_handler))
        .route(
            "/documents/{id}",
            get(get_document_handler)
                .put(update_document_handler)
                .delete(delete_document_handler),
        )
        .route("/search", post(search_handler))
        .route("/check", post(check_handler))
        .route("/ask", post(ask_handler))
        .route("/chat", post(chat_handler))
        .route("/chat/{session_id}", delete(delete_chat_session_handler))
        .layer(CorsLayer::permissive())
        .layer(TraceLayer::new_for_http())
        .with_state(state)
}

/// `GET /` — API overview and endpoint directory.
async fn index_handler() -> Json<Value> {
    Json(json!({
        "service": "rustdemovectordb",
        "version": env!("CARGO_PKG_VERSION"),
        "playground_ui": "/ui",
        "client_page": "/client",
        "docs": {
            "readme": "/docs/readme",
            "how_it_works": "/docs/how-it-works",
            "api_reference": "/docs/api-reference",
            "rust_guide": "/docs/rust-guide",
            "complete_word_guide": "/docs/complete-guide.docx"
        },
        "endpoints": {
            "health": "GET /health",
            "stats": "GET /stats",
            "create_or_upsert_document": "POST /documents",
            "update_document": "PUT /documents/{id}",
            "batch_upsert": "POST /documents/batch",
            "ingest_and_chunk": "POST /documents/ingest",
            "list_documents": "GET /documents",
            "get_document": "GET /documents/{id}?include_embedding=false",
            "delete_document": "DELETE /documents/{id}",
            "semantic_search": "POST /search",
            "check_request": "POST /check",
            "ask_question": "POST /ask",
            "chatbot_turn": "POST /chat",
            "clear_chat_session": "DELETE /chat/{session_id}"
        }
    }))
}

/// `GET /ui` and `GET /client` — Self-contained single-file Tailwind CSS + JS + SVG client.
async fn ui_handler() -> Html<&'static str> {
    Html(PLAYGROUND_HTML)
}

/// `GET /docs/complete-guide.docx` — Downloads the formatted Microsoft Word Complete Guide.
async fn word_guide_handler() -> impl IntoResponse {
    (
        [
            (
                header::CONTENT_TYPE,
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            ),
            (
                header::CONTENT_DISPOSITION,
                "attachment; filename=\"RustDemoVectorDB_Complete_Guide.docx\"",
            ),
        ],
        DOC_COMPLETE_WORD,
    )
}

/// `GET /docs/{slug}` — Serves project reference docs cleanly in the browser.
async fn docs_handler(Path(slug): Path<String>) -> Result<Html<String>, AppError> {
    let (title, markdown) = match slug.as_str() {
        "readme" => ("Project README", DOC_README),
        "how-it-works" => ("How rustdemovectordb Works", DOC_HOW_IT_WORKS),
        "api-reference" => ("API Reference", DOC_API_REFERENCE),
        "rust-guide" => ("New Rust Developer Guide", DOC_RUST_GUIDE),
        _ => {
            return Err(AppError::NotFound(format!(
                "doc '{slug}' not found (available: readme, how-it-works, api-reference, rust-guide)"
            )));
        }
    };

    let escaped = markdown
        .replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;");

    let html = format!(
        r#"<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{title} — rustdemovectordb</title>
  <script src="https://cdn.tailwindcss.com"></script>
</head>
<body class="bg-slate-50 text-slate-800 antialiased">
  <header class="bg-white border-b border-slate-200 sticky top-0 z-10">
    <div class="max-w-4xl mx-auto px-4 py-3 flex flex-wrap items-center justify-between gap-3">
      <div class="flex items-center gap-3">
        <a href="/client" class="text-sm font-semibold text-indigo-600 hover:text-indigo-800">&larr; Back to Interactive Client</a>
        <span class="text-slate-300">|</span>
        <span class="font-bold text-slate-900">{title}</span>
      </div>
      <nav class="flex flex-wrap gap-3 text-xs font-medium text-slate-600">
        <a href="/docs/readme" class="hover:text-indigo-600">README</a>
        <a href="/docs/how-it-works" class="hover:text-indigo-600">How It Works</a>
        <a href="/docs/api-reference" class="hover:text-indigo-600">API Reference</a>
        <a href="/docs/rust-guide" class="hover:text-indigo-600">Rust Dev Guide</a>
      </nav>
    </div>
  </header>
  <main class="max-w-4xl mx-auto px-4 py-8">
    <article class="bg-white border border-slate-200 rounded-2xl shadow-sm p-6 sm:p-8">
      <pre class="whitespace-pre-wrap font-sans text-sm sm:text-base leading-7 text-slate-800">{escaped}</pre>
    </article>
  </main>
</body>
</html>"#
    );

    Ok(Html(html))
}

/// `GET /health` — Readiness check with basic store info.
async fn health_handler(State(state): State<AppState>) -> Json<HealthResponse> {
    let store = state.store.read().await;
    Json(HealthResponse {
        status: "ok",
        service: "rustdemovectordb",
        version: env!("CARGO_PKG_VERSION"),
        document_count: store.len(),
        dimensions: store.dimensions(),
        storage: store.storage_description(),
    })
}

/// `GET /stats` — Detailed database statistics.
async fn stats_handler(State(state): State<AppState>) -> Json<StatsResponse> {
    // Always acquire `store` before `sessions` to maintain a consistent lock order.
    let store = state.store.read().await;
    let sessions = state.sessions.read().await;
    Json(store.stats(sessions.len()))
}

/// `POST /documents` — Insert or update a single document.
async fn upsert_document_handler(
    State(state): State<AppState>,
    Json(payload): Json<UpsertDocumentRequest>,
) -> Result<(StatusCode, Json<UpsertDocumentResponse>), AppError> {
    let mut store = state.store.write().await;
    let (doc, updated) = store.upsert(payload)?;
    let status = if updated {
        StatusCode::OK
    } else {
        StatusCode::CREATED
    };

    Ok((
        status,
        Json(UpsertDocumentResponse {
            updated,
            document: DocumentSummary::from(&doc),
        }),
    ))
}

/// `POST /documents/batch` — Insert or update multiple documents in one disk write.
async fn batch_upsert_handler(
    State(state): State<AppState>,
    Json(payload): Json<BatchUpsertRequest>,
) -> Result<(StatusCode, Json<BatchUpsertResponse>), AppError> {
    let mut store = state.store.write().await;
    let result = store.upsert_batch(payload.documents)?;
    Ok((StatusCode::CREATED, Json(result)))
}

/// `POST /documents/ingest` — Automatically chunk and index a long document.
async fn ingest_document_handler(
    State(state): State<AppState>,
    Json(payload): Json<IngestDocumentRequest>,
) -> Result<(StatusCode, Json<IngestDocumentResponse>), AppError> {
    let mut store = state.store.write().await;
    let result = store.ingest_document(payload)?;
    Ok((StatusCode::CREATED, Json(result)))
}

/// `GET /documents` — List indexed documents with optional category filter & pagination.
async fn list_documents_handler(
    State(state): State<AppState>,
    Query(query): Query<ListDocumentsQuery>,
) -> Json<ListDocumentsResponse> {
    let offset = query.offset.unwrap_or(0);
    let limit = query.limit.unwrap_or(50).clamp(1, 500);

    let store = state.store.read().await;
    let (total, documents) = store.list(query.category.as_deref(), offset, limit);

    Json(ListDocumentsResponse {
        total,
        offset,
        limit,
        documents,
    })
}

/// `GET /documents/{id}` — Fetch one document (summary by default, full vector with `?include_embedding=true`).
async fn get_document_handler(
    State(state): State<AppState>,
    Path(id): Path<String>,
    Query(query): Query<GetDocumentQuery>,
) -> Result<impl IntoResponse, AppError> {
    let store = state.store.read().await;
    let doc = store
        .get(&id)
        .ok_or_else(|| AppError::NotFound(format!("document '{id}' was not found")))?;

    if query.include_embedding {
        Ok(Json(serde_json::to_value(doc).unwrap_or_default()))
    } else {
        Ok(Json(
            serde_json::to_value(DocumentSummary::from(doc)).unwrap_or_default(),
        ))
    }
}

/// `PUT /documents/{id}` — Replace or create a document at a specific ID (RESTful Update).
async fn update_document_handler(
    State(state): State<AppState>,
    Path(id): Path<String>,
    Json(mut payload): Json<UpsertDocumentRequest>,
) -> Result<(StatusCode, Json<UpsertDocumentResponse>), AppError> {
    payload.id = Some(id);
    let mut store = state.store.write().await;
    let (doc, updated) = store.upsert(payload)?;
    let status = if updated {
        StatusCode::OK
    } else {
        StatusCode::CREATED
    };

    Ok((
        status,
        Json(UpsertDocumentResponse {
            updated,
            document: DocumentSummary::from(&doc),
        }),
    ))
}

/// `DELETE /documents/{id}` — Remove a document from the database.
async fn delete_document_handler(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> Result<Json<Value>, AppError> {
    let mut store = state.store.write().await;
    let removed = store.delete(&id)?;
    Ok(Json(json!({
        "deleted": true,
        "id": removed.id
    })))
}

/// `POST /search` — Raw cosine-similarity vector search with optional metadata filters.
async fn search_handler(
    State(state): State<AppState>,
    Json(payload): Json<SearchRequest>,
) -> Result<Json<SearchResponse>, AppError> {
    let store = state.store.read().await;
    let res = store.search(&payload, state.default_min_score)?;
    Ok(Json(res))
}

/// `POST /check` — Verify an incoming request against loaded policies, FAQs, or knowledge.
async fn check_handler(
    State(state): State<AppState>,
    Json(payload): Json<CheckRequest>,
) -> Result<Json<CheckResponse>, AppError> {
    let store = state.store.read().await;
    let res = qa::check_request(&store, payload, state.check_threshold)?;
    Ok(Json(res))
}

/// `POST /ask` — Answer a question grounded in loaded documents (with citations + RAG prompt).
async fn ask_handler(
    State(state): State<AppState>,
    Json(payload): Json<AskRequest>,
) -> Result<Json<AskResponse>, AppError> {
    let store = state.store.read().await;
    let res = qa::answer_question(&store, payload, state.default_min_score)?;
    Ok(Json(res))
}

/// `POST /chat` — Multi-turn chatbot endpoint with session history and follow-up resolution.
async fn chat_handler(
    State(state): State<AppState>,
    Json(payload): Json<ChatRequest>,
) -> Result<Json<ChatResponse>, AppError> {
    // Acquire `store` (read) before `sessions` (write) to keep lock ordering consistent.
    let store = state.store.read().await;
    let mut sessions = state.sessions.write().await;
    let res = qa::chat(&store, &mut sessions, payload, state.default_min_score)?;
    Ok(Json(res))
}

/// `DELETE /chat/{session_id}` — Clear a stored chat session's history.
async fn delete_chat_session_handler(
    State(state): State<AppState>,
    Path(session_id): Path<String>,
) -> Result<Json<Value>, AppError> {
    let mut sessions = state.sessions.write().await;
    let existed = sessions.remove(&session_id).is_some();
    if !existed {
        return Err(AppError::NotFound(format!(
            "chat session '{session_id}' was not found"
        )));
    }
    Ok(Json(json!({
        "deleted": true,
        "session_id": session_id
    })))
}
