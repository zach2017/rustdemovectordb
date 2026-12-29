//! In-memory vector database with atomic JSON persistence and metadata filtering.
//!
//! [`VectorStore`] owns the indexed documents and performs cosine-similarity
//! search across them. In the HTTP server, a single `VectorStore` is wrapped in
//! `Arc<RwLock<VectorStore>>` so many concurrent readers (`/search`, `/check`,
//! `/ask`, `/chat`) can query in parallel while writers (`/documents`) get
//! exclusive access safely.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use uuid::Uuid;

use crate::chunker::{DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE, chunk_text};
use crate::embedder::{Embedder, cosine_similarity, matched_terms, normalize};
use crate::error::AppError;
use crate::models::{
    BatchUpsertResponse, Document, DocumentSummary, IngestDocumentRequest, IngestDocumentResponse,
    SearchHit, SearchRequest, SearchResponse, StatsResponse, UpsertDocumentRequest,
};

const STORAGE_SCHEMA_VERSION: u32 = 1;

/// On-disk JSON representation of the vector store.
#[derive(Debug, Serialize, Deserialize)]
struct PersistedStore {
    version: u32,
    dimensions: usize,
    documents: BTreeMap<String, Document>,
}

/// Core vector database engine.
pub struct VectorStore {
    dimensions: usize,
    documents: BTreeMap<String, Document>,
    storage_path: Option<PathBuf>,
    embedder: Arc<dyn Embedder>,
}

impl VectorStore {
    /// Creates a new [`VectorStore`], loading any existing documents from `storage_path`.
    ///
    /// Pass `storage_path = None` for an ephemeral in-memory database (ideal for tests).
    pub fn new(
        dimensions: usize,
        storage_path: Option<PathBuf>,
        embedder: Arc<dyn Embedder>,
    ) -> Result<Self, AppError> {
        if dimensions == 0 {
            return Err(AppError::BadRequest(
                "vector dimensions must be greater than 0".to_string(),
            ));
        }

        if embedder.dimensions() != dimensions {
            return Err(AppError::DimensionMismatch {
                expected: dimensions,
                actual: embedder.dimensions(),
            });
        }

        let mut store = Self {
            dimensions,
            documents: BTreeMap::new(),
            storage_path,
            embedder,
        };

        store.load_from_disk()?;
        Ok(store)
    }

    /// Returns the configured embedding dimensionality.
    pub fn dimensions(&self) -> usize {
        self.dimensions
    }

    /// Returns a shared handle to the store's configured [`Embedder`].
    pub fn embedder(&self) -> &Arc<dyn Embedder> {
        &self.embedder
    }

    /// Returns the number of documents currently indexed.
    pub fn len(&self) -> usize {
        self.documents.len()
    }

    /// Returns `true` when no documents are stored.
    pub fn is_empty(&self) -> bool {
        self.documents.is_empty()
    }

    /// Returns a human-readable description of the active storage backend.
    pub fn storage_description(&self) -> String {
        match &self.storage_path {
            Some(path) => format!("file:{}", path.display()),
            None => "in-memory".to_string(),
        }
    }

    /// Inserts a new document or overwrites an existing one with the same ID.
    ///
    /// Returns `(stored_document, was_updated)`.
    pub fn upsert(&mut self, req: UpsertDocumentRequest) -> Result<(Document, bool), AppError> {
        let (doc, updated) = self.upsert_without_persist(req)?;
        self.persist()?;
        Ok((doc, updated))
    }

    /// Inserts or updates multiple documents and persists to disk once at the end.
    pub fn upsert_batch(
        &mut self,
        requests: Vec<UpsertDocumentRequest>,
    ) -> Result<BatchUpsertResponse, AppError> {
        if requests.is_empty() {
            return Err(AppError::BadRequest(
                "documents array must not be empty".to_string(),
            ));
        }

        // Validate all documents before mutating state so a bad item doesn't
        // leave the store half-updated.
        let mut prepared = Vec::with_capacity(requests.len());
        for req in requests {
            prepared.push(self.prepare_document(req)?);
        }

        let mut inserted = 0;
        let mut updated = 0;
        let mut ids = Vec::with_capacity(prepared.len());

        for mut doc in prepared {
            let id = doc.id.clone();
            if let Some(existing) = self.documents.get(&id) {
                doc.created_at = existing.created_at;
                updated += 1;
            } else {
                inserted += 1;
            }
            self.documents.insert(id.clone(), doc);
            ids.push(id);
        }

        self.persist()?;

        Ok(BatchUpsertResponse {
            inserted,
            updated,
            ids,
        })
    }

    /// Splits a long document into overlapping chunks and indexes every chunk.
    pub fn ingest_document(
        &mut self,
        req: IngestDocumentRequest,
    ) -> Result<IngestDocumentResponse, AppError> {
        if req.content.trim().is_empty() {
            return Err(AppError::BadRequest(
                "document content must not be empty".to_string(),
            ));
        }

        let parent_id = match req.id_prefix {
            Some(prefix) if !prefix.trim().is_empty() => prefix.trim().to_string(),
            _ => Uuid::new_v4().to_string(),
        };

        let chunk_size = req.chunk_size.unwrap_or(DEFAULT_CHUNK_SIZE);
        let chunk_overlap = req.chunk_overlap.unwrap_or(DEFAULT_CHUNK_OVERLAP);
        let chunks = chunk_text(&req.content, chunk_size, chunk_overlap);
        let total = chunks.len();

        let mut batch = Vec::with_capacity(total);
        for (idx, chunk_content) in chunks.into_iter().enumerate() {
            let mut metadata = req.metadata.clone();
            metadata.insert("parent_id".to_string(), Value::String(parent_id.clone()));
            metadata.insert("chunk_index".to_string(), Value::from(idx));
            metadata.insert("chunk_total".to_string(), Value::from(total));

            batch.push(UpsertDocumentRequest {
                id: Some(format!("{parent_id}#chunk-{idx}")),
                title: req.title.clone(),
                content: chunk_content,
                metadata,
                embedding: None,
            });
        }

        let res = self.upsert_batch(batch)?;

        Ok(IngestDocumentResponse {
            parent_id,
            chunks_created: res.ids.len(),
            chunk_ids: res.ids,
        })
    }

    /// Retrieves a full [`Document`] by ID.
    pub fn get(&self, id: &str) -> Option<&Document> {
        self.documents.get(id)
    }

    /// Lists paginated document summaries, optionally filtered by `metadata.category`.
    pub fn list(
        &self,
        category: Option<&str>,
        offset: usize,
        limit: usize,
    ) -> (usize, Vec<DocumentSummary>) {
        let filtered: Vec<&Document> = self
            .documents
            .values()
            .filter(|doc| match category {
                Some(cat) => doc
                    .metadata
                    .get("category")
                    .and_then(Value::as_str)
                    .is_some_and(|v| v.eq_ignore_ascii_case(cat)),
                None => true,
            })
            .collect();

        let total = filtered.len();
        let page = filtered
            .into_iter()
            .skip(offset)
            .take(limit)
            .map(DocumentSummary::from)
            .collect();

        (total, page)
    }

    /// Deletes a document by ID and updates the persistence file.
    pub fn delete(&mut self, id: &str) -> Result<Document, AppError> {
        let removed = self
            .documents
            .remove(id)
            .ok_or_else(|| AppError::NotFound(format!("document '{id}' was not found")))?;
        self.persist()?;
        Ok(removed)
    }

    /// Performs cosine-similarity search across stored documents.
    pub fn search(
        &self,
        req: &SearchRequest,
        default_min_score: f32,
    ) -> Result<SearchResponse, AppError> {
        let query_text = req
            .query
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());

        let query_vec = match (&req.embedding, query_text) {
            (Some(raw), _) => self.validate_and_normalize_embedding(raw.clone())?,
            (None, Some(text)) => self.embedder.embed(text),
            (None, None) => {
                return Err(AppError::BadRequest(
                    "either 'query' or 'embedding' must be provided".to_string(),
                ));
            }
        };

        let top_k = req.top_k.unwrap_or(5).clamp(1, 100);
        let min_score = req.min_score.unwrap_or(default_min_score);

        let mut total_searched = 0usize;
        let mut hits = Vec::new();

        for doc in self.documents.values() {
            if !matches_metadata_filter(&doc.metadata, &req.filter) {
                continue;
            }
            total_searched += 1;

            let score = cosine_similarity(&query_vec, &doc.embedding);
            if score >= min_score {
                let terms = match query_text {
                    Some(q) => {
                        let searchable =
                            combine_title_and_content(doc.title.as_deref(), &doc.content);
                        matched_terms(q, &searchable)
                    }
                    None => Vec::new(),
                };

                hits.push(SearchHit {
                    document: DocumentSummary::from(doc),
                    score: round_score(score),
                    matched_terms: terms,
                });
            }
        }

        // `f32` implements `PartialOrd` (not `Ord`) because of `NaN`, so
        // `f32::total_cmp` gives us a clean, panic-free total ordering.
        hits.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.document.id.cmp(&b.document.id))
        });
        hits.truncate(top_k);

        Ok(SearchResponse {
            query: query_text.map(ToString::to_string),
            total_searched,
            hits,
        })
    }

    /// Computes summary statistics for `GET /stats`.
    pub fn stats(&self, active_chat_sessions: usize) -> StatsResponse {
        let mut categories: BTreeMap<String, usize> = BTreeMap::new();
        for doc in self.documents.values() {
            let category = doc
                .metadata
                .get("category")
                .and_then(Value::as_str)
                .unwrap_or("uncategorized")
                .to_string();
            *categories.entry(category).or_insert(0) += 1;
        }

        let vector_memory_bytes = self.documents.len() * self.dimensions * size_of::<f32>();

        StatsResponse {
            document_count: self.documents.len(),
            dimensions: self.dimensions,
            vector_memory_bytes,
            categories,
            active_chat_sessions,
            storage: self.storage_description(),
        }
    }

    /// Loads seed documents from a JSON file (either a bare array or `{"documents": [...]}`).
    pub fn load_seed_file(&mut self, path: &Path) -> Result<BatchUpsertResponse, AppError> {
        let raw = fs::read_to_string(path).map_err(|e| {
            AppError::Storage(format!(
                "failed to read seed file '{}': {e}",
                path.display()
            ))
        })?;

        let docs: Vec<UpsertDocumentRequest> = if let Ok(list) = serde_json::from_str(&raw) {
            list
        } else {
            let wrapped: crate::models::BatchUpsertRequest =
                serde_json::from_str(&raw).map_err(|e| {
                    AppError::Storage(format!(
                        "failed to parse seed file '{}' as JSON document list: {e}",
                        path.display()
                    ))
                })?;
            wrapped.documents
        };

        self.upsert_batch(docs)
    }

    fn upsert_without_persist(
        &mut self,
        req: UpsertDocumentRequest,
    ) -> Result<(Document, bool), AppError> {
        let mut doc = self.prepare_document(req)?;
        let updated = if let Some(existing) = self.documents.get(&doc.id) {
            doc.created_at = existing.created_at;
            true
        } else {
            false
        };

        self.documents.insert(doc.id.clone(), doc.clone());
        Ok((doc, updated))
    }

    fn prepare_document(&self, req: UpsertDocumentRequest) -> Result<Document, AppError> {
        let content = req.content.trim().to_string();
        if content.is_empty() {
            return Err(AppError::BadRequest(
                "document 'content' must not be empty".to_string(),
            ));
        }

        let id = match req.id {
            Some(custom) => {
                let trimmed = custom.trim();
                if trimmed.is_empty() {
                    return Err(AppError::BadRequest(
                        "document 'id' must not be blank when provided".to_string(),
                    ));
                }
                trimmed.to_string()
            }
            None => Uuid::new_v4().to_string(),
        };

        let title = req
            .title
            .map(|t| t.trim().to_string())
            .filter(|t| !t.is_empty());

        let embedding = match req.embedding {
            Some(vec) => self.validate_and_normalize_embedding(vec)?,
            None => {
                let text_to_embed = combine_title_and_content(title.as_deref(), &content);
                self.embedder.embed(&text_to_embed)
            }
        };

        let now = now_unix_secs();

        Ok(Document {
            id,
            title,
            content,
            metadata: req.metadata,
            embedding,
            created_at: now,
            updated_at: now,
        })
    }

    fn validate_and_normalize_embedding(&self, mut vec: Vec<f32>) -> Result<Vec<f32>, AppError> {
        if vec.len() != self.dimensions {
            return Err(AppError::DimensionMismatch {
                expected: self.dimensions,
                actual: vec.len(),
            });
        }
        if vec.iter().any(|x| !x.is_finite()) {
            return Err(AppError::BadRequest(
                "embedding vector must contain only finite floating-point numbers".to_string(),
            ));
        }
        normalize(&mut vec);
        Ok(vec)
    }

    fn load_from_disk(&mut self) -> Result<(), AppError> {
        let Some(path) = &self.storage_path else {
            return Ok(());
        };

        if !path.exists() {
            return Ok(());
        }

        let raw = fs::read_to_string(path).map_err(|e| {
            AppError::Storage(format!(
                "failed to read database file '{}': {e}",
                path.display()
            ))
        })?;

        if raw.trim().is_empty() {
            return Ok(());
        }

        let persisted: PersistedStore = serde_json::from_str(&raw).map_err(|e| {
            AppError::Storage(format!(
                "failed to parse database file '{}': {e}",
                path.display()
            ))
        })?;

        if persisted.dimensions != self.dimensions {
            return Err(AppError::DimensionMismatch {
                expected: self.dimensions,
                actual: persisted.dimensions,
            });
        }

        self.documents = persisted.documents;
        Ok(())
    }

    /// Saves the full database atomically using write-to-temp + rename so a crash
    /// mid-write never corrupts the existing JSON file.
    fn persist(&self) -> Result<(), AppError> {
        let Some(path) = &self.storage_path else {
            return Ok(());
        };

        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|e| {
                AppError::Storage(format!(
                    "failed to create directory '{}': {e}",
                    parent.display()
                ))
            })?;
        }

        let snapshot = PersistedStore {
            version: STORAGE_SCHEMA_VERSION,
            dimensions: self.dimensions,
            documents: self.documents.clone(),
        };

        let json = serde_json::to_string_pretty(&snapshot)
            .map_err(|e| AppError::Storage(format!("failed to serialize vector store: {e}")))?;

        let tmp_path = temp_path_for(path);
        fs::write(&tmp_path, json).map_err(|e| {
            AppError::Storage(format!(
                "failed to write temporary file '{}': {e}",
                tmp_path.display()
            ))
        })?;

        fs::rename(&tmp_path, path).map_err(|e| {
            AppError::Storage(format!(
                "failed to replace database file '{}': {e}",
                path.display()
            ))
        })?;

        Ok(())
    }
}

/// Checks whether a document's metadata satisfies every key-value constraint in `filter`.
///
/// String comparisons are ASCII case-insensitive for ergonomics, and if the
/// stored metadata field is a JSON array (e.g. `"tags": ["rust", "api"]`), a
/// scalar filter like `{"tags": "rust"}` matches when the array contains it.
pub fn matches_metadata_filter(
    metadata: &BTreeMap<String, Value>,
    filter: &BTreeMap<String, Value>,
) -> bool {
    filter.iter().all(|(key, expected)| {
        let Some(actual) = metadata.get(key) else {
            return false;
        };

        if json_values_match(actual, expected) {
            return true;
        }

        if let Value::Array(items) = actual {
            return items.iter().any(|item| json_values_match(item, expected));
        }

        false
    })
}

fn json_values_match(actual: &Value, expected: &Value) -> bool {
    match (actual, expected) {
        (Value::String(a), Value::String(b)) => a.eq_ignore_ascii_case(b),
        _ => actual == expected,
    }
}

fn combine_title_and_content(title: Option<&str>, content: &str) -> String {
    match title {
        Some(t) if !t.is_empty() => format!("{t}\n{content}"),
        _ => content.to_string(),
    }
}

fn temp_path_for(path: &Path) -> PathBuf {
    let mut os = path.as_os_str().to_os_string();
    os.push(".tmp");
    PathBuf::from(os)
}

fn round_score(score: f32) -> f32 {
    (score * 10_000.0).round() / 10_000.0
}

fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embedder::HashEmbedder;
    use serde_json::json;

    fn test_store() -> VectorStore {
        let embedder = Arc::new(HashEmbedder::new(384));
        VectorStore::new(384, None, embedder).expect("in-memory store")
    }

    #[test]
    fn upsert_search_and_metadata_filter() {
        let mut store = test_store();

        let mut rust_meta = BTreeMap::new();
        rust_meta.insert("category".to_string(), json!("engineering"));
        rust_meta.insert("tags".to_string(), json!(["rust", "memory"]));

        let mut policy_meta = BTreeMap::new();
        policy_meta.insert("category".to_string(), json!("policy"));

        store
            .upsert(UpsertDocumentRequest {
                id: Some("doc-rust".to_string()),
                title: Some("Rust Memory Safety".to_string()),
                content: "Rust enforces memory safety without a garbage collector using ownership."
                    .to_string(),
                metadata: rust_meta,
                embedding: None,
            })
            .unwrap();

        store
            .upsert(UpsertDocumentRequest {
                id: Some("doc-refund".to_string()),
                title: Some("Refund Policy".to_string()),
                content: "Customers can request a full refund within 30 days of purchase."
                    .to_string(),
                metadata: policy_meta,
                embedding: None,
            })
            .unwrap();

        let mut filter = BTreeMap::new();
        filter.insert("tags".to_string(), json!("rust"));

        let res = store
            .search(
                &SearchRequest {
                    query: Some("How does Rust keep memory safe?".to_string()),
                    embedding: None,
                    top_k: Some(3),
                    min_score: Some(0.1),
                    filter,
                },
                0.1,
            )
            .unwrap();

        assert_eq!(res.total_searched, 1);
        assert_eq!(res.hits.len(), 1);
        assert_eq!(res.hits[0].document.id, "doc-rust");
        assert!(res.hits[0].score > 0.25);
    }

    #[test]
    fn persistence_round_trip() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("vectordb.json");
        let embedder = Arc::new(HashEmbedder::new(128));

        {
            let mut store = VectorStore::new(128, Some(db_path.clone()), embedder.clone()).unwrap();
            store
                .upsert(UpsertDocumentRequest {
                    id: Some("persist-1".to_string()),
                    title: Some("Persistent Doc".to_string()),
                    content: "Stored safely on disk as atomic JSON.".to_string(),
                    metadata: BTreeMap::new(),
                    embedding: None,
                })
                .unwrap();
        }

        let reloaded = VectorStore::new(128, Some(db_path), embedder).unwrap();
        assert_eq!(reloaded.len(), 1);
        assert_eq!(
            reloaded.get("persist-1").unwrap().content,
            "Stored safely on disk as atomic JSON."
        );
    }
}
