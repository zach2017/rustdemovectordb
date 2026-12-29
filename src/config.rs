//! Runtime configuration loaded from environment variables.
//!
//! Every setting has a safe default so you can start the server immediately
//! with `cargo run`, and override individual values when deploying:
//!
//! ```bash
//! PORT=8080 DB_PATH=data/kb.json SEED_FILE=examples/sample_knowledge.json cargo run
//! ```

use std::env;
use std::path::PathBuf;

/// Server and vector database configuration.
#[derive(Debug, Clone)]
pub struct Config {
    /// Network interface to bind to (default: `127.0.0.1`).
    pub host: String,
    /// TCP port to listen on (default: `3000`).
    pub port: u16,
    /// Path to the JSON persistence file, or `None` for pure in-memory mode.
    ///
    /// Set `DB_PATH=memory` to disable disk persistence.
    pub db_path: Option<PathBuf>,
    /// Number of floating-point dimensions per embedding vector (default: `768`).
    pub vector_dim: usize,
    /// Default minimum cosine similarity score for `/search`, `/ask`, and `/chat`.
    pub default_min_score: f32,
    /// Default similarity threshold used by `/check` to classify a request as matched.
    pub check_threshold: f32,
    /// Optional path to a JSON array of documents to preload when the database starts empty.
    pub seed_file: Option<PathBuf>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".to_string(),
            port: 3000,
            db_path: Some(PathBuf::from("data/vectordb.json")),
            vector_dim: 768,
            default_min_score: 0.12,
            check_threshold: 0.20,
            seed_file: None,
        }
    }
}

impl Config {
    /// Reads configuration from environment variables, falling back to [`Config::default`].
    pub fn from_env() -> Self {
        let mut cfg = Self::default();

        if let Ok(host) = env::var("HOST")
            && !host.trim().is_empty()
        {
            cfg.host = host;
        }

        if let Ok(port_str) = env::var("PORT")
            && let Ok(port) = port_str.parse::<u16>()
        {
            cfg.port = port;
        }

        if let Ok(path) = env::var("DB_PATH") {
            let trimmed = path.trim();
            if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("memory") {
                cfg.db_path = None;
            } else {
                cfg.db_path = Some(PathBuf::from(trimmed));
            }
        }

        if let Ok(dim_str) = env::var("VECTOR_DIM")
            && let Ok(dim) = dim_str.parse::<usize>()
            && dim > 0
        {
            cfg.vector_dim = dim;
        }

        if let Ok(min_str) = env::var("DEFAULT_MIN_SCORE")
            && let Ok(val) = min_str.parse::<f32>()
            && val.is_finite()
        {
            cfg.default_min_score = val;
        }

        if let Ok(thresh_str) = env::var("CHECK_THRESHOLD")
            && let Ok(val) = thresh_str.parse::<f32>()
            && val.is_finite()
        {
            cfg.check_threshold = val;
        }

        if let Ok(seed) = env::var("SEED_FILE") {
            let trimmed = seed.trim();
            if !trimmed.is_empty() {
                cfg.seed_file = Some(PathBuf::from(trimmed));
            }
        }

        cfg
    }

    /// Returns the `host:port` bind address string.
    pub fn bind_addr(&self) -> String {
        format!("{}:{}", self.host, self.port)
    }
}
