//! Binary entrypoint for the `rustdemovectordb` HTTP server.
//!
//! Run with default settings (`127.0.0.1:3000`, persisted to `data/vectordb.json`):
//! ```bash
//! cargo run
//! ```
//!
//! Or preload the included sample knowledge base on first start:
//! ```bash
//! SEED_FILE=examples/sample_knowledge.json cargo run
//! ```

use std::sync::Arc;

use tokio::net::TcpListener;
use tracing::{error, info};
use tracing_subscriber::EnvFilter;

use rustdemovectordb::api::{AppState, build_router};
use rustdemovectordb::config::Config;
use rustdemovectordb::embedder::HashEmbedder;
use rustdemovectordb::store::VectorStore;

#[tokio::main]
async fn main() {
    // Configure structured logging. Set `RUST_LOG=debug` to inspect every request.
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| EnvFilter::new("rustdemovectordb=info,tower_http=info")),
        )
        .init();

    let cfg = Config::from_env();
    let embedder = Arc::new(HashEmbedder::new(cfg.vector_dim));

    let mut store = match VectorStore::new(cfg.vector_dim, cfg.db_path.clone(), embedder) {
        Ok(store) => store,
        Err(err) => {
            error!("Failed to initialize vector store: {err}");
            std::process::exit(1);
        }
    };

    if store.is_empty()
        && let Some(seed_path) = &cfg.seed_file
    {
        match store.load_seed_file(seed_path) {
            Ok(summary) => info!(
                "Loaded {} seed documents from '{}'",
                summary.inserted,
                seed_path.display()
            ),
            Err(err) => {
                error!("Failed to load seed file '{}': {err}", seed_path.display());
                std::process::exit(1);
            }
        }
    }

    let doc_count = store.len();
    let storage_desc = store.storage_description();
    let state = AppState::new(store, cfg.default_min_score, cfg.check_threshold);
    let app = build_router(state);

    let addr = cfg.bind_addr();
    let listener = match TcpListener::bind(&addr).await {
        Ok(listener) => listener,
        Err(err) => {
            error!("Failed to bind to {addr}: {err}");
            std::process::exit(1);
        }
    };

    info!("rustdemovectordb listening on http://{addr}");
    info!("Interactive playground UI available at http://{addr}/ui");
    info!(
        "Loaded {doc_count} documents (dim={}, storage={storage_desc})",
        cfg.vector_dim
    );

    if let Err(err) = axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await
    {
        error!("Server error: {err}");
        std::process::exit(1);
    }

    info!("Server shut down cleanly.");
}

/// Waits for `Ctrl+C` (or `SIGTERM` on Unix) so active requests can finish cleanly.
async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };

    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        }
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }

    info!("Shutdown signal received, stopping HTTP server...");
}
