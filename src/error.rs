//! Application error types and HTTP error response mapping.
//!
//! Returning `Result<T, AppError>` from Axum handlers lets us use Rust's `?`
//! operator for clean error propagation while guaranteeing every failure turns
//! into a consistent JSON response with the right HTTP status code.

use std::fmt;

use axum::Json;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde::Serialize;

/// Unified error type for both the core vector store and the HTTP API.
#[derive(Debug)]
pub enum AppError {
    /// Client sent invalid or incomplete input (HTTP 400).
    BadRequest(String),
    /// Requested document or resource does not exist (HTTP 404).
    NotFound(String),
    /// Provided embedding vector does not match the store's configured dimensionality (HTTP 400).
    DimensionMismatch {
        /// Dimensionality configured for this vector database.
        expected: usize,
        /// Dimensionality supplied by the caller or found on disk.
        actual: usize,
    },
    /// Failed to read or write the persistence file (HTTP 500).
    Storage(String),
}

impl fmt::Display for AppError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BadRequest(msg) => write!(f, "bad request: {msg}"),
            Self::NotFound(msg) => write!(f, "not found: {msg}"),
            Self::DimensionMismatch { expected, actual } => write!(
                f,
                "embedding dimension mismatch: expected {expected}, got {actual}"
            ),
            Self::Storage(msg) => write!(f, "storage error: {msg}"),
        }
    }
}

impl std::error::Error for AppError {}

/// JSON error envelope returned by all failing API calls.
#[derive(Debug, Serialize)]
struct ErrorEnvelope {
    error: ErrorBody,
}

#[derive(Debug, Serialize)]
struct ErrorBody {
    code: &'static str,
    message: String,
}

impl IntoResponse for AppError {
    fn into_response(self) -> Response {
        let (status, code, message) = match self {
            Self::BadRequest(msg) => (StatusCode::BAD_REQUEST, "BAD_REQUEST", msg),
            Self::NotFound(msg) => (StatusCode::NOT_FOUND, "NOT_FOUND", msg),
            Self::DimensionMismatch { expected, actual } => (
                StatusCode::BAD_REQUEST,
                "DIMENSION_MISMATCH",
                format!("Embedding dimension mismatch: expected {expected}, got {actual}"),
            ),
            Self::Storage(msg) => (StatusCode::INTERNAL_SERVER_ERROR, "STORAGE_ERROR", msg),
        };

        let body = ErrorEnvelope {
            error: ErrorBody { code, message },
        };

        (status, Json(body)).into_response()
    }
}
