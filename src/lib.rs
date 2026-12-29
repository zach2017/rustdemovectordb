//! # rustdemovectordb
//!
//! A simple, well-documented **Vector Database HTTP server** written in Rust
//! for semantic search, request checking, and Retrieval-Augmented Generation
//! (RAG) Q&A / chatbot workflows.
//!
//! ## Architecture at a Glance
//!
//! - [`embedder`] — Converts text into L2-normalized `Vec<f32>` vectors (using
//!   a zero-dependency deterministic [`embedder::HashEmbedder`], or caller-supplied
//!   LLM embeddings) and computes cosine similarity.
//! - [`chunker`] — Splits long documents into overlapping, UTF-8-safe chunks.
//! - [`store`] — Thread-safe in-memory [`store::VectorStore`] with metadata
//!   filtering and atomic JSON disk persistence.
//! - [`qa`] — High-level AI workflows: request checking (`/check`), grounded
//!   extractive Q&A + RAG prompt generation (`/ask`), and multi-turn chatbot
//!   sessions (`/chat`).
//! - [`api`] — Clean Axum HTTP router and handlers plus an interactive web UI
//!   at `/ui`.
//! - [`config`] & [`error`] — Environment configuration and structured JSON
//!   error handling.

pub mod api;
pub mod chunker;
pub mod config;
pub mod embedder;
pub mod error;
pub mod models;
pub mod qa;
pub mod store;
