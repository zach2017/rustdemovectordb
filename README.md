# rustdemovectordb

A simple, self-contained **Vector Database HTTP server** written in Rust for semantic search, request checking, and Retrieval-Augmented Generation (RAG) Q&A / chatbot workflows — complete with full architecture documentation and a step-by-step guide for new Rust developers.

## What It Does

- **Store & index documents as vectors**: Automatically embeds text locally with zero external API keys (768-dim L2-normalized vectors via sparse signed feature hashing), **or** accepts caller-supplied embeddings from OpenAI, Gemini, Ollama, etc.
- **Automatic document chunking**: Split long manuals, articles, or policies into overlapping UTF-8-safe chunks (`POST /documents/ingest`).
- **Semantic search + metadata filtering**: Rank documents by cosine similarity (`POST /search`) with flexible metadata filters (including array membership for tags).
- **Check incoming requests (`POST /check`)**: Verify prompts, tickets, or user requests against loaded policies, FAQs, or cached knowledge (`matched` / `uncertain` / `unmatched`) before invoking a costly LLM.
- **Answer questions grounded in loaded docs (`POST /ask`)**: Synthesizes concise extractive answers with source citations, refuses safely when no document meets `min_score` (anti-hallucination), and builds a ready-to-send `rag_prompt` for external LLMs.
- **Multi-turn chatbot (`POST /chat`)**: Tracks conversation sessions and resolves short follow-up questions (e.g., *"How much does it cost?"* after *"Tell me about the Pro plan."*).
- **Crash-safe persistence**: Saves the vector store atomically to JSON (`data/vectordb.json`) using temp-file + rename, or runs purely in memory (`DB_PATH=memory`).
- **Single-file interactive Tailwind CSS, JS & SVG client (with Offline Simulation Mode)**: Open `http://127.0.0.1:3000/client` (or `/ui`) — or even open [static/index.html](static/index.html) directly with **no server running**! Everything lives in one file, including embedded static JSON datasets (`<script id="static-seed-json" type="application/json">`), an in-browser VectorDB simulator (auto-activates offline or via the **🧪 Simulation** toggle), full **CRUD**, readable result cards with **`{ } Show Raw Results`** toggles, a live highlighting pipeline SVG + 4 educational SVG flow diagrams, categorized example chat questions, reference links, and 11 middle-school explainer popups using school & grocery store analogies.

---

## Quick Start

### 1. Setup & run the server (with sample knowledge preloaded)

```bash
./scripts/setup.sh               # Verify Rust toolchain, add rustfmt/clippy, fetch crates
./scripts/run.sh --seed          # Start server with examples/sample_knowledge.json loaded
```

Or run Cargo directly:

```bash
SEED_FILE=examples/sample_knowledge.json cargo run
```

You should see:

```text
rustdemovectordb listening on http://127.0.0.1:3000
Interactive playground UI available at http://127.0.0.1:3000/ui
Loaded 8 documents (dim=768, storage=file:data/vectordb.json)
```

> **Tip**: Open [http://127.0.0.1:3000/ui](http://127.0.0.1:3000/ui) in your browser for an interactive playground, or run `./examples/demo.sh` in a second terminal to exercise every API endpoint with `curl`.

### 2. Try it with `curl`

**Load a document:**

```bash
curl -X POST http://127.0.0.1:3000/documents \
  -H "Content-Type: application/json" \
  -d '{
    "id": "policy-refund",
    "title": "Refund Policy",
    "content": "Customers may request a full refund within 30 days of purchase by emailing billing@example.com.",
    "metadata": { "category": "policy", "tags": ["refund", "billing"] }
  }'
```

**Check an incoming request against policies (`/check`):**

```bash
curl -X POST http://127.0.0.1:3000/check \
  -H "Content-Type: application/json" \
  -d '{
    "request": "Can I get a refund 15 days after buying?",
    "threshold": 0.20,
    "filter": { "category": "policy" }
  }'
```

**Ask a question grounded in loaded documents (`/ask`):**

```bash
curl -X POST http://127.0.0.1:3000/ask \
  -H "Content-Type: application/json" \
  -d '{
    "question": "How does Rust guarantee memory safety without a garbage collector?"
  }'
```

**Have a multi-turn chatbot conversation (`/chat`):**

```bash
# Turn 1
curl -X POST http://127.0.0.1:3000/chat \
  -H "Content-Type: application/json" \
  -d '{ "message": "Tell me about the Pro plan." }'

# Turn 2 (pass the session_id returned from Turn 1)
curl -X POST http://127.0.0.1:3000/chat \
  -H "Content-Type: application/json" \
  -d '{ "session_id": "<SESSION_ID>", "message": "How much does it cost?" }'
```

---

## API Overview

| Method & Path | Purpose |
| --- | --- |
| `GET /` | Service info & endpoint directory |
| `GET /ui` / `GET /client` | Single-file Tailwind CSS + JS + SVG lab (CRUD, Search, Check, Ask, Chat, Flow Diagrams, Popups) |
| `GET /docs/{slug}` | Readable local reference docs (`readme`, `how-it-works`, `api-reference`, `rust-guide`) |
| `GET /docs/complete-guide.docx` | Downloadable Microsoft Word Complete Guide & Plain-English Handbook (`.docx`) |
| `GET /health` | Readiness probe with doc count, vector dim, and storage backend |
| `GET /stats` | Category counts, vector memory footprint, active chat sessions |
| `POST /documents` | Create or upsert a single document (auto-embed or custom vector) |
| `PUT /documents/{id}` | Update/replace a document by ID and recalculate its embedding |
| `POST /documents/batch` | Insert/update multiple documents in one atomic disk save |
| `POST /documents/ingest` | Split a long document into overlapping chunks and index each chunk |
| `GET /documents` | Paginated document list (`?category=...&offset=0&limit=50`) |
| `GET /documents/{id}` | Fetch one document (`?include_embedding=true` for raw floats) |
| `DELETE /documents/{id}` | Remove a document by ID |
| `POST /search` | Cosine-similarity vector search with optional metadata filters |
| `POST /check` | Verify/classify an incoming request (`matched` / `uncertain` / `unmatched`) |
| `POST /ask` | Grounded Q&A with source citations + ready-to-send `rag_prompt` |
| `POST /chat` | Multi-turn chatbot with follow-up context resolution |
| `DELETE /chat/{session_id}` | Clear an in-memory chat session |

See [docs/API_REFERENCE.md](docs/API_REFERENCE.md) for complete JSON schemas, error codes, and Python/LLM integration examples.

---

## Configuration (Environment Variables)

| Variable | Default | Description |
| --- | --- | --- |
| `HOST` | `127.0.0.1` | Interface to bind (`0.0.0.0` for containers/LAN) |
| `PORT` | `3000` | TCP port to listen on |
| `DB_PATH` | `data/vectordb.json` | JSON persistence path, or `memory` for ephemeral mode |
| `VECTOR_DIM` | `768` | Embedding vector length (e.g. matches BERT/Gemini/Ollama, or set `1536` for OpenAI `text-embedding-3-small`) |
| `DEFAULT_MIN_SCORE` | `0.12` | Default minimum cosine similarity for `/search`, `/ask`, and `/chat` |
| `CHECK_THRESHOLD` | `0.20` | Default similarity threshold for `matched: true` on `/check` |
| `SEED_FILE` | *(unset)* | Optional JSON file loaded on startup if the database is empty |
| `RUST_LOG` | `rustdemovectordb=info,tower_http=info` | Log verbosity filter (`debug`, `info`, `warn`, `error`) |

---

## Project Layout

```text
rustdemovectordb/
├── Cargo.toml                   # Package metadata and dependencies
├── README.md                    # Project overview and quick start
├── src/
│   ├── main.rs                  # Thin binary entrypoint (logging, config, graceful shutdown)
│   ├── lib.rs                   # Library root exposing reusable modules
│   ├── config.rs                # Environment variable configuration
│   ├── error.rs                 # AppError enum + structured JSON HTTP error mapping
│   ├── models.rs                # Stored Document & API request/response DTOs
│   ├── chunker.rs               # UTF-8-safe overlapping text chunker
│   ├── embedder.rs              # Embedder trait, HashEmbedder, L2 norm & cosine similarity
│   ├── store.rs                 # VectorStore engine, metadata filtering & atomic persistence
│   ├── qa.rs                    # Request checking, extractive Q&A, RAG prompt & chatbot
│   └── api.rs                   # Axum router, AppState (Arc<RwLock<...>>) & HTTP handlers
├── static/
│   └── index.html               # Self-contained single-file HTML/Tailwind/JS/SVG client served at /ui and /client
├── tests/
│   └── api_integration.rs       # End-to-end HTTP integration tests
├── examples/
│   ├── sample_knowledge.json             # Sample policies, pricing, support & Rust docs
│   ├── school_and_grocery_knowledge.json # Middle-school & grocery store example dataset
│   └── demo.sh                           # Runnable curl walkthrough script
├── scripts/
│   ├── setup.sh                 # First-time toolchain check, components & cargo fetch
│   ├── build.sh                 # Debug/release build + optional rustdoc generation
│   ├── test.sh                  # Full suite: fmt, clippy, unit/integration/doc tests
│   └── run.sh                   # Convenience server launcher (--seed, --memory, --port)
└── docs/
    ├── RustDemoVectorDB_Complete_Guide.docx # Full plain-English Microsoft Word handbook
    ├── HOW_IT_WORKS.md                      # Deep dive into vector DB internals, math & RAG patterns
    ├── API_REFERENCE.md                     # Full HTTP API specification & integration recipes
    └── RUST_DEVELOPER_GUIDE.md              # Beginner-friendly Rust handbook using this codebase
```

---

## Documentation

- **[Complete Word Guide (`docs/RustDemoVectorDB_Complete_Guide.docx`)](docs/RustDemoVectorDB_Complete_Guide.docx)** — Formatted Microsoft Word handbook covering VectorDB basics in plain terms, Pros & Cons, Use Cases, Best Practices, Architecture, Full API Reference, and New Rust Developer Guide.
- **[How It Works (`docs/HOW_IT_WORKS.md`)](docs/HOW_IT_WORKS.md)** — Understand vector embeddings, cosine similarity, chunking, request checking, grounded Q&A, multi-turn chat, persistence, and scaling to production.
- **[API Reference (`docs/API_REFERENCE.md`)](docs/API_REFERENCE.md)** — Every endpoint, parameter, response field, error code, and integration snippet.
- **[New Rust Developer Guide (`docs/RUST_DEVELOPER_GUIDE.md`)](docs/RUST_DEVELOPER_GUIDE.md)** — Learn Rust ownership, borrowing, traits, `Result`/`Option`, async `Arc<RwLock<T>>`, testing, and 5 hands-on exercises directly through this repo.

---

## Scripts & Development Commands

```bash
./scripts/setup.sh               # Verify toolchain, rustfmt/clippy, and fetch dependencies
./scripts/build.sh               # Compile debug binary (--release for optimized, --docs for HTML docs)
./scripts/test.sh                # Run fmt, clippy (-D warnings), all tests, rustdoc, and script syntax checks
./scripts/test.sh --quick        # Fast inner loop: unit, integration, and doc tests only
./scripts/run.sh --seed          # Start server with sample knowledge (--memory, --port 8080, --release)
```

Equivalent direct Cargo commands:

```bash
cargo test                       # Run unit tests, doc-tests, and HTTP integration tests
cargo clippy --all-targets       # Run Rust's linter for idiomatic suggestions
cargo fmt --check                # Verify code formatting
cargo doc --no-deps --open       # Generate and view HTML docs from inline /// comments
cargo run --release              # Run optimized release build for maximum search speed
```
# rustdemovectordb
