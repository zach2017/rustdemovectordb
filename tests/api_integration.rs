//! End-to-end HTTP integration tests exercising the full Axum [`Router`]
//! in memory via `tower::ServiceExt::oneshot`.

use std::sync::Arc;

use axum::body::Body;
use axum::http::{Method, Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use tower::ServiceExt;

use rustdemovectordb::api::{AppState, build_router};
use rustdemovectordb::embedder::HashEmbedder;
use rustdemovectordb::store::VectorStore;

/// Helper that builds a fresh in-memory Axum router for each test.
fn test_app(dimensions: usize) -> axum::Router {
    let embedder = Arc::new(HashEmbedder::new(dimensions));
    let store = VectorStore::new(dimensions, None, embedder).expect("in-memory store");
    let state = AppState::new(store, 0.12, 0.20);
    build_router(state)
}

async fn send_json(
    app: &axum::Router,
    method: Method,
    uri: &str,
    payload: Option<Value>,
) -> (StatusCode, Value) {
    let mut builder = Request::builder().method(method).uri(uri);
    let body = match payload {
        Some(json_val) => {
            builder = builder.header("content-type", "application/json");
            Body::from(json_val.to_string())
        }
        None => Body::empty(),
    };

    let response = app
        .clone()
        .oneshot(builder.body(body).unwrap())
        .await
        .unwrap();

    let status = response.status();
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    let parsed: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    (status, parsed)
}

#[tokio::test]
async fn health_stats_and_ui_endpoints() {
    let app = test_app(384);

    let (status, health) = send_json(&app, Method::GET, "/health", None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(health["status"], "ok");
    assert_eq!(health["document_count"], 0);
    assert_eq!(health["dimensions"], 384);

    let (status, stats) = send_json(&app, Method::GET, "/stats", None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(stats["vector_memory_bytes"], 0);

    let ui_res = app
        .clone()
        .oneshot(Request::builder().uri("/ui").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(ui_res.status(), StatusCode::OK);
    let html_bytes = ui_res.into_body().collect().await.unwrap().to_bytes();
    let html = String::from_utf8(html_bytes.to_vec()).unwrap();
    assert!(html.contains("rustdemovectordb"));
    assert!(html.contains("cdn.tailwindcss.com"));
    assert!(html.contains("client.js"));

    let client_res = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/client")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(client_res.status(), StatusCode::OK);

    let js_res = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/client.js")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(js_res.status(), StatusCode::OK);
    assert!(
        js_res
            .headers()
            .get("content-type")
            .unwrap()
            .to_str()
            .unwrap()
            .contains("javascript")
    );
    let js_bytes = js_res.into_body().collect().await.unwrap().to_bytes();
    let js = String::from_utf8(js_bytes.to_vec()).unwrap();
    assert!(js.contains("EXPLAINERS"));
    assert!(js.contains("SCHOOL_GROCERY_DOCS"));

    for slug in ["readme", "how-it-works", "api-reference", "rust-guide"] {
        let doc_res = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri(format!("/docs/{slug}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(
            doc_res.status(),
            StatusCode::OK,
            "expected /docs/{slug} 200"
        );
    }

    let (status, doc_missing) = send_json(&app, Method::GET, "/docs/nonexistent", None).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(doc_missing["error"]["code"], "NOT_FOUND");
}

#[tokio::test]
async fn document_crud_and_custom_embedding_validation() {
    let app = test_app(4);

    // 1. Create document with caller-supplied 4D vector (like an external LLM embedder).
    let (status, created) = send_json(
        &app,
        Method::POST,
        "/documents",
        Some(json!({
            "id": "custom-vec-1",
            "title": "External Embedding Doc",
            "content": "Custom vectors allow plugging in OpenAI, Gemini, or Ollama embeddings.",
            "metadata": { "category": "engineering" },
            "embedding": [3.0, 4.0, 0.0, 0.0]
        })),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(created["updated"], false);
    assert_eq!(created["document"]["id"], "custom-vec-1");

    // 2. Fetch full document with normalized embedding (`[3,4,0,0]` -> `[0.6,0.8,0,0]`).
    let (status, full_doc) = send_json(
        &app,
        Method::GET,
        "/documents/custom-vec-1?include_embedding=true",
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let emb = full_doc["embedding"].as_array().unwrap();
    assert_eq!(emb.len(), 4);
    assert!((emb[0].as_f64().unwrap() - 0.6).abs() < 1e-5);
    assert!((emb[1].as_f64().unwrap() - 0.8).abs() < 1e-5);

    // 3. Upserting same ID returns 200 OK with `updated: true`.
    let (status, updated) = send_json(
        &app,
        Method::POST,
        "/documents",
        Some(json!({
            "id": "custom-vec-1",
            "content": "Updated content.",
            "embedding": [1.0, 0.0, 0.0, 0.0]
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(updated["updated"], true);

    // 4. Wrong embedding dimension returns 400 DIMENSION_MISMATCH.
    let (status, err) = send_json(
        &app,
        Method::POST,
        "/documents",
        Some(json!({
            "content": "Bad vector length",
            "embedding": [1.0, 2.0]
        })),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(err["error"]["code"], "DIMENSION_MISMATCH");

    // 5. Search by raw embedding vector.
    let (status, search_res) = send_json(
        &app,
        Method::POST,
        "/search",
        Some(json!({
            "embedding": [1.0, 0.0, 0.0, 0.0],
            "top_k": 1
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(search_res["hits"][0]["document"]["id"], "custom-vec-1");
    assert_eq!(search_res["hits"][0]["score"], 1.0);

    // 6. Delete and confirm 404 afterwards.
    let (status, del) = send_json(&app, Method::DELETE, "/documents/custom-vec-1", None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(del["deleted"], true);

    let (status, missing) = send_json(&app, Method::GET, "/documents/custom-vec-1", None).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(missing["error"]["code"], "NOT_FOUND");
}

#[tokio::test]
async fn ingest_chunks_long_document_and_answers_question() {
    let app = test_app(384);

    let long_doc = "Section 1: Onboarding. New employees receive their laptop and badge on day one from IT support.\n\n\
        Section 2: Vacation Policy. Full-time employees accrue 20 days of paid time off per year, and up to 5 unused days carry over into the next calendar year.\n\n\
        Section 3: Deployment Rules. Production releases require two code review approvals and passing CI checks before merging into main.";

    let (status, ingest) = send_json(
        &app,
        Method::POST,
        "/documents/ingest",
        Some(json!({
            "id_prefix": "handbook",
            "title": "Employee Handbook",
            "content": long_doc,
            "metadata": { "category": "hr" },
            "chunk_size": 160,
            "chunk_overlap": 30
        })),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert!(ingest["chunks_created"].as_u64().unwrap() >= 2);

    let (status, ask) = send_json(
        &app,
        Method::POST,
        "/ask",
        Some(json!({
            "question": "How many days of paid vacation do employees accrue per year?",
            "filter": { "category": "hr" }
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(ask["grounded"], true);
    assert!(ask["answer"].as_str().unwrap().contains("20 days"));
    assert!(
        ask["rag_prompt"]
            .as_str()
            .unwrap()
            .contains("Employee Handbook")
    );
}

#[tokio::test]
async fn check_ask_and_chat_end_to_end() {
    let app = test_app(384);

    // Seed knowledge via batch endpoint.
    let (status, batch) = send_json(
        &app,
        Method::POST,
        "/documents/batch",
        Some(json!({
            "documents": [
                {
                    "id": "policy-refund",
                    "title": "Refund Policy",
                    "content": "Customers may request a full refund within 30 days of purchase by emailing billing@example.com.",
                    "metadata": { "category": "policy", "tags": ["refund", "billing"] }
                },
                {
                    "id": "plan-pro",
                    "title": "Pro Plan Pricing",
                    "content": "The Pro plan costs $29 per month per seat and includes SAML SSO and 4-hour priority email support.",
                    "metadata": { "category": "billing", "tags": ["pricing", "pro"] }
                }
            ]
        })),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(batch["inserted"], 2);

    // Check matching policy request.
    let (status, check_hit) = send_json(
        &app,
        Method::POST,
        "/check",
        Some(json!({
            "request": "Can I get a refund within 30 days of purchase?",
            "threshold": 0.22,
            "filter": { "category": "policy" }
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(check_hit["matched"], true);
    assert_eq!(check_hit["status"], "matched");
    assert_eq!(check_hit["matches"][0]["document"]["id"], "policy-refund");

    // Check completely unrelated request -> unmatched.
    let (status, check_miss) = send_json(
        &app,
        Method::POST,
        "/check",
        Some(json!({
            "request": "How do I tune a classical acoustic guitar?",
            "threshold": 0.22
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(check_miss["matched"], false);
    assert_eq!(check_miss["status"], "unmatched");

    // Ask out-of-scope question -> safe ungrounded fallback.
    let (status, unknown_ask) = send_json(
        &app,
        Method::POST,
        "/ask",
        Some(json!({
            "question": "Who won the 1998 FIFA World Cup?"
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(unknown_ask["grounded"], false);
    assert_eq!(unknown_ask["confidence"], "none");

    // Multi-turn chatbot conversation.
    let (status, turn1) = send_json(
        &app,
        Method::POST,
        "/chat",
        Some(json!({ "message": "Tell me about the Pro plan." })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(turn1["grounded"], true);
    let session_id = turn1["session_id"].as_str().unwrap().to_string();

    let (status, turn2) = send_json(
        &app,
        Method::POST,
        "/chat",
        Some(json!({
            "session_id": session_id,
            "message": "How much does it cost?"
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(turn2["grounded"], true);
    assert!(turn2["reply"].as_str().unwrap().contains("$29"));
    assert_eq!(turn2["history_length"], 4);

    // Clear session.
    let (status, cleared) = send_json(
        &app,
        Method::DELETE,
        &format!("/chat/{}", turn2["session_id"].as_str().unwrap()),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(cleared["deleted"], true);
}

#[tokio::test]
async fn sample_knowledge_seed_file_loads_and_answers_demo_queries() {
    let embedder = Arc::new(HashEmbedder::new(768));
    let mut store = VectorStore::new(768, None, embedder).expect("in-memory store");
    let loaded = store
        .load_seed_file(std::path::Path::new("examples/sample_knowledge.json"))
        .expect("sample_knowledge.json should load cleanly");
    assert_eq!(loaded.inserted, 8);

    let app = build_router(AppState::new(store, 0.12, 0.20));

    let (status, policy_check) = send_json(
        &app,
        Method::POST,
        "/check",
        Some(json!({
            "request": "Can a customer get a refund 20 days after buying?",
            "threshold": 0.20,
            "filter": { "category": "policy" }
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert!(
        policy_check["matched"].as_bool().unwrap(),
        "expected policy_check matched=true, got: {policy_check}"
    );
    assert_eq!(
        policy_check["matches"][0]["document"]["id"],
        "policy-refund"
    );

    let (status, cookie_check) = send_json(
        &app,
        Method::POST,
        "/check",
        Some(json!({
            "request": "What is the best recipe for chocolate chip cookies?",
            "threshold": 0.20
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert!(
        !cookie_check["matched"].as_bool().unwrap(),
        "expected cookie_check matched=false, got: {cookie_check}"
    );
    assert_eq!(
        cookie_check["status"], "unmatched",
        "expected cookie_check unmatched, got: {cookie_check}"
    );

    let (status, rust_ask) = send_json(
        &app,
        Method::POST,
        "/ask",
        Some(json!({
            "question": "How does Rust guarantee memory safety without a garbage collector?",
            "top_k": 2
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(rust_ask["grounded"], true);
    assert!(rust_ask["answer"].as_str().unwrap().contains("ownership"));
    assert_eq!(rust_ask["sources"][0]["id"], "eng-rust-ownership");
}

#[tokio::test]
async fn school_and_grocery_dataset_supports_put_update_check_ask_and_chat() {
    let embedder = Arc::new(HashEmbedder::new(768));
    let mut store = VectorStore::new(768, None, embedder).expect("in-memory store");
    let loaded = store
        .load_seed_file(std::path::Path::new(
            "examples/school_and_grocery_knowledge.json",
        ))
        .expect("school_and_grocery_knowledge.json should load cleanly");
    assert_eq!(loaded.inserted, 8);

    let app = build_router(AppState::new(store, 0.12, 0.20));

    // 1. Update via RESTful PUT /documents/{id}
    let (status, put_res) = send_json(
        &app,
        Method::PUT,
        "/documents/school-cafeteria",
        Some(json!({
            "title": "Middle School Cafeteria Menu and Lunch Prices",
            "content": "Hot school lunch costs $4.00 and includes pizza on Mondays, tacos on Tuesdays, and milk or fruit.",
            "metadata": { "category": "school", "tags": ["lunch", "cafeteria", "prices"] }
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(put_res["updated"], true);
    assert_eq!(put_res["document"]["id"], "school-cafeteria");

    // 2. Ask verifies the updated price ($4.00) is indexed
    let (status, lunch_ask) = send_json(
        &app,
        Method::POST,
        "/ask",
        Some(json!({
            "question": "How much does hot school lunch cost?",
            "filter": { "category": "school" }
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(lunch_ask["grounded"], true);
    assert!(lunch_ask["answer"].as_str().unwrap().contains("$4.00"));

    // 3. Check grocery return policy
    let (status, grocery_check) = send_json(
        &app,
        Method::POST,
        "/check",
        Some(json!({
            "request": "Can I return spoiled fruit without a paper receipt?",
            "threshold": 0.20,
            "filter": { "category": "grocery" }
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert!(
        grocery_check["matched"].as_bool().unwrap(),
        "expected grocery return match, got: {grocery_check}"
    );
    assert_eq!(
        grocery_check["matches"][0]["document"]["id"],
        "grocery-returns"
    );

    // 4. Multi-turn chat follow-up on field trip cost
    let (status, turn1) = send_json(
        &app,
        Method::POST,
        "/chat",
        Some(json!({ "message": "Tell me about the Science Museum field trip." })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(turn1["grounded"], true);

    let (status, turn2) = send_json(
        &app,
        Method::POST,
        "/chat",
        Some(json!({
            "session_id": turn1["session_id"].as_str().unwrap(),
            "message": "How much does it cost?"
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(turn2["grounded"], true);
    assert!(
        turn2["reply"].as_str().unwrap().contains("$12"),
        "expected turn2 reply to include $12, got: {turn2}"
    );
}
