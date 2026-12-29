#!/usr/bin/env bash
# End-to-end demo script exercising every major API endpoint of rustdemovectordb.
# Start the server first in another terminal: cargo run

set -euo pipefail

BASE_URL="${BASE_URL:-http://127.0.0.1:3000}"

echo "=== 1. Health check ==="
curl -sS "$BASE_URL/health" | python3 -m json.tool

echo
echo "=== 2. Load sample knowledge base (batch upsert) ==="
curl -sS -X POST "$BASE_URL/documents/batch" \
  -H "Content-Type: application/json" \
  -d @examples/sample_knowledge.json | python3 -m json.tool

echo
echo "=== 3. Check an incoming request against policies (/check) ==="
curl -sS -X POST "$BASE_URL/check" \
  -H "Content-Type: application/json" \
  -d '{
    "request": "Can a customer get a refund 20 days after buying?",
    "threshold": 0.20,
    "filter": { "category": "policy" }
  }' | python3 -m json.tool

echo
echo "=== 4. Check an out-of-scope request (/check) ==="
curl -sS -X POST "$BASE_URL/check" \
  -H "Content-Type: application/json" \
  -d '{
    "request": "What is the best recipe for chocolate chip cookies?",
    "threshold": 0.20
  }' | python3 -m json.tool

echo
echo "=== 5. Ask a grounded question with citations + RAG prompt (/ask) ==="
curl -sS -X POST "$BASE_URL/ask" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "How does Rust guarantee memory safety without a garbage collector?",
    "top_k": 2
  }' | python3 -m json.tool

echo
echo "=== 6. Multi-turn chatbot conversation (/chat) ==="
TURN1=$(curl -sS -X POST "$BASE_URL/chat" \
  -H "Content-Type: application/json" \
  -d '{ "message": "Tell me about the Pro plan." }')
echo "$TURN1" | python3 -m json.tool

SESSION_ID=$(echo "$TURN1" | python3 -c "import sys, json; print(json.load(sys.stdin)['session_id'])")

echo
echo "=== 7. Follow-up chatbot turn reusing session_id=$SESSION_ID ==="
curl -sS -X POST "$BASE_URL/chat" \
  -H "Content-Type: application/json" \
  -d "{
    \"session_id\": \"$SESSION_ID\",
    \"message\": \"How much does it cost?\"
  }" | python3 -m json.tool
