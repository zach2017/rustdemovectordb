/*
 * rustdemovectordb — Interactive JavaScript Client & Explainer Engine
 *
 * Uses plain browser `fetch()` (no build step required!) to exercise full CRUD
 * (Create, Read, Update, Delete), Semantic Vector Search, Request Checking,
 * Grounded Q&A, and Multi-Turn Chat, while narrating every step in plain
 * middle-school language with school and grocery store analogies.
 */

'use strict';

// ============================================================================
// 1. STATE & CONFIGURATION
// ============================================================================

let activeChatSessionId = null;
let rawBlockCounter = 0;

function defaultApiBase() {
  if (window.location.protocol === 'http:' || window.location.protocol === 'https:') {
    return window.location.origin;
  }
  return 'http://127.0.0.1:3000';
}

function getApiBase() {
  const input = document.getElementById('apiBaseInput');
  const val = (input ? input.value : '').trim().replace(/\/+$/, '');
  return val || defaultApiBase();
}

// ============================================================================
// 2. MIDDLE-SCHOOL POPUP EXPLANATIONS (SCHOOL & GROCERY STORE ANALOGIES)
// ============================================================================

const EXPLAINERS = {
  vectordb: {
    emoji: '🧠',
    title: 'What is a Vector Database?',
    summary:
      'A regular database only finds exact words (like CTRL+F). A Vector Database groups ideas by MEANING using number coordinates, so it can find helpful answers even when you phrase your question differently!',
    school:
      'Imagine your school library! Instead of only sorting books alphabetically by title, a VectorDB puts all Volcano books near Earthquake books, and Algebra homework sheets near Geometry guides — so asking about "lava" leads you right to the volcano shelf.',
    grocery:
      'Walk into FreshMart Grocery Store: milk, yogurt, and butter are all right next to each other in Aisle 8 (Dairy), while apples and bananas sit together in Aisle 1 (Produce). A VectorDB is like a super-smart store map that knows which aisle fits your shopping list!',
    rust:
      'Our Rust VectorStore (src/store.rs) stores each document alongside a 768-number vector in memory and saves a crash-safe copy to data/vectordb.json whenever you add, update, or delete something.',
    refs: [
      { label: 'How This VectorDB Works (Local Doc)', href: '/docs/how-it-works' },
      { label: 'Vector Database (Wikipedia)', href: 'https://en.wikipedia.org/wiki/Vector_database', external: true }
    ]
  },
  embeddings: {
    emoji: '📍',
    title: 'What is an Embedding (Vector)?',
    summary:
      'An embedding is a secret GPS address made of numbers (like 768 small decimals between -1 and 1) that describes what a sentence is talking about. Sentences on similar topics end up at nearby addresses!',
    school:
      'Think of rating a school handout on a few scales: [Math: 9, History: 0, Homework: 8, Sports: 0]. Ms. Rivera\'s Math Homework Policy and a student asking "When is math homework due?" both get high Math and Homework numbers!',
    grocery:
      'Imagine giving every grocery item a 3-number score: [Cold, Sweet, Breakfast]. Cereal might be [0, 7, 10], Pancakes [0, 8, 9], and Milk [9, 2, 7] — while Laundry Soap is [0, 0, 0]. Items with similar scores live close together!',
    rust:
      'src/embedder.rs breaks text into words, stems ("books" -> "book"), 2-word phrases, and 4-letter chunks, hashes them into 768 slots, and scales the vector length to 1.0 (L2 normalization). You can also send your own embeddings from Gemini, OpenAI, or Ollama!',
    refs: [
      { label: 'How Embeddings Work (Local Doc)', href: '/docs/how-it-works' },
      { label: 'Word Embedding (Wikipedia)', href: 'https://en.wikipedia.org/wiki/Word_embedding', external: true }
    ]
  },
  cosine: {
    emoji: '📐',
    title: 'What is Cosine Similarity (Match Score)?',
    summary:
      'Cosine similarity measures how closely two arrows point in the SAME direction. 1.00 (100%) means identical direction, 0.35+ is a strong match, and 0.00 (0%) means totally unrelated!',
    school:
      'If you and your friend both walk straight north toward the Cafeteria, the angle between your paths is 0 degrees (score = 1.00, perfect match!). If you walk to the Cafeteria and your friend walks sideways to the Gym, the angle is 90 degrees (score = 0.00).',
    grocery:
      'Suppose your shopping list arrow points toward "Breakfast & Dairy". Aisle 8 (Milk & Yogurt) points in almost the same direction (high score!), while Aisle 12 (Dog Food & Paper Towels) points in a completely different direction (score near 0.00).',
    rust:
      'Because every vector in src/store.rs is already scaled to length 1.0, cosine_similarity() just multiplies matching slots and adds them up — super fast in Rust!',
    refs: [
      { label: 'Cosine Similarity Math (Wikipedia)', href: 'https://en.wikipedia.org/wiki/Cosine_similarity', external: true },
      { label: 'Similarity Math in Rust (Local Doc)', href: '/docs/how-it-works' }
    ]
  },
  crud: {
    emoji: '🛠️',
    title: 'What is CRUD? (Create, Read, Update, Delete)',
    summary:
      'CRUD stands for the 4 basic actions every database supports: Create (add new info), Read (look up info), Update (change info), and Delete (remove info).',
    school:
      'Think about your school locker or binder: CREATE = put your new Science worksheet in; READ = open it before the quiz; UPDATE = erase a wrong answer and fix it; DELETE = recycle old flyers at the end of the semester.',
    grocery:
      'Think about a grocery store manager updating shelf signs: CREATE = add a new "Organic Apples $2.99" sign; READ = check the price; UPDATE = change the sign to "$1.99 On Sale!"; DELETE = remove the sign when seasonal pumpkins sell out.',
    rust:
      'In src/api.rs: POST /documents Creates, GET /documents and GET /documents/{id} Read, PUT /documents/{id} Updates (and recalculates the vector!), and DELETE /documents/{id} Deletes.',
    refs: [
      { label: 'API Reference (Local Doc)', href: '/docs/api-reference' },
      { label: 'MDN: HTTP Request Methods', href: 'https://developer.mozilla.org/en-US/docs/Web/HTTP/Methods', external: true }
    ]
  },
  chunking: {
    emoji: '✂️',
    title: 'What is Document Chunking?',
    summary:
      'Chunking cuts a long page or handbook into smaller overlapping pieces before saving them, so each piece stays focused on ONE topic instead of blurring 20 topics together.',
    school:
      'If a teacher asks "What is the rule for fire drills?", handing them a 100-page School Handbook is messy. Photocopying just the 1 paragraph about fire drills (plus 2 overlapping lines before and after) makes it way easier to find the exact answer!',
    grocery:
      'Instead of printing the entire store\'s 20,000 products on one giant poster at the front door, FreshMart puts a small, clear sign above EACH aisle so shoppers spot "Pasta & Sauces" instantly.',
    rust:
      'POST /documents/ingest calls src/chunker.rs::chunk_text(), which slices along paragraph or sentence endings (never cutting a word or emoji in half!) and labels chunks #chunk-0, #chunk-1, etc.',
    refs: [
      { label: 'Chunking Architecture (Local Doc)', href: '/docs/how-it-works' },
      { label: 'API: POST /documents/ingest', href: '/docs/api-reference' }
    ]
  },
  check: {
    emoji: '✅',
    title: 'How Does "Check Request" (POST /check) Work?',
    summary:
      'Check Request tests whether a new question already matches something in your database above a chosen threshold — giving a fast Green (Matched), Yellow (Uncertain), or Red (Unmatched) verdict.',
    school:
      'Before raising your hand to interrupt the principal, you check the hallway FAQ board: "Is the bus schedule already posted?" Green = answer is right there! Yellow = close, better double-check! Red = not posted, ask an adult!',
    grocery:
      'At FreshMart, a shopper taps the self-service kiosk: "Can I return spoiled strawberries?" The kiosk checks store policies right away. If it matches (Green), it answers instantly without making you wait in line at Customer Service!',
    rust:
      'qa::check_request() in src/qa.rs compares best_score against your threshold: >= threshold is "matched", near threshold is "uncertain", and low scores are "unmatched" — great for AI guardrails and saving LLM costs.',
    refs: [
      { label: 'Request Checking Pattern (Local Doc)', href: '/docs/how-it-works' },
      { label: 'API: POST /check', href: '/docs/api-reference' }
    ]
  },
  ask: {
    emoji: '📖',
    title: 'How Does Grounded Q&A / RAG (POST /ask) Work?',
    summary:
      'RAG stands for Retrieval-Augmented Generation. Instead of guessing from memory (which causes AI "hallucinations"), the server searches your database first, grabs the best sentences, cites its sources, and refuses to guess if nothing matches!',
    school:
      'It is just like an OPEN-BOOK QUIZ! A student taking a closed-book quiz might make up a date. On an open-book quiz, you flip to Page 42, read the exact sentence about the field trip fee ($12), and write "(Source: Field Trip Guide)" next to your answer.',
    grocery:
      'Imagine asking a brand-new grocery cashier when the pharmacy closes. Instead of guessing "maybe 9 PM?", they look at the official FreshMart Hours sheet behind the counter and read "9:00 AM to 7:00 PM Monday–Saturday."',
    rust:
      'qa::answer_question() in src/qa.rs ranks every sentence inside the top matching documents, returns a grounded answer + citations, AND generates a ready-to-send `rag_prompt` you can hand to Gemini, OpenAI, or Ollama.',
    refs: [
      { label: 'Grounded Q&A & Anti-Hallucination', href: '/docs/how-it-works' },
      { label: 'Retrieval-Augmented Generation (Wikipedia)', href: 'https://en.wikipedia.org/wiki/Retrieval-augmented_generation', external: true }
    ]
  },
  chat: {
    emoji: '🤖',
    title: 'How Does Multi-Turn Chat (POST /chat) Remember Follow-Ups?',
    summary:
      'In real conversations, people say short follow-ups like "How much does it cost?" without repeating the topic. Our chatbot remembers your session and combines your follow-up with your previous question before searching!',
    school:
      'Turn 1 to your teacher: "Tell me about the Science Museum field trip." Turn 2: "How much does it cost?" Your teacher knows "it" means the field trip, so they answer "$12 bus fee" — not the price of cafeteria pizza!',
    grocery:
      'Turn 1 to a store clerk: "Where is curbside pickup?" Turn 2: "Is it free?" The clerk connects "it" to curbside pickup and tells you it\'s free on orders over $35.',
    rust:
      'qa::resolve_followup_query() in src/qa.rs inspects short messages or pronouns ("it", "they", "that", "more") and merges the previous user turn into an `effective_query` shown right in the response!',
    refs: [
      { label: 'Multi-Turn Chat Internals (Local Doc)', href: '/docs/how-it-works' },
      { label: 'API: POST /chat', href: '/docs/api-reference' }
    ]
  },
  metadata: {
    emoji: '🏷️',
    title: 'What are Metadata Filters?',
    summary:
      'Metadata is extra structured info attached to a document — like category ("school" or "grocery"), location, or tags (["milk", "dairy"]). Filters narrow the search BEFORE comparing vectors.',
    school:
      'Imagine color-coding your folders: Blue = Math, Green = Science, Yellow = Field Trips. If you filter by "Blue", you only look inside your Math folder instead of searching your whole backpack!',
    grocery:
      'On a grocery app, tapping the "Dairy" aisle filter or "Coupons" tag instantly hides pet food and hardware so you ONLY search dairy items.',
    rust:
      'store::matches_metadata_filter() in src/store.rs checks exact fields (case-insensitive for strings) AND supports checking if a tag exists inside a JSON array like `"tags": ["milk", "yogurt"]`.',
    refs: [
      { label: 'Metadata Filtering Rules (Local Doc)', href: '/docs/api-reference' }
    ]
  },
  raw_json: {
    emoji: '📦',
    title: 'What is Raw JSON & a REST API?',
    summary:
      'A REST API is like a menu of actions a server understands (GET, POST, PUT, DELETE). JSON is the neat, structured text format used to pass data back and forth — like labeled boxes!',
    school:
      'A school permission slip has neat labeled blanks — Student: "Maya", Fee: 12, Signed: true. JSON looks almost identical: {"student": "Maya", "fee": 12, "signed": true}. Because every box is labeled, both JavaScript and Rust understand it instantly.',
    grocery:
      'A grocery receipt lists structured items: name, price, aisle, and total. Clicking "{ } Show Raw Results" lets you peek at the exact JSON "receipt" our Rust server handed back to your browser!',
    rust:
      'In src/models.rs, Rust uses the `serde` crate (`#[derive(Serialize, Deserialize)]`) to automatically convert between JSON text and safe Rust structs at compile time.',
    refs: [
      { label: 'New Rust Developer Guide (Local Doc)', href: '/docs/rust-guide' },
      { label: 'MDN: Working with JSON', href: 'https://developer.mozilla.org/en-US/docs/Learn_web_development/Core/Scripting/JSON', external: true },
      { label: 'MDN: Using Fetch API', href: 'https://developer.mozilla.org/en-US/docs/Web/API/Fetch_API/Using_Fetch', external: true }
    ]
  }
};

// ============================================================================
// 3. DEMO DATASETS (SCHOOL & GROCERY STORE + TECH/POLICY)
// ============================================================================

const SCHOOL_GROCERY_DOCS = [
  {
    id: 'school-homework',
    title: "Ms. Rivera's Math Homework Policy",
    content:
      'Math homework is due at the start of homeroom each morning. Always show your step-by-step work for full credit. Late homework turned in within 2 school days earns up to 80% credit, and extra-credit Friday puzzles can add 5 bonus points. Ms. Rivera holds extra help hours every Tuesday and Thursday after school in Room 204.',
    metadata: { category: 'school', location: 'Room 204', tags: ['homework', 'math', 'late-work', 'extra-credit'] }
  },
  {
    id: 'school-cafeteria',
    title: 'Middle School Cafeteria Menu and Lunch Prices',
    content:
      'Hot school lunch costs $3.50 and includes a main dish, fruit, vegetable, and milk or water. Weekly favorites are Pizza Monday, Taco Tuesday, Pasta Wednesday, Grilled Cheese Thursday, and Popcorn Chicken Friday. A nut-free table is always reserved near the north windows, and parents can reload student lunch accounts online.',
    metadata: { category: 'school', location: 'Cafeteria', tags: ['lunch', 'cafeteria', 'prices', 'food', 'allergies'] }
  },
  {
    id: 'school-library',
    title: 'Oakwood Middle School Library Borrowing Rules',
    content:
      'Students may borrow up to 3 library books at a time for 14 days and renew each book once unless another student is on the waitlist. The school library does not charge money for late fines, but overdue books must be returned before checking out new ones. Quiet study tables are open from 7:30 AM to 4:00 PM.',
    metadata: { category: 'school', location: 'Library', tags: ['library', 'books', 'borrowing', 'overdue', 'hours'] }
  },
  {
    id: 'school-fieldtrip',
    title: 'Science Museum Field Trip Guide',
    content:
      'The 7th-grade Science Museum field trip is next Friday. The field trip costs $12 for the bus fee, and students must hand in a signed permission slip by Thursday afternoon. School buses depart at 8:15 AM sharp from the main flagpole and return at 2:45 PM. Bring a labeled sack lunch, a water bottle, and comfortable sneakers for walking.',
    metadata: { category: 'school', location: 'Main Flagpole', tags: ['field-trip', 'science', 'bus', 'permission', 'cost'] }
  },
  {
    id: 'grocery-aisles',
    title: 'FreshMart Grocery Store Aisle Directory',
    content:
      'FreshMart organizes groceries into easy-to-find aisles: Aisle 1 has Fresh Produce (apples, bananas, carrots, and spinach), Aisle 3 has Breakfast and Cereal (oatmeal, cereal boxes, and pancake mix), Aisle 5 has Pasta and Tomato Sauce, Aisle 8 has Dairy and Eggs (milk, yogurt, butter, and cheddar cheese), and the Back Wall Bakery sells fresh sourdough bread and birthday cakes.',
    metadata: { category: 'grocery', store: 'FreshMart', tags: ['aisles', 'milk', 'yogurt', 'cereal', 'produce', 'bakery'] }
  },
  {
    id: 'grocery-coupons',
    title: 'FreshMart Weekly Deals, Coupons, and Rewards',
    content:
      'FreshMart Rewards members save 10% on all fresh produce every Wednesday just by scanning their phone number at checkout. Digital coupons can be clipped in the FreshMart app and stack with store sales. Buy-one-get-one-free cereal deals apply automatically at the register without needing a paper coupon.',
    metadata: { category: 'grocery', store: 'FreshMart', tags: ['coupons', 'discounts', 'rewards', 'produce', 'cereal'] }
  },
  {
    id: 'grocery-returns',
    title: 'FreshMart Return and Freshness Guarantee',
    content:
      'Customers can return unopened grocery items with a receipt within 14 days for a full refund or exchange at the Customer Service Desk. Under the Freshness Guarantee, spoiled fruit, vegetables, or dairy products are replaced for free even without a paper receipt if the purchase was linked to your Rewards account.',
    metadata: { category: 'grocery', store: 'FreshMart', tags: ['returns', 'refund', 'receipt', 'freshness', 'produce'] }
  },
  {
    id: 'grocery-hours',
    title: 'FreshMart Store Hours and Curbside Pickup',
    content:
      'FreshMart Grocery Store is open every day from 7:00 AM to 10:00 PM. Curbside grocery pickup is free on orders over $35 (otherwise a $4.95 fee) and orders are usually packed and ready in 2 hours. The in-store pharmacy is open Monday through Saturday from 9:00 AM to 7:00 PM.',
    metadata: { category: 'grocery', store: 'FreshMart', tags: ['hours', 'pickup', 'curbside', 'delivery', 'pharmacy'] }
  }
];

const TECH_POLICY_DOCS = [
  {
    id: 'policy-refund',
    title: 'Customer Refund Policy',
    content:
      'Customers may request a full refund within 30 days of purchase by emailing billing@example.com with their order number. Refunds are processed back to the original payment method within 5 business days.',
    metadata: { category: 'policy', tags: ['refund', 'billing', 'returns'] }
  },
  {
    id: 'plan-pro',
    title: 'Pro Plan Pricing and Features',
    content:
      'The Pro plan costs $29 per month per user when billed monthly, or $290 per year. It includes unlimited vector collections, SSO login via SAML 2.0, automated daily backups, and priority email support with a 4-hour response SLA.',
    metadata: { category: 'billing', tags: ['pricing', 'pro', 'sso', 'sla'] }
  },
  {
    id: 'eng-rust-ownership',
    title: 'Rust Ownership, Borrowing, and Memory Safety',
    content:
      'Rust guarantees memory safety at compile time without a garbage collector using ownership, borrowing, and lifetimes. Every value has one owner, and references prevent data races.',
    metadata: { category: 'engineering', tags: ['rust', 'memory-safety', 'ownership'] }
  },
  {
    id: 'eng-rag-architecture',
    title: 'How Vector Databases Power RAG Chatbots',
    content:
      'Retrieval-Augmented Generation (RAG) embeds a user question into a vector, retrieves the closest matching document chunks via cosine similarity, and passes those verified excerpts to an LLM to prevent hallucinations.',
    metadata: { category: 'engineering', tags: ['rag', 'llm', 'chatbot', 'vectordb'] }
  },
  {
    id: 'policy-security-keys',
    title: 'API Key Rotation and Secrets Policy',
    content:
      'Production API keys must be rotated at least every 90 days and stored in a secret manager or environment variables. Never commit API keys or customer PII to git repositories.',
    metadata: { category: 'policy', tags: ['security', 'api-keys', 'rotation'] }
  }
];

// ============================================================================
// 4. CORE API HELPER + LIVE "WHAT JUST HAPPENED?" NARRATION
// ============================================================================

async function apiCall(method, path, payload, storyBuilder) {
  const url = getApiBase() + path;
  const started = performance.now();

  const options = {
    method,
    headers: {}
  };
  if (payload !== undefined && payload !== null) {
    options.headers['Content-Type'] = 'application/json';
    options.body = JSON.stringify(payload);
  }

  let status = 0;
  let ok = false;
  let data = null;

  try {
    const res = await fetch(url, options);
    status = res.status;
    ok = res.ok;
    const text = await res.text();
    try {
      data = text ? JSON.parse(text) : {};
    } catch {
      data = { raw_text: text };
    }
  } catch (err) {
    data = {
      error: {
        code: 'NETWORK_ERROR',
        message: `Could not reach ${url}. Is the Rust server running? (${err.message})`
      }
    };
  }

  const elapsedMs = Math.max(1, Math.round(performance.now() - started));

  updateLiveStory({
    method,
    path,
    status,
    ok,
    elapsedMs,
    requestPayload: payload,
    responseData: data,
    storyHtml: storyBuilder ? storyBuilder({ ok, status, data, payload }) : ''
  });

  return { ok, status, data, elapsedMs };
}

function updateLiveStory({ method, path, status, ok, elapsedMs, requestPayload, responseData, storyHtml }) {
  const methodColors = {
    GET: 'bg-sky-100 text-sky-800',
    POST: 'bg-emerald-100 text-emerald-800',
    PUT: 'bg-amber-100 text-amber-800',
    DELETE: 'bg-rose-100 text-rose-800'
  };

  const methodBadge = document.getElementById('traceMethodBadge');
  methodBadge.className = `px-2 py-0.5 rounded-md text-xs font-mono font-bold ${methodColors[method] || 'bg-slate-200 text-slate-800'}`;
  methodBadge.textContent = `${method} ${path}`;

  const statusBadge = document.getElementById('traceStatusBadge');
  statusBadge.className = ok
    ? 'px-2 py-0.5 rounded-md text-xs font-mono font-bold bg-emerald-100 text-emerald-800 border border-emerald-200'
    : 'px-2 py-0.5 rounded-md text-xs font-mono font-bold bg-rose-100 text-rose-800 border border-rose-200';
  statusBadge.textContent = status ? `HTTP ${status}` : 'OFFLINE';

  document.getElementById('traceLatency').textContent = `${elapsedMs} ms`;

  const storyEl = document.getElementById('storyContent');
  if (!ok) {
    const errMsg = responseData?.error?.message || 'The server returned an error.';
    storyEl.innerHTML = `
      <div class="p-3 rounded-xl bg-rose-50 border border-rose-200 text-rose-900 text-xs sm:text-sm">
        <strong>Oops — Request Failed:</strong> ${escapeHtml(errMsg)}
        <div class="text-xs text-rose-700 mt-1">Make sure the Rust server is running (<code>./scripts/run.sh --seed</code>) and the Server URL at the top matches it.</div>
      </div>
    `;
  } else if (storyHtml) {
    storyEl.innerHTML = storyHtml;
  }

  document.getElementById('globalRawReq').textContent =
    requestPayload !== undefined && requestPayload !== null
      ? JSON.stringify(requestPayload, null, 2)
      : `(${method} ${path} — no JSON body)`;
  document.getElementById('globalRawRes').textContent = JSON.stringify(responseData, null, 2);
}

function toggleGlobalRaw() {
  const panel = document.getElementById('globalRawPanel');
  const btn = document.getElementById('globalRawBtn');
  const isHidden = panel.classList.contains('hidden');
  panel.classList.toggle('hidden');
  btn.textContent = isHidden ? '{ } Hide Raw Last Exchange' : '{ } Show Raw Last Exchange';
}

// ============================================================================
// 5. REUSABLE READABLE + "SHOW RAW RESULTS" RENDERER
// ============================================================================

function renderReadableWithRaw(containerId, readableHtml, rawData, label) {
  const container = document.getElementById(containerId);
  if (!container) return;

  rawBlockCounter += 1;
  const rawId = `raw-block-${rawBlockCounter}`;
  const btnId = `raw-btn-${rawBlockCounter}`;
  const preId = `raw-pre-${rawBlockCounter}`;
  const prettyJson = JSON.stringify(rawData, null, 2);

  container.innerHTML = `
    <div class="border border-slate-200 rounded-2xl overflow-hidden bg-slate-50/60 mt-3">
      <div class="px-4 py-2.5 bg-white border-b border-slate-200 flex flex-wrap items-center justify-between gap-2">
        <span class="text-xs font-extrabold uppercase tracking-wide text-slate-600">${escapeHtml(label || 'Readable View')}</span>
        <div class="flex items-center gap-2">
          <button
            type="button"
            id="${btnId}"
            onclick="toggleRawBlock('${rawId}', '${btnId}')"
            class="px-2.5 py-1 rounded-lg text-xs font-bold bg-slate-900 text-white hover:bg-indigo-700 transition cursor-pointer"
          >
            { } Show Raw Results
          </button>
        </div>
      </div>
      <div class="p-4 space-y-3">
        ${readableHtml}
        <div id="${rawId}" class="hidden pt-3 border-t border-slate-200">
          <div class="flex items-center justify-between mb-1.5">
            <span class="text-xs font-bold text-slate-500">Raw JSON Response from Rust Server</span>
            <button
              type="button"
              onclick="copyTextById('${preId}')"
              class="px-2 py-0.5 rounded bg-slate-200 hover:bg-slate-300 text-slate-800 text-xs font-semibold cursor-pointer"
            >
              Copy JSON
            </button>
          </div>
          <pre id="${preId}" class="bg-slate-900 text-emerald-300 text-xs p-3.5 rounded-xl overflow-x-auto max-h-80 font-mono leading-relaxed">${escapeHtml(prettyJson)}</pre>
        </div>
      </div>
    </div>
  `;
}

function toggleRawBlock(rawId, btnId) {
  const el = document.getElementById(rawId);
  const btn = document.getElementById(btnId);
  if (!el || !btn) return;
  const hidden = el.classList.contains('hidden');
  el.classList.toggle('hidden');
  btn.textContent = hidden ? '{ } Hide Raw Results' : '{ } Show Raw Results';
}

async function copyTextById(elementId) {
  const el = document.getElementById(elementId);
  if (!el) return;
  try {
    await navigator.clipboard.writeText(el.textContent || '');
  } catch {
    // Fallback ignored in restricted clipboard contexts
  }
}

// ============================================================================
// 6. HEALTH & DEMO DATA LOADERS
// ============================================================================

async function refreshStatus() {
  const badge = document.getElementById('statusBadge');
  try {
    const res = await fetch(getApiBase() + '/health');
    const data = await res.json();
    badge.className =
      'inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-semibold bg-emerald-50 text-emerald-800 border border-emerald-200';
    badge.innerHTML = `<span class="w-2 h-2 rounded-full bg-emerald-500"></span> Online • ${data.document_count} docs • ${data.dimensions}-dim`;
  } catch {
    badge.className =
      'inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-semibold bg-rose-50 text-rose-800 border border-rose-200';
    badge.innerHTML = `<span class="w-2 h-2 rounded-full bg-rose-500"></span> Server Offline`;
  }
}

async function loadSchoolGroceryDemo() {
  const res = await apiCall('POST', '/documents/batch', { documents: SCHOOL_GROCERY_DOCS }, ({ data }) => `
    <ol class="list-decimal list-inside space-y-1 text-xs sm:text-sm">
      <li><strong>Batch Delivery:</strong> Your browser sent all <strong>8 School &amp; Grocery Store cards</strong> in a single trip (<code>POST /documents/batch</code>) — like unloading one grocery cart instead of 8 separate trips!</li>
      <li><strong>Made 8 Vector Addresses:</strong> Rust turned each card (homework, cafeteria, library, field trip, aisles, coupons, returns, store hours) into a 768-number map address.</li>
      <li><strong>Saved Safely:</strong> Inserted <strong>${data.inserted}</strong> new and updated <strong>${data.updated}</strong> existing cards, then saved once to disk.</li>
    </ol>
  `);
  if (res.ok) {
    renderReadableWithRaw(
      'crudActionResult',
      `<div class="p-3 rounded-xl bg-emerald-50 border border-emerald-200 text-emerald-900 text-xs sm:text-sm">
        <strong>🏫🛒 Loaded School &amp; Grocery Store Pack!</strong> Added ${res.data.inserted} new &amp; updated ${res.data.updated} documents. Try asking a question, checking a request, or editing any card on the right!
      </div>`,
      res.data,
      'Batch Load Result'
    );
    await refreshStatus();
    await loadDocuments(true);
  }
}

async function loadTechDemo() {
  const res = await apiCall('POST', '/documents/batch', { documents: TECH_POLICY_DOCS }, ({ data }) => `
    <ol class="list-decimal list-inside space-y-1 text-xs sm:text-sm">
      <li><strong>Batch Loaded Tech &amp; Policy Pack:</strong> Sent 5 sample company/engineering docs to <code>POST /documents/batch</code>.</li>
      <li><strong>Indexed &amp; Saved:</strong> Inserted <strong>${data.inserted}</strong> new and updated <strong>${data.updated}</strong> existing docs.</li>
    </ol>
  `);
  if (res.ok) {
    renderReadableWithRaw(
      'crudActionResult',
      `<div class="p-3 rounded-xl bg-indigo-50 border border-indigo-200 text-indigo-900 text-xs sm:text-sm">
        <strong>💻 Loaded Tech &amp; Policy Pack!</strong> Inserted ${res.data.inserted} new &amp; updated ${res.data.updated} documents.
      </div>`,
      res.data,
      'Batch Load Result'
    );
    await refreshStatus();
    await loadDocuments(true);
  }
}

// ============================================================================
// 7. CRUD OPERATIONS (CREATE, READ, UPDATE, DELETE)
// ============================================================================

function toggleChunkInputs() {
  const checked = document.getElementById('docChunkToggle').checked;
  document.getElementById('chunkParamsRow').classList.toggle('hidden', !checked);
}

function fillSampleNote(kind) {
  cancelEditMode();
  if (kind === 'school') {
    document.getElementById('docId').value = 'school-robotics';
    document.getElementById('docTitle').value = 'After-School Robotics Club';
    document.getElementById('docCategory').value = 'school';
    document.getElementById('docTags').value = 'club, robotics, stem, wednesday';
    document.getElementById('docContent').value =
      'The Middle School Robotics Club meets every Wednesday from 3:15 PM to 4:45 PM in the STEM Lab (Room 112). Beginners are welcome and no coding experience is needed. Snacks are provided after school.';
    document.getElementById('docChunkToggle').checked = false;
  } else if (kind === 'grocery') {
    document.getElementById('docId').value = 'grocery-icecream';
    document.getElementById('docTitle').value = 'FreshMart Weekend Ice Cream Sale';
    document.getElementById('docCategory').value = 'grocery';
    document.getElementById('docTags').value = 'ice-cream, frozen, sale, dessert';
    document.getElementById('docContent').value =
      'All half-gallon tubs of vanilla, chocolate, and strawberry ice cream in Aisle 10 (Frozen Foods) are 2 for $7 this Saturday and Sunday with your FreshMart Rewards Card.';
    document.getElementById('docChunkToggle').checked = false;
  } else if (kind === 'long') {
    document.getElementById('docId').value = 'school-handbook';
    document.getElementById('docTitle').value = 'Oakwood Student Mini-Handbook';
    document.getElementById('docCategory').value = 'school';
    document.getElementById('docTags').value = 'handbook, lockers, bus, dress-code';
    document.getElementById('docContent').value =
      'Lockers: Every 6th, 7th, and 8th grader gets a hallway locker with a combination lock. Never share your locker combination with classmates.\n\n' +
      'Morning Buses: School buses unload at the East Circle starting at 7:35 AM. Students who miss the bus should check in at the Main Office for a tardy pass.\n\n' +
      'Gym Uniforms: Students need athletic sneakers and gym shorts on PE days (Monday and Thursday). Water bottles with screw-top lids are allowed in the gymnasium.';
    document.getElementById('docChunkToggle').checked = true;
  }
  toggleChunkInputs();
}

function resetCrudForm() {
  cancelEditMode();
  document.getElementById('docId').value = '';
  document.getElementById('docTitle').value = '';
  document.getElementById('docCategory').value = '';
  document.getElementById('docTags').value = '';
  document.getElementById('docContent').value = '';
  document.getElementById('docChunkToggle').checked = false;
  toggleChunkInputs();
}

function enterEditMode(doc) {
  document.getElementById('crudEditingId').value = doc.id;
  const idInput = document.getElementById('docId');
  idInput.value = doc.id;
  idInput.readOnly = true;
  idInput.classList.add('bg-amber-50', 'text-amber-900', 'font-mono');

  document.getElementById('docTitle').value = doc.title || '';
  document.getElementById('docCategory').value = doc.metadata?.category || '';
  document.getElementById('docTags').value = Array.isArray(doc.metadata?.tags)
    ? doc.metadata.tags.join(', ')
    : '';
  document.getElementById('docContent').value = doc.content || '';

  document.getElementById('chunkOptionBox').classList.add('hidden');
  document.getElementById('crudModePill').className =
    'px-2.5 py-0.5 rounded-full text-xs font-extrabold uppercase bg-amber-100 text-amber-800';
  document.getElementById('crudModePill').textContent = 'UPDATE';
  document.getElementById('crudFormHeading').textContent = `Editing "${doc.id}"`;
  document.getElementById('crudSubmitBtn').textContent = '💾 Save Update (PUT)';
  document.getElementById('crudSubmitBtn').className =
    'px-4 py-2 rounded-xl bg-amber-600 text-white text-sm font-bold hover:bg-amber-700 shadow-sm transition cursor-pointer';
  document.getElementById('crudCancelEditBtn').classList.remove('hidden');

  document.getElementById('crudForm').scrollIntoView({ behavior: 'smooth', block: 'center' });
}

function cancelEditMode() {
  document.getElementById('crudEditingId').value = '';
  const idInput = document.getElementById('docId');
  idInput.readOnly = false;
  idInput.classList.remove('bg-amber-50', 'text-amber-900', 'font-mono');

  document.getElementById('chunkOptionBox').classList.remove('hidden');
  document.getElementById('crudModePill').className =
    'px-2.5 py-0.5 rounded-full text-xs font-extrabold uppercase bg-emerald-100 text-emerald-800';
  document.getElementById('crudModePill').textContent = 'CREATE';
  document.getElementById('crudFormHeading').textContent = 'Add a New Document';
  document.getElementById('crudSubmitBtn').textContent = '+ Create Document';
  document.getElementById('crudSubmitBtn').className =
    'px-4 py-2 rounded-xl bg-indigo-600 text-white text-sm font-bold hover:bg-indigo-700 shadow-sm transition cursor-pointer';
  document.getElementById('crudCancelEditBtn').classList.add('hidden');
}

async function submitCrudForm(event) {
  event.preventDefault();
  const editingId = document.getElementById('crudEditingId').value.trim();
  const id = document.getElementById('docId').value.trim();
  const title = document.getElementById('docTitle').value.trim();
  const category = document.getElementById('docCategory').value.trim();
  const tagsRaw = document.getElementById('docTags').value.trim();
  const content = document.getElementById('docContent').value.trim();
  const useChunking = !editingId && document.getElementById('docChunkToggle').checked;

  const metadata = {};
  if (category) metadata.category = category;
  if (tagsRaw) {
    const tags = tagsRaw
      .split(',')
      .map((t) => t.trim())
      .filter(Boolean);
    if (tags.length > 0) metadata.tags = tags;
  }

  let res;

  if (editingId) {
    // UPDATE via PUT /documents/{id}
    const payload = {
      title: title || undefined,
      content,
      metadata
    };
    res = await apiCall('PUT', `/documents/${encodeURIComponent(editingId)}`, payload, ({ data }) => `
      <ol class="list-decimal list-inside space-y-1 text-xs sm:text-sm">
        <li><strong>UPDATE Request Sent:</strong> Your browser sent <code>PUT /documents/${escapeHtml(editingId)}</code> — like updating a price sign on a grocery shelf or fixing an answer on your homework sheet.</li>
        <li><strong>Re-Calculated the Vector:</strong> Because the words changed, Rust automatically built a brand-new <strong>${data.document.dimensions}-number vector</strong> so search stays accurate!</li>
        <li><strong>Saved to Disk:</strong> Kept the original creation time, refreshed <code>updated_at</code>, and saved atomically.</li>
      </ol>
    `);

    if (res.ok) {
      renderReadableWithRaw(
        'crudActionResult',
        `<div class="p-3 rounded-xl bg-amber-50 border border-amber-200 text-amber-950 text-xs sm:text-sm">
          <strong>✏️ Updated "${escapeHtml(res.data.document.title || res.data.document.id)}"</strong>
          <div class="text-xs text-amber-800 mt-0.5">ID: <code>${escapeHtml(res.data.document.id)}</code> • Re-embedded into ${res.data.document.dimensions} numbers.</div>
        </div>`,
        res.data,
        'Update Result (PUT)'
      );
      cancelEditMode();
      resetCrudForm();
      await refreshStatus();
      await loadDocuments(true);
    }
  } else if (useChunking) {
    // CREATE + CHUNK via POST /documents/ingest
    const chunk_size = parseInt(document.getElementById('chunkSizeInput').value, 10) || 220;
    const chunk_overlap = parseInt(document.getElementById('chunkOverlapInput').value, 10) || 50;
    const payload = {
      id_prefix: id || undefined,
      title: title || undefined,
      content,
      metadata,
      chunk_size,
      chunk_overlap
    };
    res = await apiCall('POST', '/documents/ingest', payload, ({ data }) => `
      <ol class="list-decimal list-inside space-y-1 text-xs sm:text-sm">
        <li><strong>Split Long Text into Chunks:</strong> Instead of stuffing one big handbook into one vector, Rust split it into <strong>${data.chunks_created} focused overlapping chunks</strong> (max ${chunk_size} chars, ${chunk_overlap} overlap).</li>
        <li><strong>Embedded Every Piece:</strong> Each chunk got its own vector address and ID (<code>${escapeHtml(data.chunk_ids.join(', '))}</code>) so questions match the exact paragraph!</li>
      </ol>
    `);

    if (res.ok) {
      renderReadableWithRaw(
        'crudActionResult',
        `<div class="p-3 rounded-xl bg-emerald-50 border border-emerald-200 text-emerald-950 text-xs sm:text-sm">
          <strong>✂️ Chunked &amp; Created ${res.data.chunks_created} Documents!</strong>
          <div class="flex flex-wrap gap-1 mt-1.5">
            ${res.data.chunk_ids.map((cid) => `<span class="px-2 py-0.5 rounded bg-white border border-emerald-300 font-mono text-[11px]">${escapeHtml(cid)}</span>`).join('')}
          </div>
        </div>`,
        res.data,
        'Ingest & Chunk Result'
      );
      resetCrudForm();
      await refreshStatus();
      await loadDocuments(true);
    }
  } else {
    // CREATE via POST /documents
    const payload = {
      id: id || undefined,
      title: title || undefined,
      content,
      metadata
    };
    res = await apiCall('POST', '/documents', payload, ({ data }) => `
      <ol class="list-decimal list-inside space-y-1 text-xs sm:text-sm">
        <li><strong>CREATE Request Sent:</strong> Your browser sent <code>POST /documents</code> — like placing a brand-new item onto a grocery shelf or adding a new card to the school library.</li>
        <li><strong>Turned Words into Numbers:</strong> Rust extracted key words, stems, phrases, and 4-letter pieces to create a <strong>${data.document.dimensions}-number embedding</strong>.</li>
        <li><strong>Stored with ID:</strong> Saved as <code>${escapeHtml(data.document.id)}</code> and persisted to disk!</li>
      </ol>
    `);

    if (res.ok) {
      renderReadableWithRaw(
        'crudActionResult',
        `<div class="p-3 rounded-xl bg-emerald-50 border border-emerald-200 text-emerald-950 text-xs sm:text-sm">
          <strong>✅ ${res.data.updated ? 'Updated Existing' : 'Created New'} Document: "${escapeHtml(res.data.document.title || res.data.document.id)}"</strong>
          <div class="text-xs text-emerald-800 mt-0.5">ID: <code>${escapeHtml(res.data.document.id)}</code> • Indexed with ${res.data.document.dimensions} vector dimensions.</div>
        </div>`,
        res.data,
        'Create Result (POST)'
      );
      resetCrudForm();
      await refreshStatus();
      await loadDocuments(true);
    }
  }
}

async function loadDocuments(silentStory = false) {
  const category = document.getElementById('listCategoryFilter')?.value || '';
  const query = category ? `?limit=100&category=${encodeURIComponent(category)}` : '?limit=100';

  const res = await apiCall(
    'GET',
    `/documents${query}`,
    null,
    silentStory
      ? null
      : ({ data }) => `
        <ol class="list-decimal list-inside space-y-1 text-xs sm:text-sm">
          <li><strong>READ List Request:</strong> Your browser sent <code>GET /documents${escapeHtml(query)}</code> — like glancing down the school library shelf${category ? ` labeled <strong>"${escapeHtml(category)}"</strong>` : ''} to see what cards exist.</li>
          <li><strong>Fast Compact Summaries:</strong> Rust returned <strong>${data.total}</strong> document(s) without sending all 768 raw floats per card (keeping the page fast!). Click <strong>👁️ View &amp; Vector</strong> on any card to peek at its actual numbers.</li>
        </ol>
      `
  );

  if (!res.ok) {
    document.getElementById('docsListContainer').innerHTML =
      `<p class="text-xs text-rose-600 font-semibold">Could not load documents. Make sure the Rust server is running.</p>`;
    return;
  }

  const docs = res.data.documents || [];
  let readableHtml;

  if (docs.length === 0) {
    readableHtml = `
      <div class="text-center py-8 px-4 bg-white rounded-xl border border-dashed border-slate-300 space-y-2">
        <p class="text-2xl">📭</p>
        <p class="text-sm font-bold text-slate-700">No documents found${category ? ` in "${escapeHtml(category)}"` : ''} yet!</p>
        <p class="text-xs text-slate-500">Click <strong>🏫🛒 Load School &amp; Grocery Store Pack</strong> in the top bar or create your own note on the left.</p>
      </div>
    `;
  } else {
    readableHtml = `
      <div class="text-xs text-slate-500 mb-2">Showing <strong>${docs.length}</strong> of <strong>${res.data.total}</strong> stored document(s).</div>
      <div class="space-y-2.5 max-h-[540px] overflow-y-auto pr-1">
        ${docs
          .map((doc) => {
            const cat = doc.metadata?.category || 'uncategorized';
            const catColor = categoryBadgeClass(cat);
            const tags = Array.isArray(doc.metadata?.tags) ? doc.metadata.tags : [];
            const docJsonAttr = encodeURIComponent(JSON.stringify(doc));
            return `
              <article class="bg-white border border-slate-200 rounded-xl p-3.5 hover:border-indigo-300 transition shadow-xs">
                <div class="flex flex-wrap items-start justify-between gap-2">
                  <div class="min-w-0 flex-1">
                    <div class="flex flex-wrap items-center gap-1.5">
                      <span class="px-2 py-0.5 rounded-full text-[11px] font-bold ${catColor}">${escapeHtml(cat)}</span>
                      <h4 class="font-bold text-sm text-slate-900">${escapeHtml(doc.title || '(Untitled)')}</h4>
                      <code class="text-[11px] px-1.5 py-0.5 rounded bg-slate-100 text-slate-600">${escapeHtml(doc.id)}</code>
                    </div>
                  </div>
                  <div class="flex items-center gap-1.5 shrink-0">
                    <button type="button" onclick="inspectDocument('${encodeURIComponent(doc.id)}')" class="px-2.5 py-1 rounded-lg text-xs font-semibold bg-sky-50 text-sky-800 border border-sky-200 hover:bg-sky-100 cursor-pointer">
                      👁️ Read &amp; Vector
                    </button>
                    <button type="button" onclick="startEditFromEncoded('${docJsonAttr}')" class="px-2.5 py-1 rounded-lg text-xs font-semibold bg-amber-50 text-amber-800 border border-amber-200 hover:bg-amber-100 cursor-pointer">
                      ✏️ Update
                    </button>
                    <button type="button" onclick="deleteDocument('${encodeURIComponent(doc.id)}')" class="px-2.5 py-1 rounded-lg text-xs font-semibold bg-rose-50 text-rose-700 border border-rose-200 hover:bg-rose-100 cursor-pointer">
                      🗑️ Delete
                    </button>
                  </div>
                </div>
                <p class="text-xs sm:text-sm text-slate-700 mt-2 leading-relaxed">${escapeHtml(doc.content)}</p>
                ${
                  tags.length > 0
                    ? `<div class="flex flex-wrap gap-1 mt-2">${tags.map((t) => `<span class="px-2 py-0.5 rounded-md bg-slate-100 text-slate-600 text-[11px] font-medium">#${escapeHtml(t)}</span>`).join('')}</div>`
                    : ''
                }
              </article>
            `;
          })
          .join('')}
      </div>
    `;
  }

  renderReadableWithRaw('docsListContainer', readableHtml, res.data, `Documents List (${docs.length})`);
}

function startEditFromEncoded(encodedJson) {
  const doc = JSON.parse(decodeURIComponent(encodedJson));
  enterEditMode(doc);
}

async function inspectDocument(encodedId) {
  const id = decodeURIComponent(encodedId);
  const res = await apiCall('GET', `/documents/${encodedId}?include_embedding=true`, null, ({ data }) => `
    <ol class="list-decimal list-inside space-y-1 text-xs sm:text-sm">
      <li><strong>READ Single Document + Vector:</strong> Sent <code>GET /documents/${escapeHtml(id)}?include_embedding=true</code>.</li>
      <li><strong>Peeked Inside the Brain:</strong> Rust returned the full text PLUS all <strong>${(data.embedding || []).length} numbers</strong> that act as this document's GPS address in vector space!</li>
    </ol>
  `);

  if (!res.ok) return;

  const doc = res.data;
  const vec = Array.isArray(doc.embedding) ? doc.embedding : [];
  const nonZeroCount = vec.filter((n) => Math.abs(n) > 1e-6).length;
  const previewSlice = vec.slice(0, 24);
  const maxAbs = Math.max(0.01, ...previewSlice.map((v) => Math.abs(v)));

  const sparkline = previewSlice
    .map((val, idx) => {
      const pct = Math.max(10, Math.round((Math.abs(val) / maxAbs) * 100));
      const barColor = val > 0 ? 'bg-indigo-500' : val < 0 ? 'bg-orange-400' : 'bg-slate-200';
      return `<div class="flex flex-col items-center gap-0.5" title="Slot #${idx}: ${val.toFixed(4)}">
        <div class="w-2.5 h-12 bg-slate-100 rounded flex items-end overflow-hidden">
          <div class="w-full ${barColor} rounded-t" style="height:${pct}%"></div>
        </div>
      </div>`;
    })
    .join('');

  const readableHtml = `
    <div class="bg-white border border-slate-200 rounded-xl p-4 space-y-3">
      <div class="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h4 class="font-extrabold text-slate-900">${escapeHtml(doc.title || doc.id)}</h4>
          <p class="text-xs text-slate-500 font-mono">ID: ${escapeHtml(doc.id)} • Created: ${formatTimestamp(doc.created_at)} • Updated: ${formatTimestamp(doc.updated_at)}</p>
        </div>
        <button type="button" onclick="openExplainer('embeddings')" class="px-2.5 py-1 rounded-full text-xs font-semibold bg-amber-50 text-amber-800 border border-amber-200 hover:bg-amber-100 cursor-pointer">
          ? What are these numbers?
        </button>
      </div>
      <p class="text-sm text-slate-700 leading-relaxed">${escapeHtml(doc.content)}</p>
      <div class="p-3 rounded-xl bg-slate-50 border border-slate-200 space-y-2">
        <div class="flex flex-wrap items-center justify-between gap-2 text-xs">
          <span class="font-bold text-slate-700">Embedding Vector Fingerprint (first 24 of ${vec.length} numbers)</span>
          <span class="text-slate-500">${nonZeroCount} active slots • Blue = positive, Orange = negative</span>
        </div>
        <div class="flex items-end gap-1 overflow-x-auto pb-1">${sparkline}</div>
        <div class="text-[11px] font-mono text-slate-500 truncate">[${vec.slice(0, 8).map((v) => v.toFixed(4)).join(', ')}, ...]</div>
      </div>
    </div>
  `;

  renderReadableWithRaw('docDetailContainer', readableHtml, doc, `Document Detail & Vector (${doc.id})`);
  document.getElementById('docDetailContainer').scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

async function deleteDocument(encodedId) {
  const id = decodeURIComponent(encodedId);
  const res = await apiCall('DELETE', `/documents/${encodedId}`, null, () => `
    <ol class="list-decimal list-inside space-y-1 text-xs sm:text-sm">
      <li><strong>DELETE Request Sent:</strong> Your browser sent <code>DELETE /documents/${escapeHtml(id)}</code> — like taking an expired cereal box off the grocery shelf or recycling an old school flyer.</li>
      <li><strong>Removed &amp; Saved:</strong> Rust removed both the text and its 768-number vector from memory and atomically rewrote the database file.</li>
    </ol>
  `);

  if (res.ok) {
    renderReadableWithRaw(
      'crudActionResult',
      `<div class="p-3 rounded-xl bg-rose-50 border border-rose-200 text-rose-900 text-xs sm:text-sm">
        <strong>🗑️ Deleted Document:</strong> <code>${escapeHtml(res.data.id)}</code> has been removed from the VectorDB.
      </div>`,
      res.data,
      'Delete Result (DELETE)'
    );
    document.getElementById('docDetailContainer').innerHTML = '';
    if (document.getElementById('crudEditingId').value === id) {
      cancelEditMode();
    }
    await refreshStatus();
    await loadDocuments(true);
  }
}

// ============================================================================
// 8. GROUNDED Q&A (/ask) & MULTI-TURN CHAT (/chat)
// ============================================================================

function quickAsk(question) {
  document.getElementById('askQuestion').value = question;
  runAsk(new Event('submit'));
}

async function runAsk(event) {
  event.preventDefault();
  const question = document.getElementById('askQuestion').value.trim();
  if (!question) return;

  const top_k = parseInt(document.getElementById('askTopK').value, 10) || 3;
  const min_score = parseFloat(document.getElementById('askMinScore').value);
  const category = document.getElementById('askCategory').value.trim();
  const filter = category ? { category } : {};

  const payload = {
    question,
    top_k,
    min_score: Number.isFinite(min_score) ? min_score : 0.12,
    filter,
    include_rag_prompt: true
  };

  const res = await apiCall('POST', '/ask', payload, ({ data }) => `
    <ol class="list-decimal list-inside space-y-1 text-xs sm:text-sm">
      <li><strong>Embedded Your Question:</strong> Rust converted <em>"${escapeHtml(question)}"</em> into a vector map address.</li>
      <li><strong>Open-Book Search:</strong> Compared your question against stored cards${category ? ` in <strong>"${escapeHtml(category)}"</strong>` : ''} and found <strong>${(data.sources || []).length}</strong> source(s) above min score (${payload.min_score}).</li>
      <li><strong>${data.grounded ? 'Synthesized Grounded Answer:' : 'Anti-Hallucination Safety Stop:'}</strong> ${
        data.grounded
          ? `Picked the clearest sentences (top score <strong>${toPercent(data.best_score)}</strong>, confidence: <strong>${escapeHtml(data.confidence)}</strong>) and built a ready-to-use RAG prompt for external LLMs.`
          : 'No document matched closely enough — so instead of making up a fake answer, the bot honestly told you it does not know!'
      }</li>
    </ol>
  `);

  if (!res.ok) return;

  const d = res.data;
  const groundedBadge = d.grounded
    ? `<span class="px-2.5 py-0.5 rounded-full text-xs font-extrabold bg-emerald-100 text-emerald-800">✅ Grounded in DB</span>`
    : `<span class="px-2.5 py-0.5 rounded-full text-xs font-extrabold bg-rose-100 text-rose-800">🛑 Not in DB (Refused to Guess)</span>`;

  const sourcesHtml = (d.sources || []).length
    ? `<div class="space-y-2">
        <h5 class="text-xs font-extrabold uppercase tracking-wide text-slate-500">Cited Sources (Open-Book Pages)</h5>
        ${d.sources
          .map(
            (src, idx) => `
          <div class="bg-white border border-slate-200 rounded-xl p-3 space-y-1.5">
            <div class="flex flex-wrap items-center justify-between gap-2">
              <span class="text-xs font-extrabold text-slate-900">[Source ${idx + 1}] ${escapeHtml(src.title || src.id)} <code class="font-normal text-slate-500">(${escapeHtml(src.id)})</code></span>
              <span class="text-xs font-mono font-bold text-indigo-700">score ${src.score} (${toPercent(src.score)})</span>
            </div>
            ${renderScoreBar(src.score)}
            <p class="text-xs text-slate-600 italic">"${escapeHtml(src.excerpt)}"</p>
          </div>
        `
          )
          .join('')}
      </div>`
    : '';

  const ragHtml = d.rag_prompt
    ? `<details class="bg-white border border-slate-200 rounded-xl p-3">
        <summary class="text-xs font-bold text-indigo-700 cursor-pointer">🤖 View Generated LLM RAG Prompt (ready to send to Gemini / OpenAI / Ollama)</summary>
        <pre class="mt-2 bg-slate-900 text-amber-200 text-xs p-3 rounded-lg overflow-x-auto whitespace-pre-wrap font-mono">${escapeHtml(d.rag_prompt)}</pre>
      </details>`
    : '';

  const readableHtml = `
    <div class="bg-white border ${d.grounded ? 'border-emerald-200' : 'border-rose-200'} rounded-xl p-4 space-y-2.5">
      <div class="flex flex-wrap items-center justify-between gap-2">
        <div class="flex flex-wrap items-center gap-1.5">
          ${groundedBadge}
          ${confidenceBadge(d.confidence)}
        </div>
        <span class="text-xs font-mono text-slate-500">best_score: ${d.best_score}</span>
      </div>
      <p class="text-sm sm:text-base font-semibold text-slate-900 leading-relaxed">${escapeHtml(d.answer)}</p>
    </div>
    ${sourcesHtml}
    ${ragHtml}
  `;

  renderReadableWithRaw('askResultContainer', readableHtml, d, 'Readable Answer (POST /ask)');
}

function quickChat(message) {
  document.getElementById('chatMessageInput').value = message;
  runChat(new Event('submit'));
}

async function runChat(event) {
  event.preventDefault();
  const input = document.getElementById('chatMessageInput');
  const message = input.value.trim();
  if (!message) return;
  input.value = '';

  const timeline = document.getElementById('chatTimeline');
  timeline.insertAdjacentHTML(
    'beforeend',
    `<div class="flex justify-end">
      <div class="bg-indigo-600 text-white rounded-2xl rounded-br-sm px-3.5 py-2 text-xs sm:text-sm max-w-[85%] shadow-xs">
        ${escapeHtml(message)}
      </div>
    </div>`
  );
  timeline.scrollTop = timeline.scrollHeight;

  const payload = {
    message,
    session_id: activeChatSessionId || undefined
  };

  const res = await apiCall('POST', '/chat', payload, ({ data }) => {
    const expanded = data.effective_query && data.effective_query !== message;
    return `
      <ol class="list-decimal list-inside space-y-1 text-xs sm:text-sm">
        <li><strong>Session Memory:</strong> Used chat session <code>${escapeHtml((data.session_id || '').slice(0, 8))}...</code> (${data.history_length} messages stored).</li>
        <li><strong>${expanded ? 'Expanded Short Follow-Up!' : 'Direct Query:'}</strong> ${
          expanded
            ? `Your message looked like a follow-up, so Rust combined it with your previous question to search for: <em>"${escapeHtml(data.effective_query)}"</em> — just like a store clerk remembering what item you meant by "it"!`
            : `Searched directly for <em>"${escapeHtml(data.effective_query)}"</em>.`
        }</li>
        <li><strong>Grounded Reply:</strong> Found <strong>${(data.sources || []).length}</strong> source(s) (confidence: <strong>${escapeHtml(data.confidence)}</strong>).</li>
      </ol>
    `;
  });

  if (!res.ok) return;

  const d = res.data;
  activeChatSessionId = d.session_id;
  const expanded = d.effective_query !== message;

  const srcPills = (d.sources || [])
    .map(
      (s, i) =>
        `<span class="inline-flex items-center gap-1 px-2 py-0.5 rounded-md bg-slate-100 text-slate-700 text-[11px] font-medium">[${i + 1}] ${escapeHtml(s.title || s.id)} (${toPercent(s.score)})</span>`
    )
    .join('');

  timeline.insertAdjacentHTML(
    'beforeend',
    `<div class="flex justify-start">
      <div class="bg-white border border-slate-200 rounded-2xl rounded-bl-sm p-3 text-xs sm:text-sm max-w-[92%] space-y-2 shadow-xs">
        <p class="text-slate-900 leading-relaxed">${escapeHtml(d.reply)}</p>
        <div class="flex flex-wrap items-center gap-1.5 pt-1 border-t border-slate-100">
          ${confidenceBadge(d.confidence)}
          ${
            expanded
              ? `<span class="px-2 py-0.5 rounded-full bg-purple-100 text-purple-800 text-[11px] font-semibold" title="${escapeHtml(d.effective_query)}">🔗 Remembered prior turn</span>`
              : ''
          }
          ${srcPills}
        </div>
        ${
          expanded
            ? `<div class="text-[11px] text-purple-700 bg-purple-50 px-2 py-1 rounded-lg">Searched as: <code>${escapeHtml(d.effective_query)}</code></div>`
            : ''
        }
      </div>
    </div>`
  );
  timeline.scrollTop = timeline.scrollHeight;

  renderReadableWithRaw(
    'chatRawContainer',
    `<div class="text-xs text-slate-600 flex flex-wrap items-center justify-between gap-2">
      <span><strong>Session:</strong> <code>${escapeHtml(d.session_id)}</code> • <strong>Turns saved:</strong> ${d.history_length} messages</span>
      <span><strong>Effective Query:</strong> <code>${escapeHtml(d.effective_query)}</code></span>
    </div>`,
    d,
    'Latest Chat Turn Details'
  );
}

async function resetChatSession() {
  if (activeChatSessionId) {
    await apiCall('DELETE', `/chat/${encodeURIComponent(activeChatSessionId)}`, null, () => `
      <p class="text-xs sm:text-sm"><strong>Cleared Chat Memory:</strong> Sent <code>DELETE /chat/${escapeHtml(activeChatSessionId)}</code> so the chatbot starts fresh with zero prior history.</p>
    `);
  }
  activeChatSessionId = null;
  document.getElementById('chatTimeline').innerHTML = `
    <div class="bg-white border border-slate-200 rounded-xl p-3 text-xs text-slate-600 max-w-[90%]">
      ✨ Started a brand-new conversation! Try asking about school rules or FreshMart groceries.
    </div>
  `;
  document.getElementById('chatRawContainer').innerHTML = '';
}

// ============================================================================
// 9. CHECK REQUEST (/check)
// ============================================================================

function updateThresholdLabel() {
  const val = parseFloat(document.getElementById('checkThresholdInput').value) || 0.2;
  document.getElementById('checkThresholdVal').textContent = `${val.toFixed(2)} (${Math.round(val * 100)}%)`;
}

function quickCheck(requestText, category) {
  document.getElementById('checkRequestInput').value = requestText;
  document.getElementById('checkCategoryInput').value = category || '';
  runCheck(new Event('submit'));
}

async function runCheck(event) {
  event.preventDefault();
  const request = document.getElementById('checkRequestInput').value.trim();
  if (!request) return;

  const threshold = parseFloat(document.getElementById('checkThresholdInput').value) || 0.2;
  const category = document.getElementById('checkCategoryInput').value.trim();
  const filter = category ? { category } : {};

  const payload = { request, threshold, top_k: 3, filter };

  const res = await apiCall('POST', '/check', payload, ({ data }) => `
    <ol class="list-decimal list-inside space-y-1 text-xs sm:text-sm">
      <li><strong>Checked Incoming Request:</strong> Like a grocery info kiosk or school front-desk helper checking whether we already have an answer for <em>"${escapeHtml(request)}"</em>.</li>
      <li><strong>Compared Best Score vs. Threshold:</strong> Top match scored <strong>${data.best_score}</strong> (${toPercent(data.best_score)}) compared against your bar of <strong>${data.threshold}</strong> (${toPercent(data.threshold)}).</li>
      <li><strong>Verdict:</strong> <strong>${escapeHtml(String(data.status || '').toUpperCase())}</strong> — ${escapeHtml(data.recommendation)}</li>
    </ol>
  `);

  if (!res.ok) return;

  const d = res.data;
  const bannerStyles = {
    matched: {
      box: 'bg-emerald-50 border-emerald-300 text-emerald-950',
      pill: 'bg-emerald-600 text-white',
      icon: '🟢',
      headline: 'MATCHED! Known info found in the database.'
    },
    uncertain: {
      box: 'bg-amber-50 border-amber-300 text-amber-950',
      pill: 'bg-amber-500 text-white',
      icon: '🟡',
      headline: 'UNCERTAIN — Close, but below the strict threshold.'
    },
    unmatched: {
      box: 'bg-rose-50 border-rose-300 text-rose-950',
      pill: 'bg-rose-600 text-white',
      icon: '🔴',
      headline: 'UNMATCHED — Nothing in the database covers this request.'
    }
  };

  const st = bannerStyles[d.status] || bannerStyles.unmatched;

  const matchesHtml = (d.matches || []).length
    ? `<div class="space-y-2">
        <h5 class="text-xs font-extrabold uppercase tracking-wide text-slate-500">Top Matching Cards</h5>
        ${d.matches.map((h, i) => renderHitCard(h, i + 1)).join('')}
      </div>`
    : `<p class="text-xs text-slate-500 italic">No candidate cards scored high enough to display.</p>`;

  const readableHtml = `
    <div class="border rounded-xl p-4 space-y-2 ${st.box}">
      <div class="flex flex-wrap items-center justify-between gap-2">
        <div class="flex flex-wrap items-center gap-2">
          <span class="text-lg">${st.icon}</span>
          <span class="px-2.5 py-0.5 rounded-full text-xs font-extrabold uppercase ${st.pill}">${escapeHtml(d.status)}</span>
          ${confidenceBadge(d.confidence)}
        </div>
        <span class="text-xs font-mono font-bold">best_score: ${d.best_score} vs threshold: ${d.threshold}</span>
      </div>
      <p class="text-sm font-bold">${st.headline}</p>
      <p class="text-xs sm:text-sm opacity-90">${escapeHtml(d.recommendation)}</p>
      ${renderScoreBar(d.best_score, d.threshold)}
    </div>
    ${matchesHtml}
  `;

  renderReadableWithRaw('checkResultContainer', readableHtml, d, 'Request Check Verdict (POST /check)');
}

// ============================================================================
// 10. VECTOR SEARCH (/search)
// ============================================================================

function quickSearch(query, category, tag) {
  document.getElementById('searchQueryInput').value = query;
  document.getElementById('searchCategoryInput').value = category || '';
  document.getElementById('searchTagInput').value = tag || '';
  runSearch(new Event('submit'));
}

async function runSearch(event) {
  event.preventDefault();
  const query = document.getElementById('searchQueryInput').value.trim();
  if (!query) return;

  const category = document.getElementById('searchCategoryInput').value.trim();
  const tag = document.getElementById('searchTagInput').value.trim();
  const top_k = parseInt(document.getElementById('searchTopKInput').value, 10) || 5;
  const min_score = parseFloat(document.getElementById('searchMinScoreInput').value);

  const filter = {};
  if (category) filter.category = category;
  if (tag) filter.tags = tag;

  const payload = {
    query,
    top_k,
    min_score: Number.isFinite(min_score) ? min_score : 0.08,
    filter
  };

  const res = await apiCall('POST', '/search', payload, ({ data }) => `
    <ol class="list-decimal list-inside space-y-1 text-xs sm:text-sm">
      <li><strong>Filtered the Shelves First:</strong> Narrowed down to <strong>${data.total_searched}</strong> candidate card(s)${Object.keys(filter).length ? ` matching metadata <code>${escapeHtml(JSON.stringify(filter))}</code>` : ''}.</li>
      <li><strong>Measured Angles (Cosine Similarity):</strong> Turned <em>"${escapeHtml(query)}"</em> into a vector and measured how closely each card pointed in the same direction.</li>
      <li><strong>Ranked Top Results:</strong> Found <strong>${(data.hits || []).length}</strong> hit(s) above score <strong>${payload.min_score}</strong>, sorted highest-first!</li>
    </ol>
  `);

  if (!res.ok) return;

  const d = res.data;
  const readableHtml =
    (d.hits || []).length === 0
      ? `<div class="p-4 rounded-xl bg-white border border-dashed border-slate-300 text-center text-xs sm:text-sm text-slate-600">
          No documents scored above <strong>${payload.min_score}</strong> (searched ${d.total_searched} document(s)). Try lowering Min Score or clearing filters.
        </div>`
      : `<div class="text-xs text-slate-500">Searched <strong>${d.total_searched}</strong> candidate document(s) • Returned <strong>${d.hits.length}</strong> ranked match(es).</div>
         <div class="space-y-2.5">${d.hits.map((hit, i) => renderHitCard(hit, i + 1)).join('')}</div>`;

  renderReadableWithRaw('searchResultContainer', readableHtml, d, 'Vector Search Results (POST /search)');
}

// ============================================================================
// 11. POPUP MODAL & TAB NAVIGATION
// ============================================================================

function openExplainer(key) {
  const info = EXPLAINERS[key];
  if (!info) return;

  document.getElementById('modalEmoji').textContent = info.emoji;
  document.getElementById('modalTitle').textContent = info.title;
  document.getElementById('modalSummary').textContent = info.summary;
  document.getElementById('modalSchool').textContent = info.school;
  document.getElementById('modalGrocery').textContent = info.grocery;
  document.getElementById('modalRust').textContent = info.rust;

  const refsEl = document.getElementById('modalRefs');
  refsEl.innerHTML = (info.refs || [])
    .map((ref) => {
      const targetAttrs = ref.external
        ? 'target="_blank" rel="noopener noreferrer"'
        : 'target="_blank"';
      const arrow = ref.external ? '&nearr;' : '&rarr;';
      const href = ref.external ? ref.href : getApiBase() + ref.href;
      return `<a href="${escapeHtml(href)}" ${targetAttrs} class="inline-flex items-center gap-1 px-3 py-1.5 rounded-lg text-xs font-semibold bg-indigo-50 text-indigo-800 border border-indigo-200 hover:bg-indigo-100 transition">
        ${escapeHtml(ref.label)} <span>${arrow}</span>
      </a>`;
    })
    .join('');

  document.getElementById('explainerModal').classList.remove('hidden');
}

function closeExplainer() {
  document.getElementById('explainerModal').classList.add('hidden');
}

function renderConceptCards() {
  const grid = document.getElementById('conceptCardsGrid');
  if (!grid) return;

  grid.innerHTML = Object.entries(EXPLAINERS)
    .map(
      ([key, item]) => `
      <button
        type="button"
        onclick="openExplainer('${key}')"
        class="text-left p-4 rounded-xl bg-slate-50 hover:bg-indigo-50 border border-slate-200 hover:border-indigo-300 transition space-y-1.5 cursor-pointer group"
      >
        <div class="flex items-center justify-between gap-2">
          <span class="text-xl">${item.emoji}</span>
          <span class="text-[11px] font-bold text-indigo-600 group-hover:underline">Open Popup &rarr;</span>
        </div>
        <h4 class="font-extrabold text-sm text-slate-900">${escapeHtml(item.title)}</h4>
        <p class="text-xs text-slate-600 line-clamp-2">${escapeHtml(item.summary)}</p>
      </button>
    `
    )
    .join('');
}

function switchTab(tabName) {
  document.querySelectorAll('.tab-panel').forEach((p) => p.classList.remove('active'));
  const target = document.getElementById(`panel-${tabName}`);
  if (target) target.classList.add('active');

  document.querySelectorAll('.tab-btn').forEach((btn) => {
    const isActive = btn.dataset.tab === tabName;
    btn.className = isActive
      ? 'tab-btn px-4 py-2.5 rounded-xl text-sm font-bold border transition cursor-pointer bg-indigo-600 text-white border-indigo-600 shadow-sm'
      : 'tab-btn px-4 py-2.5 rounded-xl text-sm font-bold border transition cursor-pointer bg-white text-slate-700 border-slate-200 hover:border-indigo-300';
  });

  if (tabName === 'crud') {
    loadDocuments(true);
  }
}

// ============================================================================
// 12. SMALL UI HELPERS
// ============================================================================

function renderHitCard(hit, rank) {
  const doc = hit.document || {};
  const cat = doc.metadata?.category || 'uncategorized';
  const terms = hit.matched_terms || [];

  return `
    <div class="bg-white border border-slate-200 rounded-xl p-3.5 space-y-2 shadow-xs">
      <div class="flex flex-wrap items-center justify-between gap-2">
        <div class="flex flex-wrap items-center gap-1.5">
          <span class="w-6 h-6 inline-flex items-center justify-center rounded-full bg-indigo-100 text-indigo-800 text-xs font-extrabold">#${rank}</span>
          <span class="px-2 py-0.5 rounded-full text-[11px] font-bold ${categoryBadgeClass(cat)}">${escapeHtml(cat)}</span>
          <span class="font-bold text-sm text-slate-900">${escapeHtml(doc.title || doc.id)}</span>
          <code class="text-[11px] text-slate-500">(${escapeHtml(doc.id)})</code>
        </div>
        <span class="text-xs font-mono font-bold text-indigo-700">cosine: ${hit.score} (${toPercent(hit.score)})</span>
      </div>
      ${renderScoreBar(hit.score)}
      <p class="text-xs sm:text-sm text-slate-700 leading-relaxed">${escapeHtml(doc.content || '')}</p>
      ${
        terms.length > 0
          ? `<div class="flex flex-wrap items-center gap-1 text-[11px]">
              <span class="font-semibold text-slate-500">Matched words:</span>
              ${terms.map((t) => `<span class="px-2 py-0.5 rounded-full bg-sky-50 text-sky-800 border border-sky-200 font-semibold">${escapeHtml(t)}</span>`).join('')}
            </div>`
          : ''
      }
    </div>
  `;
}

function renderScoreBar(score, threshold) {
  const clamped = Math.max(0, Math.min(1, Number(score) || 0));
  const widthPct = Math.round(clamped * 100);
  const color =
    clamped >= 0.38
      ? 'bg-emerald-500'
      : clamped >= 0.2
      ? 'bg-indigo-500'
      : clamped >= 0.12
      ? 'bg-amber-500'
      : 'bg-rose-400';

  const thresholdMarker =
    typeof threshold === 'number'
      ? `<div class="absolute top-0 bottom-0 w-0.5 bg-slate-900" style="left:${Math.round(Math.max(0, Math.min(1, threshold)) * 100)}%" title="Threshold ${threshold}"></div>`
      : '';

  return `
    <div class="relative w-full h-2 bg-slate-200 rounded-full overflow-hidden">
      <div class="score-bar-fill h-full ${color} rounded-full" style="width:${widthPct}%"></div>
      ${thresholdMarker}
    </div>
  `;
}

function confidenceBadge(conf) {
  const styles = {
    high: 'bg-emerald-100 text-emerald-800',
    medium: 'bg-indigo-100 text-indigo-800',
    low: 'bg-amber-100 text-amber-800',
    none: 'bg-rose-100 text-rose-800'
  };
  return `<span class="px-2 py-0.5 rounded-full text-[11px] font-bold uppercase ${styles[conf] || 'bg-slate-100 text-slate-700'}">confidence: ${escapeHtml(conf || 'none')}</span>`;
}

function categoryBadgeClass(cat) {
  const map = {
    school: 'bg-indigo-100 text-indigo-800',
    grocery: 'bg-emerald-100 text-emerald-800',
    policy: 'bg-amber-100 text-amber-800',
    billing: 'bg-purple-100 text-purple-800',
    engineering: 'bg-sky-100 text-sky-800',
    support: 'bg-teal-100 text-teal-800'
  };
  return map[String(cat).toLowerCase()] || 'bg-slate-100 text-slate-700';
}

function toPercent(score) {
  return `${Math.round(Math.max(0, Math.min(1, Number(score) || 0)) * 100)}%`;
}

function formatTimestamp(unixSecs) {
  if (!unixSecs) return '—';
  return new Date(unixSecs * 1000).toLocaleString();
}

function escapeHtml(str) {
  return String(str).replace(/[&<>"']/g, (c) => ({
    '&': '&amp;',
    '<': '&lt;',
    '>': '&gt;',
    '"': '&quot;',
    "'": '&#39;'
  }[c]));
}

// ============================================================================
// 13. INITIALIZE ON PAGE LOAD
// ============================================================================

document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') closeExplainer();
});

function syncServerLinks() {
  const base = getApiBase();
  document.querySelectorAll('a[href^="/"]').forEach((link) => {
    if (!link.dataset.serverPath) {
      link.dataset.serverPath = link.getAttribute('href');
    }
    if (window.location.protocol === 'file:') {
      link.setAttribute('href', base + link.dataset.serverPath);
    }
  });
}

window.addEventListener('DOMContentLoaded', () => {
  const apiInput = document.getElementById('apiBaseInput');
  if (apiInput) {
    apiInput.value = defaultApiBase();
    apiInput.addEventListener('change', syncServerLinks);
  }
  syncServerLinks();
  renderConceptCards();
  updateThresholdLabel();
  refreshStatus();
  loadDocuments(true);
});
