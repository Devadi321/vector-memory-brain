# Vector Memory Brain 🧠

Your 7th Rust project — a tiny vector database in pure std Rust. No crates,
no API key, no neural model. It gives an AI (or you) a memory that can be
searched by *meaning-ish* instead of exact keywords.

## What it actually is

- **Embeddings: hashed TF-IDF vectors** (the "hashing trick"). Every word
  and word-pair is hashed into one of 1024 dimensions, weighted by TF-IDF
  (rare words count more), then L2-normalised. Cosine similarity ranks
  "same topic" above "different topic". A light stemmer makes
  `subdomains` match `subdomain` and `compiles` match `compiled`.
- **Index: a real HNSW graph** — Hierarchical Navigable Small World, the
  algorithm behind Qdrant, pgvector and Chroma. Layered graph, greedy
  descent from the top layer, `ef` controls how thorough the search is.
  `recall --exact` runs brute force so you can check HNSW against ground
  truth any time.
- **Storage: a plain text file** (`memories.db` in the current folder).
  One memory per line, human-readable. Vectors are recomputed from text
  on load, so the file never goes stale.

## Run it

```sh
cargo run --release -- remember "masala dosa is my favourite breakfast"
cargo run --release -- remember "bug bounty recon starts with subdomain enumeration"
cargo run --release -- recall "best dosa food"
cargo run --release -- recall "finding hidden subdomains"
cargo run --release -- recall --exact "finding hidden subdomains"
cargo run --release -- list
cargo run --release -- forget 2
cargo run --release -- stats
cargo run --release -- demo
```

`--db <path>` anywhere in the args uses a different database file.

Or use the built binary directly:

```sh
./target/release/vector-memory-brain demo
```

## How it works

1. **Tokenize** — lowercase, split on non-letters, drop stopwords
   (`the`, `is`, `a`...), light stemming.
2. **Features** — unigrams + adjacent word-pairs (`bug bounty` as one
   feature, so phrases matter). Bigrams count half-weight.
3. **Embed** — each feature hashes (FNV-1a) to a dimension, weighted by
   `TF × IDF`. IDF is recomputed from the whole corpus every time it
   changes, so common words fade and rare words stand out.
4. **Index** — every memory is inserted into the HNSW graph with a random
   level (`-ln(rand) / ln(8)`), linked to its 8 nearest neighbours per
   layer. Search walks greedily down the layers, then best-first searches
   layer 0 with `ef = 16`.
5. **Search** — cosine similarity between the query vector and memory
   vectors. Score `1.0` = identical, `0.0` = nothing in common.

## Verified

- `cargo test` — 6/6 pass, including HNSW top-1 == brute-force top-1
  on every meaningful query, and a save/load roundtrip with tabs,
  newlines and backslashes in the text.
- `demo` — 4/4 queries return the right memory, HNSW agrees with exact.
- Live test — remembered 4 real memories, `recall` found the right one
  both ways; `forget` removed one and later recalls correctly scored 0.

## Honest limits

- **Not neural embeddings.** It matches shared *words*, not synonyms:
  `javascript secrets` finds the JS API-keys memory because they share
  the word `javascript` — but `hacking` won't match `vulnerability`
  unless the words overlap. For real semantic search you'd swap the
  embed step for a model (e.g. `candle` + a MiniLM model) — the HNSW
  and storage code wouldn't change.
- **Scores are low** (0.1–0.35 is a good match here). Short texts share
  few words, so don't compare them to neural-embedding scores.
- **Rebuilds everything on each change.** Fine for thousands of
  memories; a million would want incremental indexing.
- Each CLI call loads the whole DB, so it's a personal memory, not a
  server. The next step if you want that: wrap it in a tiny HTTP server
  (`tiny-http` or std `TcpListener`) so an agent can query it live.

## Files

- `src/main.rs` — everything (~850 lines: embed, HNSW, CLI, tests)
- `Cargo.toml` — std-only, zero dependencies
- `memories.db` — created in the folder you run it from
