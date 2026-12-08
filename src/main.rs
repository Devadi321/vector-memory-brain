//! vector-memory-brain — a tiny vector database in pure std Rust.
//!
//! What it is, honestly:
//! - **Embeddings:** hashed TF-IDF vectors (the "hashing trick"). Each word
//!   (and word-pair) is hashed into one of 384 dimensions, weighted by
//!   TF-IDF, then L2-normalised. No neural model, no API key — but cosine
//!   similarity over these vectors genuinely ranks "same topic" above
//!   "different topic", which is the whole point of a memory.
//! - **Index:** a real HNSW graph (Hierarchical Navigable Small World —
//!   the algorithm behind Qdrant / pgvector / Chroma). Layered graph,
//!   greedy search from the top layer down, `ef` controls recall.
//! - **Storage:** a plain text file (`memories.db`), one memory per line.
//!   Vectors are recomputed from text on load, so the file stays readable.
//!
//! Commands:
//!   remember <text...>     store a memory
//!   recall <query...>      find the most similar memories (HNSW search)
//!   recall --exact <query> same, but brute-force (ground truth)
//!   list                   show every memory
//!   forget <id>            delete one memory
//!   stats                  counts + index shape
//!   demo                   in-memory demo: seeds 12 memories, runs queries,
//!                          checks HNSW agrees with brute force

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::env;
use std::fs;
use std::time::{SystemTime, UNIX_EPOCH};

// ---------------------------------------------------------------- tuning
const DIM: usize = 1024; // embedding width (wide = fewer hash collisions)
const M: usize = 8; // HNSW links per node per layer
const M_MAX0: usize = 16; // layer-0 link cap (2 * M)
const EF_CONSTRUCTION: usize = 32; // candidate pool while building
const MAX_LEVEL_CAP: usize = 8; // nobody needs more layers than this
const DEFAULT_DB: &str = "memories.db";

const STOPWORDS: &[&str] = &[
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "am", "i", "you", "he", "she",
    "it", "we", "they", "my", "your", "his", "her", "its", "our", "their", "of", "to", "in",
    "on", "at", "for", "with", "and", "or", "but", "so", "if", "then", "that", "this", "as",
    "by", "from", "not", "do", "does", "did", "have", "has", "had", "will", "would", "can",
    "could", "should", "me", "him", "us", "them", "what", "when", "where", "how", "why",
];

// ---------------------------------------------------------------- rng (std has no rand)
struct XorShift(u64);

impl XorShift {
    fn new() -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0x9e3779b97f4a7c15);
        // Mix in the pid so two runs in the same nanosecond still differ.
        let seed = nanos ^ ((std::process::id() as u64) << 32) ^ 0x2545f4914f6cdd1d;
        XorShift(if seed == 0 { 0x9e3779b97f4a7c15 } else { seed })
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    /// Uniform float in (0, 1].
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64)
    }
}

// ---------------------------------------------------------------- hashing
fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

// ---------------------------------------------------------------- text -> tokens
fn tokenize(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() {
            cur.push(ch.to_ascii_lowercase());
        } else if !cur.is_empty() {
            if cur.len() >= 2 && !STOPWORDS.contains(&cur.as_str()) {
                tokens.push(stem(&cur));
                cur.clear();
            } else {
                cur.clear();
            }
        }
    }
    if cur.len() >= 2 && !STOPWORDS.contains(&cur.as_str()) {
        tokens.push(stem(&cur));
    }
    tokens
}

/// Light stemming so "subdomains" matches "subdomain" and "compiles"
/// matches "compiled". Consistent on both sides is what matters — the
/// stem doesn't have to be a real word, just the same for both forms.
fn stem(word: &str) -> String {
    let w = word;
    if w.len() <= 3 {
        return w.to_string();
    }
    let mut s: String = if w.ends_with("ies") && w.len() > 4 {
        format!("{}y", &w[..w.len() - 3])
    } else if w.ends_with("ed") && w.len() > 4 {
        w[..w.len() - 2].to_string()
    } else if w.ends_with("es") && w.len() > 4 {
        w[..w.len() - 2].to_string()
    } else if w.ends_with('s') && !w.ends_with("ss") && !w.ends_with("us") {
        w[..w.len() - 1].to_string()
    } else {
        w.to_string()
    };
    // "compile" and "compiled" both end up "compil".
    if s.len() > 4 && s.ends_with('e') {
        s.truncate(s.len() - 1);
    }
    s
}

/// Unigrams plus adjacent word-pairs ("bi:word1 word2"). Bigrams let the
/// brain tell "bug bounty" apart from just "bug" + "bounty".
fn features(text: &str) -> Vec<String> {
    let toks = tokenize(text);
    let mut feats = toks.clone();
    for w in toks.windows(2) {
        feats.push(format!("bi:{} {}", w[0], w[1]));
    }
    feats
}

// ---------------------------------------------------------------- data
#[derive(Clone, Debug)]
struct Memory {
    id: u64,
    created: u64,
    text: String,
}

#[derive(Clone, Debug)]
struct Node {
    /// neighbors[layer] = node indices linked on that layer.
    neighbors: Vec<Vec<usize>>,
}

/// Distance wrapper so f32 can live in a BinaryHeap.
#[derive(PartialEq)]
struct Cand {
    dist: f32,
    idx: usize,
}
impl Eq for Cand {}
impl PartialOrd for Cand {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Cand {
    fn cmp(&self, other: &Self) -> Ordering {
        self.dist
            .total_cmp(&other.dist)
            .then_with(|| self.idx.cmp(&other.idx))
    }
}

struct Brain {
    mems: Vec<Memory>,
    next_id: u64,
    idf: HashMap<String, f32>,
    vecs: Vec<Vec<f32>>,
    nodes: Vec<Node>,
    entry: Option<usize>,
    max_level: usize,
    rng: XorShift,
}

impl Brain {
    fn new() -> Self {
        Brain {
            mems: Vec::new(),
            next_id: 1,
            idf: HashMap::new(),
            vecs: Vec::new(),
            nodes: Vec::new(),
            entry: None,
            max_level: 0,
            rng: XorShift::new(),
        }
    }

    fn now_secs() -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0)
    }

    // ------------------------------------------------------------ embeddings
    fn idf_for(&self, key: &str) -> f32 {
        match self.idf.get(key) {
            Some(&v) => v,
            // A word never seen before: rare, so it counts a lot.
            None => ((self.mems.len() as f32 + 1.0).ln()) + 1.0,
        }
    }

    fn embed(&self, text: &str) -> Vec<f32> {
        let feats = features(text);
        let mut tf: HashMap<&str, usize> = HashMap::new();
        for f in &feats {
            *tf.entry(f.as_str()).or_insert(0) += 1;
        }
        let mut v = vec![0.0f32; DIM];
        for (feat, count) in &tf {
            // Bigrams count half: they sharpen phrase matches, but a query
            // bigram that matches nothing shouldn't drown out real words.
            let mut w = (1.0 + (*count as f32).ln()) * self.idf_for(feat);
            if feat.starts_with("bi:") {
                w *= 0.5;
            }
            let dim = (fnv1a(feat.as_bytes()) % DIM as u64) as usize;
            v[dim] += w;
        }
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm > 0.0 {
            for x in &mut v {
                *x /= norm;
            }
        } else {
            // Empty after stopword removal (e.g. "the is a"): fall back to
            // hashing the raw text so the memory is still findable.
            let dim = (fnv1a(text.as_bytes()) % DIM as u64) as usize;
            v[dim] = 1.0;
        }
        v
    }

    fn cosine(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
    }

    fn dist_to(&self, q: &[f32], idx: usize) -> f32 {
        1.0 - Self::cosine(q, &self.vecs[idx])
    }

    // ------------------------------------------------------------ corpus ops
    fn add(&mut self, text: String) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        self.mems.push(Memory {
            id,
            created: Self::now_secs(),
            text,
        });
        self.rebuild();
        id
    }

    fn forget(&mut self, id: u64) -> bool {
        let before = self.mems.len();
        self.mems.retain(|m| m.id != id);
        if self.mems.len() == before {
            return false;
        }
        self.rebuild();
        true
    }

    /// Recompute IDF + all vectors + the whole HNSW graph from scratch.
    /// Cheap for a personal memory (thousands of items), and always correct.
    fn rebuild(&mut self) {
        // Document frequencies: in how many memories does each feature occur?
        let mut df: HashMap<String, usize> = HashMap::new();
        for m in &self.mems {
            let feats = features(&m.text);
            let mut uniq: HashSet<&str> = HashSet::new();
            for f in &feats {
                if uniq.insert(f.as_str()) {
                    *df.entry(f.clone()).or_insert(0) += 1;
                }
            }
        }
        let n = self.mems.len() as f32;
        self.idf.clear();
        for (feat, count) in &df {
            let v = ((n + 1.0) / (*count as f32 + 1.0)).ln() + 1.0;
            self.idf.insert(feat.clone(), v);
        }
        self.vecs = self.mems.iter().map(|m| self.embed(&m.text)).collect();
        self.build_hnsw();
    }

    // ------------------------------------------------------------ HNSW
    fn random_level(&mut self) -> usize {
        let mut r = self.rng.next_f64();
        if r <= 0.0 {
            r = 1e-12;
        }
        // -ln(uniform) * 1/ln(M): level 0 is common, higher is rare.
        let level = (-r.ln() * (1.0 / (M as f64).ln())) as usize;
        level.min(MAX_LEVEL_CAP)
    }

    fn build_hnsw(&mut self) {
        self.nodes.clear();
        self.entry = None;
        self.max_level = 0;
        for i in 0..self.vecs.len() {
            self.insert_idx(i);
        }
    }

    fn insert_idx(&mut self, i: usize) {
        let level = self.random_level();
        self.nodes.push(Node {
            neighbors: vec![Vec::new(); level + 1],
        });
        let Some(entry) = self.entry else {
            self.entry = Some(i);
            self.max_level = level;
            return;
        };
        let q = self.vecs[i].clone();

        // Greedy walk down from the top layer to just above this node's level.
        let mut cur = entry;
        for layer in (level + 1..=self.max_level).rev() {
            let nearest = self.search_layer(&q, cur, layer, 1);
            cur = nearest[0].0;
        }
        // Connect on every layer this node lives on, top to bottom.
        let top = level.min(self.max_level);
        for layer in (0..=top).rev() {
            let cands = self.search_layer(&q, cur, layer, EF_CONSTRUCTION);
            let m_max = if layer == 0 { M_MAX0 } else { M };
            let chosen: Vec<usize> = cands
                .iter()
                .take(M)
                .map(|c| c.0)
                .filter(|&x| x != i)
                .collect();
            for &nb in &chosen {
                self.nodes[i].neighbors[layer].push(nb);
                self.nodes[nb].neighbors[layer].push(i);
                if self.nodes[nb].neighbors[layer].len() > m_max {
                    self.prune(nb, layer, m_max);
                }
            }
            if self.nodes[i].neighbors[layer].len() > m_max {
                self.prune(i, layer, m_max);
            }
            cur = cands[0].0;
        }
        if level > self.max_level {
            self.max_level = level;
            self.entry = Some(i);
        }
    }

    /// Keep only the `m_max` nearest neighbours of `idx` on `layer`.
    /// (Reverse edges from dropped neighbours linger — the graph gets a
    /// little denser, search stays correct.)
    fn prune(&mut self, idx: usize, layer: usize, m_max: usize) {
        let q = self.vecs[idx].clone();
        let mut nbs = std::mem::take(&mut self.nodes[idx].neighbors[layer]);
        nbs.sort_by(|&a, &b| self.dist_to(&q, a).total_cmp(&self.dist_to(&q, b)));
        nbs.truncate(m_max);
        self.nodes[idx].neighbors[layer] = nbs;
    }

    /// Best-first search of one layer. Returns (node, distance) ascending.
    fn search_layer(&self, q: &[f32], entry: usize, layer: usize, ef: usize) -> Vec<(usize, f32)> {
        let mut visited: HashSet<usize> = HashSet::new();
        visited.insert(entry);
        let mut cand: BinaryHeap<std::cmp::Reverse<Cand>> = BinaryHeap::new();
        let mut res: BinaryHeap<Cand> = BinaryHeap::new(); // worst (largest dist) on top
        let d0 = self.dist_to(q, entry);
        cand.push(std::cmp::Reverse(Cand { dist: d0, idx: entry }));
        res.push(Cand { dist: d0, idx: entry });
        while let Some(std::cmp::Reverse(Cand { dist, idx })) = cand.pop() {
            let worst = res.peek().map(|c| c.dist).unwrap_or(f32::INFINITY);
            if dist > worst && res.len() >= ef {
                break;
            }
            if layer >= self.nodes[idx].neighbors.len() {
                continue;
            }
            for &nb in &self.nodes[idx].neighbors[layer] {
                if !visited.insert(nb) {
                    continue;
                }
                let d = self.dist_to(q, nb);
                let worst_now = res.peek().map(|c| c.dist).unwrap_or(f32::INFINITY);
                if res.len() < ef || d < worst_now {
                    cand.push(std::cmp::Reverse(Cand { dist: d, idx: nb }));
                    res.push(Cand { dist: d, idx: nb });
                    if res.len() > ef {
                        res.pop();
                    }
                }
            }
        }
        let mut out: Vec<(usize, f32)> = res.into_iter().map(|c| (c.idx, c.dist)).collect();
        out.sort_by(|a, b| a.1.total_cmp(&b.1));
        out
    }

    /// HNSW search: greedy descent, then ef-wide search on layer 0.
    /// Returns (memory index, cosine similarity), best first.
    fn search(&self, query: &str, k: usize, ef: usize) -> Vec<(usize, f32)> {
        let Some(entry) = self.entry else {
            return Vec::new();
        };
        let q = self.embed(query);
        let mut cur = entry;
        for layer in (1..=self.max_level).rev() {
            let nearest = self.search_layer(&q, cur, layer, 1);
            cur = nearest[0].0;
        }
        let ef = ef.max(k).max(1);
        self.search_layer(&q, cur, 0, ef)
            .into_iter()
            .take(k)
            .map(|(idx, dist)| (idx, 1.0 - dist))
            .collect()
    }

    /// Brute-force ground truth: score every memory, sort, take top k.
    fn exact_search(&self, query: &str, k: usize) -> Vec<(usize, f32)> {
        let q = self.embed(query);
        let mut scored: Vec<(usize, f32)> = self
            .vecs
            .iter()
            .enumerate()
            .map(|(i, v)| (i, Self::cosine(&q, v)))
            .collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1));
        scored.truncate(k);
        scored
    }

    fn total_edges(&self) -> usize {
        self.nodes
            .iter()
            .flat_map(|n| n.neighbors.iter())
            .map(|l| l.len())
            .sum()
    }

    // ------------------------------------------------------------ persistence
    fn save(&self, path: &str) -> std::io::Result<()> {
        let mut out = String::new();
        out.push_str("#vector-memory-brain v1\n");
        out.push_str(&format!("#next_id {}\n", self.next_id));
        for m in &self.mems {
            out.push_str(&format!("{}\t{}\t{}\n", m.id, m.created, escape(&m.text)));
        }
        fs::write(path, out)
    }

    fn load(path: &str) -> Self {
        let mut brain = Brain::new();
        let Ok(content) = fs::read_to_string(path) else {
            return brain;
        };
        for line in content.lines() {
            if let Some(rest) = line.strip_prefix("#next_id ") {
                if let Ok(n) = rest.trim().parse::<u64>() {
                    brain.next_id = n;
                }
                continue;
            }
            if line.starts_with('#') || line.trim().is_empty() {
                continue;
            }
            let mut parts = line.splitn(3, '\t');
            let (Some(id_s), Some(created_s), Some(text_s)) = (parts.next(), parts.next(), parts.next()) else {
                continue;
            };
            let (Ok(id), Ok(created)) = (id_s.parse::<u64>(), created_s.parse::<u64>()) else {
                continue;
            };
            brain.mems.push(Memory {
                id,
                created,
                text: unescape(text_s),
            });
            if id >= brain.next_id {
                brain.next_id = id + 1;
            }
        }
        brain.rebuild();
        brain
    }
}

fn escape(s: &str) -> String {
    s.replace('\\', "\\\\")
        .replace('\t', "\\t")
        .replace('\n', "\\n")
        .replace('\r', "\\r")
}

fn unescape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('t') => out.push('\t'),
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some('\\') => out.push('\\'),
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
                None => out.push('\\'),
            }
        } else {
            out.push(c);
        }
    }
    out
}

// ---------------------------------------------------------------- CLI
fn usage() -> ! {
    eprintln!("vector-memory-brain — a tiny vector DB (hashed TF-IDF + HNSW), std-only");
    eprintln!();
    eprintln!("  remember <text...>      store a memory");
    eprintln!("  recall <query...>      find similar memories (HNSW search)");
    eprintln!("  recall --exact <query> same, brute-force (ground truth)");
    eprintln!("  recall -n 5 <query>    show top 5 instead of top 3");
    eprintln!("  list                   show every memory");
    eprintln!("  forget <id>            delete one memory");
    eprintln!("  stats                  counts + index shape");
    eprintln!("  demo                   in-memory demo + HNSW vs exact check");
    eprintln!();
    eprintln!("  --db <path>  use a different database file (default: memories.db)");
    std::process::exit(2);
}

fn main() {
    let mut args: Vec<String> = env::args().skip(1).collect();

    // Global --db flag, anywhere in the args.
    let mut db = DEFAULT_DB.to_string();
    if let Some(pos) = args.iter().position(|a| a == "--db") {
        if pos + 1 < args.len() {
            db = args[pos + 1].clone();
            args.remove(pos + 1);
            args.remove(pos);
        }
    }

    let Some(cmd) = args.first().cloned() else {
        usage();
    };
    let rest = &args[1..];

    match cmd.as_str() {
        "remember" => {
            let text = rest.join(" ");
            if text.trim().is_empty() {
                eprintln!("remember needs some text: remember I love dosa");
                std::process::exit(2);
            }
            let mut brain = Brain::load(&db);
            let id = brain.add(text);
            if let Err(e) = brain.save(&db) {
                eprintln!("could not save {}: {}", db, e);
                std::process::exit(1);
            }
            println!("🧠 remembered #{} ({} memories, {}-dim vectors)", id, brain.mems.len(), DIM);
        }
        "recall" => {
            let mut top = 3usize;
            let mut exact = false;
            let mut query_parts: Vec<&str> = Vec::new();
            let mut i = 0;
            while i < rest.len() {
                match rest[i].as_str() {
                    "-n" | "--top" => {
                        if i + 1 < rest.len() {
                            top = rest[i + 1].parse().unwrap_or(3).max(1);
                            i += 2;
                        } else {
                            i += 1;
                        }
                    }
                    "--exact" => {
                        exact = true;
                        i += 1;
                    }
                    other => {
                        query_parts.push(other);
                        i += 1;
                    }
                }
            }
            let query = query_parts.join(" ");
            if query.trim().is_empty() {
                eprintln!("recall needs a query: recall best dosa place");
                std::process::exit(2);
            }
            let brain = Brain::load(&db);
            if brain.mems.is_empty() {
                println!("no memories yet — try: remember <something>");
                return;
            }
            let hits = if exact {
                brain.exact_search(&query, top)
            } else {
                brain.search(&query, top, 16)
            };
            println!(
                "🔍 \"{}\" — top {} ({})",
                query,
                hits.len(),
                if exact { "exact brute-force" } else { "HNSW" }
            );
            for (rank, (idx, sim)) in hits.iter().enumerate() {
                let m = &brain.mems[*idx];
                println!("  {}. [{:.4}] #{}  {}", rank + 1, sim, m.id, m.text);
            }
        }
        "list" => {
            let brain = Brain::load(&db);
            if brain.mems.is_empty() {
                println!("no memories yet.");
                return;
            }
            for m in &brain.mems {
                println!("#{}  {}", m.id, m.text);
            }
            println!("({} memories)", brain.mems.len());
        }
        "forget" => {
            let Some(id_s) = rest.first() else {
                eprintln!("forget needs an id: forget 3");
                std::process::exit(2);
            };
            let Ok(id) = id_s.parse::<u64>() else {
                eprintln!("forget needs a number, got '{}'", id_s);
                std::process::exit(2);
            };
            let mut brain = Brain::load(&db);
            if brain.forget(id) {
                let _ = brain.save(&db);
                println!("🗑️ forgot #{} ({} memories left)", id, brain.mems.len());
            } else {
                println!("no memory #{} — list to see the ids", id);
            }
        }
        "stats" => {
            let brain = Brain::load(&db);
            println!("🧠 vector-memory-brain");
            println!("  memories:      {}", brain.mems.len());
            println!("  dimensions:    {}", DIM);
            println!("  vocab size:    {} features", brain.idf.len());
            println!("  hnsw layers:   0..={}", brain.max_level);
            println!("  hnsw edges:    {}", brain.total_edges());
            println!("  entry point:   {:?}", brain.entry.map(|i| brain.mems[i].id));
            println!("  database:      {}", db);
        }
        "demo" => demo(),
        "help" | "-h" | "--help" => usage(),
        other => {
            eprintln!("unknown command '{}'", other);
            usage();
        }
    }
}

// ---------------------------------------------------------------- demo
fn demo() {
    let mut brain = Brain::new();
    let seeds = [
        "I love eating masala dosa with sambar for breakfast",
        "My favourite cricket player is Virat Kohli, best chaser ever",
        "Bug bounty tip: always check JavaScript files for leaked API keys",
        "Rust is fast because it has no garbage collector and no runtime",
        "The best dosa place in Kottayam is near the bus stand",
        "Subdomain enumeration finds hidden servers before anyone else",
        "MS Dhoni finishes matches with a helicopter shot",
        "Python is slow but great for quick scripts and automation",
        "Kerala fish curry with kappa is my comfort food",
        "Nuclei templates scan websites for known vulnerabilities fast",
        "Go compiles quickly and is good for backend servers",
        "I need to buy a new phone with 512GB storage next month",
    ];
    for s in seeds {
        brain.add(s.to_string());
    }
    println!("🧠 seeded {} memories, HNSW layers 0..={}", brain.mems.len(), brain.max_level);
    let queries = [
        ("best dosa food", "dosa / food memory"),
        ("javascript secrets hacking", "bug bounty memory"),
        ("fast compiled programming language", "Rust / Go memory"),
        ("cricket finisher helicopter shot", "Dhoni memory"),
    ];
    let mut agree = 0;
    for (q, expect) in queries {
        let hnsw = brain.search(q, 1, 16);
        let exact = brain.exact_search(q, 1);
        let hnsw_top = hnsw.first().map(|(i, _)| brain.mems[*i].id);
        let exact_top = exact.first().map(|(i, _)| brain.mems[*i].id);
        let ok = hnsw_top == exact_top;
        if ok {
            agree += 1;
        }
        println!();
        println!("🔍 \"{}\"  (expect: {})", q, expect);
        for (idx, sim) in brain.search(q, 3, 16) {
            println!("   [{:.4}] #{}  {}", sim, brain.mems[idx].id, brain.mems[idx].text);
        }
        println!(
            "   HNSW top-1 {} exact top-1 → {}",
            if ok { "==" } else { "!=" },
            if ok { "agree ✓" } else { "MISMATCH ✗" }
        );
    }
    println!();
    println!("HNSW vs exact agreement: {}/{} queries", agree, queries.len());
    println!("Try it yourself: remember <text>  then  recall <query>");
}

// ---------------------------------------------------------------- tests
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokenizer_drops_stopwords_and_lowercases() {
        let t = tokenize("The QUICK Brown Fox jumps over the lazy dog!");
        assert!(t.contains(&"quick".to_string()));
        assert!(t.contains(&"brown".to_string()));
        assert!(t.contains(&"lazy".to_string()));
        assert!(!t.contains(&"the".to_string()));
    }

    #[test]
    fn embedding_is_unit_length_and_self_similar() {
        let mut b = Brain::new();
        b.add("masala dosa with sambar".to_string());
        b.add("virat kohli cricket century".to_string());
        let v = &b.vecs[0];
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-5, "norm was {}", norm);
        assert!((Brain::cosine(v, v) - 1.0).abs() < 1e-5);
    }

    #[test]
    fn similar_topics_score_higher_than_unrelated() {
        let mut b = Brain::new();
        b.add("masala dosa sambar breakfast".to_string());
        b.add("cricket virat kohli batting".to_string());
        let q = b.embed("best dosa breakfast food");
        let dosa = Brain::cosine(&q, &b.vecs[0]);
        let cricket = Brain::cosine(&q, &b.vecs[1]);
        assert!(dosa > cricket, "dosa {} vs cricket {}", dosa, cricket);
    }

    #[test]
    fn hnsw_agrees_with_exact_on_top1() {
        let mut b = Brain::new();
        let topics = [
            "dosa sambar breakfast kerala food",
            "cricket kohli batting century",
            "rust programming fast systems language",
            "python scripting automation easy",
            "bug bounty javascript api keys recon",
            "football messi goal dribbling",
            "biryani rice chicken spicy hyderabad",
            "go backend server concurrency",
            "hacking nuclei vulnerability scan",
            "chess opening gambit strategy",
            "malayalam movie mammootty acting",
            "gym workout protein muscle training",
            "fish curry kappa kerala lunch",
            "javascript web frontend react",
            "dhoni helicopter shot finisher",
            "subdomain enumeration dns recon",
            "coffee filter strong morning",
            "blockchain bitcoin wallet crypto",
            "photography lens portrait light",
            "train travel india ticket booking",
        ];
        for t in topics {
            b.add(t.to_string());
        }
        for q in [
            "best breakfast dosa",
            "fast systems programming",
            "cricket batting star",
            "find hidden subdomains",
            "spicy chicken rice dish",
        ] {
            let h = b.search(q, 1, 16);
            let e = b.exact_search(q, 1);
            // Only meaningful when the best match actually matches: with
            // zero overlap every score is 0 and any top-1 is a tie.
            if let Some((_, top_score)) = e.first() {
                if *top_score > 0.05 {
                    assert_eq!(
                        h.first().map(|x| x.0),
                        e.first().map(|x| x.0),
                        "HNSW top-1 != exact top-1 for query '{}'",
                        q
                    );
                }
            }
        }
        // Stemming check: "subdomains" must find the subdomain memory.
        let e = b.exact_search("find hidden subdomains", 1);
        assert_eq!(b.mems[e[0].0].text, "subdomain enumeration dns recon");
    }

    #[test]
    fn save_load_roundtrip_keeps_text() {
        let dir = std::env::temp_dir().join(format!("vmb-test-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("mem.db");
        let path_s = path.to_string_lossy().to_string();
        let mut b = Brain::new();
        b.add("hello\ttab and\nnewline \\ backslash".to_string());
        b.add("plain memory".to_string());
        b.save(&path_s).unwrap();
        let b2 = Brain::load(&path_s);
        assert_eq!(b2.mems.len(), 2);
        assert_eq!(b2.mems[0].text, "hello\ttab and\nnewline \\ backslash");
        assert_eq!(b2.mems[1].text, "plain memory");
        assert_eq!(b2.next_id, 3);
        let _ = std::fs::remove_dir_all(&dir);
    }


    #[test]
    fn forget_removes_and_rebuilds() {
        let mut b = Brain::new();
        let id = b.add("dosa breakfast".to_string());
        b.add("cricket kohli".to_string());
        assert!(b.forget(id));
        assert_eq!(b.mems.len(), 1);
        assert!(!b.forget(id));
        assert_eq!(b.search("dosa", 1, 16).len(), 1);
    }
}
