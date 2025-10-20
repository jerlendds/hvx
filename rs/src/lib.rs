use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rand_distr::{Distribution, Normal};

use std::collections::HashMap;

#[derive(Clone, Debug)]
pub struct HV {
    pub v: Vec<f32>,
}

#[derive(Clone, Debug)]
pub struct BHV {
    pub v: Vec<i8>,
}

pub fn zeros(d: usize) -> HV {
    HV { v: vec![0.0; d] }
}

pub fn random_hrr(d: usize, seed: u64) -> HV {
    let mut rng = StdRng::seed_from_u64(seed);
    let normal = Normal::new(0.0, 1.0).unwrap();
    let mut v: Vec<f32> = (0..d).map(|_| normal.sample(&mut rng) as f32).collect();
    l2_normalize_inplace(&mut v);
    HV { v }
}

pub fn random_bipolar(d: usize, seed: u64) -> BHV {
    let mut rng = StdRng::seed_from_u64(seed);
    BHV {
        v: (0..d)
            .map(|_| if rng.gen::<bool>() { 1 } else { -1 })
            .collect(),
    }
}

pub fn sign_to_bipolar(x: &[f32]) -> BHV {
    BHV {
        v: x.iter().map(|&t| if t >= 0.0 { 1 } else { -1 }).collect(),
    }
}

pub fn bipolar_to_f32(x: &BHV) -> HV {
    HV {
        v: x.v.iter().map(|&b| b as f32).collect(),
    }
}

pub fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let mut dot = 0.0;
    let mut na = 0.0;
    let mut nb = 0.0;
    for i in 0..a.len() {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    dot / (na.sqrt() * nb.sqrt() + 1e-9)
}

pub fn hamming(a: &BHV, b: &BHV) -> f32 {
    let d = a.v.len();
    let eq = a.v.iter().zip(&b.v).filter(|(x, y)| x == y).count();
    1.0 - (eq as f32 / d as f32) // distance in [0,1]
}

fn l2_normalize_inplace(v: &mut [f32]) {
    let n: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt() + 1e-9;
    for x in v.iter_mut() {
        *x /= n;
    }
}

// ---------- superposition / binding / permutation ----------

pub fn bundle_real(xs: &[&HV]) -> HV {
    let d = xs[0].v.len();
    let mut acc = vec![0.0; d];
    for x in xs {
        for i in 0..d {
            acc[i] += x.v[i];
        }
    }
    l2_normalize_inplace(&mut acc);
    HV { v: acc }
}

pub fn bundle_bipolar(xs: &[&BHV]) -> BHV {
    let d = xs[0].v.len();
    let mut acc = vec![0i32; d];
    for x in xs {
        for i in 0..d {
            acc[i] += x.v[i] as i32;
        }
    }
    BHV {
        v: acc
            .into_iter()
            .map(|s| if s >= 0 { 1 } else { -1 })
            .collect(),
    }
}

pub fn circ_conv(a: &HV, b: &HV) -> HV {
    let d = a.v.len();
    let mut out = vec![0.0; d];
    for i in 0..d {
        let mut s = 0.0;
        for k in 0..d {
            s += a.v[k] * b.v[(d + i - k) % d];
        }
        out[i] = s;
    }
    l2_normalize_inplace(&mut out);
    HV { v: out }
}

pub fn circ_corr(a: &HV, b: &HV) -> HV {
    let d = a.v.len();
    let mut out = vec![0.0; d];
    for i in 0..d {
        let mut s = 0.0;
        for k in 0..d {
            s += a.v[k] * b.v[(k + i) % d];
        }
        out[i] = s;
    }
    l2_normalize_inplace(&mut out);
    HV { v: out }
}

// Binary binding (XOR) for BHV
pub fn xor(a: &BHV, b: &BHV) -> BHV {
    BHV {
        v: a.v
            .iter()
            .zip(&b.v)
            .map(|(x, y)| if x == y { -1 } else { 1 })
            .collect(),
    }
}

// Fixed random permutation of indices
pub struct Perm {
    p: Vec<usize>,
    inv: Vec<usize>,
}

impl Perm {
    pub fn new(d: usize, seed: u64) -> Self {
        let mut idx: Vec<usize> = (0..d).collect();
        let mut rng = StdRng::seed_from_u64(seed);
        idx.shuffle(&mut rng); // <- requires SliceRandom
        let mut inv = vec![0; d];
        for (k, &i) in idx.iter().enumerate() {
            inv[i] = k;
        }
        Self { p: idx, inv }
    }
    pub fn apply_real(&self, x: &HV) -> HV {
        HV {
            v: self.p.iter().map(|&i| x.v[i]).collect(),
        }
    }
    pub fn invert_real(&self, x: &HV) -> HV {
        let mut out = vec![0.0; x.v.len()];
        for (k, &i) in self.p.iter().enumerate() {
            out[i] = x.v[k];
        }
        HV { v: out }
    }
    pub fn apply_bin(&self, x: &BHV) -> BHV {
        BHV {
            v: self.p.iter().map(|&i| x.v[i]).collect(),
        }
    }
    pub fn invert_bin(&self, x: &BHV) -> BHV {
        let mut out = vec![0i8; x.v.len()];
        for (k, &i) in self.p.iter().enumerate() {
            out[i] = x.v[k];
        }
        BHV { v: out }
    }
}

pub struct RFF {
    w: Vec<Vec<f32>>, // [D][n]
    b: Vec<f32>,
}

impl RFF {
    pub fn new(d: usize, n: usize, seed: u64) -> Self {
        let mut rng = StdRng::seed_from_u64(seed);
        let normal = Normal::new(0.0, 1.0).unwrap();
        let w = (0..d)
            .map(|_| (0..n).map(|_| normal.sample(&mut rng) as f32).collect())
            .collect();
        let b = (0..d)
            .map(|_| rng.gen::<f32>() * (2.0 * std::f32::consts::PI))
            .collect();
        Self { w, b }
    }
    pub fn encode(&self, x: &[f32]) -> BHV {
        let d = self.w.len();
        let mut out = Vec::with_capacity(d);
        for i in 0..d {
            let dot: f32 = self.w[i].iter().zip(x).map(|(a, b)| a * b).sum();
            let v = (dot + self.b[i]).cos();
            out.push(if v >= 0.0 { 1 } else { -1 });
        }
        BHV { v: out }
    }
}

// ---------- Memories ----------

pub struct ItemMemoryB {
    map: HashMap<String, BHV>,
}

impl ItemMemoryB {
    pub fn new() -> Self {
        Self {
            map: HashMap::new(),
        }
    }
    pub fn insert(&mut self, k: &str, hv: BHV) {
        self.map.insert(k.to_string(), hv);
    }
    pub fn nearest(&self, q: &BHV) -> Option<(String, f32)> {
        self.map
            .iter()
            .map(|(k, v)| {
                let sim = 1.0 - hamming(q, v); // similarity
                (k.clone(), sim)
            })
            .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
    }
    /// Insert token if missing, using deterministic FNV-1a seed.
    pub fn get_or_insert_token(&mut self, token: &str, d: usize) -> &BHV {
        if !self.map.contains_key(token) {
            let hv = random_bipolar(d, fnv1a64(token));
            self.map.insert(token.to_string(), hv);
        }
        self.map.get(token).unwrap()
    }
}

pub struct ItemMemoryR {
    map: HashMap<String, HV>,
}

impl ItemMemoryR {
    pub fn new() -> Self {
        Self {
            map: HashMap::new(),
        }
    }
    pub fn insert(&mut self, k: &str, hv: HV) {
        self.map.insert(k.to_string(), hv);
    }
    pub fn nearest(&self, q: &HV) -> Option<(String, f32)> {
        self.map
            .iter()
            .map(|(k, v)| (k.clone(), cosine(&q.v, &v.v)))
            .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
    }
}

pub struct AssocMem {
    keys: Vec<HV>,
    vals: Vec<HV>,
}

impl AssocMem {
    pub fn new() -> Self {
        Self {
            keys: vec![],
            vals: vec![],
        }
    }
    pub fn insert(&mut self, k: HV, v: HV) {
        self.keys.push(k);
        self.vals.push(v);
    }
    pub fn query(&self, q: &HV) -> HV {
        let mut acc = zeros(self.vals[0].v.len());
        for (k, v) in self.keys.iter().zip(self.vals.iter()) {
            let w = cosine(&q.v, &k.v).max(0.0); // ReLUed cosine as soft weight
            for i in 0..acc.v.len() {
                acc.v[i] += w * v.v[i];
            }
        }
        l2_normalize_inplace(&mut acc.v);
        acc
    }
}

fn fnv1a64(s: &str) -> u64 {
    let mut hash: u64 = 0xcbf29ce484222325; // offset basis
    let prime: u64 = 0x00000100000001B3; // FNV prime
    for b in s.as_bytes() {
        hash ^= *b as u64;
        hash = hash.wrapping_mul(prime);
    }
    hash
}

pub fn tokenize_simple(s: &str) -> Vec<String> {
    fn clean(tok: &str) -> String {
        let t = tok.trim_matches(|c: char| !c.is_alphanumeric() && c != '_');
        t.to_lowercase()
    }
    s.split_whitespace()
        .map(clean)
        .filter(|t| !t.is_empty())
        .collect()
}

impl Perm {
    pub fn apply_pow_bin(&self, x: &BHV, k: usize) -> BHV {
        let mut out = x.clone();
        for _ in 0..k {
            out = self.apply_bin(&out);
        }
        out
    }
    pub fn apply_pow_real(&self, x: &HV, k: usize) -> HV {
        let mut out = x.clone();
        for _ in 0..k {
            out = self.apply_real(&out);
        }
        out
    }
}

pub fn encode_tokens_bhv(tokens: &[String], d: usize, perm: &Perm, im: &mut ItemMemoryB) -> BHV {
    let mut acc = vec![0i32; d];
    for (i, tok) in tokens.iter().enumerate() {
        let thv = im.get_or_insert_token(tok, d).clone();
        let pos = perm.apply_pow_bin(&thv, i);
        for j in 0..d {
            acc[j] += pos.v[j] as i32;
        }
    }
    BHV {
        v: acc
            .into_iter()
            .map(|s| if s >= 0 { 1 } else { -1 })
            .collect(),
    }
}

/// Convenience: String → BHV using `tokenize_simple`.
pub fn encode_string_bhv(
    tokens: Vec<String>,
    d: usize,
    perm_seed: u64,
    im: &mut ItemMemoryB,
) -> BHV {
    let perm = Perm::new(d, perm_seed);
    encode_tokens_bhv(&tokens, d, &perm, im)
}

#[inline]
fn hamming_sim(a: &BHV, b: &BHV) -> f32 {
    1.0 - hamming(a, b)
}

#[inline]
fn perm_pow_bin(perm: &Perm, x: &BHV, k: usize) -> BHV {
    let mut out = x.clone();
    for _ in 0..k {
        out = perm.apply_bin(&out);
    }
    out
}

#[inline]
fn sign_from_votes(v: &[i32]) -> BHV {
    BHV {
        v: v.iter().map(|&s| if s >= 0 { 1 } else { -1 }).collect(),
    }
}

pub fn decode_bhv_greedy(
    doc: &BHV,
    im: &ItemMemoryB,
    perm: &Perm,
    max_positions: usize,
    max_tokens: usize,
    score_threshold: f32,
) -> Vec<(usize, String, f32)> {
    let d = doc.v.len();
    // Start with a soft vote accumulator seeded from the observed signs (±1 → ±1 vote).
    let mut votes: Vec<i32> = doc.v.iter().map(|&b| b as i32).collect();
    let mut current = doc.clone();

    let mut out: Vec<(usize, String, f32)> = Vec::new();
    if im.map.is_empty() {
        return out;
    }

    for _step in 0..max_tokens {
        let mut best: Option<(usize, String, f32, BHV)> = None;
        // Brute-force search: for each token and position, pick best match.
        for (tok, thv) in im.map.iter() {
            for i in 0..max_positions {
                let pos_hv = perm_pow_bin(perm, thv, i);
                let s = hamming_sim(&current, &pos_hv);
                if best.as_ref().map_or(true, |b| s > b.2) {
                    best = Some((i, tok.clone(), s, pos_hv));
                }
            }
        }
        let Some((i_best, tok_best, s_best, pos_best)) = best else {
            break;
        };
        if s_best < score_threshold {
            break;
        }

        // Subtract its contribution from the vote accumulator, then refresh current BHV.
        for j in 0..d {
            votes[j] -= pos_best.v[j] as i32;
        }
        current = sign_from_votes(&votes);

        out.push((i_best, tok_best, s_best));
    }

    // Sort by position to reconstruct order.
    out.sort_by_key(|(i, _, _)| *i);
    out
}

pub fn decode_bhv_to_string(
    doc: &BHV,
    im: &ItemMemoryB,
    perm: &Perm,
    max_positions: usize,
    max_tokens: usize,
    score_threshold: f32,
) -> (String, Vec<(usize, String, f32)>) {
    let triples = decode_bhv_greedy(doc, im, perm, max_positions, max_tokens, score_threshold);
    let text = triples
        .iter()
        .map(|(_, t, _)| t.clone())
        .collect::<Vec<_>>()
        .join(" ");
    (text, triples)
}

pub fn decode_bhv_argmax_by_pos(
    doc: &BHV,
    im: &ItemMemoryB,
    perm: &Perm,
    length: usize,
) -> Vec<(usize, String, f32)> {
    let mut out = Vec::with_capacity(length);

    for i in 0..length {
        let mut best: Option<(String, f32)> = None;
        for (tok, thv) in im.map.iter() {
            let pos_hv = perm_pow_bin(perm, thv, i);
            let s = hamming_sim(doc, &pos_hv);
            if best.as_ref().map_or(true, |b| s > b.1) {
                best = Some((tok.clone(), s));
            }
        }
        if let Some((tok, s)) = best {
            out.push((i, tok, s));
        } else {
            // no candidates (empty IM) — push placeholder
            out.push((i, "<unk>".into(), 0.0));
        }
    }

    out
}

pub fn decode_bhv_sentence(
    doc: &BHV,
    im: &ItemMemoryB,
    perm: &Perm,
    length: usize,
) -> (String, Vec<(usize, String, f32)>) {
    let triples = decode_bhv_argmax_by_pos(doc, im, perm, length);
    let text = triples
        .iter()
        .map(|(_, t, _)| t.clone())
        .collect::<Vec<_>>()
        .join(" ");
    (text, triples)
}

pub fn shift_bhv(doc: &BHV, perm: &Perm, k: usize) -> BHV {
    perm_pow_bin(perm, doc, k)
}

pub fn append_token_bhv(
    doc: &BHV,
    token: &str,
    pos: usize,
    d: usize,
    perm: &Perm,
    im: &mut ItemMemoryB,
) -> BHV {
    let mut votes: Vec<i32> = doc.v.iter().map(|&b| b as i32).collect();
    let thv = im.get_or_insert_token(token, d).clone();
    let placed = perm_pow_bin(perm, &thv, pos);
    for j in 0..d {
        votes[j] += placed.v[j] as i32;
    }
    sign_from_votes(&votes)
}

/// Packed as Vec<u64>, D is multiple of 64, wrap-around boundary.
#[derive(Clone)]
struct HV {
    lanes: Vec<u64>,
    bits: usize,
}

fn rotate_left_1(x: &[u64]) -> Vec<u64> {
    let n = x.len();
    let mut y = vec![0u64; n];
    for i in 0..n {
        // carry from previous lane (wrap)
        let prev = if i == 0 { x[n - 1] } else { x[i - 1] };
        y[i] = (x[i] << 1) | (prev >> 63);
    }
    y
}

fn rotate_right_1(x: &[u64]) -> Vec<u64> {
    let n = x.len();
    let mut y = vec![0u64; n];
    for i in 0..n {
        let next = if i + 1 == n { x[0] } else { x[i + 1] };
        y[i] = (x[i] >> 1) | (next << 63);
    }
    y
}

/// One Rule-30 step: next = L ^ (C | R)
fn rule30_step(hv: &HV) -> HV {
    let L = rotate_left_1(&hv.lanes);
    let R = rotate_right_1(&hv.lanes);
    let mut nxt = Vec::with_capacity(hv.lanes.len());
    for ((l, c), r) in L.iter().zip(&hv.lanes).zip(&R) {
        nxt.push(l ^ (c | r));
    }
    HV {
        lanes: nxt,
        bits: hv.bits,
    }
}

/// Fast XOR binding
fn bind(a: &HV, b: &HV) -> HV {
    let lanes = a.lanes.iter().zip(&b.lanes).map(|(x, y)| x ^ y).collect();
    HV {
        lanes,
        bits: a.bits,
    }
}

/// Majority bundling with tie-breaker from a PRF bitstream
fn bundle(hvs: &[HV], tiebreaker: &HV) -> HV {
    let nlanes = hvs[0].lanes.len();
    let mut out = vec![0u64; nlanes];
    for lane in 0..nlanes {
        let mut ones = [0u32; 64];
        for hv in hvs {
            let w = hv.lanes[lane];
            for b in 0..64 {
                ones[b] += ((w >> b) & 1) as u32;
            }
        }
        let half = (hvs.len() / 2) as u32;
        let mut w = 0u64;
        for b in 0..64 {
            let bit = if ones[b] > half {
                1
            } else if ones[b] < half {
                0
            } else {
                // tie: use tiebreaker bit
                ((tiebreaker.lanes[lane] >> b) & 1) as u64
            };
            w |= bit << b;
        }
        out[lane] = w;
    }
    HV {
        lanes: out,
        bits: hvs[0].bits,
    }
}
