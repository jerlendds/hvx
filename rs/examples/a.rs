use hvx::{decode_bhv_sentence, encode_tokens_bhv, tokenize_simple, ItemMemoryB, Perm};

fn main() {
    let d = 100;
    let mut im = ItemMemoryB::new();
    let perm = Perm::new(d, 123);

    let toks = tokenize_simple("sometimes wish i was retarded");
    let hv = encode_tokens_bhv(&toks, d, &perm, &mut im);

    let (decoded, triples) = decode_bhv_sentence(&hv, &im, &perm, toks.len());
    println!("decoded: {}", decoded);
    for (pos, tok, score) in triples {
        println!("pos={:<2} score={:.3} token={}", pos, score, tok);
    }
}
