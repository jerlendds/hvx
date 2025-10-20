use hvx::{
    append_token_bhv, decode_bhv_sentence, encode_tokens_bhv, shift_bhv, tokenize_simple,
    ItemMemoryB, Perm,
};

fn main() {
    let d = 8192;
    let perm_seed = 123;
    let perm = Perm::new(d, perm_seed);
    let mut im = ItemMemoryB::new();

    let toks = tokenize_simple("sometimes wish i was retarded");
    let hv = encode_tokens_bhv(&toks, d, &perm, &mut im);

    let hv_shifted = shift_bhv(&hv, &perm, 28);
    let (decoded_shift, trip_shift) = decode_bhv_sentence(&hv_shifted, &im, &perm, toks.len());
    println!("[shift+1]  {}", decoded_shift);
    for (i, t, s) in trip_shift {
        println!("  i={}  s={:.3}  {}", i, s, t);
    }

    let hv_appended = append_token_bhv(&hv, "indeed", toks.len(), d, &perm, &mut im);
    let (decoded_app, trip_app) = decode_bhv_sentence(&hv_appended, &im, &perm, toks.len() + 1);
    println!("[append]   {}", decoded_app);
    for (i, t, s) in trip_app {
        println!("  i={}  s={:.3}  {}", i, s, t);
    }
}
