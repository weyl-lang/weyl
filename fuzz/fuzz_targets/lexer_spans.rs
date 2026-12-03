#![no_main]

use libfuzzer_sys::fuzz_target;
use weyl_syntax::lex;

fuzz_target!(|data: &[u8]| {
    if let Ok(src) = std::str::from_utf8(data) {
        let tokens = lex(src);
        let mut cursor = 0usize;
        let mut reconstructed = String::with_capacity(src.len());
        for tok in &tokens {
            assert_eq!(tok.start as usize, cursor);
            let end = cursor + tok.text.len();
            assert!(end <= src.len());
            assert_eq!(tok.text, &src[cursor..end]);
            reconstructed.push_str(tok.text);
            cursor = end;
        }
        assert_eq!(cursor, src.len());
        assert_eq!(reconstructed, src);
    }
});
