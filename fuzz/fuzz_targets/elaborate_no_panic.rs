#![no_main]

use libfuzzer_sys::fuzz_target;
use weyl_hir::elaborate;
use weyl_syntax::{FileId, parse};

fuzz_target!(|data: &[u8]| {
    if let Ok(src) = std::str::from_utf8(data) {
        let parsed = parse(src, FileId(0));
        let _ = elaborate(&parsed.syntax(), FileId(0));
    }
});
