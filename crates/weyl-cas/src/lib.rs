//! KIR term-stream symbolic engine (`weyl-cas`).

pub mod kir;
pub mod ladder;
pub mod sort;
pub mod stream;

pub use kir::{KirMachine, KirStats, KirValue, Layout, QTerm, RationalTerm, Source};
pub use ladder::{LadderOp, LadderWord};

pub use sort::{SortStats, SortingSink, WireCoeff, normalize_with, wire_bytes};
pub use stream::{
    CasError, FLAG_IMAGINARY, KirOp, MemBudget, Sector, SourceRef, SpillDir, Stream, StreamId,
    TermHeader, TermRecord, TermSink, VecTermSink, encode_pauli_mono, normalize,
    normalize_naive, source_ref_from_sir,
};

#[cfg(test)]
mod tests {
    use weyl_canonical::{PauliAxis, PauliWord};
    use weyl_num::{Fp, PrimeId};

    use super::*;

    #[test]
    fn term_header_is_8_byte_aligned() {
        assert_eq!(std::mem::align_of::<TermHeader>(), 8);
        assert_eq!(std::mem::size_of::<TermHeader>(), 8);
        let h = TermHeader::new(4, 5, true);
        assert_eq!(h.len % 8, 0);
        assert!(h.is_imaginary());
    }

    #[test]
    fn normalize_merges_like_terms_drops_zeros_and_keeps_imag_separate() {
        let p0 = PrimeId(0);
        let p1 = PrimeId(1);
        let w_a = PauliWord::single(2, PauliAxis::Z);
        let w_b = PauliWord::single(0, PauliAxis::X);
        let w_c = PauliWord::single(1, PauliAxis::Y);

        let mut sink = VecTermSink::new(2);
        // Term w_a pushed twice (sums to 5)
        sink.push(&[Fp::from_i64(2, p0), Fp::from_i64(2, p1)], w_a.as_ref());
        sink.push(&[Fp::from_i64(3, p0), Fp::from_i64(3, p1)], w_a.as_ref());
        // Imaginary component on same w_a must NOT merge with real component!
        sink.push_flagged(
            &[Fp::from_i64(7, p0), Fp::from_i64(7, p1)],
            w_a.as_ref(),
            true,
        );
        // Term w_b cancels to 0 and must be dropped
        sink.push(&[Fp::from_i64(4, p0), Fp::from_i64(4, p1)], w_b.as_ref());
        sink.push(&[Fp::from_i64(-4, p0), Fp::from_i64(-4, p1)], w_b.as_ref());
        // Term w_c appears out of order and must sort before w_a (site 1 < site 2)
        sink.push(&[Fp::from_i64(-1, p0), Fp::from_i64(-1, p1)], w_c.as_ref());

        let out = normalize(sink.finish(), &MemBudget::default(), &SpillDir::default());
        assert!(out.sorted);
        assert_eq!(out.n_terms, 3);
        assert_eq!(out.records[0].mono, w_c.as_ref());
        assert!(!out.records[0].is_imaginary());
        assert_eq!(
            out.records[0].coeff,
            vec![Fp::from_i64(-1, p0), Fp::from_i64(-1, p1)]
        );

        assert_eq!(out.records[1].mono, w_a.as_ref());
        assert!(!out.records[1].is_imaginary());
        assert_eq!(
            out.records[1].coeff,
            vec![Fp::from_i64(5, p0), Fp::from_i64(5, p1)]
        );

        assert_eq!(out.records[2].mono, w_a.as_ref());
        assert!(out.records[2].is_imaginary());
        assert_eq!(
            out.records[2].coeff,
            vec![Fp::from_i64(7, p0), Fp::from_i64(7, p1)]
        );
    }
}
