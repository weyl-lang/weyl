//! Packed 𝔽₂ elimination shared by boundary syndromes and bond relations.

#[derive(Debug, Clone)]
pub(crate) struct BitVecRow {
    words: Vec<u64>,
}

impl BitVecRow {
    pub(crate) fn zeros(n_bits: usize) -> Self {
        let n_words = n_bits.div_ceil(64).max(1);
        Self {
            words: vec![0u64; n_words],
        }
    }

    #[inline]
    pub(crate) fn get(&self, bit: usize) -> u8 {
        ((self.words[bit >> 6] >> (bit & 63)) & 1) as u8
    }

    #[inline]
    pub(crate) fn set(&mut self, bit: usize) {
        self.words[bit >> 6] |= 1u64 << (bit & 63);
    }

    fn xor_assign(&mut self, other: &Self) {
        for (a, &b) in self.words.iter_mut().zip(&other.words) {
            *a ^= b;
        }
    }

    pub(crate) fn is_zero(&self) -> bool {
        self.words.iter().all(|&w| w == 0)
    }

    pub(crate) fn dot_mod2(&self, other: &Self) -> u8 {
        let mut parity = 0u32;
        for (&a, &b) in self.words.iter().zip(&other.words) {
            parity ^= (a & b).count_ones() & 1;
        }
        parity as u8
    }
}

/// Reduce a matrix in place and return the pivot positions.
pub(crate) fn rref(mat: &mut [BitVecRow], n_bits: usize) -> Vec<(usize, usize)> {
    let mut pivots: Vec<(usize, usize)> = Vec::new(); // (row_idx, pivot_col)
    let mut r = 0usize;

    for col in 0..n_bits {
        if r >= mat.len() {
            break;
        }
        let Some(piv_rel) = (r..mat.len()).find(|&rr| mat[rr].get(col) == 1) else {
            continue;
        };
        mat.swap(r, piv_rel);
        let piv_row = mat[r].clone();
        for (rr, row) in mat.iter_mut().enumerate() {
            if rr != r && row.get(col) == 1 {
                row.xor_assign(&piv_row);
            }
        }
        pivots.push((r, col));
        r += 1;
    }

    pivots
}

/// Basis of the right kernel of a binary matrix.
pub(crate) fn f2_nullspace(mut mat: Vec<BitVecRow>, n_bits: usize) -> Vec<BitVecRow> {
    let pivots = rref(&mut mat, n_bits);
    let mut is_pivot_col = vec![false; n_bits];
    for &(_, c) in &pivots {
        is_pivot_col[c] = true;
    }

    let mut basis = Vec::new();
    // The index addresses the pivot table and the bit columns.
    for (free_col, &is_pivot) in is_pivot_col.iter().enumerate() {
        if is_pivot {
            continue;
        }
        let mut v = BitVecRow::zeros(n_bits);
        v.set(free_col);
        for &(row_idx, piv_col) in &pivots {
            if mat[row_idx].get(free_col) == 1 {
                v.set(piv_col);
            }
        }
        basis.push(v);
    }
    basis
}
