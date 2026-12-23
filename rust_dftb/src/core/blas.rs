//! Thin f64 BLAS-3 wrappers over the OpenBLAS already linked through `openblas-src` (column-major).
//! Only what the dense Hessian needs; dimensions are asserted because the FFI cannot check them.

use std::os::raw::{c_char, c_int};

extern "C" {
    fn dgemm_(ta: *const c_char, tb: *const c_char, m: *const c_int, n: *const c_int, k: *const c_int, alpha: *const f64, a: *const f64, lda: *const c_int, b: *const f64, ldb: *const c_int, beta: *const f64, c: *mut f64, ldc: *const c_int);
    fn dsyrk_(uplo: *const c_char, trans: *const c_char, n: *const c_int, k: *const c_int, alpha: *const f64, a: *const f64, lda: *const c_int, beta: *const f64, c: *mut f64, ldc: *const c_int);
}

/// `C[m×n] += alpha · A[k×m]ᵀ · B[k×n]`, leading dimensions `lda, ldb, ldc`.
#[allow(clippy::too_many_arguments)]
pub fn gemm_tn_add(m: usize, n: usize, k: usize, alpha: f64, a: &[f64], lda: usize, b: &[f64], ldb: usize, c: &mut [f64], ldc: usize) {
    if m == 0 || n == 0 || k == 0 { return; }
    assert!(lda >= k && ldb >= k && ldc >= m, "gemm_tn_add: ld ({lda},{ldb},{ldc}) for m={m} n={n} k={k}");
    assert!(a.len() >= lda * (m - 1) + k && b.len() >= ldb * (n - 1) + k && c.len() >= ldc * (n - 1) + m, "gemm_tn_add: buffers ({},{},{}) too short for m={m} n={n} k={k}", a.len(), b.len(), c.len());
    let (t, nn, one) = (b'T' as c_char, b'N' as c_char, 1.0f64);
    unsafe { dgemm_(&t, &nn, &(m as c_int), &(n as c_int), &(k as c_int), &alpha, a.as_ptr(), &(lda as c_int), b.as_ptr(), &(ldb as c_int), &one, c.as_mut_ptr(), &(ldc as c_int)) }
}

/// Lower triangle of `C[n×n] += alpha · A[k×n]ᵀ · A[k×n]`.
pub fn syrk_t_lower_add(n: usize, k: usize, alpha: f64, a: &[f64], lda: usize, c: &mut [f64], ldc: usize) {
    if n == 0 || k == 0 { return; }
    assert!(lda >= k && ldc >= n, "syrk_t_lower_add: ld ({lda},{ldc}) for n={n} k={k}");
    assert!(a.len() >= lda * (n - 1) + k && c.len() >= ldc * (n - 1) + n, "syrk_t_lower_add: buffers ({},{}) too short for n={n} k={k}", a.len(), c.len());
    let (l, t, one) = (b'L' as c_char, b'T' as c_char, 1.0f64);
    unsafe { dsyrk_(&l, &t, &(n as c_int), &(k as c_int), &alpha, a.as_ptr(), &(lda as c_int), &one, c.as_mut_ptr(), &(ldc as c_int)) }
}
