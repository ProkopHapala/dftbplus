//! Term lists of the kernels in `omm_terms.cl` (host side, no OpenCL): for every output block the pairs (left block, right block) that contribute, listed once per set of supports.
//!
//! Port of `lists()` in `scripts/LBO_ML/lmo_terms.py` without tables group x atom, atom x atom or group x group: every list is a join of two sorted rows (`join`), e.g. projection (g, h): atoms of X_g and atoms of Y_h.
//! `Plan` says which outputs exist and in which order (outputs that share blocks are neighbours), the join finds the terms, `pack` divides them among work-items and work-groups.
//! The join runs on the GPU (`omm_lists.cl`, same order of the terms) or here, threaded over the outputs; `pack` needs only the number of terms of each output.

use super::lmo_topology::{AtomLists, Rows, Supports, NONE};
use crate::core::error::{DftbError, Result};

pub const WF: usize = 32; // work-group of the flat kernels: one warp
pub const WR: usize = 256; // work-group of the residual: 16 chunks x 4 atoms x 4 rows
pub const STAGE_MAX: usize = 223; // staged blocks of the residual, 45 kB of local memory (lmo_terms.py)
pub const KTR: usize = 32; // terms per chunk of the residual
pub const PIECE: usize = 1024; // outputs that rb_pack divides by itself: the last work-group of a piece is half empty on average, 0.5 - 1.5 % of them
const CHUNKS: usize = 65536; // terms per chunk of a flat list = terms / CHUNKS within 4 ..= 12 (lmo_terms.py: 16; at 3000 and 10 000 atoms 12 and 16 are equal within the noise of the runs, with 32 the projections take twice as long)

/// Sorted rows as a join sees them: keys `key[ks * k + ko]`, values `val.0[val.1 * k]` or k itself.
#[derive(Clone, Copy)]
pub struct Csr<'a> { pub ptr: &'a [u32], pub key: &'a [u32], pub ks: usize, pub ko: usize, pub val: Option<(&'a [u32], usize)> }

/// Groups and atoms in clusters of up to four with similar patterns, clusters numbered along a bisection of space. `cat`: four atoms per cluster, NONE = empty; `gord`, `aord`: groups and atoms in this order; `tg`, `ta`: cluster of each.
#[derive(Debug, Clone, Default)]
pub struct Order { pub gord: Vec<u32>, pub tg: Vec<u32>, pub cat: Vec<u32>, pub aord: Vec<u32>, pub ta: Vec<u32> }

/// Rank of every point: neighbours in space become neighbours in the order (`order` in lmo_terms.py).
fn bisect(x: &[[f64; 3]]) -> Vec<usize> {
    fn cut(i: &mut [usize], x: &[[f64; 3]]) {
        if i.len() < 2 { return; }
        let wide = |c: usize| { let (lo, hi) = i.iter().fold((f64::MAX, f64::MIN), |(l, h), &k| (l.min(x[k][c]), h.max(x[k][c]))); hi - lo }; let w = [wide(0), wide(1), wide(2)]; let c = (0..3).fold(0, |a, b| if w[b] > w[a] { b } else { a });
        let h = i.len() / 2; i.select_nth_unstable_by(h, |&a, &b| x[a][c].total_cmp(&x[b][c]).then(a.cmp(&b))); let (l, r) = i.split_at_mut(h); cut(l, x); cut(r, x);
    }
    let mut i: Vec<usize> = (0..x.len()).collect(); cut(&mut i, x); let mut r = vec![0; x.len()]; for (k, &p) in i.iter().enumerate() { r[p] = k; } r
}

/// Rows of `k` in clusters of up to four with similar columns; `t` = its transpose, `x` = place of each row, the sum of `w` in a cluster stays within `cap`. Only rows that share a column are compared. Four numbers per cluster, NONE = empty.
fn clusters(k: &Rows, t: &Rows, x: &[[f64; 3]], w: &[usize], cap: usize) -> Result<Vec<u32>> {
    let n = k.n(); if let Some(i) = (0..n).find(|&i| w[i] > cap) { return Err(DftbError::InvalidInput(format!("lmo_lists::clusters: atom or group {i} needs {} staged blocks, room for {cap} (STAGE_MAX {STAGE_MAX})", w[i]))); }
    let mut by: Vec<usize> = (0..n).collect(); by.sort_by_key(|&i| std::cmp::Reverse(k.row(i).len())); let (mut free, mut common, mut inside) = (vec![true; n], vec![0u32; n], vec![usize::MAX; t.n()]); let (mut seen, mut out): (Vec<usize>, Vec<Vec<usize>>) = (vec![], vec![]);
    for i in by {
        if !free[i] { continue; } let (mut g, mut size, mut s) = (vec![i], 0usize, w[i]); free[i] = false;
        loop {
            for &c in k.row(g[g.len() - 1]) { if inside[c as usize] != i { inside[c as usize] = i; size += 1; for &j in t.row(c as usize) { let j = j as usize; if common[j] == 0 { seen.push(j); } common[j] += 1; } } }
            if g.len() == 4 { break; }
            let Some(&j) = seen.iter().filter(|&&j| free[j] && s + w[j] <= cap).min_by_key(|&&j| (size + k.row(j).len() - 2 * common[j] as usize, j)) else { break }; g.push(j); free[j] = false; s += w[j];
        }
        for j in seen.drain(..) { common[j] = 0; } out.push(g);
    }
    let mid: Vec<[f64; 3]> = out.iter().map(|g| [0, 1, 2].map(|c| g.iter().map(|&i| x[i][c]).sum::<f64>() / g.len() as f64)).collect(); let r = bisect(&mid); let mut v = vec![NONE; 4 * out.len()];
    for (g, r) in out.iter().zip(r) { for (l, &i) in g.iter().enumerate() { v[4 * r + l] = i as u32; } } Ok(v)
}

impl Order {
    pub fn new(s: &Supports, x: &[[f64; 3]]) -> Result<Self> {
        let mid: Vec<[f64; 3]> = (0..s.x.n()).map(|g| { let r = s.x.row(g); [0, 1, 2].map(|c| r.iter().map(|&a| x[a as usize][c]).sum::<f64>() / r.len().max(1) as f64) }).collect(); let wy: Vec<usize> = (0..s.a.n()).map(|a| s.ya.row(a).len()).collect();
        let g4 = clusters(&s.x, &s.a, &mid, &vec![0; s.x.n()], 1)?; let a4 = clusters(&s.a, &s.x, x, &wy, wy.iter().copied().max().unwrap_or(0).max(STAGE_MAX * 4 / 5).min(STAGE_MAX))?; /* room for supports that grow at the next rebuilds */ Ok(Self::from_clusters(&g4, a4, s.x.n(), s.a.n()))
    }
    pub fn from_clusters(g4: &[u32], a4: Vec<u32>, g: usize, n: usize) -> Self {
        let flat = |c: &[u32], n: usize| { let mut t = vec![NONE; n]; let v: Vec<u32> = c.iter().enumerate().filter(|e| *e.1 != NONE).map(|(k, &i)| { t[i as usize] = k as u32 / 4; i }).collect(); (v, t) }; let (gord, tg) = flat(g4, g); let (aord, ta) = flat(&a4, n); Self { gord, tg, cat: a4, aord, ta }
    }
    /// Does the order fit these supports? It is kept over a rebuild as long as the residual finds room for its staged blocks: the order changes the speed, not the result.
    pub fn fits(&self, s: &Supports) -> bool { self.gord.len() == s.x.n() && self.aord.len() == s.a.n() && self.cat.chunks_exact(4).all(|c| c.iter().filter(|&&a| a != NONE).map(|&a| s.ya.row(a as usize).len()).sum::<usize>() <= STAGE_MAX) }
    /// Clusters of atoms with more staged blocks than the residual has room for give atoms away until they fit; those make new clusters of up to four next to them, filled to 4/5 only. `ya[a]` = blocks of H C on atom a. Everything else stays. Returns the number of clusters that had to give.
    pub fn refit(&mut self, ya: &[u32]) -> Result<usize> {
        let w = |a: u32| if a == NONE { 0 } else { ya[a as usize] as usize }; if let Some(a) = ya.iter().position(|&v| v as usize > STAGE_MAX) { return Err(DftbError::InvalidInput(format!("lmo_lists::Order::refit: atom {a} needs {} staged blocks, room for {STAGE_MAX} (STAGE_MAX)", ya[a]))); }
        let (mut cat, mut loose, mut hit): (Vec<u32>, Vec<u32>, usize) = (Vec::with_capacity(self.cat.len() + 64), vec![], 0); let nc = self.cat.len() / 4;
        for (t, c) in self.cat.chunks_exact(4).enumerate() {
            let mut c = [c[0], c[1], c[2], c[3]]; let mut s: usize = c.iter().map(|&a| w(a)).sum(); hit += (s > STAGE_MAX) as usize;
            while s > STAGE_MAX { let k = (0..4).fold(0, |m, k| if w(c[k]) > w(c[m]) { k } else { m }); s -= w(c[k]); loose.push(c[k]); c[k] = NONE; } cat.extend(c);
            if loose.len() >= 4 || (t + 1 == nc && !loose.is_empty()) { let (mut q, mut n, mut sum) = ([NONE; 4], 0, 0); for a in loose.drain(..) { if n == 4 || (n > 0 && sum + w(a) > STAGE_MAX * 4 / 5) { cat.extend(q); (q, n, sum) = ([NONE; 4], 0, 0); } q[n] = a; n += 1; sum += w(a); } cat.extend(q); }
        }
        if hit > 0 { let n = self.ta.len(); let g = std::mem::take(&mut self.gord); let tg = std::mem::take(&mut self.tg); *self = Self::from_clusters(&[], cat, 0, n); (self.gord, self.tg) = (g, tg); } Ok(hit)
    }
}

/// Outputs of all lists in their order. `p`: pairs g <= h of the projections; `f`: all pairs (shift, product); `x`: blocks of X (push, mix, step); `u`: blocks of Y (right products, H C); `d`: symmetric atom pairs of D.
/// Residual: `unit` = (cluster of atoms, group), `rout` = its four outputs (X block or NONE, Y block, 0, 0), `stage` = Y blocks on the atoms of each cluster, `rstage` = first of them per cluster.
#[derive(Debug, Clone, Default)]
pub struct Plan { pub p: Vec<[u32; 4]>, pub f: Vec<[u32; 4]>, pub x: Vec<[u32; 4]>, pub u: Vec<[u32; 4]>, pub d: Vec<[u32; 4]>, pub unit: Vec<[u32; 2]>, pub rout: Vec<[u32; 4]>, pub stage: Vec<u32>, pub first_stage: Vec<u32> }

impl Plan {
    /// `nog`: orbitals of each group. Two threads at most: five independent loops.
    pub fn new(s: &Supports, l: &AtomLists, o: &Order, nog: &[u32], threads: usize) -> Result<Self> {
        let pairs = || { let (mut p, mut f) = (Vec::with_capacity(s.up.len()), Vec::with_capacity(s.o.col.len())); for &g in &o.gord { for k in s.o.range(g as usize) { let h = s.o.col[k]; f.push([k as u32, 0, 0, 0]); if (o.tg[g as usize], g) <= (o.tg[h as usize], h) { p.push([k as u32, s.mir[k], nog[g as usize], 0]); } } } (p, f) };
        let blocks = || { let (mut x, mut u) = (Vec::with_capacity(s.ablk.len()), Vec::with_capacity(s.ywork.len()));
            for &a in &o.aord { let r = s.a.range(a as usize); x.extend(s.ablk[r.clone()].iter().map(|e| [e[0], 0, 0, 0])); let mut k = r.start; for &[y, g] in &s.ywork[s.ya.range(a as usize)] { while k < r.end && s.ablk[k][1] < g { k += 1; } u.push([y, if k < r.end && s.ablk[k][1] == g { s.ablk[k][0] } else { NONE }, 0, 0]); } } (x, u) };
        let density = || { let mut d = Vec::with_capacity(l.h.col.len() / 2 + s.a.n()); for &a in &o.aord { for k in l.h.range(a as usize) { let b = l.h.col[k]; if (o.ta[a as usize], a) <= (o.ta[b as usize], b) { d.push([k as u32, l.hmir[k], 0, 0]); } } } d };
        let residual = || -> Result<_> { let (mut unit, mut rout, mut stage, mut first) = (vec![], vec![], Vec::with_capacity(s.ywork.len()), vec![0u32]);
            for (t, c) in o.cat.chunks_exact(4).enumerate() {
                let mut p = [0; 4]; let mut e = [0; 4]; let mut y = [0; 4]; let mut z = [0; 4]; for l in 0..4 { if c[l] != NONE { let (r, q) = (s.a.range(c[l] as usize), s.ya.range(c[l] as usize)); stage.extend(s.ywork[q.clone()].iter().map(|e| e[0])); (p[l], e[l], y[l], z[l]) = (r.start, r.end, q.start, q.end); } } first.push(stage.len() as u32);
                loop { let g = (0..4).filter(|&l| p[l] < e[l]).map(|l| s.ablk[p[l]][1]).min(); let Some(g) = g else { break }; unit.push([t as u32, g]);
                    for l in 0..4 { if p[l] < e[l] && s.ablk[p[l]][1] == g { while y[l] < z[l] && s.ywork[y[l]][1] < g { y[l] += 1; } if y[l] == z[l] || s.ywork[y[l]][1] != g { return Err(DftbError::InvalidInput(format!("lmo_lists::Plan: group {g} has an orbital block but no block of H C on atom {}", c[l]))); } rout.push([s.ablk[p[l]][0], s.ywork[y[l]][0], 0, 0]); p[l] += 1; } else { rout.push([NONE, 0, 0, 0]); } } }
            } Ok((unit, rout, stage, first)) };
        let ((p, f), d, (x, u), r) = if threads > 1 { std::thread::scope(|t| { let h = t.spawn(|| (pairs(), density())); let b = blocks(); let r = residual(); let (a, d) = h.join().unwrap_or_else(|e| std::panic::resume_unwind(e)); (a, d, b, r) }) } else { (pairs(), density(), blocks(), residual()) };
        let (unit, rout, stage, first_stage) = r?; Ok(Self { p, f, x, u, d, unit, rout, stage, first_stage })
    }
}

/// What list `q` joins: outputs, table output block -> rows (i, j), swapped terms or not, rows A, rows B. `blk`: (row, column) of the blocks of X, Y, O and H. The engine binds the device buffers of the same arrays (`JOINS` in lmo_engine.rs).
pub fn sides<'a>(q: char, p: &'a Plan, s: &'a Supports, l: &'a AtomLists, blk: [&'a [[u32; 2]]; 4]) -> (&'a [[u32; 4]], &'a [[u32; 2]], bool, Csr<'a>, Csr<'a>) {
    let [xb, yb, ob, hb] = blk; let x = Csr { ptr: &s.x.ptr, key: &s.x.col, ks: 1, ko: 0, val: None }; let y = Csr { ptr: &s.y.ptr, key: &s.y.col, ..x }; let o = Csr { ptr: &s.o.ptr, key: &s.o.col, ..x }; let h = Csr { ptr: &l.h.ptr, key: &l.h.col, ..x }; let om = Csr { val: Some((&s.mir, 1)), ..o };
    let (ab, yw) = (s.ablk.as_flattened(), s.ywork.as_flattened()); let a = Csr { ptr: &s.a.ptr, key: ab, ks: 2, ko: 1, val: Some((ab, 2)) }; let ya = Csr { ptr: &s.ya.ptr, key: yw, ks: 2, ko: 1, val: Some((yw, 2)) }; let n = Csr { ptr: &l.prow, key: l.prs.as_flattened(), ks: 4, ko: 1, val: None };
    match q { 'P' => (&p.p, ob, false, x, y), 'F' => (&p.f, ob, false, x, y), 'M' => (&p.f, ob, false, o, om), 'K' => (&p.p, ob, false, o, om),'X' => (&p.x, xb, true, o, a), 'U' => (&p.u, yb, true, o, a), 'H' => (&p.u, yb, true, x, h), 'D' => (&p.d, hb, false, a, ya), 'N' => (&p.x, xb, true, x, n), _ => panic!("lmo_lists::sides: no list {q}") }
}

/// Terms of every output `out[t][0]` = o with rows (i, j) = blk[o] of a and b: number of terms per output and all terms, as `tl_join` in omm_lists.cl.
pub fn join(out: &[[u32; 4]], blk: &[[u32; 2]], swap: bool, a: Csr, b: Csr, threads: usize) -> (Vec<u32>, Vec<[u32; 2]>) {
    let part = |o: &[[u32; 4]]| { let (mut n, mut tm) = (Vec::with_capacity(o.len()), Vec::with_capacity(32 * o.len())); let val = |c: &Csr, k: usize| c.val.map_or(k as u32, |(v, s)| v[s * k]);
        for q in o { let ij = blk[q[0] as usize]; let (mut i, mut j) = (a.ptr[ij[0] as usize] as usize, b.ptr[ij[1] as usize] as usize); let (i1, j1) = (a.ptr[ij[0] as usize + 1] as usize, b.ptr[ij[1] as usize + 1] as usize); let m = tm.len();
            while i < i1 && j < j1 { let (x, y) = (a.key[a.ks * i + a.ko], b.key[b.ks * j + b.ko]); if x == y { let (l, r) = (val(&a, i), val(&b, j)); tm.push(if swap { [r, l] } else { [l, r] }); } i += (x <= y) as usize; j += (y <= x) as usize; } n.push((tm.len() - m) as u32); } (n, tm) };
    split(out, 1, threads, part)
}
/// Terms of the residual, as `tl_residual` in omm_lists.cl.
pub fn join_residual(p: &Plan, s: &Supports, cat: &[u32], threads: usize) -> (Vec<u32>, Vec<[u32; 4]>) {
    let id: Vec<u32> = (0..p.unit.len() as u32).collect(); let part = |o: &[u32]| { let (mut n, mut ct) = (Vec::with_capacity(o.len()), Vec::with_capacity(64 * o.len()));
        for &u in o { let [t, g] = p.unit[u as usize]; let (mut q, mut e, mut b, mut c) = ([0; 4], [0; 4], [0; 4], 1); for l in 0..4 { let a = cat[4 * t as usize + l]; if a == NONE { continue; } let r = s.ya.range(a as usize); q[l] = r.start; e[l] = if p.rout[4 * u as usize + l][0] != NONE { r.end } else { r.start }; b[l] = c; c += r.len(); } let p0 = q; let m = ct.len();
            for k in s.o.range(g as usize) { let h = s.o.col[k]; let mut z = [0u32; 4]; for l in 0..4 { while q[l] < e[l] && s.ywork[q[l]][1] < h { q[l] += 1; } if q[l] < e[l] && s.ywork[q[l]][1] == h { z[l] = (b[l] + q[l] - p0[l]) as u32; } } if z != [0; 4] { ct.push([s.mir[k], z[0] | z[1] << 16, z[2] | z[3] << 16, 0]); } } n.push((ct.len() - m) as u32); } (n, ct) };
    split(&id, 1, threads, part)
}
fn split<O: Sync, T: Send + Copy>(out: &[O], least: usize, threads: usize, part: impl Fn(&[O]) -> (Vec<u32>, Vec<T>) + Sync) -> (Vec<u32>, Vec<T>) {
    if threads < 2 { return part(out); } let step = out.len().div_ceil(threads).max(least);
    let v: Vec<_> = std::thread::scope(|t| { let hs: Vec<_> = out.chunks(step).map(|o| { let part = &part; t.spawn(move || part(o)) }).collect(); hs.into_iter().map(|h| h.join().unwrap_or_else(|e| std::panic::resume_unwind(e))).collect() }); let mut it = v.into_iter(); let (mut n, mut tm) = it.next().unwrap_or_default(); for (a, b) in it { n.extend(a); tm.extend(b); } (n, tm)
}

/// Division of the terms: `wg` = (first, last output) of each work-group; `it[w * cap + c]` = (first term, number) of chunk c; `un` = (first chunk in the work-group, chunks) of each output; `first` = first term of each output.
#[derive(Debug, Clone, Default)]
pub struct Pack { pub wg: Vec<[u32; 2]>, pub it: Vec<[u32; 2]>, pub un: Vec<[u32; 2]>, pub first: Vec<u32>, pub terms: usize }
/// Whole outputs, `n[o]` terms each, in groups of `cap` chunks; no group crosses an output where `cut` is true. An output that would need more chunks than a group has gets longer ones.
fn divide(n: &[u32], cap: usize, kt0: u32, cut: impl Fn(usize) -> bool) -> Result<Pack> {
    let total: u64 = n.iter().map(|&v| v as u64).sum(); if total >= u32::MAX as u64 { return Err(DftbError::InvalidInput(format!("lmo_lists::divide: {total} terms do not fit into 32-bit indices"))); }
    let mut p = Pack { wg: vec![], it: Vec::with_capacity(total as usize / kt0 as usize + 2 * n.len()), un: Vec::with_capacity(n.len()), first: Vec::with_capacity(n.len()), terms: total as usize }; let (mut used, mut o0, mut s) = (0, 0, 0u32);
    for (o, &m) in n.iter().enumerate() {
        let kt = kt0.max(m.div_ceil(cap as u32)); let ch = m.div_ceil(kt).max(1); if used > 0 && (used + ch > cap as u32 || cut(o)) { p.wg.push([o0, o as u32]); p.it.resize(p.wg.len() * cap, [0, 0]); (used, o0) = (0, o as u32); }
        p.un.push([used, ch]); p.first.push(s); let mut r = 0; for _ in 0..ch { p.it.push([s + r, kt.min(m - r)]); r += kt.min(m - r); } used += ch; s += m;
    }
    if used > 0 { p.wg.push([o0, n.len() as u32]); p.it.resize(p.wg.len() * cap, [0, 0]); } Ok(p)
}
/// Terms per chunk of a flat list with `t` terms.
pub fn chunk(t: usize) -> u32 { (t / CHUNKS).clamp(4, 12) as u32 }
pub fn pack(n: &[u32]) -> Result<Pack> { let t: usize = n.iter().map(|&v| v as usize).sum(); divide(n, WF, chunk(t), |_| false) }
/// The same with `kt` terms per chunk.
pub fn pack_by(n: &[u32], kt: u32) -> Result<Pack> { divide(n, WF, kt, |_| false) }
pub fn pack_residual(n: &[u32], unit: &[[u32; 2]]) -> Result<Pack> { divide(n, WR / 16, KTR as u32, |o| unit[o][0] != unit[o - 1][0]) }

// ---- diagnostics: how much of the lists changes in a rebuild (`rebuild_stats` of lmo_bench). Groups and atoms keep their numbers over a rebuild, so entries are compared by (row, column) and terms by (output, common key) ----
/// Entries of `a` and `b`: old, new, gone, added; rows, rows that differ.
pub fn row_changes(a: &Rows, b: &Rows) -> [usize; 6] {
    let mut r = [a.col.len(), b.col.len(), 0, 0, a.n(), 0]; for i in 0..a.n() { let (p, q) = (a.row(i), b.row(i)); let both = common(p, q); r[2] += p.len() - both; r[3] += q.len() - both; r[5] += (p != q) as usize; } r
}
fn common(p: &[u32], q: &[u32]) -> usize { let (mut i, mut j, mut n) = (0, 0, 0); while i < p.len() && j < q.len() { n += (p[i] == q[j]) as usize; let (x, y) = (p[i], q[j]); i += (x <= y) as usize; j += (y <= x) as usize; } n }
/// Terms of a list with the outputs `out` (row i, column j; `half`: only i <= j) and the terms = common keys of row i of `a` and row j of `b`, for (old, new): terms old, new, gone, added; outputs of both together, outputs with another set of terms.
pub fn term_changes(out: [&Rows; 2], half: bool, a: [&Rows; 2], b: [&Rows; 2]) -> [usize; 6] {
    let mut r = [0; 6]; let (mut t0, mut t1) = (vec![], vec![]); let keys = |k: usize, i: usize, j: usize, v: &mut Vec<u32>| { v.clear(); let (p, q) = (a[k].row(i), b[k].row(j)); let (mut m, mut n) = (0, 0); while m < p.len() && n < q.len() { let (x, y) = (p[m], q[n]); if x == y { v.push(x); } m += (x <= y) as usize; n += (y <= x) as usize; } };
    for i in 0..out[0].n() { let (p, q) = (out[0].row(i), out[1].row(i)); let (mut m, mut n) = (0, 0);
        while m < p.len() || n < q.len() { let (x, y) = (p.get(m).copied().unwrap_or(NONE), q.get(n).copied().unwrap_or(NONE)); let j = x.min(y) as usize; m += (x <= y) as usize; n += (y <= x) as usize; if half && j < i { continue; } if x <= y { keys(0, i, j, &mut t0); } else { t0.clear(); } if y <= x { keys(1, i, j, &mut t1); } else { t1.clear(); }
            let both = common(&t0, &t1); r[0] += t0.len(); r[1] += t1.len(); r[2] += t0.len() - both; r[3] += t1.len() - both; r[4] += 1; r[5] += (x != y || t0 != t1) as usize; } } r
}
/// One line per table: name, then the six numbers of `row_changes` or `term_changes`.
pub fn changes(l: [&AtomLists; 2], s: [&Supports; 2]) -> Vec<(&'static str, [usize; 6])> {
    let prs = l.map(|l| Rows { ptr: l.prow.clone(), col: l.prs.iter().map(|p| p[1]).collect() }); let prs = [&prs[0], &prs[1]]; let (h, x, y, o, a, ya) = ([&l[0].h, &l[1].h], s.map(|s| &s.x), s.map(|s| &s.y), s.map(|s| &s.o), s.map(|s| &s.a), s.map(|s| &s.ya));
    vec![("H, S: atoms x neighbours", row_changes(h[0], h[1])), ("learned pairs", row_changes(prs[0], prs[1])), ("C: groups x atoms", row_changes(x[0], x[1])), ("H C: groups x atoms", row_changes(y[0], y[1])), ("groups x groups", row_changes(o[0], o[1])),
        ("terms P", term_changes(o, true, x, y)), ("terms F", term_changes(o, false, x, y)), ("terms K", term_changes(o, true, o, o)), ("terms X", term_changes(x, false, o, a)), ("terms U", term_changes(y, false, o, a)), ("terms H", term_changes(y, false, x, h)), ("terms D", term_changes(h, true, a, ya)), ("terms N", term_changes(x, false, x, prs)), ("terms R", term_changes(x, false, o, ya))]
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{collections::HashMap, fs, time::Instant};

    fn words(d: &str, f: &str) -> Vec<u32> { let p = format!("{d}/{f}.bin"); fs::read(&p).unwrap_or_else(|e| panic!("{p}: {e}")).chunks_exact(4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect() }
    fn two(v: Vec<u32>) -> Vec<[u32; 2]> { v.chunks_exact(2).map(|c| [c[0], c[1]]).collect() }
    fn four(v: Vec<u32>) -> Vec<[u32; 4]> { v.chunks_exact(4).map(|c| [c[0], c[1], c[2], c[3]]).collect() }
    fn rows(ptr: Vec<u32>, blk: &[[u32; 2]]) -> Rows { Rows { ptr, col: blk.iter().map(|b| b[1]).collect() } }
    /// Output -> sorted terms, from the arrays that the kernels see; checks on the way that every chunk lies in the work-group that owns its output.
    fn sets(wg: &[[u32; 2]], it: &[[u32; 2]], un: &[[u32; 2]], out: &[[u32; 4]], tm: &[[u32; 2]]) -> HashMap<[u32; 4], Vec<[u32; 2]>> {
        let mut m = HashMap::new(); for (w, g) in wg.iter().enumerate() { for o in g[0]..g[1] { let u = un[o as usize]; assert!(u[0] + u[1] <= WF as u32); let mut v: Vec<[u32; 2]> = (u[0]..u[0] + u[1]).flat_map(|c| { let r = it[w * WF + c as usize]; tm[r[0] as usize..(r[0] + r[1]) as usize].to_vec() }).collect(); v.sort_unstable(); assert!(m.insert(out[o as usize], v).is_none(), "output {:?} twice", out[o as usize]); } } m
    }
    /// Residual: (X block, Y block) -> sorted (staged block, streamed block).
    fn rsets(wg: &[[u32; 4]], stage: &[u32], it: &[[u32; 2]], ct: &[[u32; 4]], un: &[[u32; 2]], out: &[[u32; 4]]) -> HashMap<[u32; 4], Vec<[u32; 2]>> {
        let mut m = HashMap::new(); let c1 = WR / 16; for (w, g) in wg.iter().enumerate() { assert!(g[3] as usize <= STAGE_MAX); for o in g[0]..g[1] { let u = un[o as usize]; for l in 0..4 { let k = out[4 * o as usize + l]; let mut v = vec![]; for c in u[0]..u[0] + u[1] { let r = it[w * c1 + c as usize]; for t in &ct[r[0] as usize..(r[0] + r[1]) as usize] { let s = t[1 + l / 2] >> (16 * (l % 2)) & 0xffff; if s > 0 { v.push([stage[(g[2] + s - 1) as usize], t[0]]); } } } if k[0] == NONE { assert!(v.is_empty()); continue; } v.sort_unstable(); assert!(m.insert([k[0], k[1], 0, 0], v).is_none()); } } } m
    }

    /// Term sets against `lists()` of lmo_terms.py: scripts/LBO_ML/export_terms.py <system> ..., then LMO_TERMS=<dir>[,<dir>...]
    #[test]
    #[ignore = "needs LMO_TERMS"]
    fn same_terms_as_numpy() {
        for d in std::env::var("LMO_TERMS").expect("LMO_TERMS: directories written by export_terms.py").split(',') {
            let w = |f: &str| words(d, f); let (xb, yb, ob, hb) = (two(w("xblk")), two(w("yblk")), two(w("oblk")), two(w("hblk"))); let n = w("row").len() - 1; let nog = w("nog"); let g = nog.len();
            let ptr = |b: &[[u32; 2]], g: usize| { let mut p = vec![0u32; g + 1]; for e in b { p[e[0] as usize + 1] += 1; } for i in 0..g { p[i + 1] += p[i]; } p }; let (x, y, o, h) = (rows(ptr(&xb, g), &xb), rows(ptr(&yb, g), &yb), rows(ptr(&ob, g), &ob), rows(ptr(&hb, n), &hb));
            let s = Supports::index(x, y, o, n, false); let mut l = AtomLists::default(); (l.hmir, l.h, l.prs, l.prow) = (h.transpose(n).1, h, four(w("prs")), w("prow"));
            let quad = |t: Vec<u32>, l: Vec<u32>| { let mut v = vec![NONE; 4 * (*t.iter().max().unwrap() as usize + 1)]; for i in 0..t.len() { v[(4 * t[i] + l[i]) as usize] = i as u32; } v }; let or = Order::from_clusters(&quad(w("tg"), w("lg")), quad(w("ta"), w("la")), g, n);
            let t0 = Instant::now(); let own = Order::new(&s, &vec![[0.0; 3]; n]).unwrap(); let tc = t0.elapsed().as_secs_f64() * 1e3; assert!(own.fits(&s) && own.gord.len() == g && own.aord.len() == n);
            let nt = 2; let t0 = Instant::now(); let p = Plan::new(&s, &l, &or, &nog, nt).unwrap(); let tp = t0.elapsed().as_secs_f64() * 1e3; let mut bad = vec![]; let (mut tj, mut tk, mut total) = (0.0, 0.0, 0);
            for q in "PFMXUHD".chars() {
                let (out, blk, swap, a, b) = sides(q, &p, &s, &l, [&xb, &yb, &ob, &hb]); let t0 = Instant::now(); let (c, tm) = join(out, blk, swap, a, b, nt); tj += t0.elapsed().as_secs_f64() * 1e3; let t0 = Instant::now(); let k = pack(&c).unwrap(); tk += t0.elapsed().as_secs_f64() * 1e3; total += tm.len();
                let f = |v: &str| w(&format!("{v}_{q}")); let r = sets(&k.wg, &k.it, &k.un, out, &tm); let mut m = sets(&two(f("wg")), &two(f("it")), &two(f("un")), &four(f("out")), &two(f("tm"))); if q == 'H' { m = m.into_iter().map(|(o, v)| { let [g, a] = yb[o[0] as usize]; ([o[0], s.x.find(g as usize, a as usize).map_or(NONE, |k| k as u32), 0, 0], v) }).collect(); }
                let miss = m.iter().filter(|(o, v)| r.get(*o) != Some(v)).count(); println!("  {q}: {} outputs, {} terms, {} work-groups (numpy {}, {}, {}); {miss} outputs differ", r.len(), tm.len(), k.wg.len(), m.len(), f("tm").len() / 2, f("wg").len() / 2); if miss > 0 || r.len() != m.len() { bad.push(q); }
            }
            let t0 = Instant::now(); let (c, ct) = join_residual(&p, &s, &or.cat, nt); tj += t0.elapsed().as_secs_f64() * 1e3; let k = pack_residual(&c, &p.unit).unwrap(); let wg: Vec<[u32; 4]> = k.wg.iter().map(|g| { let t = p.unit[g[0] as usize][0] as usize; [g[0], g[1], p.first_stage[t], p.first_stage[t + 1] - p.first_stage[t]] }).collect();
            let r = rsets(&wg, &p.stage, &k.it, &ct, &k.un, &p.rout); let m = rsets(&four(w("rwg")), &w("rstage"), &two(w("rit")), &four(w("rct")), &two(w("run")), &four(w("rout"))); let miss = m.iter().filter(|(o, v)| r.get(*o) != Some(v)).count();
            println!("  R: {} outputs, {} terms, {} work-groups, {} staged blocks (numpy {}, {}, {}, {}); {miss} outputs differ", r.len(), ct.len(), wg.len(), p.stage.len(), m.len(), w("rct").len() / 4, w("rwg").len() / 4, w("rstage").len()); if miss > 0 || r.len() != m.len() { bad.push('R'); }
            println!("{d}: {n} atoms, {g} groups; own clusters {tc:.1} ms, outputs {tp:.1} ms, joins {tj:.1} ms for {total} terms, packing {tk:.1} ms, {nt} threads"); assert!(bad.is_empty(), "{d}: lists {bad:?} differ");
        }
    }
}
