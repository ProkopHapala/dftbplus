//! Neighbour lists, orbital supports and index arrays of the localized-orbital engine (host side, no OpenCL).
//!
//! Port of `scripts/LBO_ML/lmo_cl.py` (`LMO.lists`, `LMO2.rebuild`) and `sparse_step.py` (`Sparse.patterns`) without tables atom x atom or orbital x atom in the host work:
//! cell list for the atoms, sorted atom lists for the supports, pairs of groups found through shared neighbours. Order of all arrays as in numpy (row-major), so both can be compared element by element.
//! `pos_x`, `pos_y`, `pos_o`, `pos_a` are full tables because the kernels index them. Design: `doc/prokop/tasts/Localized_Orbitals/Rust_Engine_Design.md`.

use crate::core::error::{DftbError, Result};

pub const NONE: u32 = u32::MAX;
const BOND: f64 = 1.9; // Å: atoms closer than this turn together (ol_turn)
const RPAIR: f64 = 4.0; // Å: reach of the learned pair blocks
pub const REACH: f64 = 1.0; // Å: pairs up to this far outside the lists are watched

/// Compressed rows with sorted columns.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Rows { pub ptr: Vec<u32>, pub col: Vec<u32> }

impl Rows {
    pub fn from_lists(l: &[Vec<u32>]) -> Self {
        let mut r = Rows { ptr: Vec::with_capacity(l.len() + 1), col: Vec::with_capacity(l.iter().map(Vec::len).sum()) };
        r.ptr.push(0);
        for v in l { r.col.extend_from_slice(v); r.ptr.push(r.col.len() as u32); }
        r
    }
    pub fn n(&self) -> usize { self.ptr.len() - 1 }
    pub fn range(&self, i: usize) -> std::ops::Range<usize> { self.ptr[i] as usize..self.ptr[i + 1] as usize }
    pub fn row(&self, i: usize) -> &[u32] { &self.col[self.range(i)] }
    /// Index of (i, j), if stored.
    pub fn find(&self, i: usize, j: usize) -> Option<usize> { self.row(i).binary_search(&(j as u32)).ok().map(|k| k + self.ptr[i] as usize) }
    /// Columns become rows; also the position in `self` of every entry.
    pub fn transpose(&self, ncol: usize) -> (Rows, Vec<u32>) {
        let mut ptr = vec![0u32; ncol + 1];
        for &c in &self.col { ptr[c as usize + 1] += 1; }
        for i in 0..ncol { ptr[i + 1] += ptr[i]; }
        let (mut at, mut col, mut src) = (ptr.clone(), vec![0; self.col.len()], vec![0; self.col.len()]);
        for i in 0..self.n() { for k in self.range(i) { let p = &mut at[self.col[k] as usize]; col[*p as usize] = i as u32; src[*p as usize] = k as u32; *p += 1; } }
        (Rows { ptr, col }, src)
    }
    fn table(&self, ncol: usize) -> Vec<u32> { let mut t = vec![NONE; self.n() * ncol]; for i in 0..self.n() { for k in self.range(i) { t[i * ncol + self.col[k] as usize] = k as u32; } } t }
}

/// All pairs closer than `cut`, both directions, without i = i, from cells of width `cut`: for each atom (neighbour, distance), sorted.
fn close(x: &[[f64; 3]], cut: f64) -> Result<Vec<Vec<(u32, f64)>>> {
    if let Some(i) = x.iter().position(|p| p.iter().any(|v| !v.is_finite())) { return Err(DftbError::InvalidInput(format!("lmo_topology::close: position of atom {i} not finite: {:?}", x[i]))); }
    let lo = [0, 1, 2].map(|k| x.iter().map(|p| p[k]).fold(f64::INFINITY, f64::min));
    let mut cells: Vec<([i64; 3], u32)> = x.iter().enumerate().map(|(i, p)| ([0, 1, 2].map(|k| ((p[k] - lo[k]) / cut) as i64), i as u32)).collect();
    let home: Vec<[i64; 3]> = cells.iter().map(|c| c.0).collect();
    cells.sort_unstable();
    Ok((0..x.len()).map(|i| {
        let (h, p, mut l) = (home[i], x[i], Vec::with_capacity(64));
        for a in -1..=1 { for b in -1..=1 { // cells are sorted by z last: the three cells along z are one range
            let (c0, c1) = ([h[0] + a, h[1] + b, h[2] - 1], [h[0] + a, h[1] + b, h[2] + 1]);
            for &(c, j) in &cells[cells.partition_point(|c| c.0 < c0)..] {
                if c > c1 { break; }
                let q = x[j as usize]; let r = ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2)).sqrt();
                if j as usize != i && r < cut { l.push((j, r)); }
            }
        } }
        l.sort_unstable_by_key(|e| e.0); l
    }).collect())
}

/// Lists that depend on the atoms only; field names are the buffer names of `lmo_cl.py`.
#[derive(Debug, Clone, Default)]
pub struct AtomLists { pub h: Rows, pub brow: Vec<u32>, pub hdiag: Vec<u32>, pub pairs: Vec<[i32; 4]>, pub rpairs: Vec<[i32; 2]>, pub fp: Vec<u32>, pub fl: Vec<i32>, pub gp: Vec<u32>, pub gl: Vec<i32>, pub turn: Rows, pub prs: Vec<[u32; 4]>, pub prow: Vec<u32>, x0: Vec<[f64; 3]>, skin: f64, watch: Vec<(u32, u32, f64)> }

/// Pairs of each atom: 2k if it is the first atom of pair k, 2k + 1 if the second.
fn incident(n: usize, p: impl Iterator<Item = (usize, usize)>) -> (Vec<u32>, Vec<i32>) {
    let (mut a, mut b) = (vec![Vec::new(); n], vec![Vec::new(); n]);
    for (k, (i, j)) in p.enumerate() { a[i].push(2 * k as u32); b[j].push(2 * k as u32 + 1); }
    for (v, w) in a.iter_mut().zip(&b) { v.extend_from_slice(w); }
    let r = Rows::from_lists(&a);
    (r.ptr, r.col.into_iter().map(|v| v as i32).collect())
}

impl AtomLists {
    /// `sp`: element index 0..4 of each atom; `rcut` of H0 and S, `rrep` of the repulsion [Å]; every list is longer by `skin`.
    pub fn new(sp: &[usize], x: &[[f64; 3]], rcut: f64, rrep: &[[f64; 4]; 4], skin: f64) -> Result<Self> {
        let n = x.len();
        if sp.len() != n || sp.iter().any(|&s| s > 3) { return Err(DftbError::InvalidInput(format!("AtomLists::new: {} species for {n} atoms, largest index {:?} (allowed 0..=3)", sp.len(), sp.iter().max()))); }
        let far = rrep.iter().flatten().fold(rcut.max(RPAIR), |a, &b| a.max(b)) + skin + REACH; let nb = close(x, far)?;
        let pick = |own: bool, f: &dyn Fn(usize, usize, f64) -> bool| Rows::from_lists(&(0..n).map(|i| { let mut v: Vec<u32> = nb[i].iter().filter(|e| f(i, e.0 as usize, e.1)).map(|e| e.0).collect(); if own { let p = v.partition_point(|&j| (j as usize) < i); v.insert(p, i as u32); } v }).collect::<Vec<_>>());
        let h = pick(true, &|_, _, r| r - skin < rcut); let brow: Vec<u32> = (0..n).flat_map(|i| std::iter::repeat(i as u32).take(h.row(i).len())).collect();
        let at = |i: usize, j: usize| h.find(i, j).ok_or_else(|| DftbError::InvalidInput(format!("AtomLists::new: block {i}-{j} is missing in the list of H0 (rcut {rcut}, skin {skin})")));
        let hdiag = (0..n).map(|i| at(i, i).map(|k| k as u32)).collect::<Result<Vec<_>>>()?;
        let mut pairs = Vec::with_capacity(h.col.len() / 2);
        for i in 0..n { for k in h.range(i) { let j = h.col[k] as usize; if j > i { pairs.push([i as i32, j as i32, k as i32, at(j, i)? as i32]); } } }
        let rpairs: Vec<[i32; 2]> = (0..n).flat_map(|i| nb[i].iter().filter(move |e| e.0 as usize > i).filter(|e| e.1 - skin < rrep[sp[i]][sp[e.0 as usize]]).map(move |e| [i as i32, e.0 as i32]).collect::<Vec<_>>()).collect();
        let (fp, fl) = incident(n, pairs.iter().map(|p| (p[0] as usize, p[1] as usize))); let (gp, gl) = incident(n, rpairs.iter().map(|p| (p[0] as usize, p[1] as usize)));
        let bond = pick(true, &|_, _, r| r < BOND);
        let turn = Rows::from_lists(&(0..n).map(|i| { let mut v: Vec<u32> = bond.row(i).iter().flat_map(|&j| bond.row(j as usize).iter().copied()).filter(|&k| k as usize != i).collect(); v.sort_unstable(); v.dedup(); v }).collect::<Vec<_>>());
        let p4 = pick(false, &|_, _, r| r - skin < RPAIR); let (_, mirror) = p4.transpose(n); // symmetric pattern: entry k of the transpose is (i, j), its source is (j, i)
        let mut prs = Vec::with_capacity(p4.col.len());
        for i in 0..n { for k in p4.range(i) { let j = p4.col[k] as usize; prs.push([i as u32, j as u32, at(i, j)? as u32, mirror[k]]); } }
        let mut watch = Vec::new();
        for i in 0..n { for &(j, r) in nb[i].iter().filter(|e| e.0 as usize > i) { for cut in [rcut, rrep[sp[i]][sp[j as usize]], RPAIR] { if r - skin >= cut && r < cut + skin + REACH { watch.push((i as u32, j, cut * cut)); } } } }
        Ok(Self { x0: x.to_vec(), skin, watch, h, brow, hdiag, pairs, rpairs, fp, fl, gp, gl, turn, prs, prow: p4.ptr })
    }
    /// Do the lists contain every pair within its cutoff at `x`? Pairs left out are looked at only when the atoms have moved far enough.
    pub fn complete(&self, x: &[[f64; 3]]) -> bool {
        let r2 = |a: &[f64; 3], b: &[f64; 3]| (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2); let d = 2.0 * x.iter().zip(&self.x0).map(|(a, b)| r2(a, b)).fold(0.0, f64::max).sqrt();
        d < self.skin || (d < self.skin + REACH && self.watch.iter().all(|&(i, j, c2)| r2(&x[i as usize], &x[j as usize]) >= c2))
    }
    pub fn max_neighbours(&self) -> usize { (0..self.h.n()).map(|i| self.h.row(i).len()).max().unwrap_or(0) }
}

/// Values stored in the order of `old`, brought to the order of `new`; pairs that `old` does not have are zero.
pub fn remap(old: &Rows, v: &[f32], new: &Rows) -> Vec<f32> { (0..new.n()).flat_map(|i| new.row(i).iter().map(move |&j| old.find(i, j as usize).map_or(0.0, |k| v[k]))).collect() }

/// Groups of up to four orbitals with similar supports (sorted atom lists): the largest free orbital takes those that differ least from the union so far (`group` in sparse_step.py; equal cases may come out differently).
pub fn group(keep: &[Vec<u32>], n: usize) -> Vec<Vec<usize>> {
    let m = keep.len(); let (at, _) = Rows::from_lists(keep).transpose(n); let mut order: Vec<usize> = (0..m).collect(); order.sort_by_key(|&i| std::cmp::Reverse(keep[i].len())); let mut free = vec![true; m]; let mut out = Vec::with_capacity(m / 4 + 1);
    let (mut common, mut inside) = (vec![0usize; m], vec![usize::MAX; n]); // atoms shared with the union
    for i in order {
        if !free[i] { continue; }
        common.fill(0); let (mut g, mut size) = (vec![i], 0); free[i] = false;
        loop {
            for &a in &keep[g[g.len() - 1]] { if inside[a as usize] != i { inside[a as usize] = i; size += 1; for &j in at.row(a as usize) { common[j as usize] += 1; } } }
            if g.len() == 4 { break; }
            let Some(j) = (0..m).filter(|&j| free[j]).min_by_key(|&j| size + keep[j].len() - 2 * common[j]) else { break }; g.push(j); free[j] = false;
        }
        out.push(g);
    }
    out
}

/// Supports: groups of four orbitals x atoms (`x`: C; `y`: H C and S C), kept pairs of groups (`o`) and all index arrays of the kernels.
#[derive(Debug, Clone, Default)]
pub struct Supports { pub x: Rows, pub y: Rows, pub o: Rows, pub mir: Vec<u32>, pub up: Vec<[u32; 4]>, pub a: Rows, pub ablk: Vec<[u32; 2]>, pub job: Vec<[u32; 4]>, pub ywork: Vec<[u32; 2]>, pub pos_x: Vec<u32>, pub pos_y: Vec<u32>, pub pos_o: Vec<u32>, pub pos_a: Vec<u32> }

impl Supports {
    /// `x`: atoms of each group; `c`: norm of each of the four orbitals on each block of `x`; `s`, `hn`: norms of the blocks of S and H [eV] in the order of `h`.
    /// A pair of groups is kept if the bound of the overlap or of the energy coupling / 10 eV exceeds `tol` for one of its orbital pairs. Threads over groups.
    pub fn new(x: Rows, c: &[[f32; 4]], h: &Rows, s: &[f32], hn: &[f32], tol: f32, threads: usize) -> Result<Self> {
        let (g, n) = (x.n(), h.n());
        if c.len() != x.col.len() || s.len() != h.col.len() || hn.len() != h.col.len() { return Err(DftbError::InvalidInput(format!("Supports::new: {} orbital norms for {} blocks, {} and {} matrix norms for {} blocks", c.len(), x.col.len(), s.len(), hn.len(), h.col.len()))); }
        let (a, asrc) = x.transpose(n);
        let work = |g0: usize, g1: usize| -> Vec<Vec<u32>> { // partners of the groups g0..g1
            let (mut ys, mut yh, mut on) = (vec![[0f32; 4]; n], vec![[0f32; 4]; n], vec![false; n]); let (mut vs, mut vh, mut seen) = (vec![[0f32; 16]; g], vec![[0f32; 16]; g], vec![false; g]); let (mut ly, mut lo) = (Vec::new(), Vec::new());
            (g0..g1).map(|i| {
                for k in x.range(i) { let ck = c[k]; for m in h.range(x.col[k] as usize) { let b = h.col[m] as usize; if !on[b] { on[b] = true; ly.push(b); } for q in 0..4 { ys[b][q] += ck[q] * s[m]; yh[b][q] += ck[q] * hn[m]; } } }
                for &b in &ly { for m in a.range(b) { let (j, cj) = (a.col[m] as usize, &c[asrc[m] as usize]); if !seen[j] { seen[j] = true; lo.push(j); } for q in 0..4 { for r in 0..4 { vs[j][4 * q + r] += ys[b][q] * cj[r]; vh[j][4 * q + r] += yh[b][q] * cj[r]; } } } ys[b] = [0.0; 4]; yh[b] = [0.0; 4]; on[b] = false; }
                ly.clear();
                let mut v: Vec<u32> = lo.iter().filter(|&&j| j == i || (0..16).any(|q| vs[j][q] > tol || vh[j][q] / 10.0 > tol)).map(|&j| j as u32).collect();
                for j in lo.drain(..) { vs[j] = [0.0; 16]; vh[j] = [0.0; 16]; seen[j] = false; }
                v.sort_unstable(); v
            }).collect()
        };
        let nt = threads.clamp(1, g.max(1)); let step = g.div_ceil(nt).max(1);
        let part = |f: &(dyn Fn(usize, usize) -> Vec<Vec<u32>> + Sync)| -> Vec<Vec<u32>> { std::thread::scope(|t| { let hs: Vec<_> = (0..g).step_by(step).map(|k| t.spawn(move || f(k, (k + step).min(g)))).collect(); hs.into_iter().flat_map(|h| h.join().unwrap_or_else(|e| std::panic::resume_unwind(e))).collect() }) };
        let mut o = part(&work);
        let miss: Vec<(usize, u32)> = (0..g).flat_map(|i| o[i].iter().filter(|&&j| o[j as usize].binary_search(&(i as u32)).is_err()).map(|&j| (j as usize, i as u32)).collect::<Vec<_>>()).collect(); // rounding at the limit: a pair is kept if either direction keeps it
        for (j, i) in miss { if let Err(p) = o[j].binary_search(&i) { o[j].insert(p, i); } }
        let o = Rows::from_lists(&o);
        let ylist = |g0: usize, g1: usize| -> Vec<Vec<u32>> { // neighbours of the support where a kept partner has coefficients
            let (mut near, mut hit) = (vec![usize::MAX; n], vec![usize::MAX; n]);
            (g0..g1).map(|i| { let mut v = Vec::new(); for &b in x.row(i) { for &d in h.row(b as usize) { near[d as usize] = i; } } for &j in o.row(i) { for &d in x.row(j as usize) { let d = d as usize; if near[d] == i && hit[d] != i { hit[d] = i; v.push(d as u32); } } } v.sort_unstable(); v }).collect()
        };
        let y = Rows::from_lists(&part(&ylist)); let (_, mir) = o.transpose(g);
        let up = (0..g).flat_map(|i| o.range(i).filter(|&k| o.col[k] as usize >= i).map(|k| [i as u32, o.col[k], k as u32, mir[k]]).collect::<Vec<_>>()).collect();
        let ablk = a.col.iter().zip(&asrc).map(|(&g, &k)| [k, g]).collect(); let (ya, ysrc) = y.transpose(n); let ywork = ya.col.iter().zip(&ysrc).map(|(&g, &k)| [k, g]).collect();
        let job = (0..n).flat_map(|i| (ya.ptr[i]..ya.ptr[i + 1]).step_by(32).map(|s| [i as u32, s, ya.ptr[i + 1], 0]).collect::<Vec<_>>()).collect();
        Ok(Self { pos_x: x.table(n), pos_y: y.table(n), pos_o: o.table(g), pos_a: a.table(g), x, y, o, mir, up, a, ablk, job, ywork })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{collections::HashMap, fs, time::Instant};

    fn words(d: &str, f: &str) -> Vec<u32> { let p = format!("{d}/{f}.bin"); fs::read(&p).unwrap_or_else(|e| panic!("{p}: {e}")).chunks_exact(4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect() }
    fn real(d: &str, f: &str) -> Vec<f64> { let p = format!("{d}/{f}.bin"); fs::read(&p).unwrap_or_else(|e| panic!("{p}: {e}")).chunks_exact(8).map(|b| f64::from_le_bytes(b.try_into().unwrap())).collect() }

    #[test]
    fn cells_find_all_pairs() {
        let mut s = 1u64; let mut u = || { s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (s >> 33) as f64 / 2f64.powi(31) };
        let x: Vec<[f64; 3]> = (0..300).map(|_| [30.0 * u() - 9.0, 12.0 * u(), 5.0 * u()]).collect(); let c = close(&x, 5.0).unwrap(); let mut np = 0;
        for i in 0..300 { let b: Vec<u32> = (0..300).filter(|&j| j != i && (0..3).map(|k| (x[i][k] - x[j][k]).powi(2)).sum::<f64>().sqrt() < 5.0).map(|j| j as u32).collect(); np += b.len(); assert_eq!(b, c[i].iter().map(|e| e.0).collect::<Vec<_>>(), "atom {i}"); }
        println!("{np} directed pairs"); assert!(np > 1000);
    }

    /// Element by element against numpy: `python3 scripts/LBO_ML/export_lmo.py <molecule> ...`, then LMO_EXPORT=<dir>[,<dir>...]
    #[test]
    #[ignore = "needs LMO_EXPORT"]
    fn same_as_numpy() {
        for d in std::env::var("LMO_EXPORT").expect("LMO_EXPORT: directories written by export_lmo.py").split(',') {
            let sp: Vec<usize> = words(d, "species").into_iter().map(|v| v as usize).collect(); let x: Vec<[f64; 3]> = real(d, "x").chunks_exact(3).map(|p| [p[0], p[1], p[2]]).collect(); let p = real(d, "param"); let mut rr = [[0.0; 4]; 4]; for k in 0..16 { rr[k / 4][k % 4] = p[3 + k]; }
            let f = |n: &str| -> Vec<f32> { words(d, n).into_iter().map(f32::from_bits).collect() }; let xr = Rows { ptr: words(d, "xrow"), col: words(d, "xcol") }; let c: Vec<[f32; 4]> = f("cnorm").chunks_exact(4).map(|v| [v[0], v[1], v[2], v[3]]).collect(); let (s, h) = (f("snorm"), f("hnorm"));
            let t = Instant::now(); let l = AtomLists::new(&sp, &x, p[0], &rr, p[1]).unwrap(); let t1 = t.elapsed(); for nt in [1, 2, 4, 8] { let v: Vec<f64> = (0..7).map(|_| { let xr = xr.clone(); let t = Instant::now(); std::hint::black_box(Supports::new(xr, &c, &l.h, &s, &h, p[2] as f32, nt).unwrap()); t.elapsed().as_secs_f64() * 1e3 }).collect(); println!("  {nt} threads: {v:.2?} ms"); }
            let t = Instant::now(); let q = Supports::new(xr, &c, &l.h, &s, &h, p[2] as f32, 4).unwrap(); let t2 = t.elapsed();
            let i4 = |v: &[i32]| v.iter().map(|&k| k as u32).collect::<Vec<_>>(); let blk = |r: &Rows| (0..r.n()).flat_map(|i| r.row(i).iter().flat_map(move |&c| [i as u32, c]).collect::<Vec<_>>()).collect::<Vec<_>>();
            let got: HashMap<&str, Vec<u32>> = [("row", l.h.ptr.clone()), ("col", l.h.col.clone()), ("brow", l.brow.clone()), ("hdiag", l.hdiag.clone()), ("pairs", i4(l.pairs.as_flattened())), ("rpairs", i4(l.rpairs.as_flattened())), ("fp", l.fp.clone()), ("fl", i4(&l.fl)), ("gp", l.gp.clone()), ("gl", i4(&l.gl)), ("nrow", l.turn.ptr.clone()), ("ncol", l.turn.col.clone()), ("prs", l.prs.as_flattened().to_vec()), ("prow", l.prow.clone()),
                ("xblk", blk(&q.x)), ("yblk", blk(&q.y)), ("orow", q.o.ptr.clone()), ("oblk", blk(&q.o)), ("mir", q.mir.clone()), ("up", q.up.as_flattened().to_vec()), ("arow", q.a.ptr.clone()), ("ablk", q.ablk.as_flattened().to_vec()), ("job", q.job.as_flattened().to_vec()), ("ywork", q.ywork.as_flattened().to_vec()), ("posX", q.pos_x.clone()), ("posY", q.pos_y.clone()), ("posO", q.pos_o.clone()), ("posA", q.pos_a.clone())].into();
            let mut bad = Vec::new(); for (k, v) in &got { let w = words(d, k); if *v != w { bad.push(format!("{k}: {} against {} numbers, first difference at {:?}", v.len(), w.len(), v.iter().zip(&w).position(|(a, b)| a != b))); } }
            println!("{d}: {} atoms, {} groups, {} blocks of H, {} pairs of groups; lists {:.2} ms, supports {:.2} ms (numpy {:.0} ms); {} arrays compared, {} differ", x.len(), q.x.n(), l.h.col.len(), q.o.col.len(), t1.as_secs_f64() * 1e3, t2.as_secs_f64() * 1e3, p[19], got.len(), bad.len()); assert!(bad.is_empty(), "{d}: {bad:#?}");
        }
    }
}
