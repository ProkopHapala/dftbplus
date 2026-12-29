//! `support` = Spheres with `index` = Masks: no product of the electronic step reads a term list and none is built (kernels `omm_masks.cl`, part of `lmo_engine.rs`). LABBOOK E82.
//!
//! The lists P and F have their masks from `lmo_index.rs`. Here: K (first-order matrix), X and U (pushes, right-multiplications), D (density), N (network step), R (residual). The products H C and S C use staged rows with places (`ot_rows`), list H does not exist.
//! An output is a join of two sorted rows; its index data is two bit masks over the rows, `room` words per output with `room` from the longest rows, so sizes are known before anything is written. X takes the data of U, as with term lists. The buffers of the term lists (`TmK` ..., `Rct`) hold the masks.

use super::*;
use super::super::lmo_lists::{Pack, WF, WR};
use super::super::lmo_topology::Supports;

/// List -> (output's row A first in its table?, row A, row B, lookup table of row B: heads, words, entries, places of the keys; Dummy = side by side).
type Rowt = (B, B, u32, u32);
fn sides(i: usize) -> (i32, Rowt, Rowt, [B; 4]) {
    use B::*; let (o, a): (Rowt, Rowt) = ((Orow, Oblk, 2, 1), (Arow, Ablk, 2, 1)); let to = [Hdo, Rko, Odo, Plg];
    match i { 2 => (0, o, o, to), 3 | 4 => (1, a, o, to), 6 => (0, a, (YrowA, Ywork, 2, 1), [Dummy; 4]), 7 => (1, (Prow, Prs, 4, 1), (Xrow, Xblk, 2, 1), [Hdx, Rkx, Odx, Pla]), _ => panic!("lmo_masks::sides: list {i}") }
}
pub(super) fn launches() -> Vec<(K, &'static str, Size, Vec<Ar>)> {
    [(K::MkMerge, "mk_merge"), (K::MkLook, "mk_look"), (K::MkResidualMerge, "mk_residual_merge"), (K::MkResidualLook, "mk_residual_look"), (K::MkFill, "mk_fill"), (K::MkFillResidual, "mk_fill_residual")].map(|(k, n)| (k, n, Size::Fixed(0, 64), vec![])).to_vec()
}
/// Kernel with a term list, the same with masks, how it finds its blocks, more buffers (at the end of the arguments).
const READ: [(&str, &str, &str, &[B]); 9] = [("ot_push", "mk_push_l", "MK_ATOM(", &[B::Ablk]), ("nt_push", "mk_push", "MK_ATOM(", &[B::Ablk]), ("ot_mix_res", "mk_mix_res", "MK_ATOM(", &[B::Ablk]), ("ot_right_charge", "mk_right_charge", "MK_ATOM(", &[B::Ablk]),
    ("ot_right", "mk_right", "MK_ATOM(", &[B::Ablk]), ("ot_moved", "mk_moved", "MK_ATOM(", &[B::Ablk]), ("ot_density_one", "mk_density_one", "MK_BOTH(", &[B::Ablk, B::Ywork]), ("nt_apply", "mk_apply", "MK_SAME(", &[]), ("ot_step", "mk_step", "MK_SAME(", &[])]; // the last one: cold start
/// Kernels of omm_masks.cl and the nine above, made out of the text of the kernels with term lists: only TERMS, the name and the arguments at the end differ, so the arithmetic exists once.
pub(super) fn source() -> Result<String> {
    let mut s = include_str!("omm_masks.cl").to_string(); let old = [include_str!("omm_terms.cl"), include_str!("omm_net.cl")];
    for (name, new, how, more) in READ {
        let head = format!("KERNEL void {name}(LISTS,"); let e = |w: &str| DftbError::InvalidInput(format!("lmo_masks::source: kernel {name}: {w}")); let t = old.iter().find_map(|t| t.find(&head).map(|i| &t[i..])).ok_or_else(|| e("not found"))?; let t = &t[..t.find("\n}").ok_or_else(|| e("no end"))? + 2];
        if t.matches("TERMS(").count() != 1 { return Err(e("one TERMS expected")); } let extra: String = more.iter().map(|b| format!(", __global const uint2* restrict {}", if *b == B::Ablk { "ablk" } else { "ywork" })).collect();
        s += "\n"; s += &t.replacen(&format!("{name}("), &format!("{new}("), 1).replacen("TERMS(", how, 1).replacen(") {", &format!("{extra}) {{"), 1); s += "\n";
    } Ok(s)
}
const TERMS: [B; 9] = [B::TmP, B::TmF, B::TmM, B::TmX, B::TmU, B::TmH, B::TmD, B::TmN, B::Rct];
/// Every launch that reads a term list gets its kernel with masks. Those of other flows and of list H are taken out, to call one is an error; any other without such a kernel stops here.
pub(super) fn convert(table: &mut Vec<(K, &'static str, Size, Vec<Ar>)>) -> Result<()> {
    table.retain(|t| !["ot_apply", "ot_apply2", "ot_multiply"].contains(&t.1)); let mut done = vec![];
    for (k, name, _, args) in table.iter_mut() {
        if name.starts_with("ix_") || !args.iter().any(|a| matches!(a, Ar::B(b) if TERMS.contains(b))) { continue; } done.push(*k);
        if *name == "nt_first_order" { *name = "mk_first_order"; } else if *name == "ot_residual" { *name = "mk_residual"; args.push(Ar::B(B::Mir)); }
        else if let Some(r) = READ.iter().find(|r| r.0 == *name) { *name = r.1; args.extend(r.3.iter().map(|&b| Ar::B(b))); } else { return bad(format!("lmo_masks::convert: launch {k:?} ({name}) reads a term list and has no kernel with masks")); }
    } log::info!("lmo_engine: no term lists: masks for {done:?}"); Ok(())
}

impl LmoEngine {
    /// No product has a term list.
    pub(super) fn masks(&self) -> bool { self.cfg.masks() }
    /// Words per output of every list from the longest rows: blocks of C by atom, of H C by atom, pairs of a group, learned pairs of an atom, blocks of C of a group.
    pub(super) fn mk_rooms(&mut self, a: usize, ya: usize, o: usize, p: usize, x: usize) {
        let w = |n: usize| n.div_ceil(32); let r = |p: usize, q: usize| (4 + w(p) + w(q)).next_multiple_of(4); self.mroom = [0, 0, r(o, o), r(a, o), r(a, o), 0, r(a, ya), r(p, x), 8 + 4 * (w(o) + w(ya))]; self.mwords = [w(o), w(ya)];
    }
    /// Masks and numbers of products of list i (n outputs, numbers to num[o0 ..]); look = through the lookup tables of the rebuild, else rows side by side.
    pub(super) fn mk_make(&mut self, i: usize, look: bool, n: usize, o0: usize) -> Result<()> {
        use Ar::{B as M, I, U}; let room = self.mroom[i]; let words = room * n; if words >= u32::MAX as usize { return bad(format!("lmo_masks: {words} words for list {i} do not fit into 32-bit places")); }
        if i == 8 { self.reserve(B::Rct, words)?; let [wo, wy] = self.mwords; let l = if look { [B::Hdo, B::Rko, B::Odo, B::Plg] } else { [B::Dummy; 4] }; let a = [vec![U(o0 as u32), U(wo as u32), U(wy as u32)], [B::Unit, B::Rout, B::Cat, B::Orow, B::Oblk, B::YrowA, B::Ywork].map(M).to_vec(), l.map(M).to_vec(), vec![M(B::Num), M(B::Rct)]].concat(); return self.build(if look { K::MkResidualLook } else { K::MkResidualMerge }, n, &a); }
        let j = &JOINS_NET[i]; let (other, p, q, t) = sides(i); let look = look && t[0] != B::Dummy; self.reserve(j.to[3], words)?; let row = |s: Rowt| vec![M(s.0), M(s.1), U(s.2), U(s.3)];
        let a = [vec![U(o0 as u32), U(room as u32), I(other), M(j.out), M(j.blk)], row(p), row(q), if look { t } else { [B::Dummy; 4] }.map(M).to_vec(), vec![M(B::Num), M(j.to[3])]].concat(); self.build(if look { K::MkLook } else { K::MkMerge }, n, &a)
    }
    /// Division among work-groups in place of ce_fill. given: the places of the outputs are in `First` already (X with the data of U).
    pub(super) fn mk_fill(&mut self, i: usize, given: bool, n: usize, o0: usize, s0: usize, to: [B; 3]) -> Result<()> {
        use Ar::{B as M, I, U}; let (kt, room) = (self.kt[i], self.mroom[i] as u32); let to = to.map(M).to_vec();
        if i == 8 { return self.build(K::MkFillResidual, n, &[vec![U(o0 as u32), U((WR / 16) as u32), U(kt), U(s0 as u32), U(room)], [B::Num, B::Pl, B::Rfirst, B::Unit, B::Segat].map(M).to_vec(), to].concat()); }
        self.build(K::MkFill, n, &[vec![I(given as i32), U(o0 as u32), U(kt), U(s0 as u32), U(room)], [B::Num, B::Pl, B::First, B::Segat].map(M).to_vec(), to].concat())
    }
    /// Host route: longest rows of the supports and lists on the host.
    pub(super) fn mk_rooms_host(&mut self) { let most = |p: &[u32]| p.windows(2).map(|w| w[1] - w[0]).max().unwrap_or(0) as usize; let s = &self.sup; let m = [&s.a.ptr, &s.ya.ptr, &s.o.ptr, &self.lists.prow, &s.x.ptr].map(|p| most(p)); self.mk_rooms(m[0], m[1], m[2], m[3], m[4]); }
    /// Host route: what a lane does, as mk_fill and mk_fill_residual write it.
    pub(super) fn mk_lanes(&self, mut packs: Vec<Pack>, num: &[u32]) -> Result<Vec<Pack>> {
        if let Some(i) = num.iter().position(|&n| n >= index::FULL) { return bad(format!("lmo_masks: output {i} of all lists did not fit into its room, rooms {:?}", self.mroom)); }
        for i in [2, 3, 4, 6, 7, 8] { let room = self.mroom[i] as u32; let cap = if i == 8 { WR / 16 } else { WF }; let k = &mut packs[i]; for w in 0..k.wg.len() { for t in k.wg[w][0]..k.wg[w][1] { let [c0, ch] = k.un[t as usize]; for c in 0..ch { let l = &mut k.it[w * cap + (c0 + c) as usize]; *l = if i == 8 { [t * room, (l[0] - k.first[t as usize]) | l[1] << 16] } else { [t * room, c | ch << 16] }; } } } } Ok(packs)
    }

    // ---- diagnostics ----
    /// Units of the residual, most products of one, 99 % quantile, limit (MK_CHUNK x 16; a larger unit is an error of the rebuild). Reads the heads of all masks: slow, for benchmarks only.
    pub fn largest_unit(&mut self) -> Result<Option<[usize; 4]>> {
        let nw = self.c(Cnt::LR); if !self.masks() || nw == 0 { return Ok(None); } let wg: Vec<u32> = self.read(B::Rwg, 4 * nw)?; let (n, room) = (wg[4 * nw - 3] as usize, self.mroom[8]); let h: Vec<u32> = self.read(B::Rct, n * room)?;
        let mut m: Vec<u32> = h.chunks_exact(room).map(|h| h[6]).collect(); m.sort_unstable(); Ok(Some([n, m[n - 1] as usize, m[(n - 1) * 99 / 100] as usize, 64 * WR / 16]))
    }
    /// Lists K, X, U, D, N, R as the kernels read them, output by output, against a join on the host with the supports `s` and the lists `l`. Part of `check_lists`, slow.
    pub(super) fn mk_check(&mut self, l: &AtomLists, s: &Supports, p: &Plan, what: &str) -> Result<()> {
        if !self.masks() { return Ok(()); } let (xb, yb, ob, hb) = (s.x.blocks(), s.y.blocks(), s.o.blocks(), l.h.blocks()); let mut all = [0usize; 9];
        for i in [2, 3, 4, 6, 7, 8] {
            let r = i == 8; let name = if r { 'R' } else { JOINS_NET[i].q }; let e = |m: String| bad::<()>(format!("lmo_masks::mk_check: list {name}, {what}: {m}")); let room = self.mroom[i]; let (cap, st) = if r { (WR / 16, 4) } else { (WF, 2) }; let (bw, bi, bu, bt, c) = if r { (B::Rwg, B::Rit, B::Run, B::Rct, Cnt::LR) } else { let j = &JOINS_NET[i]; (j.to[0], j.to[1], j.to[2], j.to[3], j.c) };
            let nout = if r { p.unit.len() } else { match i { 2 => p.p.len(), 4 => p.u.len(), 6 => p.d.len(), _ => p.x.len() } }; let nw = self.c(c); let (wg, it, un): (Vec<u32>, Vec<u32>, Vec<u32>) = (self.read(bw, st * nw)?, self.read(bi, 2 * cap * nw)?, self.read(bu, 2 * nout)?); let words = self.buf[bt as usize].1; let data: Vec<u32> = self.read(bt, words)?;
            let bits = |q: usize, w: usize, s: usize| -> Vec<u32> { (0..w).flat_map(|k| { let v = data[q + s * k]; (0..32).filter(move |b| v >> b & 1 == 1).map(move |b| 32 * k as u32 + b) }).collect() };
            let mut next = 0; for w in 0..nw { let (a, b) = (wg[st * w] as usize, wg[st * w + 1] as usize); if a != next || b <= a || b > nout { return e(format!("work-group {w} has outputs {a}..{b}, expected to begin at {next}")); } next = b; let mut c0 = 0;
                if r { let t = p.unit[a][0] as usize; if (a..b).any(|o| p.unit[o][0] as usize != t) || wg[4 * w + 2] != p.first_stage[t] || wg[4 * w + 3] != p.first_stage[t + 1] - p.first_stage[t] { return e(format!("work-group {w} crosses clusters or stages other blocks: {:?}", &wg[4 * w..4 * w + 4])); } }
                let (num, want) = if r { let q = Plan { unit: p.unit[a..b].to_vec(), rout: p.rout[4 * a..4 * b].to_vec(), ..Default::default() }; let (n, t) = lmo_lists::join_residual(&q, s, &self.order.cat, 1); (n, t.into_flattened()) } else { let (o, blk, sw, x, y) = lmo_lists::sides(name, p, s, l, [&xb, &yb, &ob, &hb]); let (n, t) = lmo_lists::join(&o[a..b], blk, sw, x, y, 1); (n, t.into_flattened()) };
                let mut z = 0; for t in a..b { let m = num[t - a]; let (u, ch) = (un[2 * t], un[2 * t + 1]); if u != c0 || ch == 0 || (u + ch) as usize > cap { return e(format!("output {t}: lanes {u} + {ch}, expected to begin at {c0}")); } c0 += ch; let at = it[2 * (w * cap + u as usize)] as usize; let mut f = 0; if at + room > words || (i != 3 && at != t * room) { return e(format!("output {t}: data at {at}, room {room}")); }
                    for c in 0..ch { let k = 2 * (w * cap + (u + c) as usize); let v = it[k + 1]; if it[k] as usize != at || if r { v & 0xFFFF != f } else { v != c | ch << 16 } { return e(format!("output {t}, lane {c}: {:?}", &it[k..k + 2])); } f += v >> 16; } if r && f != m { return e(format!("output {t}: chunks with {f} products, host {m}")); }
                    let h = &data[at..]; let got: Vec<u32> = if r { let [wo, wy] = self.mwords; if h[6] != m || h[5] as usize != 8 + 4 * wo { return e(format!("unit {t}: head {:?}, host {m} products", &h[..8])); } let mut v = std::collections::BTreeMap::new(); for q in 0..4 { let (o, y) = (bits(at + 8 + q, wo, 4), bits(at + 8 + 4 * wo + q, wy, 4)); if o.len() != y.len() { return e(format!("unit {t}, atom {q}: {} and {} bits", o.len(), y.len())); } for (o, y) in o.iter().zip(&y) { v.entry(*o).or_insert([0u32; 4])[q] = h[q] + y; } } v.iter().flat_map(|(o, z)| [s.mir[(h[4] + o) as usize], z[0] | z[1] << 16, z[2] | z[3] << 16, 0]).collect() }
                        else { let (x, y) = (bits(at + 4, h[3] as usize - 4, 1), bits(at + h[3] as usize, room - h[3] as usize, 1)); let y = &y[..y.len().min(m as usize)]; if x.len() != y.len() || h[2] != m || x.len() != m as usize { return e(format!("output {t}: {} and {} bits, {} products, host {m}", x.len(), y.len(), h[2])); } x.iter().zip(y).flat_map(|(x, y)| { let (x, y) = (h[0] + x, h[1] + y); match i { 2 => [x, s.mir[y as usize]], 3 | 4 => [s.ablk[x as usize][0], y], 6 => [s.ablk[x as usize][0], s.ywork[y as usize][0]], _ => [x, y] } }).collect() };
                    if got[..] != want[z..z + got.len()] { return e(format!("output {t}: {got:?}, host {:?}", &want[z..z + got.len()])); } z += got.len(); all[i] += m as usize; }
                if z != want.len() { return e(format!("work-group {w}: {z} numbers, host {}", want.len())); } if (c0 as usize..cap).any(|q| it[2 * (w * cap + q) + 1] != 0) { return e(format!("work-group {w}: a lane without output has work")); }
            } if next != nout { return e(format!("{next} of {nout} outputs in work-groups")); }
        } log::info!("lmo_engine: check of the masks, {what}: products of the lists K {}, X {}, U {}, D {}, N {}, R {} are those of joins on the host", all[2], all[3], all[4], all[6], all[7], all[8]); Ok(())
    }
}
impl LmoConfig { pub(super) fn masks(&self) -> bool { self.support == Support::Spheres && self.index == Index::Masks } }
