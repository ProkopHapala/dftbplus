//! How the products over shared atoms find their blocks (`LmoConfig::index`): the lists P (pairs written once) and F (all ordered pairs), both row g of C or X against row h of H C or S C. Kernels `omm_index.cl`, part of `lmo_engine.rs`. LABBOOK E80 (kernel lab), E81 (engine).
//!
//! Terms: a list of (left block, right block) per product, a lane takes a run of neighbouring terms. Order: the same list, the lanes of a pair take turns. Masks, Pairs, Table: no term lists for P and F, `TmF` holds two bit masks per pair, a list of positions per pair, or one lookup table per row of H C instead.
//! The index is made once for all ordered pairs (one place per block (g, h) of the pair table), P reads the same data. Division among work-groups: the packing of ce_pack as for all other lists, only the number of terms per lane differs.
//! Sizes are known before anything is written (longest rows, or a prefix sum read at a synchronization that the rebuild has anyway), so nothing can overflow; the kernels test their room all the same and report `FULL`, which stops the engine.

use super::*;
use super::super::lmo_lists::{Pack, WF};
use super::super::lmo_topology::Supports;
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Index { Terms, Order, Masks, Table, Pairs }
impl Index {
    pub fn parse(s: &str) -> Option<Self> { Some(match s { "terms" => Self::Terms, "order" => Self::Order, "masks" => Self::Masks, "table" => Self::Table, "pairs" => Self::Pairs, _ => return None }) }
    /// P and F have no term lists.
    pub(super) fn own(self) -> bool { !matches!(self, Self::Terms | Self::Order) }
    /// Terms per lane for `t` terms in the list: at most 12 as the term lists have, 16 for masks and pairs, 24 for the table, whose "terms" are atoms to look up (best packing in E80).
    pub(super) fn chunk(self, t: usize) -> u32 { match self { Self::Terms | Self::Order => lmo_lists::chunk(t), Self::Masks | Self::Pairs => (t >> 16).clamp(4, 16) as u32, Self::Table => (t >> 16).clamp(4, 24) as u32 } }
    fn kind(self) -> i32 { match self { Self::Terms => -1, Self::Order => 0, Self::Masks => 1, Self::Pairs => 2, Self::Table => 3 } }
}
pub(super) const FULL: u32 = 1 << 21; // IX_FULL
const SLOT: usize = 12; // of ce_scan in Tot
/// Words per pair of row g for `Pairs`, IX_ROOM.
fn room(nx: u32) -> u32 { 4 + nx.next_multiple_of(4) }

pub(super) fn launches() -> Vec<(K, &'static str, Size, Vec<Ar>)> {
    let f = |k, n, w| (k, n, Size::Fixed(0, w), vec![]); vec![f(K::IxFill, "ix_fill", 64), f(K::IxBound, "ix_bound", 64), f(K::IxMasksMerge, "ix_masks_merge", 64), f(K::IxMasksLook, "ix_masks_look", 64), f(K::IxPairsMerge, "ix_pairs_merge", 64), f(K::IxPairsLook, "ix_pairs_look", 64), f(K::IxLengths, "ix_lengths", 64), f(K::IxWords, "ix_words", 64), f(K::IxTable, "ix_table", 32)]
}
/// Every launch that reads the lists P or F gets the kernel for `ix`; one that has none is an error.
pub(super) fn convert(ix: Index, table: &mut [(K, &'static str, Size, Vec<Ar>)]) -> Result<()> {
    const OLD: [&str; 4] = ["ot_project", "ot_project_a", "ot_shift", "ot_contract"];
    let new: [&'static str; 4] = match ix { Index::Terms => return Ok(()), Index::Order => ["ix_project_order", "ix_project_a_order", "ix_shift_order", "ix_contract_order"], Index::Masks => ["ix_project_masks", "ix_project_a_masks", "ix_shift_masks", "ix_contract_masks"], Index::Pairs => ["ix_project_pairs", "ix_project_a_pairs", "ix_shift_pairs", "ix_contract_pairs"], Index::Table => ["ix_project_table", "ix_project_a_table", "ix_shift_table", "ix_contract_table"] };
    let mut done = vec![]; for (k, name, _, args) in table.iter_mut() {
        if !args.iter().any(|a| matches!(a, Ar::B(B::TmP | B::TmF))) { continue; } let i = OLD.iter().position(|o| o == name).ok_or_else(|| DftbError::InvalidInput(format!("lmo_index::convert: launch {k:?} ({name}) reads the lists P or F and has no kernel for index = {ix:?}")))?;
        *name = new[i]; if ix == Index::Table { args.extend([B::Oblk, B::Xrow, B::Xblk].map(Ar::B)); } done.push(*k);
    } log::debug!("lmo_index: {ix:?} for the launches {done:?}"); Ok(())
}

impl LmoEngine {
    fn ix_words(&mut self, room: usize, words: usize) -> Result<()> {
        if words >= u32::MAX as usize { return bad(format!("lmo_index: {words} words for the index {:?} do not fit into 32-bit places", self.cfg.index)); }
        self.ixroom = room; self.ixwords = words; self.reserve(B::TmF, words)?; self.buf[B::TmP as usize] = self.buf[B::TmF as usize].clone(); Ok(())
    }
    /// Rebuild, before the host reads the number of pairs: places of the lists of `Pairs`, their sum goes to Tot.
    pub(super) fn ix_places(&mut self, g: usize) -> Result<()> {
        if self.cfg.index != Index::Pairs { return Ok(()); } self.reserve(B::Ixn, g)?; self.reserve(B::Ixs, g + 1)?; self.build(K::IxBound, g, &[B::Orow, B::Xrow, B::Ixn].map(Ar::B))?; self.scan(SLOT, g, B::Ixn, true, cells::Out::P(B::Ixs))
    }
    /// Rebuild: index and number of shared atoms of all pairs (num[o0 ..]). mx, my = longest rows of C and H C, places = sum left by `ix_places`. For `Table` the numbers only: its words are written by `ix_tables` when their sum is known.
    pub(super) fn ix_count(&mut self, no: usize, o0: usize, mx: usize, my: usize, places: usize) -> Result<()> {
        match self.cfg.index {
            Index::Masks => { let r = (4 + mx.div_ceil(32) + my.div_ceil(32)).next_multiple_of(4); self.ix_words(r, r * no)?; } Index::Pairs => self.ix_words(places, places)?,
            Index::Table => { let g = self.c(Cnt::G); self.reserve(B::Ixn, g)?; self.reserve(B::Ixs, g + 1)?; self.build(K::IxWords, g, &[B::Yrow, B::Yblk, B::Ixn].map(Ar::B))?; self.scan(SLOT, g, B::Ixn, true, cells::Out::P(B::Ixs))?; } i => return bad(format!("lmo_index::ix_count: {i:?} has term lists")),
        } self.ix_make(true, no, o0)
    }
    fn ix_make(&mut self, look: bool, no: usize, o0: usize) -> Result<()> {
        use Ar::{B as M, U}; let k = match (self.cfg.index, look) { (Index::Masks, true) => K::IxMasksLook, (Index::Masks, false) => K::IxMasksMerge, (Index::Pairs, true) => K::IxPairsLook, (Index::Pairs, false) => K::IxPairsMerge, _ => return self.build(K::IxLengths, no, &[U(o0 as u32), M(B::OuF), M(B::Oblk), M(B::Xrow), M(B::Num)]) };
        let l = if look { [B::Hdy, B::Rky, B::Ody, B::Pla] } else { [B::Dummy; 4] }; let a = [vec![U(o0 as u32), U(self.ixroom as u32)], [B::OuF, B::Oblk, B::Orow, B::Ixs, B::Xrow, B::Xblk, B::Yrow, B::Yblk].map(M).to_vec(), l.map(M).to_vec(), vec![M(B::Num), M(B::TmF)]].concat(); self.build(k, no, &a)
    }
    /// `Table`: heads and words of the lookup tables, `sum` words of all rows.
    pub(super) fn ix_tables(&mut self, sum: usize) -> Result<()> { if self.cfg.index != Index::Table { return Ok(()); } let g = self.c(Cnt::G); self.ix_words(0, 4 * g + 2 * sum)?; self.build32(K::IxTable, g, &[Ar::U(g as u32), Ar::B(B::Yrow), Ar::B(B::Yblk), Ar::B(B::Ixs), Ar::B(B::TmF)]) }
    /// Pieces of the packing with a pair that had no room.
    pub(super) fn ix_test(&self, v: &[[u32; 2]]) -> Result<()> { if let Some(i) = v.iter().position(|e| e[1] >= FULL) { return bad(format!("lmo_index: {:?}: {} shared atoms among the {} pairs from pair {} on: a pair did not fit into its room (room {}, {} words in all)", self.cfg.index, v[i][1], lmo_lists::PIECE, i * lmo_lists::PIECE, self.ixroom, self.ixwords)); } Ok(()) }
    /// Division among work-groups on the device in place of ce_fill; list i = 0 (P) or 1 (F).
    pub(super) fn ix_fill(&mut self, i: usize, n: usize, o0: usize, s0: usize, to: [B; 3]) -> Result<()> {
        use Ar::{B as M, I, U}; let ix = self.cfg.index; let a = [vec![I(ix.kind()), I((i == 0) as i32), U(o0 as u32), U(self.kt[i]), U(s0 as u32), U(self.ixroom as u32)], [B::Num, B::Pl, B::First, B::Segat, if i == 0 { B::OuP } else { B::OuF }, B::Oblk, B::Orow, B::Xrow, B::Ixs].map(M).to_vec(), to.map(M).to_vec()].concat(); self.build(K::IxFill, n, &a)
    }

    // ---- lists of the host route (cold start, `host_rebuild`) ----
    /// Index of all pairs from the supports of the host, made on the device; the numbers go to num[o0 ..].
    pub(super) fn ix_host(&mut self, o0: usize) -> Result<()> {
        let s = &self.sup; let (x, y, o) = (&s.x.ptr, &s.y.ptr, &s.o.ptr); let most = |p: &[u32]| p.windows(2).map(|w| w[1] - w[0]).max().unwrap_or(0) as usize; let sum = |n: Vec<u32>| { let mut v = vec![0u32]; let mut a = 0u64; for q in n { a += q as u64; v.push(a.min(u32::MAX as u64) as u32); } v }; let (no, g, mx, my) = (s.o.col.len(), s.x.n(), most(x), most(y));
        match self.cfg.index {
            Index::Masks => { let r = (4 + mx.div_ceil(32) + my.div_ceil(32)).next_multiple_of(4); self.ix_words(r, r * no)?; }
            Index::Pairs => { let v = sum((0..g).map(|i| (o[i + 1] - o[i]) * room(x[i + 1] - x[i])).collect()); let w = v[g] as usize; self.put(B::Ixs, &v)?; self.ix_words(w, w)?; }
            Index::Table => { let v = sum((0..g).map(|i| { let r = s.y.row(i); if r.is_empty() { 0 } else { (r[r.len() - 1] >> 5) - (r[0] >> 5) + 1 } }).collect()); let w = v[g] as usize; self.put(B::Ixs, &v)?; self.ix_tables(w)?; }
            i => return bad(format!("lmo_index::ix_host: {i:?} has term lists")),
        } self.ix_make(false, no, o0)
    }
    /// Numbers of the pairs written once out of those of all pairs.
    pub(super) fn ix_once(&self, mut num: Vec<u32>, p: &Plan, at: &[usize]) -> Result<Vec<u32>> {
        if !self.cfg.index.own() { return Ok(num); } let mut n = vec![0u32; p.f.len()]; for (o, &m) in p.f.iter().zip(&num[at[1]..at[2]]) { if m >= FULL { return bad(format!("lmo_index: {:?}: pair {} did not fit into its room (room {}, {} words in all)", self.cfg.index, o[0], self.ixroom, self.ixwords)); } n[o[0] as usize] = m; } for (o, v) in p.p.iter().zip(&mut num[at[0]..at[1]]) { *v = n[o[0] as usize]; } Ok(num)
    }
    /// What a lane does, see omm_index.cl: place of the output with block `o`, first term `f`.
    fn ix_lane(&self, o: u32, f: u32, m: u32, c: u32, ch: u32, s: &Supports) -> [u32; 2] {
        match self.cfg.index { Index::Order | Index::Terms => [f + c, (m + ch - 1 - c) / ch | ch << 16], Index::Masks => [o * self.ixroom as u32, c | ch << 16], Index::Table => [o, c | ch << 16],
            Index::Pairs => { let g = s.o.ptr.partition_point(|&p| p <= o) - 1; let a: u32 = (0..g).map(|i| (s.o.ptr[i + 1] - s.o.ptr[i]) * room(s.x.ptr[i + 1] - s.x.ptr[i])).sum(); [a + (o - s.o.ptr[g]) * room(s.x.ptr[g + 1] - s.x.ptr[g]), c | ch << 16] } }
    }
    pub(super) fn ix_lanes(&self, mut packs: Vec<Pack>, num: &[u32], p: &Plan, at: &[usize]) -> Vec<Pack> {
        if self.cfg.index == Index::Terms { return packs; }
        for (i, out) in [&p.p, &p.f].into_iter().enumerate() { let k = &mut packs[i]; for w in 0..k.wg.len() { for t in k.wg[w][0] as usize..k.wg[w][1] as usize { let [c0, ch] = k.un[t]; for c in 0..ch { k.it[w * WF + (c0 + c) as usize] = self.ix_lane(out[t][0], k.first[t], num[at[i] + t], c, ch, &self.sup); } } } } packs
    }

    // ---- diagnostics ----
    /// Lists P and F as the kernels read them, entry by entry, against a join on the host with the supports `s`: every output once, every lane with its share, every pair of blocks in order. Part of `check_lists`, slow.
    pub(super) fn ix_check(&mut self, s: &Supports, p: &Plan, what: &str) -> Result<()> {
        let ix = self.cfg.index; if ix == Index::Terms { return Ok(()); } let (xb, yb) = (s.x.blocks(), s.y.blocks()); let ob = s.o.blocks(); let e = |m: String| bad::<()>(format!("lmo_index::ix_check: {ix:?}, {what}: {m}")); let mut data: Vec<u32> = if ix.own() { let w = self.ixwords; self.read(B::TmF, w)? } else { vec![] }; let mut n = [0usize; 2]; let key = |v: &[[u32; 2]], k: usize| v[k][1];
        for (i, (out, c, to)) in [(&p.f, Cnt::LF, [B::WgF, B::ItF, B::UnF]), (&p.p, Cnt::LP, [B::WgP, B::ItP, B::UnP])].into_iter().enumerate() {
            let nw = self.c(c); let (wg, it, un): (Vec<u32>, Vec<u32>, Vec<u32>) = (self.read(to[0], 2 * nw)?, self.read(to[1], 2 * WF * nw)?, self.read(to[2], 2 * out.len())?); let mut next = 0; let mut first = 0u32; let mut place = HashMap::new(); if i == 1 && ix == Index::Order { let mut f = 0; for o in &p.f { place.insert(o[0], f); f += shared(s, &xb, &yb, ob[o[0] as usize]).len() as u32; } }
            for w in 0..nw { let (a, b) = (wg[2 * w] as usize, wg[2 * w + 1] as usize); if a != next || b <= a || b > out.len() { return e(format!("list {i}, work-group {w} has outputs {a}..{b}, expected to begin at {next}")); } next = b; let mut c0 = 0;
                for t in a..b { let o = out[t][0]; let gh = ob[o as usize]; let want = shared(s, &xb, &yb, gh); let (u, ch) = (un[2 * t], un[2 * t + 1]); if u != c0 || ch == 0 || u + ch > WF as u32 { return e(format!("list {i}, output {t}: lanes {u} + {ch}, expected to begin at {c0}")); } c0 += ch;
                    let m = if ix == Index::Table { s.x.ptr[gh[0] as usize + 1] - s.x.ptr[gh[0] as usize] } else { want.len() as u32 }; if i == 1 && ix == Index::Order { first = place[&o]; }
                    for c in 0..ch { let k = 2 * (w * WF + (u + c) as usize); let l = self.ix_lane(o, first, m, c, ch, s); if it[k..k + 2] != l { return e(format!("list {i}, output {t}, lane {c}: {:?}, expected {l:?}", &it[k..k + 2])); } }
                    if ix == Index::Order && i == 0 && data.is_empty() { let total: usize = p.f.iter().map(|o| shared(s, &xb, &yb, ob[o[0] as usize]).len()).sum(); data = self.read(B::TmF, 2 * total)?; }
                    let a0 = self.ix_lane(o, first, m, 0, ch, s)[0] as usize; let got: Vec<[u32; 2]> = match ix {
                        Index::Order | Index::Terms => (a0..a0 + m as usize).map(|k| [data[2 * k], data[2 * k + 1]]).collect(),
                        Index::Masks => { let h = &data[a0..a0 + self.ixroom]; let bits = |q: usize, len: u32| -> Vec<u32> { (0..len).filter(|&b| h[q + b as usize / 32] >> (b % 32) & 1 == 1).collect() }; let (nx, ny) = (s.x.ptr[gh[0] as usize + 1] - s.x.ptr[gh[0] as usize], s.y.ptr[gh[1] as usize + 1] - s.y.ptr[gh[1] as usize]); let (l, r) = (bits(4, nx), bits(h[3] as usize, ny)); if l.len() != r.len() || l.len() != h[2] as usize { return e(format!("list {i}, output {t}: {} and {} bits, {} products", l.len(), r.len(), h[2])); } l.iter().zip(&r).map(|(a, b)| [h[0] + a, h[1] + b]).collect() }
                        Index::Pairs => { let h = &data[a0..]; (0..h[2] as usize).map(|k| if h[3] != 0 { [h[0] + (h[4 + k] & 0xFFFF), h[1] + (h[4 + k] >> 16)] } else { let v = h[4 + k / 2] >> (16 * (k % 2)) & 0xFFFF; [h[0] + (v & 0xFF), h[1] + (v >> 8)] }).collect() }
                        Index::Table => { let h = 4 * gh[1] as usize; let (st, w0, nw, y0) = (data[h] as usize, data[h + 1], data[h + 2], data[h + 3]); s.x.range(gh[0] as usize).filter_map(|k| { let a = key(&xb, k); let u = (a >> 5).wrapping_sub(w0); if u >= nw { return None; } let (b, q) = (data[st + 2 * u as usize], data[st + 2 * u as usize + 1]); (b >> (a % 32) & 1 == 1).then(|| [k as u32, y0 + q + (b & ((1 << (a % 32)) - 1)).count_ones()]) }).collect() }
                    }; if got != want { return e(format!("list {i}, output {t} (pair {gh:?}): {got:?}, host {want:?}")); } n[i] += want.len(); first += m;
                } if (c0 as usize..WF).any(|q| it[2 * (w * WF + q) + 1] != 0) { return e(format!("list {i}, work-group {w}: a lane without output has work")); }
            } if next != out.len() { return e(format!("list {i}: {next} of {} outputs in work-groups", out.len())); }
        } log::info!("lmo_engine: check of the index {ix:?}, {what}: {} products of all pairs and {} of the pairs written once are those of a join on the host", n[0], n[1]); Ok(())
    }
    /// Memory [bytes] of what the products over shared atoms read as index (division, terms or their replacement, places), and of all buffers; a buffer under two names counts once. As allocated, with the reserve.
    pub fn index_memory(&self) -> (usize, usize) {
        let sum = |b: &[B]| { let mut seen = vec![]; b.iter().filter_map(|&q| { let (m, w) = &self.buf[q as usize]; let p = m.as_ptr(); if seen.contains(&p) { None } else { seen.push(p); Some(4 * w) } }).sum() }; (sum(&[B::WgP, B::ItP, B::UnP, B::TmP, B::WgF, B::ItF, B::UnF, B::TmF, B::Ixs, B::Ixn]), sum(B::ALL))
    }
}
/// Blocks (of C, of H C) on the atoms that row g of C and row h of H C share.
fn shared(s: &Supports, x: &[[u32; 2]], y: &[[u32; 2]], gh: [u32; 2]) -> Vec<[u32; 2]> { let (mut v, mut j) = (vec![], s.y.ptr[gh[1] as usize] as usize); let e = s.y.ptr[gh[1] as usize + 1] as usize; for i in s.x.range(gh[0] as usize) { while j < e && y[j][1] < x[i][1] { j += 1; } if j < e && y[j][1] == x[i][1] { v.push([i as u32, j as u32]); } } v }
