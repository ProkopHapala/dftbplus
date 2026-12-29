//! Rebuild of `support` = Spheres with `index` = Masks in which the device does not wait for the host. Same kernels and same numbers as the route in `lmo_cells.rs` (`waits` = true goes there); only the order differs. LABBOOK E82, part c.
//!
//! Why sizes are read at all: OpenCL 1.2 has no launch whose size comes from a buffer, and local memory and buffers need the numbers too. A read costs little by itself, what costs is a queue that runs empty meanwhile.
//! So every read is put into the queue without waiting, the host launches something that does not need its numbers, and only then waits for it:
//!   sizes of the neighbour lists | meanwhile the atoms of the spheres are chosen
//!   sizes of the supports        | meanwhile the neighbour lists are written
//!   sizes of pairs and H C       | meanwhile the orbitals are carried to the new blocks
//!   division among work-groups   | meanwhile the places of the staged rows are written
//! Uploads do not wait either: the arrays stay in `stash` until a later read has come back. The lists of pairs to watch are not read: `sp_moved` tests them on the device.

use super::*;

/// Reads that are under way. Their memory must live until they are done, also when an error drops them.
struct Late { ev: core::Event, data: Vec<Vec<u32>>, open: bool }
impl Late {
    fn get(mut self) -> Result<Vec<Vec<u32>>> { core::wait_for_event(&self.ev).map_err(ce)?; self.open = false; Ok(std::mem::take(&mut self.data)) }
}
impl Drop for Late { fn drop(&mut self) { if self.open { if let Err(e) = core::wait_for_event(&self.ev) { log::error!("lmo_resident: waiting for a read that is given up: {e}"); } } } }

impl LmoEngine {
    /// Reads into the queue, without waiting; the queue is sent off.
    fn ask(&mut self, what: &[(B, usize)]) -> Result<Late> {
        let mut data: Vec<Vec<u32>> = what.iter().map(|e| vec![0; e.1]).collect(); let q = self.rt.queue().as_core(); let mut ev = core::Event::null(); let mut r = Ok(());
        for (o, &(b, n)) in data.iter_mut().zip(what) { if n > 0 && r.is_ok() { r = unsafe { core::enqueue_read_buffer(q, self.mem(b), false, 0, &mut o[..], NO_WAIT, NO_EVENT) }.map_err(ce); } }
        if r.is_ok() { r = core::enqueue_marker_with_wait_list(q, NO_WAIT, Some(&mut ev), None).map_err(ce).and_then(|_| core::flush(q).map_err(ce)); }
        if let Err(e) = r { core::finish(q).map_err(ce)?; return Err(e); } self.stats.syncs += 1; Ok(Late { ev, data, open: true })
    }
    /// Upload without waiting.
    fn post<T: OclPrm + Send>(&mut self, b: B, v: Vec<T>) -> Result<()> {
        self.reserve(b, std::mem::size_of_val(&v[..]) / 4)?; if v.is_empty() { return Ok(()); } let r = unsafe { core::enqueue_write_buffer(self.rt.queue().as_core(), self.mem(b), false, 0, &v[..], NO_WAIT, NO_EVENT) }.map_err(ce); self.stash.push(Box::new(v)); r
    }
    /// Corner and axes of the grid for `sp_choose`, by the way of the caller: a write that waits would wait for everything launched before.
    pub(in super::super) fn post_org(&mut self, v: [f64; 8]) -> Result<()> { if self.no_wait() { self.post(B::Org, v.to_vec()) } else { self.put(B::Org, &v) } }
    pub(super) fn no_wait(&self) -> bool { self.geo() && self.masks() && !self.cfg.waits }

    pub(super) fn rebuild_spheres(&mut self, x: &[[f64; 3]]) -> Result<()> { let r = self.overlapped(x); if r.is_err() { core::finish(self.rt.queue().as_core()).map_err(ce)?; self.stash.clear(); } r }

    fn overlapped(&mut self, x: &[[f64; 3]]) -> Result<()> {
        use {Ar::{B as M, F, I, L, U}, Bu as b}; let t = Instant::now(); let mut tp = t; let (n, g) = (self.n, self.c(Cnt::G)); let nx0 = self.c(Cnt::Nx); let ws = |v: usize| U(v as u32); let half = |v: usize| (v + 1).div_ceil(2); let (skin, rcut) = (self.cfg.skin, self.cfg.rcut);
        let before = if self.cfg.check_lists { Some(self.host_lists(x, self.cfg.leave)?) } else { None };
        // cells, on the host: 0.1 ms with 3066 atoms
        let far = self.rrep.iter().flatten().fold(rcut.max(RPAIR), |a, &b| a.max(b)); if far > rcut { return bad(format!("lmo_resident: a list reaches {far:.2} Å, rcut is {rcut:.2} Å")); } let all = far + skin + REACH; let ce_ = Cells::new(x, (all + 1e-3) / WIDTH, 4 * n + 64)?; let long = ce_.steps(FAR_HOME); let far2 = ((all + 1e-3) as f32).powi(2);
        let hc: Vec<[u32; 4]> = self.homes.iter().map(|h| ce_.at[h[0] as usize]).collect(); let (gs, gin) = sort(&ce_.dim, hc.iter()); let xs: Vec<u32> = ce_.order.iter().flat_map(|&i| { let p = x[i as usize]; [(p[0] as f32).to_bits(), (p[1] as f32).to_bits(), (p[2] as f32).to_bits(), i] }).collect();
        let mut cuts = vec![rcut, RPAIR, skin, REACH]; cuts.extend(self.rrep.iter().flatten()); let xd: Vec<f64> = x.iter().flat_map(|p| [p[0], p[1], p[2], 0.0]).collect(); let grid = vec![ce_.dim[0] as u32, ce_.dim[1] as u32, ce_.dim[2] as u32, 1, ce_.steps(all + 1e-3), ce_.steps(rcut + skin), 0, 0];
        self.stats.part("spheres: cells on the host", &mut tp);
        self.post(b::Cuts, cuts)?; self.post(b::Xd, xd)?; self.post(b::Xs, xs)?; self.post(b::Grid, grid)?; self.post(b::Cst, ce_.start.clone())?; self.post(b::Gst0, gs)?; self.post(b::Gin, gin)?; self.post(b::Ac, ce_.at.as_flattened().to_vec())?; self.fill(b::U, 16)?; // the block of zeros that new atoms start from
        for (q, w) in [(b::Na, 8 * n), (b::Nc, n.max(g)), (b::Nc2, n.max(g)), (b::Nc3, n.max(self.order.cat.len() / 4)), (b::Nfar, n), (b::Dummy, 1), (b::Tot, 12 * SCANS), (b::Scan8, 20), (b::At, 8 * (n + 1)), (b::Row2, n + 1), (b::Prow, n + 1), (b::Wrow, n + 1), (b::Fp, 1), (b::Gp, 1), (b::Nlg, g), (b::Lg0, g + 1), (b::Lg, g), (b::N4, 4 * n.max(g)), (b::Nup4, 4 * g), (b::Gbox, 8 * g), (b::Xrow2, g + 1), (b::Arow, n + 1), (b::Qat, 2 * (g + 1)), (b::Nrow, n + 1), (b::Orow, g + 1), (b::Yrow, g + 1), (b::Wat, 4 * (g + 1)), (b::Hdx, 4 * g), (b::Hdy, 4 * g), (b::Hdo, 4 * g), (b::YrowA, n + 1)] { self.reserve(q, w)?; }
        self.stats.part("spheres: uploads", &mut tp);
        // neighbours counted; atoms of the spheres chosen, cells around them counted
        let mut s8 = self.count_near(n, far2)?; self.sp_choose(x, &ce_, long, nx0)?; self.build(K::CeQuery, g, &[b::Grid, b::Cst, b::Gst0, b::Gbox, b::Tot, b::N4].map(M))?; self.scan(2, g, b::N4, false, Out::A2(b::Qat))?; let sup = self.ask(&[(b::Tot, 12 * SCANS)])?;
        let place = |c: &[[u32; 4]]| { let turned: Vec<[u32; 4]> = c.iter().map(|c| [c[2], c[1], c[0], 0]).collect(); let (_, o) = sort(&[ce_.dim[2], ce_.dim[1], ce_.dim[0]], turned.iter()); let mut p = vec![0u32; o.len()]; for (r, &i) in o.iter().enumerate() { p[i as usize] = r as u32; } p }; let (pla, plg) = (place(&ce_.at), place(&hc)); // numbers along the longest axis, for the lookup tables
        self.stats.part("spheres: launches 1 and places on the host", &mut tp);
        let s = loop { let s = s8.get()?.remove(0); let m = s[16] as usize; if m <= self.room { break s; } log::info!("lmo_engine: {m} atoms within {all:.2} Å of one, room for {}: searched again", self.room); self.room = m + m / 4; s8 = self.count_near(n, far2)?; }; self.stats.part("spheres: WAIT 1, sizes of the neighbour lists", &mut tp);
        let all8 = |q: usize| s[q] as usize; if s[17] != 0 { return bad("lmo_resident: sums of the neighbour lists do not fit into 32-bit indices".into()); } if all8(8) > self.dmax { return bad(format!("lmo_engine: {} neighbours of one atom within {} Å, kernels compiled for {}: build a new engine at this geometry", s[8], rcut + skin, self.dmax)); }
        let (nb, npr, nw, mprow) = (all8(0), all8(1), all8(2), all8(9)); for (q, w) in [(b::Col2, nb), (b::Hblk, 2 * nb), (b::Brow, nb), (b::Hdiag, n), (b::Prs, 4 * npr), (b::Upr, all8(5)), (b::Watch, 2 * nw), (b::Slack, n), (b::Rpairs, 2 * all8(6)), (b::Nrm2, 2 * nb), (b::Hmir, nb), (b::Pairs, 1), (b::PairsK, 1), (b::Hp, 2 * nb)] { self.reserve(q, w)?; }
        self.build(K::RbNear, n, &near(1, self.room))?; self.build(K::RbRemap, nb, &[b::Hblk, b::Row, b::Col, b::Nrm, b::Nrm2].map(M))?; for (p, q) in [(b::Row, b::Row2), (b::Col, b::Col2), (b::Nrm, b::Nrm2)] { self.buf.swap(p as usize, q as usize); }
        self.build(K::RbMirror, nb, &[M(b::Hblk), M(b::Row), M(b::Hmir), I(0), M(b::At), M(b::Hdiag), M(b::Pairs), M(b::PairsK)])?; self.build(K::RbReverse, npr, &[M(b::Prow), M(b::Prs)])?; for (c, v) in [(Cnt::Nb, nb), (Cnt::Np, all8(4)), (Cnt::Nr, all8(6)), (Cnt::Npr, npr), (Cnt::Nup, all8(5))] { self.cnt[c as usize] = v; }
        let turn = |fill: i32| [I(fill), Ar::D(BOND), M(b::Xd), M(b::Row), M(b::Col), M(if fill == 1 { b::Dummy } else { b::Nc3 }), M(if fill == 1 { b::Nrow } else { b::Dummy }), M(if fill == 1 { b::Ncol } else { b::Dummy })]; self.build(K::RbTurn, n, &turn(0))?; self.scan(4, n, b::Nc3, true, Out::P(b::Nrow))?; self.build(K::CePlace, nb, &[b::Col, b::Ac, b::Hp].map(M))?; core::flush(self.rt.queue().as_core()).map_err(ce)?;
        self.stats.part("spheres: launches 2, neighbour lists", &mut tp); let v = sup.get()?.remove(0); self.stats.part("spheres: WAIT 2, sizes of the supports", &mut tp);
        let ([nx, ..], [mx, ..]) = tot(&v, 0, "atoms of each group")?; tot(&v, 1, "blocks of C by atom")?; tot(&v, 3, "long groups")?; let ([nbox, ncand, ..], [mbox, mcand, mcol, _]) = tot(&v, 2, "atoms and groups around each group")?;
        self.sp_blocks(x, &ce_, long, nx, mx)?; self.buf.swap(b::Xrow as usize, b::Xrow2 as usize); self.buf.swap(b::Xblk as usize, b::Xblk2 as usize); self.cnt[Cnt::Nx as usize] = nx;
        // pairs of groups, blocks of H C
        self.post(b::Pla, pla)?; self.post(b::Plg, plg)?; self.reserve(b::Upl, ncand)?; self.reserve(b::Ytl, nbox)?; if self.top == 0 { let y = &self.sup.y.ptr; let most = y.windows(2).map(|w| w[1] - w[0]).max().unwrap_or(0) as usize; (self.top, self.part) = (3 * most / 2 + 16, 512); }
        let ya = |fill: i32| [I(fill), M(b::Grid), M(b::Gst0), M(b::Gin), M(b::Lg), M(b::Ac), M(b::Gbox), M(b::Tot), M(b::Qat), M(b::Yrow), M(b::Ytl), M(b::Nc2), M(if fill == 1 { b::YrowA } else { b::Dummy }), M(if fill == 1 { b::Ywork } else { b::Dummy })];
        let mut carried = false; let v = loop { let (top, part, nw_) = (self.top.min(mbox), self.part.min(mcand), mbox.div_ceil(32) + 1); let local = 4 * (4 * mcol + 2 * nw_ + 2 * half(nw_) + half(mx) + 9 * top + 2 * part); if local > LOCAL_BYTES { return bad(format!("lmo_resident: {local} bytes of local memory for {mbox} atoms and {mcol} columns of cells around one group, {top} atoms within reach and {part} partners, {LOCAL_BYTES} exist")); }
            self.sp_pairs(g, part)?; self.scan(5, g, b::Nup4, false, Out::No)?;
            self.build32(K::CeClose, g, &[ws(top), ws(part), M(b::Grid), M(b::Cst), M(b::Gst0), M(b::Xs), M(b::Gin), M(b::Lg), M(b::Xp), M(b::Hp), M(b::Ac), M(b::Gbox), M(b::Tot), M(b::Qat), M(b::Xrow), M(b::Xblk), M(b::Row), M(b::Arow), M(b::Ablk), M(b::Nup4), M(b::Upl), M(b::Ytl), M(b::N4), L(4 * mcol), L(nw_), L(half(nw_)), L(top), L(part), L(part)])?; self.scan(6, g, b::N4, false, Out::P2(b::Orow, b::Yrow))?;
            self.build(K::CeWindows, g, &[b::Qat, b::Xrow, b::Xblk, b::Orow, b::Yrow, b::Upl, b::Ytl, b::Pla, b::Plg, b::N4].map(M))?; self.scan(7, g, b::N4, false, Out::A4(b::Wat))?; self.build32(K::CeYa, n, &ya(0))?; self.scan(8, n, b::Nc2, true, Out::P(b::YrowA))?; self.count_units()?; let r = self.ask(&[(b::Tot, 12 * SCANS), (b::YrowA, n + 1), (b::Row, n + 1)])?;
            if !std::mem::replace(&mut carried, true) { for (k, p, q, m) in [(K::CarryC, b::C, b::C2, 1), (K::CarryCref, b::Cref, b::Cref2, 1), (K::CarryHist, b::Hist, b::Hist2, 5)] { self.reserve(q, 16 * m * nx)?; self.build(k, nx, &[U(nx0 as u32), ws(m), M(b::From), M(p), M(b::U), M(q)])?; self.buf.swap(p as usize, q as usize); } core::flush(self.rt.queue().as_core()).map_err(ce)?; }
            self.stats.part("spheres: launches 3, pairs and orbitals", &mut tp); let v = r.get()?; self.stats.part("spheres: WAIT 3, sizes of pairs and H C", &mut tp);
            let ((p0, p), (o0, o)) = (tot(&v[0], 5, "pairs of groups")?, tot(&v[0], 6, "blocks of H C")?); let (a, c) = (self.sp_within(p0[0], o0[0], o[1], top), p[2].max(o[3])); let small = a > top || c > part; if small { log::info!("lmo_engine: {a} atoms within reach of a group, {c} partners, room for {top} and {part}: searched again"); } (self.top, self.part) = (a + a / 8, c + c / 8); if !small { break v; } };
        let (s, ya0, row) = (&v[0], &v[1], &v[2]); let ([no, ny, nh, _], [mo, my, ..]) = tot(s, 6, "blocks of H C")?; let nturn = tot(s, 4, "atoms that turn together: an atom has more than 15 bonds")?.0[0]; let ([wx, wy, wo, _], wide) = tot(s, 7, "words of the lookup tables")?; let wide = wide[0].max(wide[1]).max(wide[2]); if 8 * wide > LOCAL_BYTES { return bad(format!("lmo_resident: a row of the lookup tables spans {wide} words, local memory holds {}", LOCAL_BYTES / 8)); }
        let mya = tot(s, 8, "blocks of H C by atom")?.1[0]; let mut nu = tot(s, 9, "units of the residual")?.0[0]; log::debug!("lmo_resident: {nh} products of H C, {nw} pairs to watch, {nturn} pairs that turn");
        // outputs of the lists
        let nya: Vec<u32> = ya0.windows(2).map(|w| w[1] - w[0]).collect(); let split = self.order.refit(&nya)? > 0; self.stats.orders += split as usize; for (q, v) in [(b::Gord, self.order.gord.clone()), (b::Tg, self.order.tg.clone()), (b::Aord, self.order.aord.clone()), (b::Ta, self.order.ta.clone()), (b::Cat, self.order.cat.clone())] { self.post(q, v)?; } let nq = self.order.cat.len() / 4;
        if split { self.reserve(b::Nc3, nq)?; self.count_units()?; nu = tot(&self.ask(&[(b::Tot, 12 * SCANS)])?.get()?[0], 9, "units of the residual")?.0[0]; } // other clusters of atoms than the ones counted
        let mut rfirst = Vec::with_capacity(nq + 1); rfirst.push(0); let mut f = 0; for c in self.order.cat.chunks_exact(4) { f += c.iter().filter(|&&a| a != NONE).map(|&a| nya[a as usize]).sum::<u32>(); rfirst.push(f); } let mut job: Vec<u32> = Vec::with_capacity(4 * (ny / 32 + n)); let mut slot = 0; for i in 0..n { let k = row[i + 1] - row[i]; for s in (ya0[i]..ya0[i + 1]).step_by(32) { job.extend([i as u32, s, ya0[i + 1], slot]); slot += k; } } let jobs = job.len() / 4;
        let (np, nd) = ((no + g) / 2, (nb + n) / 2); for (c, v) in [(Cnt::Ny, ny), (Cnt::No, no), (Cnt::Nu, np), (Cnt::Job, jobs)] { self.cnt[c as usize] = v; }
        for (q, w) in [(b::Oblk, 2 * no), (b::Yblk, 2 * ny), (b::Mir, no), (b::Odiag, no), (b::Gdiag, g), (b::Ywork, 2 * ny), (b::Ncol, nturn), (b::Rkx, 2 * wx), (b::Rky, 2 * wy), (b::Rko, 2 * wo), (b::Odx, nx), (b::Ody, ny), (b::Odo, no), (b::Gst, 2 * (g + 1)), (b::Ast, 4 * (n + 1)), (b::OuF, 4 * no), (b::OuP, 4 * np), (b::OuX, 4 * nx), (b::OuU, 4 * ny), (b::OuD, 4 * nd), (b::Rstage, ny), (b::Unit, 2 * nu), (b::Rout, 16 * nu), (b::Slot, 16 * slot as usize)] { self.reserve(q, w)?; }
        let joins = &JOINS_NET; let mut off = vec![0usize]; for w in joins.iter().map(|j| match j.out { B::OuP => np, B::OuF => no, B::OuX => nx, B::OuU => ny, _ => nd }).chain([nu]) { off.push(off[off.len() - 1] + w); } let mut seg = vec![0usize]; for i in 0..9 { seg.push(seg[i] + (off[i + 1] - off[i]).div_ceil(PIECE)); }
        let cap = |i: usize| if i == 8 { WR / 16 } else { WF }; let pieces = |kt: &[u32; 9]| -> Vec<u32> { (0..9).flat_map(|i| (0..seg[i + 1] - seg[i]).map(move |k| (i, k))).flat_map(|(i, k)| { let o = off[i] + k * PIECE; [o as u32, if i == 5 { 0 } else { PIECE.min(off[i + 1] - o) as u32 }, cap(i) as u32, kt[i]] }).collect() }; // list 5 = H C by terms: rows of H are staged instead
        self.post(b::Rfirst, rfirst)?; self.post(b::Job, job)?; self.post(b::Pc, pieces(&self.kt))?; self.stats.h_by_list = false; self.stats.part("spheres: order, jobs and pieces on the host", &mut tp);
        self.build(K::RbTurn, n, &turn(1))?; self.build32(K::CeRows, g, &[b::Qat, b::Nup4, b::Upl, b::Ytl, b::Orow, b::Yrow, b::Oblk, b::Yblk].map(M))?; self.build(K::RbMir, no, &[b::Orow, b::Oblk, b::Mir, b::Odiag, b::Gdiag].map(M))?; self.build32(K::CeYa, n, &ya(1))?;
        for (k, r, q, p, h, o, d) in [(0, b::Xrow, b::Xblk, b::Pla, b::Hdx, b::Rkx, b::Odx), (1, b::Yrow, b::Yblk, b::Pla, b::Hdy, b::Rky, b::Ody), (2, b::Orow, b::Oblk, b::Plg, b::Hdo, b::Rko, b::Odo)] { self.build32(K::CeRank, g, &[U(k), M(b::Wat), M(r), M(q), M(p), M(h), M(o), M(d), L(wide), L(wide)])?; }
        self.build(K::CeOutGroups, g, &[b::Gord, b::Tg, b::Orow, b::Oblk, b::N4].map(M))?; self.scan(10, g, b::N4, false, Out::A2(b::Gst))?; self.build(K::CeOutAtoms, n, &[b::Aord, b::Ta, b::Arow, b::YrowA, b::Row, b::Col, b::N4].map(M))?; self.scan(11, n, b::N4, false, Out::A4(b::Ast))?;
        self.build(K::RbOutGroups, g, &[I(1), M(b::Gord), M(b::Tg), M(b::Orow), M(b::Oblk), M(b::Mir), M(b::Nog), M(b::Nc), M(b::Gst), M(b::OuF), M(b::OuP)])?; self.build(K::RbOutAtoms, n, &[I(1), I(1), M(b::Aord), M(b::Ta), M(b::Arow), M(b::Ablk), M(b::YrowA), M(b::Ywork), M(b::Row), M(b::Col), M(b::Hmir), M(b::Nc2), M(b::Ast), M(b::OuX), M(b::OuU), M(b::OuD), M(b::Rstage)])?;
        self.build(K::RbUnits, nq, &[I(1), M(b::Cat), M(b::Arow), M(b::Ablk), M(b::YrowA), M(b::Ywork), M(b::Nc3), M(b::Ust), M(b::Unit), M(b::Rout)])?;
        // masks and numbers of products, then the division among work-groups
        self.reserve(b::Num, off[9])?; self.reserve(b::First, off[9])?; self.reserve(b::Seg, 2 * seg[9])?; self.reserve(b::Pl, 2 * off[9])?; self.mk_rooms(mya, mya, mo, mprow, mx); self.ix_count(no, off[1], mx, my, 0)?; let twin = [(0, 1, b::OuP), (3, 4, b::OuX)]; // P and X have the products of F and U
        for i in [2, 4, 6, 7] { self.mk_make(i, true, off[i + 1] - off[i], off[i])?; } for (i, k, o) in twin { self.build(K::RbSame, off[i + 1] - off[i], &[ws(off[i]), ws(off[k]), M(o), M(b::Num)])?; } self.mk_make(8, true, nu, off[8])?;
        let mut again = false; let (mut v, total) = loop {
            if again { self.post(b::Pc, pieces(&self.kt))?; } self.build32(K::CePack, seg[9], &[M(b::Pc), ws(off[8]), M(b::Num), M(b::Unit), M(b::Seg), M(b::Pl)])?; let r = self.ask(&[(b::Seg, 2 * seg[9]), (b::Tot, 12 * SCANS)])?;
            if !again { self.build(K::ListSlots, 32 * jobs, &[b::Job, b::Ywork, b::Row, b::Col, b::Arow, b::Ablk, b::Slot].map(M))?; core::flush(self.rt.queue().as_core()).map_err(ce)?; } self.stats.part("spheres: launches 4, outputs and masks", &mut tp); let r = r.get()?; self.stash.clear(); // all uploads up to here were before this read in the queue
            self.stats.part("spheres: WAIT 4, division among work-groups", &mut tp);
            let (p, d) = (tot(&r[1], 10, "pairs of groups written once")?.0, tot(&r[1], 11, "atom pairs written once")?.0); if [p[0], p[1], d[0], d[1], d[2]] != [no, np, nx, ny, nd] { return bad(format!("lmo_resident: outputs (pairs, pairs once, blocks of C, of H C, atom pairs once) {:?}, expected {:?}", [p[0], p[1], d[0], d[1], d[2]], [no, np, nx, ny, nd])); }
            let v: Vec<[u32; 2]> = r[0].chunks_exact(2).map(|c| [c[0], c[1]]).collect(); self.ix_test(&v)?; let total: Vec<u64> = (0..9).map(|i| v[seg[i]..seg[i + 1]].iter().map(|e| e[1] as u64).sum()).collect(); if let Some(i) = total.iter().position(|&t| t >= u32::MAX as u64) { return bad(format!("lmo_resident: {} products in list {i} do not fit into 32-bit indices", total[i])); }
            let mut kt = self.kt; for i in 0..9 { if i != 5 { kt[i] = if i == 8 { KTR as u32 } else { self.cfg.index.chunk(total[i] as usize) }; } } if kt == self.kt { break (v, total); } if again { return bad(format!("lmo_resident: products per chunk {:?}, then {kt:?} for the same products {total:?}", self.kt)); } self.kt = kt; again = true;
        };
        let mut wgs = [0usize; 9]; for i in 0..9 { let (mut w, mut s) = (0u32, 0u32); for e in &mut v[seg[i]..seg[i + 1]] { let q = *e; *e = [w, s]; w += q[0]; s += q[1]; } wgs[i] = w as usize; } self.post(b::Segat, v.into_flattened())?; self.stats.terms = total.iter().map(|&t| t as usize).sum();
        for i in [1, 4, 0, 3, 2, 5, 6, 7, 8] { // F and U before P and X
            let (c, to, w) = if i == 8 { (Cnt::LR, [b::Rwg, b::Rit, b::Run], 4) } else { let j = &joins[i]; (j.c, [j.to[0], j.to[1], j.to[2]], 2) }; self.cnt[c as usize] = wgs[i]; if i == 5 { continue; } let m = off[i + 1] - off[i]; for (q, w) in [(to[0], w * wgs[i]), (to[1], 2 * cap(i) * wgs[i]), (to[2], 2 * m)] { self.reserve(q, w)?; }
            if i < 2 { self.ix_fill(i, m, off[i], seg[i], to)?; continue; } let same = twin.iter().find(|e| e.0 == i); if let Some(&(_, k, o)) = same { self.buf[joins[i].to[3] as usize] = self.buf[joins[k].to[3] as usize].clone(); self.build(K::RbSame, m, &[ws(off[i]), ws(off[k]), M(o), M(b::First)])?; } self.mk_fill(i, same.is_some(), m, off[i], seg[i], to)?; }
        core::flush(self.rt.queue().as_core()).map_err(ce)?; self.stats.part("spheres: launches 5, division", &mut tp); self.size_work()?; self.stats.part("spheres: arguments of all kernels", &mut tp);
        if self.guard.is_none() { self.guard = Some(Guard::default()); } // = lists and supports on the host are old; its lists are empty, `sp_moved` tests the ones on the device
        self.stats.rebuilds += 1; self.stats.ms_supports += t.elapsed().as_secs_f64() * 1e3; if let Some((l, s)) = before { let skips: Vec<bool> = (0..9).map(|i| i == 5).collect(); self.compare_lists(&l, &s, &total, &skips, &off)?; self.lists = l; self.sup = s; } Ok(())
    }
    /// Neighbours of all atoms counted; their sums are under way.
    fn count_near(&mut self, n: usize, far2: f32) -> Result<Late> {
        use {Ar::{B as M, F, I, L, U}, Bu as b}; let room = self.room; self.reserve(b::Cand, n * room)?; self.build32(K::CeFar, n, &[F(far2), U(room as u32), M(b::Grid), M(b::Cst), M(b::Xs), M(b::Ac), M(b::Nfar), M(b::Cand), L(room)])?; self.build(K::RbNear, n, &near(0, room))?;
        self.one256(K::CeScan8, &[U(n as u32), I(0), M(b::Nfar), M(b::Na), M(b::Scan8), M(b::At), M(b::Row2), M(b::Prow), M(b::Wrow), M(b::Fp), M(b::Gp)])?; self.ask(&[(b::Scan8, 20)])
    }
    /// Units of the residual counted for the present clusters of atoms.
    fn count_units(&mut self) -> Result<()> { let nq = self.order.cat.len() / 4; self.reserve(B::Ust, nq + 1)?; self.build(K::CeUnits, nq, &[B::Cat, B::Arow, B::Ablk, B::Nc3].map(Ar::B))?; self.scan(9, nq, B::Nc3, true, Out::P(B::Ust)) }
}
/// Arguments of rb_near, counting or writing.
fn near(fill: i32, room: usize) -> Vec<Ar> {
    use {Ar::{B as M, I, U}, Bu as b}; let d = if fill == 1 { [b::Col2, b::Hblk, b::Brow, b::Hdiag, b::Prs, b::Upr, b::Watch, b::Slack, b::Rpairs] } else { [b::Dummy; 9] };
    [vec![I(fill), M(b::Nfar), M(b::Cand), U(room as u32)], [b::Xd, b::Species, b::Cuts, b::Na, if fill == 1 { b::At } else { b::Dummy }].map(M).to_vec(), d.map(M).to_vec()].concat()
}
