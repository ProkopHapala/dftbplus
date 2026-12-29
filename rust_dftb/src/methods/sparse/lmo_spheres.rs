//! The sphere contract (`LmoConfig::support` = Spheres): which atoms a group of orbitals has and which groups form a pair follows from positions alone, in every rebuild. Kernels `omm_spheres.cl`, part of `lmo_engine.rs`. LABBOOK E82; the numeric choice of E46 - E81 stays the default.
//!
//! Sphere of a group: centre = mean of its home atoms, moving with them; radius = `fill` x distance of the farthest atom of the list that the cold start and `settle` left, fixed when the path starts. The cold start itself is numeric: there are no spheres before.
//! Atoms: everything inside the radius; a listed atom leaves only `fill_margin` beyond it. Pairs: two groups whose spheres (radius + margin) overlap. A gap up to `pair_reach` still counts (default 0). With rcut + skin no pair with a nonzero block of C^T S C or C^T H C is left out; with 0 pairs that touch only through H between the rims of two spheres are: the forces are the same within 5e-6 eV/Å (378 and 406 atoms, 60 geometries of 0.1 Å), with a quarter fewer pairs in stacks.
//! Next rebuild: when an atom that is not listed lies deeper than `fill_margin` inside a sphere (`sp_inside`), or a pair of atoms outside the neighbour lists comes within a cutoff (`sp_moved`); found on the device with every geometry and read with its forces. The answer comes one geometry late, so both also look at the geometry expected next, `look_ahead` x the last move further; if a geometry was nevertheless computed with lists that had become too short, it gets new lists and another electronic step (`stats.late`).

use super::cells::{Cells, Out};
use super::*;

/// Who decides on atoms and pairs in a rebuild on a path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Support { /** limits on energies, gains and overlaps */ Numeric, /** geometry alone */ Spheres }
impl Support { pub fn parse(s: &str) -> Option<Self> { Some(match s { "numeric" => Self::Numeric, "spheres" => Self::Spheres, _ => return None }) } }
// `look_ahead` = 1.5: 13 and 28 instead of 0 and 0 rebuilds in 61 geometries of 0.2 Å (378 and 406 atoms), 0.5: 0 and 0; no geometry was late with any of them

impl LmoConfig {
    /// All settings that belong to `Support::Spheres`.
    pub fn spheres(self) -> Self { Self { support: Support::Spheres, flow: Flow::Net, fill: 1.0, fill_margin: 0.5, all_pairs: true, near: 8.0, settle: 2, index: Index::Masks, ..self } }
    /// Settings that contradict the spheres. No setting is corrected silently.
    pub(super) fn test_spheres(&self) -> Result<()> {
        if let Some(d) = self.fragment { if self.support != Support::Spheres { return bad(format!("LmoEngine::new: fragment = {d} belongs to support = Spheres")); } if !(d >= 0.0 && d <= 4.0) { return bad(format!("LmoEngine::new: fragment: hydrogen bonds below {d} Å, expected 0 (covalent bonds only) to 4")); } }
        if self.waits && !self.masks() { return bad("LmoEngine::new: waits belongs to support = Spheres with index = Masks, every other rebuild waits anyway".into()); }
        if self.support == Support::Numeric { return if self.pair_reach.is_some() { bad(format!("LmoEngine::new: pair_reach = {:?} belongs to support = Spheres", self.pair_reach)) } else { Ok(()) }; }
        if !(self.look_ahead >= 0.0 && self.look_ahead.is_finite()) { return bad(format!("LmoEngine::new: look_ahead = {}", self.look_ahead)); } let d = Self::default(); let wrong: Vec<String> = [("flow must be Net", self.flow != Flow::Net), ("fill must be > 0", !(self.fill > 0.0)), ("fill_margin must be > 0", !(self.fill_margin > 0.0)), ("all_pairs must be set", !self.all_pairs), ("gain must be 0", self.gain != 0.0), ("members must be 1", self.members != 1), ("pair_tol is not used", self.pair_tol != d.pair_tol), ("fill_near is not possible", self.fill_near), ("fill_class is not possible", self.fill_class), ("report_drops reads weights that are not made", self.report_drops), ("confine is not possible", self.confine != 0.0),
            ("rebuilds must go through cells", !self.cell_rebuild || self.host_rebuild || self.host_lists), ("rebuild_stats needs the numeric route", self.rebuild_stats), ("index must be Terms or Masks", !matches!(self.index, Index::Terms | Index::Masks)), ("pair_reach must be between 0 and rcut + skin", self.pair_reach.is_some_and(|r| !(r >= 0.0 && r <= self.rcut + self.skin)))].into_iter().filter(|e| e.1).map(|e| e.0.to_string()).collect();
        if wrong.is_empty() { Ok(()) } else { bad(format!("LmoEngine::new: support = Spheres: {}", wrong.join("; "))) }
    }
}
pub(super) fn launches() -> Vec<(K, &'static str, Size, Vec<Ar>)> { let f = |k, n, w| (k, n, Size::Fixed(0, w), vec![]); vec![f(K::SpCentres, "sp_centres", 64), f(K::SpAtoms, "sp_atoms", 32), f(K::SpRows, "sp_rows", 32), f(K::SpColumns, "sp_columns", 32), f(K::SpPairs, "sp_pairs", 32), f(K::SpMoved, "sp_moved", 64), f(K::SpInside, "sp_inside", 32)] }

impl LmoEngine {
    /// The lists follow the spheres now (from the start of the path on).
    pub(super) fn geo(&self) -> bool { self.full && self.cfg.support == Support::Spheres }
    fn reach(&self) -> f64 { self.cfg.pair_reach.unwrap_or(0.0) }

    // ---- rebuild ----
    /// Centres, atoms of every group (counted, starts in Xrow2), boxes, long groups, blocks per atom (starts in Arow). `far` = cells from home from which a group is long.
    pub(super) fn sp_choose(&mut self, x: &[[f64; 3]], ce: &Cells, far: u32, nx0: usize) -> Result<()> {
        use {Ar::{B as M, F, I, L, U}, Bu as b}; let (n, g) = (self.n, self.c(Cnt::G)); if self.sroom == 0 { let y = self.supports()?; let m = (0..g).map(|i| y.row(i).len()).max().unwrap_or(0); self.sroom = m + m / 2 + 8; log::debug!("lmo_spheres: {nx0} blocks of C before the first rebuild, room for {} atoms in a sphere", self.sroom); } // once, before the path
        let lo: [f64; 3] = std::array::from_fn(|k| x.iter().map(|p| p[k]).fold(f64::INFINITY, f64::min)); let ext: [f64; 3] = std::array::from_fn(|k| x.iter().map(|p| p[k]).fold(f64::NEG_INFINITY, f64::max) - lo[k]); let mut ax = [0, 1, 2]; ax.sort_by(|&a, &b| ext[a].total_cmp(&ext[b])); // as Cells::new
        // before part c of E82, a write that waits for the launches before it: self.put(b::Org, &[lo[ax[0]], lo[ax[1]], lo[ax[2]], ce.width, ax[0] as f64, ax[1] as f64, ax[2] as f64, far as f64])?; let (room, m) = (self.sroom, self.cfg.fill_margin as f32); self.reserve(b::Stl, g * room)?; self.reserve(b::Ball, 8 * g)?;
        self.post_org([lo[ax[0]], lo[ax[1]], lo[ax[2]], ce.width, ax[0] as f64, ax[1] as f64, ax[2] as f64, far as f64])?; let (room, m) = (self.sroom, self.cfg.fill_margin as f32); self.reserve(b::Stl, g * room)?; self.reserve(b::Ball, 8 * g)?;
        self.build(K::SpCentres, g, &[b::HomeR, b::HomeC, b::Xd, b::Rad, b::Ball].map(M))?;
        // before E84 without the last three: self.build32(K::SpAtoms, g, &[F(m), U(room as u32), M(b::Org), M(b::Grid), M(b::Cst), M(b::Xs), M(b::Xd), M(b::Ball), M(b::Xrow), M(b::Xblk), M(b::HomeR), M(b::HomeC), M(b::Ac), M(b::Stl), M(b::N4), M(b::Nlg), M(b::Gbox), L(room)])?;
        self.build32(K::SpAtoms, g, &[F(m), U(room as u32), M(b::Org), M(b::Grid), M(b::Cst), M(b::Xs), M(b::Xd), M(b::Ball), M(b::Xrow), M(b::Xblk), M(b::HomeR), M(b::HomeC), M(b::Ac), M(b::Stl), M(b::N4), M(b::Nlg), M(b::Gbox), L(room), M(b::Mol), M(b::Frow), M(b::Fcol)])?;
        self.scan(0, g, b::N4, false, Out::P(b::Xrow2))?; self.scan(3, g, b::Nlg, true, Out::P(b::Lg0))?; self.build(K::CeLong, g, &[b::Nlg, b::Lg0, b::Lg].map(M))?; self.build32(K::SpColumns, n, &self.sp_columns(0))?; self.scan(1, n, b::Nc2, true, Out::P(b::Arow))
    }
    fn sp_columns(&self, fill: i32) -> Vec<Ar> { use {Ar::{B as M, F, I, U}, Bu as b}; vec![I(fill), F(self.cfg.fill_margin as f32), U(self.sroom as u32), M(b::Grid), M(b::Gst0), M(b::Gin), M(b::Lg), M(b::Ac), M(b::Gbox), M(b::Tot), M(b::Xd), M(b::Ball), M(b::Xrow2), M(b::Stl), M(if fill == 1 { b::Dummy } else { b::Nc2 }), M(if fill == 1 { b::Arow } else { b::Dummy }), M(if fill == 1 { b::Ablk } else { b::Dummy })] }
    /// Blocks of C, now that their number `nx` and the largest number of atoms `most` are known.
    pub(super) fn sp_blocks(&mut self, x: &[[f64; 3]], ce: &Cells, far: u32, nx: usize, most: usize) -> Result<()> {
        use {Ar::{B as M, U}, Bu as b}; if most > self.sroom { log::info!("lmo_engine: spheres: {most} atoms in a sphere, room for {}: searched again", self.sroom); self.sroom = most + most / 4; self.sp_choose(x, ce, far, nx)?; } // the counts were right, only the table was too narrow
        let (n, g) = (self.n, self.c(Cnt::G)); for (q, w) in [(b::Xblk2, 2 * nx), (b::From, nx), (b::Xp, 2 * nx), (b::Ablk, 2 * nx)] { self.reserve(q, w)?; }
        self.build32(K::SpRows, g, &[U(self.sroom as u32), M(b::Xrow2), M(b::Stl), M(b::Xrow), M(b::Xblk), M(b::Ac), M(b::Xblk2), M(b::From), M(b::Xp)])?; let a = self.sp_columns(1); self.build32(K::SpColumns, n, &a)
    }
    /// Partners j >= g of every group, in place of ce_pairs.
    pub(super) fn sp_pairs(&mut self, g: usize, part: usize) -> Result<()> {
        use {Ar::{B as M, F, L, U}, Bu as b}; let a = [F(self.cfg.fill_margin as f32), F(self.reach() as f32), U(part as u32), M(b::Grid), M(b::Gst0), M(b::Gin), M(b::Lg), M(b::Gbox), M(b::Tot), M(b::Qat), M(b::Ball), M(b::Upl), M(b::Nup4), L(part)]; self.build32(K::SpPairs, g, &a)
    }
    /// Atoms within reach of a group: ce_close leaves out a group with more than `top`, so the pairs of its count (sum `closed`) do not match those of sp_pairs (`up`, once each). Then more than `top` is returned.
    pub(super) fn sp_within(&self, up: usize, closed: usize, most: usize, top: usize) -> usize { if closed == 2 * up - self.c(Cnt::G) { most } else { top + top / 2 } }

    /// Fragments of `fragment` = Some(d): atoms joined by covalent bonds (closer than 1.25 x the sum of the radii, the rule of `lewis_orbitals`) or by hydrogen bonds (H closer than d to N or O). Numbered by their first atom. Made once at the start of the path and kept: a hydrogen bond that opens later changes nothing, molecules that come together later do not join.
    pub(super) fn sp_fragments(&self, x: &[[f64; 3]], d: f64) -> Result<(Vec<u32>, u32)> {
        let par = ELEMS.iter().map(|e| Ok(super::super::omm_local::lewis_params(e)?.0)).collect::<Result<Vec<f64>>>()?; let far = par.iter().fold(d, |m, r| m.max(2.5 * r)); let ce = Cells::new(x, far, 4 * self.n + 64)?; let k = ce.steps(far) as usize; let mut mol = vec![u32::MAX; self.n]; let (mut nm, mut hyd, mut size) = (0usize, 0usize, vec![]);
        for i in 0..self.n { if mol[i] != u32::MAX { continue; } let mut s = vec![i]; let mut m = 0; mol[i] = nm as u32;
            while let Some(j) = s.pop() { m += 1; let c = ce.at[j]; let r = |a: usize| (c[a] as usize).saturating_sub(k)..=(c[a] as usize + k).min(ce.dim[a] - 1);
                for a in r(0) { for b in r(1) { for e in r(2) { let q = (a * ce.dim[1] + b) * ce.dim[2] + e; for &o in &ce.order[ce.start[q] as usize..ce.start[q + 1] as usize] { let o = o as usize; if o == j { continue; } let u = (0..3).map(|k| (x[o][k] - x[j][k]).powi(2)).sum::<f64>().sqrt();
                    let (p, q) = (self.sp[j], self.sp[o]); let bond = u < 1.25 * (par[p] + par[q]); let bridge = !bond && u < d && ((p == 0 && q >= 2) || (q == 0 && p >= 2)); /* ELEMS = H, C, N, O */ hyd += (bridge && j < o) as usize; if (bond || bridge) && mol[o] == u32::MAX { mol[o] = nm as u32; s.push(o); } } } } } }
            size.push(m); nm += 1; }
        size.sort_unstable(); let mut kinds: Vec<(usize, usize)> = vec![]; for m in size { match kinds.last_mut() { Some(q) if q.0 == m => q.1 += 1, _ => kinds.push((m, 1)) } } let many = self.homes.iter().filter(|h| h.iter().any(|&a| mol[a as usize] != mol[h[0] as usize])).count();
        log::info!("lmo_engine: spheres: fragments: covalent bonds and hydrogen bonds below {d} Å: {nm} fragments, (atoms, how many) {:?}{}; {hyd} pairs H - N, O below {d} Å that are not covalent; {many} of {} groups have home atoms in more than one fragment", &kinds[..kinds.len().min(12)], if kinds.len() > 12 { " ..." } else { "" }, self.homes.len()); Ok((mol, nm as u32))
    }
    /// Fragments of the home atoms of every group.
    pub(super) fn sp_owners(&self, mol: &[u32]) -> Vec<Vec<u32>> { self.homes.iter().map(|h| { let mut v: Vec<u32> = h.iter().map(|&a| mol[a as usize]).collect(); v.sort_unstable(); v.dedup(); v }).collect() }

    // ---- when to rebuild ----
    /// Launch of the test for the present geometry; its answer is read with the forces.
    pub(super) fn sp_watch(&mut self) -> Result<()> {
        if !self.geo() { return Ok(()); } use {Ar::{B as M, F, U}, Bu as b}; let (n, g) = (self.n, self.c(Cnt::G)); self.h_moved.resize(8 * n.div_ceil(64), 0.0); self.reserve(b::Moved, 8 * n.div_ceil(64))?;
        self.build(K::SpMoved, n, &[U(g as u32), F(self.cfg.look_ahead), M(b::Xyz), M(b::Xold), M(b::Xd), M(b::Wrow), M(b::Watch), M(b::Slack), M(b::Cuts), M(b::HomeR), M(b::HomeC), M(b::Moved)])?;
        // before E84 without the last three: self.h_lacks.resize(g, 0); self.reserve(b::Lacks, g)?; self.build32(K::SpInside, g, &[F(self.cfg.fill_margin as f32), F(self.cfg.look_ahead), M(b::Grid), M(b::Cst), M(b::Xs), M(b::Xyz), M(b::Xold), M(b::Ball), M(b::HomeR), M(b::HomeC), M(b::Gbox), M(b::Xrow), M(b::Xblk), M(b::Lacks)])
        self.h_lacks.resize(g, 0); self.reserve(b::Lacks, g)?; self.build32(K::SpInside, g, &[F(self.cfg.fill_margin as f32), F(self.cfg.look_ahead), M(b::Grid), M(b::Cst), M(b::Xs), M(b::Xyz), M(b::Xold), M(b::Ball), M(b::HomeR), M(b::HomeC), M(b::Gbox), M(b::Xrow), M(b::Xblk), M(b::Lacks), M(b::Mol), M(b::Frow), M(b::Fcol)])
    }
    /// The answer: `due` = new lists before the next geometry, `late` = this one was computed with lists that no longer hold everything.
    pub(super) fn sp_moved(&mut self) {
        let mut m = [0f32; 8]; for c in self.h_moved.chunks_exact(8) { for k in 0..8 { m[k] = m[k].max(c[k]); } } let far = 2.0 * self.cfg.fill_margin as f32; let lack = |bit: u32| self.h_lacks.iter().filter(|&&f| f & bit != 0).count(); let (now, next) = (lack(1), lack(2)); // beyond `far` sp_inside might not have looked at every atom
        self.late = m[4] > 0.0 || now > 0 || m[0] + m[2] > far || (self.cfg.late_at > 0 && self.stats.geometries == self.cfg.late_at && self.stats.late == 0); self.due = self.late || m[5] > 0.0 || next > 0 || m[1] + m[3] > far; self.stats.moved = (m[0], m[2]);
        if self.due { log::info!("lmo_engine: spheres: new lists after geometry {}: moved since the last rebuild: atoms {:.3} Å, centres {:.3} Å, at the expected next geometry {:.3} and {:.3}; pairs of atoms missing now {}, next {}; spheres with a missing atom now {now}, next {next}", self.stats.geometries, m[0], m[2], m[1], m[3], m[4] > 0.0, m[5] > 0.0); }
    }
    /// New lists for a geometry that is already there, and the matrices on them; `step` follows.
    pub(super) fn sp_again(&mut self, x: &[[f64; 3]]) -> Result<()> { self.stats.late += 1; self.due = false; self.late = false; self.rebuild_at(x)?; self.launch(K::NAssemble, &[])?; self.fresh_geometry = true; self.h_ready = false; self.it = 0; self.good = true; Ok(()) }

    // ---- diagnostics ----
    /// The contract by the plain definition, all groups x all atoms and all pairs of groups on the host in f64: what a rebuild at `x` has to make out of the present lists. `compare_lists` compares it with the device, number by number. Part of `check_lists`, slow.
    pub(super) fn sphere_lists(&mut self, x: &[[f64; 3]]) -> Result<(AtomLists, Supports)> {
        let old = self.supports()?; let l = AtomLists::new(&self.sp, x, self.cfg.rcut, &self.rrep, self.cfg.skin, self.cfg.threads)?; let (m, reach) = (self.cfg.fill_margin as f32, self.reach() as f32); let d2 = |a: &[f64; 3], b: &[f64]| { let d: [f32; 3] = std::array::from_fn(|k| (a[k] - b[k]) as f32); d[0] * d[0] + d[1] * d[1] + d[2] * d[2] };
        let ball: Vec<[f64; 4]> = self.balls(x).iter().zip(&self.homes).map(|(b, h)| [b[0], b[1], b[2], h.iter().map(|&a| (0..3).map(|k| (x[a as usize][k] - b[k]).powi(2)).sum::<f64>().sqrt() + 1e-3).fold(b[3], f64::max)]).collect(); let ng = ball.len();
        // before E84: let rows = Rows::from_lists(&ball.iter().enumerate().map(|(g, b)| (0..self.n).filter(|&a| { let (u, r) = (d2(&x[a], &b[..3]), b[3] as f32); u <= r * r || (u <= (r + m).powi(2) && old.find(g, a).is_some()) }).map(|a| a as u32).collect()).collect::<Vec<Vec<u32>>>());
        let (mol, own) = &self.frags; let rows = Rows::from_lists(&ball.iter().enumerate().map(|(g, b)| (0..self.n).filter(|&a| own[g].is_empty() || own[g].contains(&mol[a])).filter(|&a| { let (u, r) = (d2(&x[a], &b[..3]), b[3] as f32); u <= r * r || (u <= (r + m).powi(2) && old.find(g, a).is_some()) }).map(|a| a as u32).collect()).collect::<Vec<Vec<u32>>>());
        let pairs = Rows::from_lists(&(0..ng).map(|g| (0..ng).filter(|&j| { let (g, j) = (g.min(j), g.max(j)); let (a, b) = (&ball[g], &ball[j]); g == j || d2(&[a[0], a[1], a[2]], &b[..3]) <= (a[3] as f32 + 2.0 * m + reach + b[3] as f32).powi(2) }).map(|j| j as u32).collect()).collect::<Vec<Vec<u32>>>());
        let (mut near, mut hit) = (vec![usize::MAX; self.n], vec![usize::MAX; self.n]); let y = Rows::from_lists(&(0..ng).map(|g| { let mut v = vec![]; for &a in rows.row(g) { for &d in l.h.row(a as usize) { near[d as usize] = g; } } for &j in pairs.row(g) { for &d in rows.row(j as usize) { let d = d as usize; if near[d] == g && hit[d] != g { hit[d] = g; v.push(d as u32); } } } v.sort_unstable(); v }).collect::<Vec<Vec<u32>>>());
        let touch = Rows::from_lists(&(0..ng).map(|g| { for &a in rows.row(g) { for &d in l.h.row(a as usize) { near[d as usize] = g + ng; } } pairs.row(g).iter().copied().filter(|&j| rows.row(j as usize).iter().any(|&d| near[d as usize] == g + ng)).collect::<Vec<u32>>() }).collect::<Vec<Vec<u32>>>());
        log::info!("lmo_engine: spheres: contract at the {} rebuild: {} atoms in {ng} spheres, {} pairs of groups (both orders), {} of them with atoms within reach of H", self.stats.rebuilds + 1, rows.col.len(), pairs.col.len(), touch.col.len());
        let mut s = Supports::index(rows, y, pairs, self.n, false); let mut turn = 0; for j in &mut s.job { j[3] = turn; turn += l.h.row(j[0] as usize).len() as u32; } Ok((l, s))
    }
}
