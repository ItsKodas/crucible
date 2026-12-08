//! Flexible materials: string, fabric and rubber. Their particles are tied together by links,
//! each a distance held by a position-based constraint (solved every substep), rather than
//! bonded into rigid bodies like ice or stone (see rigid.rs). How they are woven decides how
//! they behave:
//!   * String (`Weave::Chain`): each bit is tied to at most two others, so it forms strands
//!     that hang, swing and drape, and can be pulled tight.
//!   * Fabric (`Weave::Cloth`): every bit is tied to its neighbours along two of the three
//!     directions of the packing, so the weave can shear and fold but not stretch much: it
//!     drapes over things and tears under a hard pull.
//!   * Rubber (`Weave::Solid`): tied in all three directions with soft links, so it keeps its
//!     shape but squashes when hit and springs back, which is what makes it bounce.
//!   * Metal (`Weave::Solid` with `Plastic`): tied in all three directions with stiff links
//!     that give: strained past its yield a link takes on its new length, so metal dents and
//!     bends and keeps the shape; heat makes it softer and quicker to give. Stretched past how
//!     far the metal can be drawn out (its ductility), or with its two ends plainly apart, a link
//!     tears; torn ends still pressed against the same metal tie straight back on, so metal
//!     squashed hard flows like forged metal instead of crumbling, while metal pulled apart parts.
//!     Every link is solved together with the contacts, so metal can't be squeezed into itself:
//!     crushed, it bulges out at its weak points.
//! A flexible particle painted against any solid (a wall, a stone block, a plank) is tied to
//! it too, so ropes can hang from a wall or hold up a weight. Links snap when stretched past
//! the material's limit, and go when either end stops being what it was (burnt, melted).

use crate::sim::{DIAMETER, Material, World};
use glam::Vec2;

/// How a flexible material's particles are tied together.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Weave {
    Chain,
    Cloth,
    Solid,
}

/// A flexible material's links.
#[derive(Clone, Copy, Debug)]
pub struct Linkage {
    pub weave: Weave,
    /// Share of a link's stretch or squash put right per constraint pass (1: rigid as string,
    /// less: springy like rubber).
    pub stiffness: f32,
    /// A link snaps when stretched to this many times its length.
    pub snaps_at: f32,
    /// Putty (melted rubber): the share of the difference between a link's length and where
    /// it is held that it gives way to per substep, so the goo slumps and spreads slowly and
    /// keeps whatever shape it is pulled into. 0: it springs back.
    pub creep: f32,
    /// Metal: how its links give and tear (none: they spring back, and snap at `snaps_at`).
    pub plastic: Option<Plastic>,
}

/// How a metal's links give and tear.
#[derive(Clone, Copy, Debug)]
pub struct Plastic {
    /// A link strained (stretched or squashed) past this share of its length gives, taking on
    /// the new length (less when hot).
    pub yield_strain: f32,
    /// A link drawn out past this share beyond the length it was made at tears.
    pub ductility: f32,
}

/// A link between two particles, at rest `rest` apart (made `made` apart: metal's links change
/// length as it gives).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Link {
    pub a: u32,
    pub b: u32,
    pub rest: f32,
    pub made: f32,
}

impl Link {
    /// A new link, at rest `rest` apart.
    pub fn new(a: u32, b: u32, rest: f32) -> Self {
        Self { a, b, rest, made: rest }
    }
}

/// Metal welds to metal it slams into faster than this (units/s: about what a drop of 35
/// units reaches), across gaps up to `WELD_REACH` diameters (so the weld has some depth), and
/// to metal it touches (`WELD_TOUCH`) once both are this share of the way to melting (white
/// hot iron: forge welding).
const WELD_SPEED: f32 = 130.0;
const WELD_REACH: f32 = 1.45;
const WELD_TOUCH: f32 = 1.05;
const FORGE: f32 = 0.7;

/// Below this many metal links a substep, they are solved on one thread (see
/// `solve_metal_links`).
const METAL_SPREAD: usize = 4000;

/// The threads metal is solved on: a few (each colour of each pass is little work, and the
/// more threads, the longer they wait on each other).
fn metal_pool() -> &'static rayon::ThreadPool {
    static POOL: std::sync::OnceLock<rayon::ThreadPool> = std::sync::OnceLock::new();
    POOL.get_or_init(|| {
        let n = (rayon::current_num_threads() / 2).clamp(1, 8);
        rayon::ThreadPoolBuilder::new().num_threads(n).thread_name(|i| format!("metal-{i}")).build().expect("metal threads")
    })
}

/// A barrier for threads that are all running at once (see `solve_metal_links`): each waits,
/// spinning, until all have arrived. What each wrote before it is seen by all after it.
struct SpinBarrier {
    arrived: std::sync::atomic::AtomicUsize,
    round: std::sync::atomic::AtomicUsize,
    n: usize,
}

impl SpinBarrier {
    fn new(n: usize) -> Self {
        Self { arrived: Default::default(), round: Default::default(), n }
    }

    fn wait(&self) {
        use std::sync::atomic::Ordering::*;
        let round = self.round.load(Acquire);
        if self.arrived.fetch_add(1, AcqRel) + 1 == self.n {
            self.arrived.store(0, Relaxed);
            self.round.fetch_add(1, Release);
        } else {
            // Spinning a little, then letting the others have the core (one of them may be
            // waiting for it).
            let mut spins = 0u32;
            while self.round.load(Acquire) == round {
                if spins < 256 {
                    spins += 1;
                    std::hint::spin_loop();
                } else {
                    std::thread::yield_now();
                }
            }
        }
    }
}

/// A metal link as `solve_metal_links` works on it: packed with what solving it needs.
#[derive(Clone, Copy, Default)]
struct Tie {
    /// Which link it is.
    k: u32,
    a: u32,
    b: u32,
    rest: f32,
    made: f32,
    /// The ends' inverse masses.
    wa: f32,
    wb: f32,
    /// How hard it pulls back to its length (its stiffness and strength over both ends' mass).
    pull: f32,
    /// The strain past which it gives (less when hot).
    give: f32,
    ductility: f32,
}

/// Particles of the same flexible material this close (as a multiple of the diameter) are
/// tied when painted, and a flexible particle is tied to something else (a wall, a weight)
/// within the longer `ANCHOR_RANGE` (so a rope ends a little short of what it should hang
/// from, and still ties on).
const TIE_RANGE: f32 = 1.2;
const ANCHOR_RANGE: f32 = 1.8;
/// How far (world units per substep) a rope may draw a hanging piece back towards its length
/// beyond stopping it moving away (see `hang_from_anchors`).
const CATCH_UP: f32 = 0.004;
/// Constraint passes over the links per substep, alternately forwards and backwards (string
/// and fabric hang from walls and hold weights, so they need several to stay taut).
const PASSES: usize = 6;
/// Passes over metal's links each substep (in parallel, see `solve_metal_links`), and the size of
/// the cells they are shared out by (world units; coloured 3 by 3, cells of a colour are two
/// cells apart, more than twice as far as a metal link can reach before it tears).
const METAL_PASSES: usize = 30;
const METAL_CELL: f32 = 4.0;
/// A springy link material (rubber) starts softening at `SOFT_FROM` deg C, falling away
/// steeply (as the square of how far it is to melting) to `SOFTEST` of its stiffness just
/// below its melting point. (The links get several passes a substep, so only a steep fall
/// makes it feel much softer.)
const SOFT_FROM: f32 = 40.0;
const SOFTEST: f32 = 0.03;
/// Metal: how much of its stiffness and yield it keeps at its hottest (just below melting).
const METAL_HOTTEST: f32 = 0.35;
/// Metal links whose ends are this much (diameters) further apart than their length have torn
/// apart, and torn metal ties back on to the same metal within `REJOIN_RANGE`.
const METAL_GAP: f32 = 0.6;
/// Metal ties to the same metal this far round each particle (diameters): its neighbours and
/// the ring beyond, so it is stiff to bend as well as to stretch.
const METAL_REACH: f32 = 2.2;
const REJOIN_RANGE: f32 = 1.0;
/// A gap opening in metal (as in a crush) doesn't tear a link if either end would be left with
/// this few links or fewer (so crushed metal doesn't crumble into grains), unless its ends are
/// `METAL_GAP_WIDE` (diameters) further apart than its length: then it has plainly parted.
const KEEP_LINKS: u8 = 3;
const METAL_GAP_WIDE: f32 = 2.0;
/// Contact push (world units a substep, summed round a particle) past which metal counts as
/// squeezed: drawn out, it flows on instead of tearing.
const SQUEEZED: f32 = 0.01;
/// A squashed metal link never gets shorter than this (diameters): about as close as contact
/// lets its two particles sit.
const METAL_SHORTEST: f32 = 0.95;

/// How much of its cold strength a metal keeps at `temp`: all of it when cold, falling towards
/// its melting point.
/// How strong metal `m` is at `temp`, against cold (1).
pub(crate) fn metal_strength(m: Material, temp: f32) -> f32 {
    metal_strength_at(m, temp)
}

/// How much of its stiffness a link of `kind` keeps with its end of `m` at `temp`: rubber
/// softens as it warms towards melting; everything else keeps all of it.
pub(crate) fn link_warmth(kind: Linkage, m: Material, temp: f32) -> f32 {
    let melt = m.props().melt.map_or(f32::INFINITY, |p| p.at);
    if kind.weave != Weave::Solid || kind.plastic.is_some() || !melt.is_finite() {
        return 1.0;
    }
    let x = ((temp - SOFT_FROM) / (melt - SOFT_FROM)).clamp(0.0, 1.0);
    ((1.0 - x) * (1.0 - x)).max(SOFTEST)
}

fn metal_strength_at(m: Material, temp: f32) -> f32 {
    let melt = m.props().melt.map_or(1500.0, |p| p.at);
    let x = ((temp - 20.0) / (melt - 20.0)).clamp(0.0, 1.0);
    ((1.0 - x) * (1.0 - x)).max(METAL_HOTTEST)
}

/// Whether a particle of `m` can be the other end of a link (anything solid, but not a liquid
/// or a gas).
fn holds(m: Material) -> bool {
    !m.is_fluid() && !m.is_gas()
}

impl World {
    /// Tie the freshly added particles of flexible materials (from `first` on) to each other and
    /// to the solids they touch, by their materials' weaves.
    pub fn link_new(&mut self, first: usize) {
        let these: Vec<usize> = (first..self.len()).collect();
        self.link_these(&these);
    }

    /// Tie each of `these` (where it is a link material) to its neighbours, as `link_new` does
    /// for new particles: for melted rubber setting again, say.
    pub(crate) fn link_these(&mut self, these: &[usize]) {
        let n = self.len();
        if these.iter().all(|&i| self.mat[i].props().link.is_none()) {
            return;
        }
        let sp = self.space();
        self.grid.build(&self.pos);
        self.grid_valid = true;
        let mut count = vec![0u8; n];
        for l in &self.links {
            count[l.a as usize] = count[l.a as usize].saturating_add(1);
            count[l.b as usize] = count[l.b as usize].saturating_add(1);
        }
        let mut tied: std::collections::HashSet<(u32, u32)> = self.links.iter().map(|l| (l.a.min(l.b), l.a.max(l.b))).collect();
        let (r2, anchor2) = ((TIE_RANGE * DIAMETER).powi(2), (ANCHOR_RANGE * DIAMETER).powi(2));
        for &i in these {
            let Some(kind) = self.mat[i].props().link else { continue };
            let mut near: Vec<(f32, usize)> = Vec::new();
            // (Metal ties only to the same metal: painted against a wall, it doesn't stick to it.)
            let metal = kind.plastic.is_some();
            // (Metal ties to its next ring of neighbours too, which makes it stiff to bend.)
            let own = if metal { (METAL_REACH * DIAMETER).powi(2) } else { r2 };
            self.grid.for_each_near(self.pos[i], |j| {
                if j == i || j >= n {
                    return;
                }
                let d2 = sp.d(self.pos[j] - self.pos[i]).length_squared();
                let reach = if self.mat[j] == self.mat[i] { own } else { anchor2 };
                if d2 < reach && (self.mat[j] == self.mat[i] || (!metal && holds(self.mat[j]))) {
                    near.push((d2, j));
                }
            });
            near.sort_by(|a, b| a.0.total_cmp(&b.0));
            for (_, j) in near {
                let key = (i.min(j) as u32, i.max(j) as u32);
                if tied.contains(&key) {
                    continue;
                }
                let same = self.mat[j] == self.mat[i];
                let d = sp.d(self.pos[j] - self.pos[i]);
                let ok = match kind.weave {
                    // A strand: at most two ties each.
                    Weave::Chain => count[i] < 2 && (!same || count[j] < 2),
                    // Along the rows of the packing and one diagonal, not the other.
                    Weave::Cloth => {
                        let a = d.y.atan2(d.x).to_degrees().rem_euclid(180.0);
                        !same || a < 15.0 || a > 165.0 || (a - 60.0).abs() < 15.0
                    }
                    Weave::Solid => true,
                };
                if !ok {
                    continue;
                }
                tied.insert(key);
                count[i] = count[i].saturating_add(1);
                count[j] = count[j].saturating_add(1);
                // (Never shorter than the particles' own width: contacts push them that far
                // apart at once, which would read as a stretch and snap the link.)
                let rest = d.length().max(DIAMETER);
                self.links.push(Link::new(i as u32, j as u32, rest));
            }
        }
    }

    /// Hold every link at its length (a few Gauss-Seidel passes, each pair moved by inverse
    /// mass), and snap those pulled past their limit. A link tied to a solid piece (a stone
    /// weight, a plank) moves the whole piece, as heavy as the whole piece is: pulling on one
    /// of its particles alone, the piece's shape put it straight back, so a string couldn't hold
    /// a weight up.
    pub(crate) fn solve_links(&mut self) {
        if self.links.is_empty() {
            return;
        }
        let sp = self.space();
        let mut snapped = false;
        let mut torn_metal = Vec::new();
        let n_links = self.links.len();
        // (Metal's links are solved apart, in parallel: `solve_metal_links`.)
        let is_metal = |k: usize| self.mat[self.links[k].a as usize].props().link.is_some_and(|l| l.plastic.is_some());
        let others: Vec<usize> = (0..n_links).filter(|&k| !is_metal(k)).collect();
        let has_metal = others.len() < n_links;
        let tp = std::time::Instant::now();
        for pass in 0..PASSES {
            let count = others.len();
            for step in 0..count {
                let k = others[if pass % 2 == 0 { step } else { count - 1 - step }];
                let Link { a, b, rest, made, .. } = self.links[k];
                let (a, b) = (a as usize, b as usize);
                let (ma, mb) = (self.mat[a], self.mat[b]);
                let kind = ma.props().link.or(mb.props().link);
                let Some(kind) = kind else { continue };
                // A particle of a solid piece carries the whole piece's mass.
                let piece = |i: usize| {
                    let body = self.bodies.body_of.get(i).copied().unwrap_or(u32::MAX);
                    if body == u32::MAX {
                        None
                    } else {
                        let (s, e) = self.bodies.ranges[body as usize];
                        Some((s as usize, e as usize))
                    }
                };
                let (pa, pb) = (piece(a), piece(b));
                let size = |p: Option<(usize, usize)>| p.map_or(1.0, |(s, e)| (e - s) as f32);
                let (wa, wb) = (ma.props().inv_mass / size(pa), mb.props().inv_mass / size(pb));
                if wa + wb == 0.0 {
                    continue;
                }
                let d = sp.d(self.pos[b] - self.pos[a]);
                let len = d.length();
                if len < 1e-6 {
                    continue;
                }
                let _ = made;
                if pass == 0 && len > rest * kind.snaps_at {
                    self.links[k].rest = -1.0;
                    snapped = true;
                    continue;
                }
                // Putty gives way to where it is held (never shorter than particles touch).
                let rest = if pass == 0 && kind.creep > 0.0 && rest > 0.0 {
                    let r = (rest + (len - rest) * kind.creep).max(0.9 * DIAMETER);
                    self.links[k].rest = r;
                    r
                } else {
                    rest
                };
                // String and fabric only hold against stretching: slack, a rope doesn't push.
                // (Rubber pushes back too: that is its spring.)
                if rest < 0.0 || (len < rest && kind.weave != Weave::Solid) {
                    continue;
                }
                // Rubber softens as it warms towards melting.
                let warm = |m: Material, t: f32| {
                    let melt = m.props().melt.map_or(f32::INFINITY, |p| p.at);
                    if kind.weave != Weave::Solid || !melt.is_finite() {
                        return 1.0;
                    }
                    let x = ((t - SOFT_FROM) / (melt - SOFT_FROM)).clamp(0.0, 1.0);
                    ((1.0 - x) * (1.0 - x)).max(SOFTEST)
                };
                let k = kind.stiffness * warm(ma, self.temp[a]).min(warm(mb, self.temp[b]));
                let fix = d / len * ((len - rest) * k / (wa + wb));
                for (end, piece, w, sign) in [(a, pa, wa, 1.0f32), (b, pb, wb, -1.0)] {
                    match piece {
                        Some((s, e)) => {
                            for m in s..e {
                                let i = self.bodies.members[m] as usize;
                                self.pos[i] += fix * (w * sign);
                            }
                        }
                        None => self.pos[end] += fix * (w * sign),
                    }
                }
            }
        }
        self.stats.prof[20] += tp.elapsed().as_secs_f32() * 1000.0;
        let tp = std::time::Instant::now();
        let (mut piece, mut squeeze) = (Vec::new(), Vec::new());
        if has_metal {
            torn_metal = self.solve_metal_links();
            snapped |= !torn_metal.is_empty();
            // Only if something tore: which piece each metal particle was in before it did
            // (torn bits only join back to their own piece; the links torn are still listed,
            // marked, until below), and how hard each is squeezed.
            if !torn_metal.is_empty() {
                let tq = std::time::Instant::now();
                piece = self.metal_pieces();
                squeeze = self.squeeze();
                self.stats.prof[23] += tq.elapsed().as_secs_f32() * 1000.0;
            }
        }
        if snapped {
            let gone: Vec<(usize, usize)> = self.links.iter().filter(|l| l.rest < 0.0).map(|l| (l.a as usize, l.b as usize)).collect();
            for (a, b) in gone {
                self.snapped(a, b);
            }
            self.links.retain(|l| l.rest >= 0.0);
        }
        // Torn metal still pressed against the same metal ties straight back on (it flows).
        if !torn_metal.is_empty() {
            self.rejoin_metal(&torn_metal, &piece, &squeeze);
        }
        self.stats.prof[21] += tp.elapsed().as_secs_f32() * 1000.0;
        let tp = std::time::Instant::now();
        self.hang_from_anchors();
        self.stats.prof[22] += tp.elapsed().as_secs_f32() * 1000.0;
    }

    /// Metal's links: `METAL_PASSES` passes a substep (metal is stiff, and a long beam needs its
    /// corrections carried right along it), solved in parallel. Each link belongs to the cell
    /// (`METAL_CELL` square) its first end is in; cells are coloured 3 by 3, so cells of a
    /// colour are far enough apart that no two of their links share a particle (a metal link
    /// never reaches far: it tears first), and each colour's cells run at once. In a looped
    /// world whose cells don't divide by three, the cells along the join go last, one by one.
    /// Gives past the yield, and tears (returns the ends of the links torn).
    fn solve_metal_links(&mut self) -> Vec<usize> {
        use rayon::prelude::*;
        let sp = self.space();
        let wrap = self.params.edges == crate::sim::Edges::Loop;
        let (ncx, ncy) = ((self.width / METAL_CELL).ceil().max(1.0) as usize, (self.height / METAL_CELL).ceil().max(1.0) as usize);
        // The cell each metal link belongs to (`seam`: the looped join's, solved last).
        let seam = ncx * ncy;
        let (mat, temp, pos) = (&self.mat, &self.temp, &self.pos);
        let fixed = &self.fixed;
        let cell_of = |l: &Link| -> Option<usize> {
            let kind = mat[l.a as usize].props().link?;
            kind.plastic?;
            // (A sleeping piece's links aren't solved: see sleep.rs.)
            if l.rest < 0.0 || (!fixed.is_empty() && fixed[l.a as usize]) {
                return None;
            }
            let p = pos[l.a as usize];
            let cx = ((p.x / METAL_CELL).floor() as isize).clamp(0, ncx as isize - 1) as usize;
            let cy = ((p.y / METAL_CELL).floor() as isize).clamp(0, ncy as isize - 1) as usize;
            // (Looped: cells by the join whose colours don't carry on across it go last.)
            let by_join = wrap && ((ncx % 3 != 0 && (cx >= ncx - 3 || cx < 3)) || (ncy % 3 != 0 && (cy >= ncy - 3 || cy < 3)));
            Some(if by_join { seam } else { cy * ncx + cx })
        };
        let tq = std::time::Instant::now();
        let cell: Vec<Option<usize>> = self.links.par_iter().with_min_len(4096).map(cell_of).collect();
        // The metal links, packed cell by cell (a counting sort), with what solving them needs.
        let mut start = vec![0u32; seam + 2];
        for c in cell.iter().flatten() {
            start[c + 1] += 1;
        }
        for c in 0..=seam {
            start[c + 1] += start[c];
        }
        let mut fill = start.clone();
        let mut ties = vec![Tie::default(); start[seam + 1] as usize];
        for (k, c) in cell.iter().enumerate() {
            let Some(c) = *c else { continue };
            let l = self.links[k];
            let (a, b) = (l.a as usize, l.b as usize);
            let kind = mat[a].props().link.unwrap();
            let plastic = kind.plastic.unwrap();
            let soft = metal_strength_at(mat[a], 0.5 * (temp[a] + temp[b]));
            let (wa, wb) = (mat[a].props().inv_mass, mat[b].props().inv_mass);
            ties[fill[c] as usize] = Tie {
                k: k as u32,
                a: l.a,
                b: l.b,
                rest: l.rest,
                made: l.made,
                wa,
                wb,
                pull: if wa + wb > 0.0 { kind.stiffness * soft / (wa + wb) } else { 0.0 },
                give: plastic.yield_strain * soft,
                ductility: plastic.ductility,
            };
            fill[c] += 1;
        }
        let colours: Vec<Vec<usize>> = (0..9)
            .map(|k| (0..seam).filter(|&i| (i % ncx) % 3 == k % 3 && (i / ncx) % 3 == k / 3 && start[i + 1] > start[i]).collect())
            .collect();
        // Links at each particle (so a tear never strips a particle bare).
        let mut count = vec![0u8; self.pos.len()];
        for l in &self.links {
            if l.rest >= 0.0 {
                count[l.a as usize] = count[l.a as usize].saturating_add(1);
                count[l.b as usize] = count[l.b as usize].saturating_add(1);
            }
        }
        // The passes run on the metal's own particles, copied out and packed together in the
        // order their links come (so they sit together in the cache, rather than scattered
        // through every other particle), then copied back: the same work, done faster.
        let mut local = vec![u32::MAX; self.pos.len()];
        let mut global: Vec<u32> = Vec::new();
        for t in ties.iter_mut() {
            for end in [&mut t.a, &mut t.b] {
                let g = *end as usize;
                if local[g] == u32::MAX {
                    local[g] = global.len() as u32;
                    global.push(g as u32);
                }
                *end = local[g];
            }
        }
        let mut count: Vec<u8> = global.iter().map(|&g| count[g as usize]).collect();
        let mut metal_pos: Vec<Vec2> = global.iter().map(|&g| self.pos[g as usize]).collect();
        self.stats.prof[24] += tq.elapsed().as_secs_f32() * 1000.0;
        let tq = std::time::Instant::now();
        let count = crate::sim::SharedSlice::new(&mut count);
        let pos = crate::sim::SharedSlice::new(&mut metal_pos);
        let shared = crate::sim::SharedSlice::new(&mut ties);
        // One link: give, tear (on the first pass) and hold.
        // SAFETY: links of different cells of one colour share no particle (see above), and
        // each link is in one cell; the seam's run alone.
        let solve = |t: usize, first: bool| unsafe {
            let mut l = shared.get(t);
            if l.rest < 0.0 {
                return;
            }
            let (a, b) = (l.a as usize, l.b as usize);
            let (pa, pb) = (pos.get(a), pos.get(b));
            let d = sp.d(pb - pa);
            let len = d.length();
            if len < 1e-6 {
                return;
            }
            if first {
                // Drawn out past its ductility it tears (that is metal breaking), as long as
                // neither end is left with no links at all (a neck parts; no grain is stripped
                // bare); a gap opening (as in a crush) tears it only if both ends keep a few
                // others, or once plainly wide.
                let drawn = l.rest / l.made - 1.0 > l.ductility;
                let gap = len > l.rest + METAL_GAP * DIAMETER;
                let wide = len > l.rest + METAL_GAP_WIDE * DIAMETER;
                let (ca, cb) = (count.get(a), count.get(b));
                if wide || (drawn && ca > 1 && cb > 1) || (gap && ca > KEEP_LINKS && cb > KEEP_LINKS) {
                    l.rest = -1.0;
                    shared.set(t, l);
                    count.set(a, ca - 1);
                    count.set(b, cb - 1);
                    return;
                }
                let strain = (len - l.rest) / l.rest;
                if strain.abs() > l.give {
                    l.rest = (l.rest + (len - l.rest) * (1.0 - l.give / strain.abs())).max(METAL_SHORTEST * DIAMETER);
                    shared.set(t, l);
                }
            }
            let fix = d * ((len - l.rest) / len * l.pull);
            pos.set(a, pa + fix * l.wa);
            pos.set(b, pb - fix * l.wb);
        };
        let run = |c: usize, pass: usize| {
            let (s, e) = (start[c] as usize, start[c + 1] as usize);
            if pass % 2 == 0 {
                (s..e).for_each(|t| solve(t, pass == 0));
            } else {
                (s..e).rev().for_each(|t| solve(t, pass == 0));
            }
        };
        if ties.len() < METAL_SPREAD {
            for pass in 0..METAL_PASSES {
                for colour in &colours {
                    colour.iter().for_each(|&c| run(c, pass));
                }
                run(seam, pass);
            }
        } else {
            // Every thread works through all the passes together, each taking its share of a
            // colour's cells and waiting for the others before the next colour (handing each
            // colour of each pass out afresh costs more than solving it, for a few pieces).
            let pool = metal_pool();
            let all = pool.current_num_threads();
            let barrier = SpinBarrier::new(all);
            // Each thread's share of each colour's cells: a run of them with about as many links
            // as every other thread's, so none waits long on another. (Cells of a colour share
            // no particle, so who solves which doesn't change the result.)
            let shares: Vec<Vec<std::ops::Range<usize>>> = colours
                .iter()
                .map(|colour| {
                    let total: u32 = colour.iter().map(|&c| start[c + 1] - start[c]).sum();
                    let mut cuts = vec![0usize; all + 1];
                    let (mut seen, mut thread) = (0u32, 1usize);
                    for (k, &c) in colour.iter().enumerate() {
                        seen += start[c + 1] - start[c];
                        while thread < all && seen as u64 * all as u64 >= total as u64 * thread as u64 {
                            cuts[thread] = k + 1;
                            thread += 1;
                        }
                    }
                    for t in thread..=all {
                        cuts[t] = colour.len();
                    }
                    (0..all).map(|t| cuts[t]..cuts[t + 1]).collect()
                })
                .collect();
            let has_seam = start[seam + 1] > start[seam];
            pool.broadcast(|ctx| {
                let me = ctx.index();
                for pass in 0..METAL_PASSES {
                    for (colour, share) in colours.iter().zip(&shares) {
                        colour[share[me].clone()].iter().for_each(|&c| run(c, pass));
                        barrier.wait();
                    }
                    // (The looped join's cells, if any, alone.)
                    if has_seam {
                        if me == 0 {
                            run(seam, pass);
                        }
                        barrier.wait();
                    }
                }
            });
        }
        self.stats.prof[25] += tq.elapsed().as_secs_f32() * 1000.0;
        for (l, &g) in global.iter().enumerate() {
            self.pos[g as usize] = metal_pos[l];
        }
        // What gave and what tore, back to the links.
        let mut torn = Vec::new();
        for t in &ties {
            self.links[t.k as usize].rest = t.rest;
            if t.rest < 0.0 {
                torn.extend([global[t.a as usize] as usize, global[t.b as usize] as usize]);
            }
        }
        torn
    }

    /// Tie each of `ends` (metal) to the same metal it is now pressed against (within
    /// `REJOIN_RANGE`), at the length it is now.
    /// How hard each particle is being squeezed by its neighbours this substep (the contact
    /// pushes on it): metal squeezed hard flows on without tearing, as in forging, and joins up
    /// again where it is pressed together.
    fn squeeze(&self) -> Vec<f32> {
        let n = self.pos.len();
        let mut squeeze = vec![0.0f32; n];
        if self.neighbor_count.len() == n && self.pair_push.len() == n * crate::sim::MAX_NEIGHBORS {
            for i in 0..n {
                for s in 0..self.neighbor_count[i] as usize {
                    let push = self.pair_push[i * crate::sim::MAX_NEIGHBORS + s];
                    if push > 0.0 {
                        let j = self.neighbors[i * crate::sim::MAX_NEIGHBORS + s] as usize;
                        squeeze[i] += push;
                        if j < n {
                            squeeze[j] += push;
                        }
                    }
                }
            }
        }
        squeeze
    }

    /// Which piece (joined by links) each particle is in, as a label (its own index if alone).
    /// For the Stress view: every metal link between nearest neighbours as (a, b, load), the
    /// load as a share of what bends it for good (+ stretched, - squashed), or, if more, of how
    /// far it can be drawn out before it tears.
    pub fn metal_link_loads(&self) -> impl Iterator<Item = (usize, usize, f32)> + '_ {
        let sp = self.space();
        self.links.iter().filter_map(move |l| {
            let (a, b) = (l.a as usize, l.b as usize);
            let plastic = self.mat.get(a)?.props().link?.plastic?;
            if l.rest < 0.0 || l.made > 1.2 * DIAMETER || b >= self.pos.len() {
                return None;
            }
            let len = sp.d(self.pos[b] - self.pos[a]).length();
            let give = plastic.yield_strain * metal_strength_at(self.mat[a], 0.5 * (self.temp[a] + self.temp[b]));
            let bend = (len - l.rest) / l.rest / give.max(1e-6);
            let drawn = (l.rest / l.made - 1.0) / plastic.ductility.max(1e-6);
            Some((a, b, if drawn > bend.abs() { drawn } else { bend }))
        })
    }

    pub(crate) fn metal_pieces(&self) -> Vec<u32> {
        let n = self.len();
        let mut parent: Vec<u32> = (0..n as u32).collect();
        fn find(p: &mut [u32], i: u32) -> u32 {
            let mut r = i;
            while p[r as usize] != r {
                p[r as usize] = p[p[r as usize] as usize];
                r = p[r as usize];
            }
            r
        }
        // (Metal to metal only: a rope tied between two pieces doesn't make them one.)
        let metal = |i: u32| self.mat[i as usize].props().link.is_some_and(|k| k.plastic.is_some());
        for l in self.links.iter().filter(|l| metal(l.a) && metal(l.b)) {
            let (ra, rb) = (find(&mut parent, l.a), find(&mut parent, l.b));
            if ra != rb {
                parent[ra as usize] = rb;
            }
        }
        (0..n as u32).map(|i| find(&mut parent, i)).collect()
    }

    fn rejoin_metal(&mut self, ends: &[usize], piece: &[u32], squeeze: &[f32]) {
        let sp = self.space();
        let r2 = (REJOIN_RANGE * DIAMETER).powi(2);
        let n = self.len();
        let mut tied: std::collections::HashSet<(u32, u32)> = self.links.iter().map(|l| (l.a.min(l.b), l.a.max(l.b))).collect();
        // Only to its own piece, as it was before this substep's tearing (so two pieces pressed
        // together don't fuse, and a bit torn right off still joins back).
        let kin = |i: usize, j: usize| piece.get(i).is_some_and(|p| piece.get(j) == Some(p));
        let mut new = Vec::new();
        for &i in ends {
            if self.neighbor_count.len() != n {
                break;
            }
            // (Only metal pressed together joins up: pulled apart, it stays torn.)
            if squeeze.get(i).copied().unwrap_or(0.0) < SQUEEZED {
                continue;
            }
            let list = &self.neighbors[i * crate::sim::MAX_NEIGHBORS..i * crate::sim::MAX_NEIGHBORS + self.neighbor_count[i] as usize];
            for &j in list {
                let j = j as usize;
                if j >= n || self.mat[j] != self.mat[i] {
                    continue;
                }
                let d2 = sp.d(self.pos[j] - self.pos[i]).length_squared();
                if d2 < r2 && kin(i, j) && tied.insert((i.min(j) as u32, i.max(j) as u32)) {
                    let rest = d2.sqrt().max(METAL_SHORTEST * DIAMETER);
                    new.push(Link::new(i as u32, j as u32, rest));
                }
            }
        }
        self.links.extend(new);
    }

    /// Metal welds to metal (any metal, steel to copper too) where they meet hard enough: where
    /// two pieces slammed together this frame faster than `WELD_SPEED` and stopped (a hard
    /// drop, a crash), and wherever two are pressed together hot enough to forge (`FORGE` of
    /// the way to melting). Welded, they are one piece: it holds, bends and tears like one.
    pub(crate) fn weld_metal(&mut self) {
        let n = self.len();
        if self.sound_v0.len() != n || self.neighbor_count.len() != n {
            return;
        }
        let metal = |m: Material| m.props().link.is_some_and(|k| k.plastic.is_some());
        let forging = |i: usize| {
            let m = self.mat[i];
            let melt = m.props().melt.map_or(f32::INFINITY, |p| p.at);
            self.temp[i] > 20.0 + FORGE * (melt - 20.0)
        };
        let sp = self.space();
        let (reach2, touch2) = ((WELD_REACH * DIAMETER).powi(2), (WELD_TOUCH * DIAMETER).powi(2));
        let mut found: Vec<(usize, usize, f32, bool)> = Vec::new();
        for i in 0..n {
            if !metal(self.mat[i]) {
                continue;
            }
            let hot = forging(i);
            for &j in &self.neighbors[i * crate::sim::MAX_NEIGHBORS..i * crate::sim::MAX_NEIGHBORS + self.neighbor_count[i] as usize] {
                let j = j as usize;
                if j <= i || j >= n || !metal(self.mat[j]) {
                    continue;
                }
                let d = sp.d(self.pos[j] - self.pos[i]);
                let l2 = d.length_squared();
                if l2 > reach2 || l2 < 1e-8 {
                    continue;
                }
                let len = l2.sqrt();
                let toward = d / len;
                let before = (self.sound_v0[i] - self.sound_v0[j]).dot(toward);
                let after = (self.vel[i] - self.vel[j]).dot(toward);
                let slammed = before > WELD_SPEED && after < 0.5 * before;
                let forged = hot && l2 < touch2 && forging(j);
                if slammed || forged {
                    found.push((i, j, len, slammed && !forged));
                }
            }
        }
        if found.is_empty() {
            return;
        }
        // A slam welds two pieces together (inside one piece, it is only its own particles
        // jostling); forging also mends a piece's own cracks.
        let piece = self.metal_pieces();
        let mut tied: std::collections::HashSet<(u32, u32)> = self.links.iter().map(|l| (l.a.min(l.b), l.a.max(l.b))).collect();
        for (i, j, len, slam_only) in found {
            if slam_only && piece[i] == piece[j] {
                continue;
            }
            if tied.insert((i.min(j) as u32, i.max(j) as u32)) {
                let rest = len.max(METAL_SHORTEST * DIAMETER);
                self.links.push(Link::new(i as u32, j as u32, rest));
            }
        }
    }

    /// Whatever hangs from something fixed (a rope tied to a wall, and the weight tied to the
    /// rope) is pulled into place from the anchor outwards: each link, taken in order of how
    /// far it is from the anchor along the rope, holds its far end (and a whole solid piece, if
    /// one is tied on) at its length from its near end, which counts as fixed. Without this a
    /// light rope couldn't hold up a heavy weight: the solve shares each correction out by mass,
    /// so the rope stretched a little more every pass until it let go.
    fn hang_from_anchors(&mut self) {
        let n = self.len();
        let sp = self.space();
        let mut next: Vec<Vec<(u32, usize)>> = vec![Vec::new(); n];
        let mut depth = vec![u32::MAX; n];
        let mut queue = std::collections::VecDeque::new();
        for (k, l) in self.links.iter().enumerate() {
            // (Ropes and cloth only: rubber and metal are springs, held by their own links. Pulled
            // rigidly into place from a wall, a warm, soft rubber bar fought its own springs,
            // and when a link snapped the rest were flung.)
            let rope = |i: u32| self.mat[i as usize].props().link.is_none_or(|k| k.weave != Weave::Solid);
            if !rope(l.a) || !rope(l.b) {
                continue;
            }
            next[l.a as usize].push((l.b, k));
            next[l.b as usize].push((l.a, k));
            for e in [l.a as usize, l.b as usize] {
                if self.mat[e].props().inv_mass == 0.0 && depth[e] == u32::MAX {
                    depth[e] = 0;
                    queue.push_back(e);
                }
            }
        }
        if queue.is_empty() {
            return;
        }
        // Outward from the anchors, link by link (a solid piece is reached through the link
        // tied to it, and isn't searched through).
        let mut order = Vec::new();
        while let Some(i) = queue.pop_front() {
            for &(j, k) in &next[i] {
                let j = j as usize;
                if depth[j] == u32::MAX {
                    depth[j] = depth[i] + 1;
                    order.push((i, j, k));
                    if self.mat[j].props().link.is_some() {
                        queue.push_back(j);
                    }
                }
            }
        }
        for (near, far, k) in order {
            let rest = self.links[k].rest;
            let d = sp.d(self.pos[far] - self.pos[near]);
            let len = d.length();
            if len <= rest || len < 1e-6 {
                continue;
            }
            // Only pulled in when stretched: a rope goes slack, it doesn't push.
            let fix = d / len * (len - rest);
            let body = self.bodies.body_of.get(far).copied().unwrap_or(u32::MAX);
            if body == u32::MAX {
                if self.mat[far].props().inv_mass > 0.0 {
                    self.pos[far] -= fix;
                }
            } else {
                // A rope only stops a piece moving away from where it hangs from: it takes off
                // no more than how far the piece moved away this substep. (Pulling it fully back
                // let the rope winch the piece up: anything nudging the rope's end up, a contact
                // with the piece itself, was followed by the whole piece, until a weight climbed
                // its own rope.)
                // (Measured at the tied particle itself: a swinging piece turns as it swings,
                // and its tied corner moves further than its middle.)
                let (s0, e0) = self.bodies.ranges[body as usize];
                let dir = d / len;
                let moved = sp.d(self.pos[far] - self.prev[far]).dot(dir);
                // (Plus a slow catch-up, so slips at the rope's end don't add up until it snaps;
                // far too slow for anything to winch a weight up with.)
                let take = (len - rest).min(moved.max(0.0) + CATCH_UP);
                if take <= 0.0 {
                    continue;
                }
                for m in s0..e0 {
                    let i = self.bodies.members[m as usize] as usize;
                    self.pos[i] -= dir * take;
                }
            }
        }
    }

    /// Links follow their particles to new indices; links to erased particles go.
    pub(crate) fn remap_links(&mut self, new_index: &[u32]) {
        self.links.retain_mut(|l| {
            let (a, b) = (new_index[l.a as usize], new_index[l.b as usize]);
            l.a = a;
            l.b = b;
            a != u32::MAX && b != u32::MAX
        });
    }

    /// Drop links whose ends are no longer what they were tied as: a flexible particle at one
    /// end at least, and something solid at the other.
    pub(crate) fn drop_stale_links(&mut self) {
        let mat = &self.mat;
        self.links.retain(|l| {
            let (ma, mb) = (mat[l.a as usize], mat[l.b as usize]);
            (ma.props().link.is_some() || mb.props().link.is_some()) && holds(ma) && holds(mb)
        });
    }

    /// The links along strings, as pairs of positions (for drawing the cord).
    pub fn link_segments(&self) -> Vec<(Vec2, Vec2)> {
        let sp = self.space();
        self.links
            .iter()
            .filter(|l| self.mat[l.a as usize] == Material::String || self.mat[l.b as usize] == Material::String)
            .map(|l| {
                let p = self.pos[l.a as usize];
                (p, p + sp.d(self.pos[l.b as usize] - p))
            })
            .collect()
    }
}
