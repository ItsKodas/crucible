//! Ice, stone and glass as breakable rigid bodies, with internal stress. (The notes below
//! talk about ice; stone and glass work the same way, with their own strengths.)
//!
//! Ice particles are tied to touching ice particles by bonds. Every connected group of
//! bonded particles is one rigid body, held in shape by shape matching (Müller et al. 2005,
//! "Meshless Deformations Based on Shape Matching"): after the contact solve has pushed some
//! of its particles, the body's best-fit rotation and centre are found, and every particle is
//! pulled to where the rigid rest shape says it should be. That spreads a push on one particle
//! over the whole body, so an iceberg floats, tumbles and can be thrown as one piece.
//!
//! Stress. Shape matching keeps a body perfectly rigid, so it says nothing about the forces
//! inside it. Those are worked out separately once per frame, the way a truss is analysed:
//!   1. The outside forces on every particle are measured: gravity, plus how far the
//!      contacts, water, walls and floor pushed it during the frame (a push of dx in a
//!      substep of length h is a force of m dx / h^2).
//!   2. The body moves as one rigid piece, so it accelerates (and spins up) as the total
//!      outside force and torque dictate. Whatever force each particle needs to follow that
//!      motion beyond its own outside force has to come through its bonds.
//!   3. The bonds are treated as springs and the static problem "which bond forces deliver
//!      exactly those per-particle forces" is solved by conjugate gradients, warm-started
//!      from the previous frame. The result is the tension (positive) or compression
//!      (negative) in every bond.
//! Bonds past their limit snap; ice is far weaker in tension than in compression, so a
//! sagging bar cracks on its stretched side. Only the most overloaded few snap per frame, so
//! the load moves on to their neighbours and cracks run through the ice instead of it
//! crumbling everywhere at once. Each bond's strength varies by +-30%, so cracks follow weak
//! paths. Pieces that break off are bodies of their own: each particle keeps its rest-shape
//! position, so any subset of a body is still a valid rigid shape.

/// A metal bond stretched this far past its (bent) length in one go tears whatever its
/// ductility: pulled apart, not bent.
const METAL_WRENCH: f32 = 1.0;
/// Cold metal pushed further out of its place in its piece's rigid fit than its `plastic`
/// (less when hot) moves its place in the rest shape by this share of the excess per round,
/// so a knock dents it and a drag bends it, and it keeps the shape.
const PLASTIC_FLOW: f32 = 0.5;
/// Metal is held in shape by a blend of two fits: its whole piece's rigid fit, and the fit of
/// each particle's own small cluster (itself and what it is bonded to), which only keeps the
/// shape locally, so the piece can flex. How much the rigid fit counts: `W_COLD` for cold
/// metal, down to `W_HOT` near its melting point (hot metal is floppy).
const W_COLD: f32 = 0.4;
const W_HOT: f32 = 0.0;
/// A metal bond strained (stretched or squeezed) past this share of its length yields: it
/// takes on `FLOW` of the excess as its new length each frame, and the piece's rest shape is
/// relaxed to the new lengths, so the piece keeps the bend. Hot metal yields sooner (the
/// strain scales with `metal_strength_at`).
const YIELD_STRAIN: f32 = 0.02;
const FLOW: f32 = 1.0;
/// Passes relaxing a yielded piece's rest shape to its bonds' new lengths.
const RESHAPE_PASSES: usize = 12;

/// How much a metal particle at `temp` holds to its piece's rigid shape (see `W_COLD`).
fn metal_rigidity(props: &crate::sim::MaterialProps, temp: f32) -> f32 {
    W_HOT + (W_COLD - W_HOT) * metal_strength_at(props, temp)
}


/// How much of its cold strength a metal keeps at `temp`: all of it when cold, falling away
/// towards its melting point, so hot metal bends easily (red-hot steel sags under its own
/// weight; just below melting it barely holds its shape).
fn metal_strength_at(props: &crate::sim::MaterialProps, temp: f32) -> f32 {
    let melt = props.melt.map_or(1500.0, |m| m.at);
    let x = ((temp - 20.0) / (melt - 20.0)).clamp(0.0, 1.0);
    ((1.0 - x) * (1.0 - x)).max(0.02)
}

use crate::sim::{DIAMETER, MAX_NEIGHBORS, Material, RADIUS, SharedSlice, World};
use glam::Vec2;
use rayon::prelude::*;

/// Bodies with fewer particles than this look like snow rather than solid ice.
pub const MIN_SOLID: u32 = 6;

/// Ice particles closer than this when they freeze (or are painted) get bonded.
pub const BOND_RANGE: f32 = 1.2 * DIAMETER;

/// Snow sintering (see `sinter_snow`): seconds for fully pressed snow to turn to ice, the
/// weight on it (in particles) below which it never does and above which it goes at full
/// speed, the most it may be moving (units/s), and how many ice particles within
/// `SINTER_RANGE` diameters it must touch to count as packed.
const SINTER_TIME: f32 = 8.0;
const SINTER_MIN_WEIGHT: f32 = 6.0;
const SINTER_FULL_WEIGHT: f32 = 20.0;
const SINTER_SPEED: f32 = 3.0;
const SINTER_TOUCHING: u32 = 5;
const SINTER_RANGE: f32 = 1.1;

/// Glass grit is worn into sand after rubbing this far against what it touches (world units,
/// ~diameters).
const WEAR_TRAVEL: f32 = 30.0;
/// Rubbing slower than this (units/s) is the jitter of a pile at rest and doesn't wear.
const WEAR_JITTER: f32 = 3.0;

/// Erosion (see `erode`): liquid flowing slower than this past stone (units/s) doesn't wear
/// it, and liquid counts as touching within this many diameters (the liquid's own pressure
/// keeps it a little apart from solids).
const ERODE_TRICKLE: f32 = 6.0;
const ERODE_REACH: f32 = 1.5;

/// A bond within about 30 degrees of the grain counts as running along it (a fibre).
const GRAIN_COS: f32 = 0.86;

/// The long axis of a set of points (the main direction of their spread), or `None` if they
/// are not clearly longer one way than the other.
fn long_axis(pts: &[Vec2]) -> Option<Vec2> {
    let c = pts.iter().fold(Vec2::ZERO, |a, b| a + *b) / pts.len() as f32;
    let (mut xx, mut yy, mut xy) = (0.0f32, 0.0f32, 0.0f32);
    for p in pts {
        let d = *p - c;
        xx += d.x * d.x;
        yy += d.y * d.y;
        xy += d.x * d.y;
    }
    let (tr, det) = (xx + yy, xx * yy - xy * xy);
    let disc = (tr * tr / 4.0 - det).max(0.0).sqrt();
    let (big, small) = (tr / 2.0 + disc, tr / 2.0 - disc);
    if big < 1e-6 || big < 2.0 * small.max(0.0) {
        return None;
    }
    // Eigenvector of the larger eigenvalue.
    let v = if xy.abs() > 1e-6 { Vec2::new(big - yy, xy) } else if xx >= yy { Vec2::X } else { Vec2::Y };
    Some(v.normalize_or(Vec2::X))
}

/// Ice particles closer than this (in diameters) count as touching, for cracks.
const CRACK_TOUCH: f32 = 1.15;

/// How much a crack concentrates stress: a bond with one end on a crack face snaps at
/// 1 / (1 + CRACK_TIP) of its strength, with both ends at 1 / (1 + 2 CRACK_TIP). This is what
/// makes breaks join up into running cracks instead of scattering through the ice.
const CRACK_TIP: f32 = 0.3;

/// Loose ice touching at least this many particles of solid ice is sealed inside it (a bit a
/// crack cut free): it is drawn as ice, not as a speck of snow, and soon sinters back in.
const SEALED: u32 = 4;

#[derive(Clone, Copy, Debug)]
pub struct Bond {
    pub a: u32,
    pub b: u32,
    pub rest: f32,
    /// Metal: the length it has been bent to (it starts at `rest`; see `solve_stress`).
    pub len: f32,
    /// This bond's strength relative to the material's (0.7..1.3).
    pub strength: f32,
    /// Load as a fraction of what breaks it: positive = tension, negative = compression.
    pub stress: f32,
    /// In a grained material (wood), whether this bond runs along the grain (a fibre).
    pub along: bool,
}

impl Bond {
    fn new(a: usize, b: usize, rest: f32) -> Self {
        // A fixed pseudo-random strength per pair, so cracks have weak paths to follow.
        let mut h = (a as u32).wrapping_mul(0x9E37_79B9) ^ (b as u32).wrapping_mul(0x85EB_CA6B);
        h ^= h >> 15;
        h = h.wrapping_mul(0x2C1B_3C6D);
        h ^= h >> 12;
        let r = (h & 0xFFFF) as f32 / 65535.0;
        let rest = rest.max(0.5 * DIAMETER);
        Bond { a: a as u32, b: b as u32, rest, len: rest, strength: 0.7 + 0.6 * r, stress: 0.0, along: false }
    }
}

/// Connected groups of bonded particles, rebuilt whenever bonds change or indices move.
#[derive(Default)]
pub struct Bodies {
    /// Particle indices grouped by body.
    pub members: Vec<u32>,
    /// Body k is `members[ranges[k].0 as usize..ranges[k].1 as usize]`.
    pub ranges: Vec<(u32, u32)>,
    /// Body index of every particle, or `u32::MAX` if it has no bonds.
    pub body_of: Vec<u32>,
    /// Each particle's position within its body's member list.
    pub local: Vec<u32>,
    /// Bond indices grouped by body, like `members`.
    pub bond_order: Vec<u32>,
    pub bond_ranges: Vec<(u32, u32)>,
}

impl Bodies {
    /// True if particle `i` (of material `m`) is a loose bit of a bondable material: not in a
    /// body of at least `MIN_SOLID` particles. Loose ice is snow, loose stone is rubble.
    #[inline]
    pub fn is_loose(&self, i: usize, m: Material) -> bool {
        if !m.is_bondable() {
            return false;
        }
        match self.body_of.get(i) {
            Some(&b) if b != u32::MAX => {
                let (s, e) = self.ranges[b as usize];
                e - s < MIN_SOLID
            }
            _ => true,
        }
    }

    /// True if both particles belong to the same rigid body (contacts between them are
    /// skipped: the body's shape already keeps them apart).
    #[inline]
    pub fn same(&self, i: usize, j: usize) -> bool {
        let b = self.body_of.get(i).copied().unwrap_or(u32::MAX);
        b != u32::MAX && self.body_of.get(j).copied() == Some(b)
    }
}

fn find(parent: &mut [u32], mut x: u32) -> u32 {
    while parent[x as usize] != x {
        let p = parent[parent[x as usize] as usize];
        parent[x as usize] = p;
        x = p;
    }
    x
}

impl World {
    /// Point bonds (and pending rebases) at new particle indices; `u32::MAX` means removed.
    pub(crate) fn remap_bonds(&mut self, new_index: &[u32]) {
        self.bonds.retain_mut(|b| {
            let (a, c) = (new_index[b.a as usize], new_index[b.b as usize]);
            if a == u32::MAX || c == u32::MAX {
                return false;
            }
            b.a = a;
            b.b = c;
            true
        });
        self.remap_links(new_index);
        self.rebase.retain_mut(|i| {
            let n = new_index[*i as usize];
            *i = n;
            n != u32::MAX
        });
        self.bodies_dirty = true;
    }

    /// Bond freshly added particles of bondable materials (indices from `first` on) to every
    /// particle of the same material they touch, old or new. Used when ice, stone or glass
    /// is painted.
    pub fn bond_new(&mut self, first: usize) {
        let sp = self.space();
        self.grid.build(&self.pos);
        self.grid_valid = true;
        let r2 = BOND_RANGE * BOND_RANGE;
        let mut fresh = Vec::new();
        for i in first..self.len() {
            let m = self.mat[i];
            if !m.is_bondable() {
                continue;
            }
            let pi = self.pos[i];
            self.grid.for_each_near(pi, |j| {
                // Pairs of new particles are bonded once, from the lower index.
                if j == i || self.mat[j] != m || (j >= first && j < i) {
                    return;
                }
                let d2 = sp.d(pi - self.pos[j]).length_squared();
                if d2 < r2 {
                    fresh.push(Bond::new(i, j, d2.sqrt()));
                }
            });
            self.rebase.push(i as u32);
        }
        self.apply_grain(first, &mut fresh);
        self.bonds.extend(fresh);
        self.bodies_dirty = true;
    }

    /// Grain: for a grained material (wood, see `MaterialProps::grain`), the freshly added
    /// particles' long axis is the grain (a plank's runs its length; a roughly round blob gets
    /// a level grain, like a plank). Bonds running along it are fibres, strong; bonds across
    /// it are weak, so cracks open between the fibres and run along the grain: wood splits and
    /// splinters into long pieces instead of cracking into chunks like stone.
    fn apply_grain(&self, first: usize, fresh: &mut [Bond]) {
        let sp = self.space();
        for m in Material::ALL {
            let Some((along, across)) = m.props().grain else { continue };
            let pts: Vec<Vec2> = (first..self.len()).filter(|&i| self.mat[i] == m).map(|i| self.pos[first] + sp.d(self.pos[i] - self.pos[first])).collect();
            if pts.is_empty() {
                continue;
            }
            let axis = long_axis(&pts).unwrap_or(Vec2::X);
            for b in fresh.iter_mut() {
                if self.mat[b.a as usize] != m {
                    continue;
                }
                let d = sp.d(self.pos[b.b as usize] - self.pos[b.a as usize]).normalize_or_zero();
                b.along = d.dot(axis).abs() > GRAIN_COS;
                b.strength *= if b.along { along } else { across };
            }
        }
    }

    /// Bond particles that just set into a bondable solid (water freezing to ice, lava to
    /// stone, molten glass to glass) to the same solid around them, using the current
    /// neighbour lists. `frozen` must be sorted.
    pub(crate) fn bond_set(&mut self, frozen: &[usize]) {
        let sp = self.space();
        let r2 = BOND_RANGE * BOND_RANGE;
        let mut is_new = vec![false; self.len()];
        for &i in frozen {
            is_new[i] = true;
        }
        for &i in frozen {
            let list = &self.neighbors[i * MAX_NEIGHBORS..i * MAX_NEIGHBORS + self.neighbor_count[i] as usize];
            for &j in list {
                let j = j as usize;
                if self.mat[j] != self.mat[i] || (is_new[j] && j < i) {
                    continue;
                }
                let d2 = sp.d(self.pos[i] - self.pos[j]).length_squared();
                if d2 < r2 {
                    self.bonds.push(Bond::new(i, j, d2.sqrt()));
                }
            }
            self.rebase.push(i as u32);
        }
        self.bodies_dirty = true;
    }

    /// How much material rests on every particle, in particle weights (of ice): a vertical
    /// sweep down 2-diameter-wide columns, adding up everything above that touches the
    /// column below it. A gap breaks the chain (what is above a gap is not resting on this),
    /// and stone holds up whatever sits on it.
    fn overburden(&self) -> Vec<f32> {
        let n = self.len();
        let bin_w = 2.0 * DIAMETER;
        let bins = (self.width / bin_w).ceil() as usize + 1;
        let mut columns: Vec<Vec<(f32, u32)>> = vec![Vec::new(); bins];
        for i in 0..n {
            if self.mat[i].is_gas() {
                continue;
            }
            let b = ((self.pos[i].x / bin_w) as usize).min(bins - 1);
            columns[b].push((self.pos[i].y, i as u32));
        }
        let unit = 1.0 / Material::Ice.props().inv_mass;
        let mut load = vec![0.0f32; n];
        let per = columns
            .par_iter_mut()
            .map(|col| {
                col.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                let mut out = Vec::with_capacity(col.len());
                let (mut above, mut last_y) = (0.0f32, f32::NEG_INFINITY);
                for &(y, i) in col.iter() {
                    if y - last_y > 2.5 * DIAMETER {
                        above = 0.0;
                    }
                    // Two particles per row in a 2-wide column.
                    out.push((i, above * 0.5));
                    let w = self.mat[i as usize].props().inv_mass;
                    above = if w == 0.0 { 0.0 } else { above + 1.0 / (w * unit) };
                    last_y = y;
                }
                out
            })
            .collect::<Vec<_>>();
        for col in per {
            for (i, l) in col {
                load[i as usize] = l;
            }
        }
        load
    }

    /// Compacted snow slowly sinters back into ice. Loose ice that is below freezing, nearly
    /// still and packed tight (touching at least `SINTER_TOUCHING` ice particles) gains
    /// progress towards turning solid, faster the more weight presses on it: a few metres of
    /// snow, or a block of ice resting on it, turns the bottom layers to ice over some
    /// seconds, while the loose surface stays powder. Snow sealed inside solid ice (bits a
    /// crack cut loose) re-freezes quickly. Once there, a particle bonds to the solid ice
    /// and ready snow it touches. Runs once per frame on the last substep's neighbour lists.
    pub(crate) fn sinter_snow(&mut self, dt: f32) {
        let sp = self.space();
        let n = self.len();
        if n == 0 || self.neighbor_count.len() != n || self.progress.len() != n || self.bodies.body_of.len() != n {
            return;
        }
        if !self.mat.iter().any(|&m| m == Material::Ice) {
            return;
        }
        let weight = self.overburden();
        let touch2 = (SINTER_RANGE * DIAMETER).powi(2);
        let (pos, vel, mat, temp, bodies) = (&self.pos, &self.vel, &self.mat, &self.temp, &self.bodies);
        let (nbrs, counts) = (&self.neighbors, &self.neighbor_count);
        let rate = dt / SINTER_TIME;
        self.progress.par_iter_mut().enumerate().with_min_len(crate::sim::CHEAP_CHUNK).for_each(|(i, packed)| {
            // Only snow sinters; other materials' progress (glass grit's wear) is left alone.
            if mat[i] != Material::Ice {
                return;
            }
            if !bodies.is_loose(i, Material::Ice) {
                *packed = 0.0;
                return;
            }
            let (mut touching, mut solid) = (0u32, 0u32);
            for &j in &nbrs[i * MAX_NEIGHBORS..i * MAX_NEIGHBORS + counts[i] as usize] {
                let j = j as usize;
                if mat[j] == Material::Ice && sp.d(pos[i] - pos[j]).length_squared() < touch2 {
                    touching += 1;
                    if !bodies.is_loose(j, Material::Ice) {
                        solid += 1;
                    }
                }
            }
            let cold_and_still = temp[i] <= 0.0 && vel[i].length() < SINTER_SPEED;
            let speed = if !cold_and_still || touching < SINTER_TOUCHING {
                0.0
            } else if solid >= SEALED {
                // Sealed in solid ice.
                4.0
            } else {
                ((weight[i] - SINTER_MIN_WEIGHT) / SINTER_FULL_WEIGHT).clamp(0.0, 1.0)
            };
            *packed = if speed > 0.0 { (*packed + rate * speed).min(1.0) } else { (*packed - rate).max(0.0) };
        });

        // Only snow: other materials keep their own progress here (glass grit's wear).
        let ready: Vec<usize> = (0..n).filter(|&i| self.mat[i] == Material::Ice && self.progress[i] >= 1.0).collect();
        if ready.is_empty() {
            return;
        }
        // Bond to everything touching that is already ice: any body (so neighbouring patches
        // that froze separately fuse into one, with no seam between them), or snow that is
        // ready too. Touching uses the crack test's reach, so sintered ice shows no cracks.
        let bond2 = (CRACK_TOUCH * DIAMETER).powi(2);
        let pairs = self.bonded_pairs();
        let mut fresh = Vec::new();
        for &i in &ready {
            let list = &self.neighbors[i * MAX_NEIGHBORS..i * MAX_NEIGHBORS + self.neighbor_count[i] as usize];
            for &j in list {
                let j = j as usize;
                if self.mat[j] != Material::Ice || sp.d(self.pos[i] - self.pos[j]).length_squared() >= bond2 {
                    continue;
                }
                let j_ready = self.progress[j] >= 1.0;
                let j_body = self.bodies.body_of[j] != u32::MAX;
                // Ready pairs are bonded once, from the lower index.
                if (j_ready && j > i) || (!j_ready && !j_body) {
                    continue;
                }
                if pairs.binary_search(&(i.min(j) as u32, i.max(j) as u32)).is_ok() {
                    continue;
                }
                fresh.push(Bond::new(i, j, sp.d(self.pos[i] - self.pos[j]).length()));
            }
        }
        if fresh.is_empty() {
            return;
        }
        for &i in &ready {
            self.progress[i] = 0.0;
            self.rebase.push(i as u32);
        }
        self.bonds.extend(fresh);
        self.bodies_dirty = true;
    }

    /// Hot solids weld: a stone or glass particle still above its `soft_above` temperature
    /// bonds to every touching particle of its own material it isn't bonded to yet. Lava and
    /// molten glass set in patches here and there; without welding, patches that grew into
    /// each other stayed separate pieces with a seam (drawn as a crack) between them.
    pub(crate) fn weld_hot(&mut self) {
        let sp = self.space();
        let n = self.len();
        if n == 0 || self.neighbor_count.len() != n {
            return;
        }
        let soft = |i: usize| self.mat[i].is_bondable() && self.temp[i] > self.mat[i].props().soft_above;
        if !(0..n).any(soft) {
            return;
        }
        let pairs = self.bonded_pairs();
        let r2 = BOND_RANGE * BOND_RANGE;
        let fresh: Vec<(usize, usize, f32)> = (0..n)
            .into_par_iter()
            .with_min_len(crate::sim::CHEAP_CHUNK)
            .flat_map_iter(|i| {
                let mut out = Vec::new();
                if soft(i) {
                    for &j in &self.neighbors[i * MAX_NEIGHBORS..i * MAX_NEIGHBORS + self.neighbor_count[i] as usize] {
                        let j = j as usize;
                        // Each pair once: from the lower index, or from the hot one if only one is.
                        if j >= n || self.mat[j] != self.mat[i] || (j < i && soft(j)) {
                            continue;
                        }
                        let d2 = sp.d(self.pos[i] - self.pos[j]).length_squared();
                        if d2 < r2 && pairs.binary_search(&(i.min(j) as u32, i.max(j) as u32)).is_err() {
                            out.push((i, j, d2.sqrt()));
                        }
                    }
                }
                out.into_iter()
            })
            .collect();
        if fresh.is_empty() {
            return;
        }
        for &(i, j, d) in &fresh {
            self.bonds.push(Bond::new(i, j, d));
            self.rebase.push(i as u32);
            self.rebase.push(j as u32);
        }
        self.bodies_dirty = true;
    }

    /// Bits of a broken body too small to be a solid piece (glass grit) wear down into their
    /// material's `loose_to` form (sand) as they rub against things: wear (kept in `progress`)
    /// grows with how far a bit travels while touching something, and once it is worn through
    /// the bit becomes that material. Grit at rest or falling through the air doesn't wear.
    /// Hot bits (above `soft_above`) and bits touching the liquid they are setting from are
    /// left alone: the first drops of molten glass to set have no glass to bond to yet, and
    /// the glass that sets next to them bonds them in.
    pub(crate) fn wear_loose(&mut self, dt: f32) {
        let sp = self.space();
        let n = self.len();
        if n == 0 || self.neighbor_count.len() != n || self.bodies.body_of.len() != n || self.progress.len() != n {
            return;
        }
        let touch2 = (CRACK_TOUCH * DIAMETER).powi(2);
        let (pos, vel, mat, temp, bodies) = (&self.pos, &self.vel, &self.mat, &self.temp, &self.bodies);
        let (nbrs, counts) = (&self.neighbors, &self.neighbor_count);
        self.progress.par_iter_mut().enumerate().with_min_len(crate::sim::CHEAP_CHUNK).for_each(|(i, wear)| {
            let m = mat[i];
            if m.props().loose_to.is_none() {
                return;
            }
            if !bodies.is_loose(i, m) {
                *wear = 0.0;
                return;
            }
            if temp[i] > m.props().soft_above {
                return;
            }
            // Rubbing is speed relative to what it touches: grit falling or riding along
            // together with its neighbours doesn't wear, nor does the small jitter of a pile at
            // rest (under `WEAR_JITTER`).
            // The fastest rub against any one neighbour counts: grit sliding down a slope as a
            // mass rubs hard on the slope even though it moves with the grit around it.
            let (mut fastest, mut setting) = (-1.0f32, false);
            for &j in &nbrs[i * MAX_NEIGHBORS..i * MAX_NEIGHBORS + counts[i] as usize] {
                let j = j as usize;
                if sp.d(pos[i] - pos[j]).length_squared() < touch2 {
                    fastest = fastest.max((vel[i] - vel[j]).length());
                    setting |= mat[j].props().freeze.is_some_and(|f| f.to == m);
                }
            }
            if fastest >= 0.0 && !setting {
                let rub = fastest - WEAR_JITTER;
                if rub > 0.0 {
                    *wear = (*wear + rub * dt / WEAR_TRAVEL).min(1.0);
                }
            }
        });
        let worn: Vec<usize> = (0..n)
            .filter(|&i| self.progress[i] >= 1.0 && self.mat[i].props().loose_to.is_some())
            .collect();
        if worn.is_empty() {
            return;
        }
        for i in worn {
            self.mat[i] = self.mat[i].props().loose_to.unwrap();
            self.progress[i] = 0.0;
            self.still[i] = 0;
        }
        self.drop_stale_bonds();
        self.rebuild_bodies();
    }

    /// Erosion: liquid flowing past a material that erodes (stone) wears it, by how fast the
    /// liquid moves relative to it (beyond `ERODE_TRICKLE`, so still or barely moving water does
    /// nothing). Wear is kept in `progress`. A worn-through particle of a solid piece breaks
    /// off: its bonds are cut and it is a loose bit (rubble), so a stream carves into a rock
    /// from its surface, and a piece undercut far enough falls apart under its own stress.
    /// Loose bits tumbling in the flow wear twice as fast and become the material's
    /// `erodes_to` (sand), which the water carries on.
    pub(crate) fn erode(&mut self, dt: f32) {
        let sp = self.space();
        let n = self.len();
        if n == 0 || self.neighbor_count.len() != n || self.bodies.body_of.len() != n || self.progress.len() != n {
            return;
        }
        if !self.mat.iter().any(|m| m.props().erosion > 0.0) {
            return;
        }
        let wet2 = (ERODE_REACH * DIAMETER).powi(2);
        let (pos, vel, mat, bodies) = (&self.pos, &self.vel, &self.mat, &self.bodies);
        let (nbrs, counts) = (&self.neighbors, &self.neighbor_count);
        self.progress.par_iter_mut().enumerate().with_min_len(crate::sim::CHEAP_CHUNK).for_each(|(i, wear)| {
            let distance = mat[i].props().erosion;
            if distance <= 0.0 {
                return;
            }
            let flow = nbrs[i * MAX_NEIGHBORS..i * MAX_NEIGHBORS + counts[i] as usize]
                .iter()
                .map(|&j| j as usize)
                .filter(|&j| mat[j].is_fluid() && sp.d(pos[i] - pos[j]).length_squared() < wet2)
                .map(|j| (vel[j] - vel[i]).length())
                .fold(0.0f32, f32::max);
            let rub = flow - ERODE_TRICKLE;
            if rub > 0.0 {
                let loose = if bodies.is_loose(i, mat[i]) { 2.0 } else { 1.0 };
                *wear = (*wear + rub * dt * loose / distance).min(1.0);
            }
        });
        let worn: Vec<usize> = (0..n).filter(|&i| self.mat[i].props().erosion > 0.0 && self.progress[i] >= 1.0).collect();
        if worn.is_empty() {
            return;
        }
        let mut cut = vec![false; n];
        let mut changed = false;
        for i in worn {
            self.progress[i] = 0.0;
            if self.bodies.is_loose(i, self.mat[i]) {
                if let Some(to) = self.mat[i].props().erodes_to {
                    self.mat[i] = to;
                    self.still[i] = 0;
                    changed = true;
                }
            } else {
                cut[i] = true;
            }
        }
        if cut.iter().any(|&c| c) {
            self.bonds.retain(|b| !cut[b.a as usize] && !cut[b.b as usize]);
            changed = true;
        }
        if changed {
            self.drop_stale_bonds();
            self.rebuild_bodies();
        }
    }

    /// How wear has gone for a loose bit (0 = fresh, 1 = worn through), for drawing.
    pub fn wear(&self, i: usize) -> f32 {
        if self.mat[i].props().loose_to.is_some() && self.bodies.is_loose(i, self.mat[i]) {
            self.progress.get(i).copied().unwrap_or(0.0)
        } else {
            0.0
        }
    }
    /// Drop every bond whose particles are no longer the same bondable material (one melted,
    /// or a fragment turned into something else).
    pub(crate) fn drop_stale_bonds(&mut self) {
        let mat = &self.mat;
        self.bonds.retain(|b| {
            let (ma, mb) = (mat[b.a as usize], mat[b.b as usize]);
            ma == mb && ma.is_bondable()
        });
        self.drop_stale_links();
        self.bodies_dirty = true;
    }

    /// Group bonded particles into bodies (union-find over the bonds). Bodies that gained
    /// particles take their current shape as the new rest shape; bodies that only split keep
    /// their rest shapes.
    pub(crate) fn rebuild_bodies(&mut self) {
        let sp = self.space();
        let n = self.len();
        let mut parent: Vec<u32> = (0..n as u32).collect();
        let mut bonded = vec![false; n];
        for b in &self.bonds {
            bonded[b.a as usize] = true;
            bonded[b.b as usize] = true;
            let (ra, rb) = (find(&mut parent, b.a), find(&mut parent, b.b));
            if ra != rb {
                parent[ra.max(rb) as usize] = ra.min(rb);
            }
        }

        let mut body_of = vec![u32::MAX; n];
        let mut root_body = vec![u32::MAX; n];
        let mut sizes: Vec<u32> = Vec::new();
        for i in 0..n {
            if !bonded[i] {
                continue;
            }
            let r = find(&mut parent, i as u32) as usize;
            if root_body[r] == u32::MAX {
                root_body[r] = sizes.len() as u32;
                sizes.push(0);
            }
            body_of[i] = root_body[r];
            sizes[root_body[r] as usize] += 1;
        }

        let group = |sizes: &[u32]| {
            let mut ranges = Vec::with_capacity(sizes.len());
            let mut start = 0u32;
            for &s in sizes {
                ranges.push((start, start + s));
                start += s;
            }
            ranges
        };
        let ranges = group(&sizes);
        let mut cursor: Vec<u32> = ranges.iter().map(|r| r.0).collect();
        let mut members = vec![0u32; ranges.last().map_or(0, |r| r.1) as usize];
        let mut local = vec![0u32; n];
        for i in 0..n {
            let b = body_of[i];
            if b != u32::MAX {
                let slot = cursor[b as usize];
                members[slot as usize] = i as u32;
                local[i] = slot - ranges[b as usize].0;
                cursor[b as usize] += 1;
            }
        }

        let mut bond_sizes = vec![0u32; sizes.len()];
        for b in &self.bonds {
            bond_sizes[body_of[b.a as usize] as usize] += 1;
        }
        let bond_ranges = group(&bond_sizes);
        let mut cursor: Vec<u32> = bond_ranges.iter().map(|r| r.0).collect();
        let mut bond_order = vec![0u32; self.bonds.len()];
        for (k, b) in self.bonds.iter().enumerate() {
            let body = body_of[b.a as usize] as usize;
            bond_order[cursor[body] as usize] = k as u32;
            cursor[body] += 1;
        }

        let mut rebase_body = vec![false; ranges.len()];
        for &i in &self.rebase {
            let b = *body_of.get(i as usize).unwrap_or(&u32::MAX);
            if b != u32::MAX {
                rebase_body[b as usize] = true;
            }
        }
        for (k, &(s, e)) in ranges.iter().enumerate() {
            if rebase_body[k] {
                // (Taken whole, across the join of a looped world.)
                let o = self.pos[members[s as usize] as usize];
                for &i in &members[s as usize..e as usize] {
                    self.rest[i as usize] = o + sp.d(self.pos[i as usize] - o);
                }
            }
        }
        self.rebase.clear();
        self.bodies = Bodies { members, ranges, body_of, local, bond_order, bond_ranges };
        self.bond_pairs = self.sort_bond_pairs();
        self.bodies_dirty = false;
    }

    /// Backstop for extreme distortion within one substep: snap bonds stretched or squashed
    /// by more than `ice_strength` of their rest length. Normal breaking is stress-based (see
    /// `solve_stress`). Returns true if any broke.
    pub(crate) fn break_bonds(&mut self) -> bool {
        let sp = self.space();
        let limit = self.params.ice_strength;
        let (pos, rest, mat) = (&self.pos, &self.rest, &self.mat);
        let broken: Vec<bool> = self
            .bonds
            .par_iter()
            .with_min_len(4096)
            .map(|b| {
                let d = sp.d(pos[b.a as usize] - pos[b.b as usize]).length();
                let props = mat[b.a as usize].props();
                if props.ductility > 0.0 {
                    // Metal gives rather than snapping when knocked out of shape: it tears only
                    // once bent further than it can take, or wrenched apart outright.
                    let r0 = (rest[b.a as usize] - rest[b.b as usize]).length().max(0.5);
                    let bent = (b.len / b.rest - 1.0).abs();
                    return bent > props.ductility || (d - r0) / r0 > METAL_WRENCH;
                }
                ((d - b.rest) / b.rest).abs() > limit
            })
            .collect();
        if !broken.iter().any(|&x| x) {
            return false;
        }
        if self.sound.listening() {
            let snapped: Vec<(usize, usize)> = self.bonds.iter().zip(&broken).filter(|(_, x)| **x).map(|(b, _)| (b.a as usize, b.b as usize)).collect();
            for (a, b) in snapped {
                self.snap_sound(a, b);
            }
        }
        let mut k = broken.iter();
        self.bonds.retain(|_| !*k.next().unwrap());
        self.bodies_dirty = true;
        true
    }

    /// Record how far everything outside the body (contacts, water, walls, floor) pushed each
    /// body particle this substep, before shape matching. Summed over the frame for
    /// `solve_stress`.
    pub(crate) fn record_outside_push(&mut self) {
        let body_of = &self.bodies.body_of;
        (&mut self.sub_push, &self.pos, &self.free)
            .into_par_iter()
            .enumerate()
            .with_min_len(crate::sim::CHEAP_CHUNK)
            .for_each(|(i, (o, p, f))| {
                if body_of.get(i).copied().unwrap_or(u32::MAX) != u32::MAX {
                    *o += *p - *f;
                }
            });
    }

    /// Add this substep's outside pushes to the frame's totals, scaled per body so that they
    /// add up to the force that actually changed the body's motion: its change in velocity
    /// over the substep, less gravity. The pushes say where the force acts; the momentum says
    /// how big it is. Raw pushes overstate it badly where a body rests on stone or another
    /// body: the contact pushes the touching particles out, shape matching pulls most of that
    /// back in, and the same overlap is pushed out again a little each substep, every push
    /// counted as force (a beam set down on two pillars read as ten times its weight).
    /// Called after `rigidify_velocities`, before friction.
    pub(crate) fn commit_outside_push(&mut self, h: f32) {
        let sp = self.space();
        let (members, vel, v_start, mat, pos) = (&self.bodies.members, &self.vel, &self.v_start, &self.mat, &self.pos);
        let wind = &self.wind;
        let push = &self.sub_push;
        let outside = SharedSlice::new(&mut self.outside);
        self.bodies.ranges.par_iter().for_each(|&(s, e)| {
            let m = &members[s as usize..e as usize];
            if m.is_empty() {
                return;
            }
            // A body is all one material (bonds only join equals).
            let scale = mat[m[0] as usize].props().gravity_scale;
            let (mut dv, mut raw, mut air, mut g) = (Vec2::ZERO, Vec2::ZERO, Vec2::ZERO, Vec2::ZERO);
            for &i in m {
                let i = i as usize;
                g += sp.gravity_at(pos[i]) * scale;
                dv += vel[i] - v_start[i];
                raw += push[i];
                air += wind.get(i).map_or(Vec2::ZERO, |w| w.push);
            }
            // Total outside displacement the momentum change calls for, in push units (less
            // gravity and the air's pressure, which are counted as forces of their own).
            let wanted = dv * h - (g + air) * (h * h);
            let r2 = raw.length_squared();
            let scale = if r2 > 1e-12 { (wanted.dot(raw) / r2).clamp(0.0, 1.0) } else { 0.0 };
            for &i in m {
                let i = i as usize;
                // SAFETY: bodies are disjoint sets of particles, so each task owns its own.
                unsafe { outside.set(i, outside.get(i) + push[i] * scale) };
            }
        });
    }

    /// Pull every body's particles towards its best-fit rigid placement of the rest shape.
    ///
    /// The fit and the box take turns for a few rounds: fit the rigid shape, push any particle
    /// that ended up outside the box back in, and fit again to those positions. Each re-fit can
    /// rotate as well as move the body, so a body landing tilted pivots about where it touches
    /// instead of being lifted bodily (a whole-body lift threw the far end of long pieces up
    /// like a catapult), and no particle is left sunk into the floor (which, fighting the
    /// shape every substep, made bodies bounce). The pushes back are the floor holding the
    /// body up, so they are recorded as outside pushes for the stress solve.
    pub(crate) fn match_shapes(&mut self) {
        let sp = self.space();
        let stiffness = self.params.ice_stiffness;
        let rounds = self.params.box_fit_rounds.max(1);
        let members = &self.bodies.members;
        let (mat, temp, bonds, local) = (&self.mat, &self.temp, &self.bonds, &self.bodies.local);
        let bond_order = &self.bodies.bond_order;
        let (lo, hi) = sp.inner(RADIUS);
        let rest = SharedSlice::new(&mut self.rest);
        let pos = SharedSlice::new(&mut self.pos);
        let outside = SharedSlice::new(&mut self.sub_push);
        // The box holding a body up also gives it friction (see `apply_friction`).
        let wall_push = SharedSlice::new(&mut self.wall_push);
        self.bodies.ranges.par_iter().zip(self.bodies.bond_ranges.par_iter()).for_each(|(&(s, e), &(bs, be))| {
            let m = &members[s as usize..e as usize];
            if m.len() < 2 {
                return;
            }
            // Metal: each particle's cluster (itself and what it is bonded to, by place in the
            // body), and how much the whole piece's rigid fit counts for it.
            let props = mat[m[0] as usize].props();
            let ductile = props.ductility > 0.0;
            // Clusters as flat lists: cluster k is `cl[start[k]..start[k + 1]]`.
            let (start, cl, rigid): (Vec<u32>, Vec<u32>, Vec<f32>) = if ductile {
                let order = &bond_order[bs as usize..be as usize];
                let ends = |k: u32| {
                    let b = &bonds[k as usize];
                    (local[b.a as usize], local[b.b as usize])
                };
                let mut count = vec![1u32; m.len() + 1];
                for &k in order {
                    let (la, lb) = ends(k);
                    count[la as usize] += 1;
                    count[lb as usize] += 1;
                }
                let mut start = vec![0u32; m.len() + 1];
                for k in 0..m.len() {
                    start[k + 1] = start[k] + count[k];
                }
                let mut fill: Vec<u32> = start[..m.len()].to_vec();
                let mut cl = vec![0u32; start[m.len()] as usize];
                for k in 0..m.len() {
                    cl[fill[k] as usize] = k as u32;
                    fill[k] += 1;
                }
                for &k in order {
                    let (la, lb) = ends(k);
                    cl[fill[la as usize] as usize] = lb;
                    fill[la as usize] += 1;
                    cl[fill[lb as usize] as usize] = la;
                    fill[lb as usize] += 1;
                }
                (start, cl, m.iter().map(|&i| metal_rigidity(props, temp[i as usize])).collect())
            } else {
                (Vec::new(), Vec::new(), Vec::new())
            };
            let mut local_goal = vec![Vec2::ZERO; if ductile { m.len() } else { 0 }];
            for _ in 0..rounds {
                // Centres are averaged relative to the body's first particle, in f64: summing
                // raw world positions of a large body in f32 loses about as much precision as
                // one substep of falling, which held long bodies in mid-air.
                // SAFETY: bodies are disjoint sets of particles, so each task owns its own.
                let (o, o0) = (unsafe { pos.get(m[0] as usize) }, unsafe { rest.get(m[0] as usize) });
                let (mut sx, mut sy, mut rx, mut ry) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
                for &i in m {
                    let p = sp.d(unsafe { pos.get(i as usize) } - o);
                    let q = unsafe { rest.get(i as usize) } - o0;
                    sx += p.x as f64;
                    sy += p.y as f64;
                    rx += q.x as f64;
                    ry += q.y as f64;
                }
                let n = m.len() as f64;
                let c = o + Vec2::new((sx / n) as f32, (sy / n) as f32);
                let c0 = o0 + Vec2::new((rx / n) as f32, (ry / n) as f32);
                // Best-fit rotation: maximise sum p . (R q) over the body.
                let (mut dot, mut cross) = (0.0f64, 0.0f64);
                for &i in m {
                    let p = sp.d(unsafe { pos.get(i as usize) } - c);
                    let q = unsafe { rest.get(i as usize) } - c0;
                    dot += (p.x * q.x + p.y * q.y) as f64;
                    cross += (p.y * q.x - p.x * q.y) as f64;
                }
                let (sin, cos) = (cross.atan2(dot) as f32).sin_cos();
                // Metal: every cluster's own best fit, all from the same positions.
                if ductile {
                    for k in 0..m.len() {
                        let cl = &cl[start[k] as usize..start[k + 1] as usize];
                        // Relative to the cluster's own particle (for wrapping and precision).
                        let o = unsafe { pos.get(m[k] as usize) };
                        let o0 = unsafe { rest.get(m[k] as usize) };
                        let (mut cp, mut cq) = (Vec2::ZERO, Vec2::ZERO);
                        for &l in cl {
                            let j = m[l as usize] as usize;
                            cp += sp.d(unsafe { pos.get(j) } - o);
                            cq += unsafe { rest.get(j) } - o0;
                        }
                        let inv = 1.0 / cl.len() as f32;
                        let (cp, cq) = (cp * inv, cq * inv);
                        let (mut d, mut x) = (0.0f32, 0.0f32);
                        for &l in cl {
                            let j = m[l as usize] as usize;
                            let p = sp.d(unsafe { pos.get(j) } - o) - cp;
                            let q = unsafe { rest.get(j) } - o0 - cq;
                            d += p.x * q.x + p.y * q.y;
                            x += p.y * q.x - p.x * q.y;
                        }
                        let (ls, lc) = x.atan2(d).sin_cos();
                        let q = -cq;
                        local_goal[k] = o + cp + Vec2::new(lc * q.x - ls * q.y, ls * q.x + lc * q.y);
                    }
                }
                let mut pushed = false;
                for (k, &i) in m.iter().enumerate() {
                    let q = unsafe { rest.get(i as usize) } - c0;
                    let mut goal = c + Vec2::new(cos * q.x - sin * q.y, sin * q.x + cos * q.y);
                    if ductile {
                        // Pushed well out of its place: the dent or bend is kept.
                        let give_at = props.plastic * metal_strength_at(props, temp[i as usize]);
                        let dev = sp.d(unsafe { pos.get(i as usize) } - goal);
                        let l = dev.length();
                        if l > give_at {
                            let give = dev * ((1.0 - give_at / l) * PLASTIC_FLOW);
                            // Into the rest shape's frame (the inverse of the fit's rotation).
                            let back = Vec2::new(cos * give.x + sin * give.y, -sin * give.x + cos * give.y);
                            // SAFETY: bodies are disjoint sets of particles.
                            unsafe { rest.set(i as usize, rest.get(i as usize) + back) };
                            goal += give;
                        }
                        let w = rigid[k];
                        goal = local_goal[k] + sp.d(goal - local_goal[k]) * w;
                    }
                    let inside = goal.clamp(lo, hi);
                    // SAFETY: as above.
                    unsafe {
                        if inside != goal {
                            pushed = true;
                            outside.set(i as usize, outside.get(i as usize) + (inside - goal));
                            wall_push.set(i as usize, wall_push.get(i as usize) + (inside - goal).abs());
                        }
                        let x = pos.get(i as usize);
                        pos.set(i as usize, x + sp.d(inside - x) * stiffness);
                    }
                }
                if !pushed {
                    break;
                }
            }
        });
    }

    /// Give each body's particles one shared rigid motion (the body's average velocity plus
    /// its spin), which removes the jitter shape matching would otherwise leave inside a body.
    ///
    /// Then, where the body touches the box, any speed away from the wall that the position
    /// solve just created (the particle was moving into the wall before it) is cancelled by an
    /// impulse on the whole body, changing both its motion and its spin. Pushing the body out
    /// of the floor would otherwise turn into a bounce; this way a body landing tilted pivots
    /// down onto the floor. Speed away from the wall that it already had (a fling) is kept.
    pub(crate) fn rigidify_velocities(&mut self, h: f32) {
        let sp = self.space();
        let (members, pos, prev, free) = (&self.bodies.members, &self.pos, &self.prev, &self.free);
        let (mat, body_of, ranges) = (&self.mat, &self.bodies.body_of, &self.bodies.ranges);
        let temp = &self.temp;
        let (nbrs, counts) = (&self.neighbors, &self.neighbor_count);
        let (lo, hi) = sp.inner(RADIUS + 0.05);
        let inv_h = 1.0 / h;
        let vel = SharedSlice::new(&mut self.vel);
        self.bodies.ranges.par_iter().for_each(|&(s, e)| {
            let m = &members[s as usize..e as usize];
            if m.len() < 3 {
                return;
            }
            let inv = 1.0 / m.len() as f32;
            // Relative to the first particle, for precision (see `match_shapes`).
            let o = pos[m[0] as usize];
            let (mut c, mut v) = (Vec2::ZERO, Vec2::ZERO);
            for &i in m {
                c += sp.d(pos[i as usize] - o);
                // SAFETY: bodies are disjoint sets of particles, so each task owns its own.
                v += unsafe { vel.get(i as usize) };
            }
            c = o + c * inv;
            v *= inv;
            let (mut spin, mut inertia) = (0.0f32, 0.0f32);
            for &i in m {
                let r = sp.d(pos[i as usize] - c);
                let u = unsafe { vel.get(i as usize) } - v;
                spin += r.x * u.y - r.y * u.x;
                inertia += r.length_squared();
            }
            let mut w = if inertia > 1e-6 { spin / inertia } else { 0.0 };

            // Contacts: (body particle, normal pointing away from what it touches, that thing's
            // velocity before this substep's solve). The box is still; a touching solid
            // particle (sand, wall, another body's ice) is taken at its velocity from before
            // the solve, so a body never picks up a neighbour's solver-made speed (which
            // would itself be the kind of artificial push this pass removes).
            let body = body_of[m[0] as usize];
            // Contacts carry the inverse mass of what is touched: 0 for the box and walls,
            // a grain's own for loose particles, and a whole body's for other ice. Treating a
            // small chunk as immovable made a body take on the chunk's solver-made speed, the
            // chunk then took on the body's, and the pair ratcheted each other up to
            // hundreds of units/s.
            let mut contacts: Vec<(usize, Vec2, Vec2, f32)> = Vec::new();
            for &i in m {
                let i = i as usize;
                let p = pos[i];
                for (hit, n) in [
                    (p.y >= hi.y, Vec2::new(0.0, -1.0)),
                    (p.y <= lo.y, Vec2::new(0.0, 1.0)),
                    (p.x >= hi.x, Vec2::new(-1.0, 0.0)),
                    (p.x <= lo.x, Vec2::new(1.0, 0.0)),
                ] {
                    if hit {
                        contacts.push((i, n, Vec2::ZERO, 0.0));
                    }
                }
                for &j in &nbrs[i * MAX_NEIGHBORS..i * MAX_NEIGHBORS + counts[i] as usize] {
                    let j = j as usize;
                    if body_of[j] == body || mat[j].is_fluid() || mat[j].is_gas() {
                        continue;
                    }
                    let d = sp.d(p - pos[j]);
                    let dist = d.length();
                    if dist < 1e-6 || dist > DIAMETER * 1.02 {
                        continue;
                    }
                    let inv_other = match body_of[j] {
                        u32::MAX => mat[j].props().inv_mass,
                        b => {
                            let (bs, be) = ranges[b as usize];
                            mat[j].props().inv_mass / (be - bs) as f32
                        }
                    };
                    contacts.push((i, d / dist, (free[j] - prev[j]) * inv_h, inv_other));
                }
            }
            if !contacts.is_empty() && inertia > 1e-6 {
                // In units of this body's particles (a body is all one material), so
                // `inv_other` is rescaled.
                let mass = m.len() as f32;
                let unit = 1.0 / mat[m[0] as usize].props().inv_mass;
                // Only undo separation the solve created: the two were closing in before it.
                contacts.retain(|&(i, n, other, _)| ((free[i] - prev[i]) * inv_h - other).dot(n) < 0.0);
                // Projected Gauss-Seidel with accumulated impulses: each contact may only pull
                // the body towards what it touches (impulse <= 0), but a pull applied in an
                // earlier round can be taken back. Without that, pulling one corner down
                // lifted the other through the spin, which was then pulled down too, and the
                // rounds added up to a body driven into the floor (seen by the stress solve as
                // a huge floor force, cracking ice that had only been set down).
                let mut acc = vec![0.0f32; contacts.len()];
                for _ in 0..8 {
                    for (k, &(i, n, other, inv_other)) in contacts.iter().enumerate() {
                        let r = sp.d(pos[i] - c);
                        let vn = (v + Vec2::new(-w * r.y, w * r.x) - other).dot(n);
                        let rn = r.x * n.y - r.y * n.x;
                        let total = (acc[k] - vn / (1.0 / mass + rn * rn / inertia + inv_other * unit)).min(0.0);
                        let j = total - acc[k];
                        acc[k] = total;
                        v += n * (j / mass);
                        w += rn * j / inertia;
                    }
                }
            }
            // Metal flexes: only part of its motion is made rigid (see `metal_rigidity`).
            let props = mat[m[0] as usize].props();
            let ductile = props.ductility > 0.0;
            for &i in m {
                let r = sp.d(pos[i as usize] - c);
                let rigid_v = v + Vec2::new(-w * r.y, w * r.x);
                // SAFETY: as above.
                unsafe {
                    if ductile {
                        let k = metal_rigidity(props, temp[i as usize]);
                        let own = vel.get(i as usize);
                        vel.set(i as usize, own + (rigid_v - own) * k);
                    } else {
                        vel.set(i as usize, rigid_v);
                    }
                }
            }
        });
    }

    /// Metal yields: every bond strained past the metal's yield (less when hot) takes on part
    /// of its new length (`reshape` false: every substep, cheap). Once a frame (`reshape`
    /// true) a piece whose bonds changed has its rest shape relaxed to their lengths, so it
    /// keeps the dent or the bend, and every bond's length is then taken from the rest shape
    /// again (which also picks up dents from `match_shapes`).
    pub(crate) fn yield_metal(&mut self, reshape: bool) {
        let sp = self.space();
        let (members, bond_order, mat, temp, pos) = (&self.bodies.members, &self.bodies.bond_order, &self.mat, &self.temp, &self.pos);
        if !members.iter().any(|&i| mat[i as usize].props().ductility > 0.0) {
            return;
        }
        let bonds = SharedSlice::new(&mut self.bonds);
        let rest = SharedSlice::new(&mut self.rest);
        self.bodies.ranges.par_iter().zip(self.bodies.bond_ranges.par_iter()).for_each(|(&(s, e), &(bs, be))| {
            let m = &members[s as usize..e as usize];
            if m.len() < 2 {
                return;
            }
            let props = mat[m[0] as usize].props();
            if props.ductility <= 0.0 {
                return;
            }
            let order = &bond_order[bs as usize..be as usize];
            // SAFETY (all below): bonds and particles are grouped by body, one task each.
            let rest_len = |b: &Bond| unsafe { (rest.get(b.b as usize) - rest.get(b.a as usize)).length() }.max(1e-3);
            if !reshape {
                for &k in order {
                    let mut b = unsafe { bonds.get(k as usize) };
                    let (a, c) = (b.a as usize, b.b as usize);
                    let now = sp.d(pos[c] - pos[a]).length();
                    let strain = (now - b.len) / b.len;
                    let limit = YIELD_STRAIN * metal_strength_at(props, 0.5 * (temp[a] + temp[c]));
                    if strain.abs() > limit {
                        b.len += (now - b.len) * (1.0 - limit / strain.abs()) * FLOW;
                        unsafe { bonds.set(k as usize, b) };
                    }
                }
                return;
            }
            let yielded = order.iter().any(|&k| {
                let b = unsafe { bonds.get(k as usize) };
                (b.len - rest_len(&b)).abs() > 1e-4
            });
            if yielded {
                for pass in 0..RESHAPE_PASSES {
                    let fwd = pass % 2 == 0;
                    for k in 0..order.len() {
                        let bi = order[if fwd { k } else { order.len() - 1 - k }] as usize;
                        unsafe {
                            let b = bonds.get(bi);
                            let (ra, rb) = (rest.get(b.a as usize), rest.get(b.b as usize));
                            let d = rb - ra;
                            let l = d.length();
                            if l > 1e-5 {
                                let fix = d * ((l - b.len) / l * 0.5);
                                rest.set(b.a as usize, ra + fix);
                                rest.set(b.b as usize, rb - fix);
                            }
                        }
                    }
                }
            }
            for &k in order {
                let mut b = unsafe { bonds.get(k as usize) };
                b.len = rest_len(&b);
                unsafe { bonds.set(k as usize, b) };
            }
        });
    }

    /// Turn this frame's outside pushes into forces (per unit mass; a push of dx in a substep
    /// of length h is an acceleration of dx / h^2, averaged over the frame) and blend them into
    /// each particle's smoothed load. See `Params::load_smoothing`.
    pub(crate) fn smooth_loads(&mut self, dt: f32, h: f32) {
        let to_accel = 1.0 / (h * dt);
        let k = (dt / self.params.load_smoothing.max(dt)).min(1.0);
        (&mut self.load, &self.outside)
            .into_par_iter()
            .with_min_len(crate::sim::CHEAP_CHUNK)
            .for_each(|(l, o)| *l += (*o * to_accel - *l) * k);
    }

    /// Work out the tension or compression in every bond from this frame's outside forces
    /// (see the module notes), then snap the most overloaded bonds. `h` is the substep.
    /// Returns true if any bond snapped.
    ///
    /// `round` counts the re-solves within this frame: a body takes part in the first
    /// `crack_rounds x crack_speed` of them, so cracks in brittle glass can run further in one
    /// frame than in ice or stone.
    pub(crate) fn solve_stress(&mut self, dt: f32, h: f32, round: u32) -> bool {
        let sp = self.space();
        let n = self.len();
        if self.bonds.is_empty() || self.bodies.body_of.len() != n {
            return false;
        }
        let strength_scale = self.params.strength_scale;
        let iterations = self.params.stress_iterations;
        let crack_rate = self.params.crack_rate;
        let base_rounds = self.params.crack_rounds as f32;
        let _ = (dt, h);
        // Where the cracks are, and how many bonds every particle has left.
        let contacts = self.crack_contacts(&self.bonded_pairs());
        let (pos, mat, load, temp) = (&self.pos, &self.mat, &self.load, &self.temp);
        let wind = &self.wind;
        let progress = &self.progress;
        let bodies = &self.bodies;
        let bonds = SharedSlice::new(&mut self.bonds);
        let guess = SharedSlice::new(&mut self.stress_u);

        let breaks: Vec<u32> = bodies
            .ranges
            .par_iter()
            .zip(bodies.bond_ranges.par_iter())
            .flat_map_iter(|(&(s, e), &(bs, be))| {
                let m = &bodies.members[s as usize..e as usize];
                let order = &bodies.bond_order[bs as usize..be as usize];
                let count = m.len();
                let mut snapped = Vec::new();
                // The body's material sets how much its bonds take (bonds only join equals).
                let props = mat[m[0] as usize].props();
                let limits = props.strength.unwrap_or(crate::sim::Strength { tensile: f32::INFINITY, compressive: f32::INFINITY, crack_speed: 1.0 });
                if round as f32 >= base_rounds * limits.crack_speed {
                    return snapped.into_iter();
                }
                // Mostly too hot to crack (fresh from lava or molten glass; see `soft_above`):
                // the solve is skipped. Soft bonds can't snap, and a thin cooled crust on a mostly
                // molten slab isn't worth it: a big setting slab would otherwise run the full
                // solve every frame (it changes shape as it sets, so it never settles).
                // (Not metal: hot metal doesn't crack anyway, but it does bend, more easily the
                // hotter it is.)
                let ductile = props.ductility > 0.0;
                let soft_count = m.iter().filter(|&&i| temp[i as usize] > props.soft_above).count();
                let all_soft = !ductile && soft_count * 2 > count;
                if count < 3 || order.is_empty() || all_soft {
                    for &k in order {
                        // SAFETY: bonds are grouped by body, so each task writes its own.
                        let mut b = unsafe { bonds.get(k as usize) };
                        b.stress = 0.0;
                        unsafe { bonds.set(k as usize, b) };
                    }
                    return snapped.into_iter();
                }

                let (tensile, compressive) = (limits.tensile * strength_scale, limits.compressive * strength_scale);
                let soft_above = props.soft_above;
                let burns = props.burn.is_some();
                let grained = props.grain.is_some();

                // 1. Outside force on every particle, and the rigid motion they produce.
                let mut force = Vec::with_capacity(count);
                let mut mass = Vec::with_capacity(count);
                let o = pos[m[0] as usize];
                let (mut c, mut total_m, mut total_f) = (Vec2::ZERO, 0.0f32, Vec2::ZERO);
                for &i in m {
                    let i = i as usize;
                    let props = mat[i].props();
                    let mi = 1.0 / props.inv_mass;
                    // Gravity, what touches it, and the air's pressure on its surface.
                    let air = wind.get(i).map_or(Vec2::ZERO, |w| w.push);
                    let f = mi * (sp.gravity_at(pos[i]) * props.gravity_scale + load[i] + air);
                    force.push(f);
                    mass.push(mi);
                    c += sp.d(pos[i] - o) * mi;
                    total_m += mi;
                    total_f += f;
                }
                c = o + c / total_m;
                let accel = total_f / total_m;
                let (mut torque, mut inertia) = (0.0f32, 0.0f32);
                for (k, &i) in m.iter().enumerate() {
                    let r = sp.d(pos[i as usize] - c);
                    torque += r.x * force[k].y - r.y * force[k].x;
                    inertia += mass[k] * r.length_squared();
                }
                let spin_accel = if inertia > 1e-6 { torque / inertia } else { 0.0 };

                // 2. The force each particle must get from its bonds to move rigidly; the
                //    bond problem K u = -f_internal is solved for spring displacements u.
                let mut rhs = Vec::with_capacity(count);
                for (k, &i) in m.iter().enumerate() {
                    let r = sp.d(pos[i as usize] - c);
                    let a = accel + Vec2::new(-spin_accel * r.y, spin_accel * r.x);
                    rhs.push(-(mass[k] * a - force[k]));
                }
                // The springs can't resist sliding or turning the whole body, so any leftover
                // net force or torque in the right-hand side (rounding) would make the solve
                // drift without bound. Remove it, and the same motions from the solution.
                let offsets: Vec<Vec2> = m.iter().map(|&i| sp.d(pos[i as usize] - c)).collect();
                let remove_rigid = |v: &mut [Vec2]| {
                    let mean = v.iter().fold(Vec2::ZERO, |a, b| a + *b) / count as f32;
                    let (mut turn, mut norm) = (0.0f32, 0.0f32);
                    for (k, x) in v.iter_mut().enumerate() {
                        *x -= mean;
                        let r = offsets[k];
                        turn += r.x * x.y - r.y * x.x;
                        norm += r.length_squared();
                    }
                    let w = if norm > 1e-6 { turn / norm } else { 0.0 };
                    for (k, x) in v.iter_mut().enumerate() {
                        let r = offsets[k];
                        *x -= Vec2::new(-w * r.y, w * r.x);
                    }
                };
                remove_rigid(&mut rhs);
                let local = |i: u32| bodies.local[i as usize] as usize;
                let dirs: Vec<(usize, usize, Vec2)> = order
                    .iter()
                    .map(|&k| {
                        // SAFETY: bonds are grouped by body, so each task reads its own.
                        let b = unsafe { bonds.get(k as usize) };
                        let d = sp.d(pos[b.b as usize] - pos[b.a as usize]);
                        (local(b.a), local(b.b), d / d.length().max(1e-6))
                    })
                    .collect();
                // Besides the bonds, every particle has a very weak spring to its place in the
                // body. Shape matching really does hold each particle in place, and without
                // this a particle hanging by one bond (or two in a line) after some bonds snap
                // could swing freely in the spring model, sending the solve to infinity.
                let anchor = 1e-4f32;
                let apply = |v: &[Vec2], out: &mut [Vec2]| {
                    for (o, x) in out.iter_mut().zip(v) {
                        *o = *x * anchor;
                    }
                    for &(a, b, e) in &dirs {
                        let d = e * e.dot(v[a] - v[b]);
                        out[a] += d;
                        out[b] -= d;
                    }
                };

                // 3. Conjugate gradients, warm-started from last frame's displacements.
                // SAFETY: bodies are disjoint sets of particles, so each task owns its own.
                let mut u: Vec<Vec2> = m.iter().map(|&i| unsafe { guess.get(i as usize) }).collect();
                remove_rigid(&mut u);
                let mut ku = vec![Vec2::ZERO; count];
                apply(&u, &mut ku);
                let mut r: Vec<Vec2> = rhs.iter().zip(&ku).map(|(b, k)| *b - *k).collect();
                let mut p = r.clone();
                let mut rs: f32 = r.iter().map(|x| x.length_squared()).sum();
                let scale: f32 = rhs.iter().map(|x| x.length_squared()).sum::<f32>().max(1e-6);
                let mut ap = vec![Vec2::ZERO; count];
                // CG needs about as many steps as the body is particles across to carry a load
                // from one side to the other; stopped short, the leftover error reads as random
                // stress all through a big block, which then cracked everywhere at once.
                // Capped: a body too big to converge in one frame carries on from here next frame.
                // Brittle materials (`crack_speed` above 1) also get about as many steps as the
                // body is long: a thin glass pane only cracks right through if its solve settles
                // before the brief impact load fades. (Ice and stone keep the plain count.)
                let extent = if limits.crack_speed > 1.0 {
                    offsets.iter().fold(0.0f32, |a, r| a.max(r.length())) * 2.0 / DIAMETER
                } else {
                    0.0
                };
                let steps = iterations.max((((5.0 * (count as f32).sqrt()).max(3.0 * extent)) as u32).min(300));
                for _ in 0..steps {
                    if rs <= 1e-8 * scale {
                        break;
                    }
                    apply(&p, &mut ap);
                    let pap: f32 = p.iter().zip(&ap).map(|(a, b)| a.dot(*b)).sum();
                    if pap.abs() < 1e-12 {
                        break;
                    }
                    let alpha = rs / pap;
                    for k in 0..count {
                        u[k] += p[k] * alpha;
                        r[k] -= ap[k] * alpha;
                    }
                    let rs_new: f32 = r.iter().map(|x| x.length_squared()).sum();
                    let beta = rs_new / rs;
                    for k in 0..count {
                        p[k] = r[k] + p[k] * beta;
                    }
                    rs = rs_new;
                }
                // Only act on a solve that got close: an unconverged one reads as random stress
                // all through the body (a slab that snow keeps sintering onto changes shape
                // every frame, and its solve needs a few frames to catch up). It still keeps
                // its displacements, so the next frame carries on from here.
                let converged = rs <= 1e-2 * scale;
                remove_rigid(&mut u);
                for (k, &i) in m.iter().enumerate() {
                    unsafe { guess.set(i as usize, u[k]) };
                }

                // 4. Stress. Single bond forces mislead: squashing a triangle of bonds from
                //    above stretches its base, so a block that was only being pressed down
                //    showed tension everywhere and cracked all over. Instead the bond forces
                //    around each particle are averaged into a stress tensor (sum of f e (x) e,
                //    rescaled for particles on the surface with fewer bonds), and each bond is
                //    judged by the normal stress across the plane square to it: tension there
                //    opens a crack along that plane, the way real ice fails.
                let force: Vec<f32> = dirs.iter().map(|&(a, b, e)| e.dot(u[b] - u[a])).collect(); // > 0: tension
                let mut tensor = vec![(0.0f32, 0.0f32, 0.0f32); count];
                let mut bonds_at = vec![0u8; count];
                for (k, &(a, b, e)) in dirs.iter().enumerate() {
                    let f = force[k] * 0.5;
                    let add = (f * e.x * e.x, f * e.x * e.y, f * e.y * e.y);
                    for p in [a, b] {
                        tensor[p].0 += add.0;
                        tensor[p].1 += add.1;
                        tensor[p].2 += add.2;
                        bonds_at[p] = bonds_at[p].saturating_add(1);
                    }
                }
                for (s, &d) in tensor.iter_mut().zip(&bonds_at) {
                    let fill = (6.0 / d.max(1) as f32).min(2.0);
                    *s = (s.0 * fill, s.1 * fill, s.2 * fill);
                }
                let mut over: Vec<(f32, u32)> = Vec::new();
                for (k, &bi) in order.iter().enumerate() {
                    let (a, b, e) = dirs[k];
                    let (sa, sb) = (tensor[a], tensor[b]);
                    let s = ((sa.0 + sb.0) * 0.5, (sa.1 + sb.1) * 0.5, (sa.2 + sb.2) * 0.5);
                    let t = s.0 * e.x * e.x + 2.0 * s.1 * e.x * e.y + s.2 * e.y * e.y;
                    let mut bond = unsafe { bonds.get(bi as usize) };
                    // Charring weakens a burning material (fuel used, in `progress`, down to 20%).
                    let char = if burns { 1.0 - 0.8 * progress[bond.a as usize].max(progress[bond.b as usize]).min(1.0) } else { 1.0 };
                    let strength = bond.strength * char;
                    let mut ratio = if t > 0.0 { t / (tensile * strength) } else { t / (compressive * strength) };
                    // Between the fibres of a grained material the layers also give way when
                    // they slide past each other (shear across the bond's plane), which is how
                    // wood splits lengthwise and splinters.
                    if grained && !bond.along {
                        let shear = (s.2 - s.0) * e.x * e.y + s.1 * (e.x * e.x - e.y * e.y);
                        let slip = shear.abs() / (tensile * strength);
                        if slip > ratio.abs() {
                            ratio = slip;
                        }
                    }
                    // Hot metal is weaker (and so bends sooner).
                    if ductile {
                        ratio /= metal_strength_at(props, 0.5 * (temp[bond.a as usize] + temp[bond.b as usize]));
                    }
                    bond.stress = ratio;
                    unsafe { bonds.set(bi as usize, bond) };
                    // Stress concentrates at the tip of a crack.
                    let tips = (contacts[bond.a as usize].1 > 0) as u32 + (contacts[bond.b as usize].1 > 0) as u32;
                    let felt = ratio.abs() * (1.0 + CRACK_TIP * tips as f32);
                    // Too hot to be brittle: it has only just set (see `soft_above`).
                    let soft = !ductile && temp[bond.a as usize].max(temp[bond.b as usize]) > soft_above;
                    // Metal bends instead of cracking (see `yield_metal`): it tears only once bent
                    // past its ductility.
                    let mut tough = false;
                    if ductile {
                        tough = (bond.len / bond.rest - 1.0).abs() < props.ductility;
                    }
                    if felt > 1.0 && converged && !soft && !tough {
                        over.push((felt, bi));
                    }
                }
                // Only the worst few snap per frame, so cracks run instead of the body crumbling.
                over.sort_by(|x, y| y.0.total_cmp(&x.0));
                let limit = ((order.len() as f32 * crack_rate * limits.crack_speed).ceil() as usize).max(1);
                // New cracks start in only a few places per round; everything else that snaps
                // has to be at the tip of an existing crack, so breaks grow into thin running
                // lines instead of a band of scattered damage.
                let mut starts = ((1 + count / 2000) as f32 * limits.crack_speed) as usize;
                for &(_, k) in &over {
                    if snapped.len() >= limit {
                        break;
                    }
                    // SAFETY: bonds and their particles belong to this task's body.
                    let b = unsafe { bonds.get(k as usize) };
                    let (a, c) = (b.a as usize, b.b as usize);
                    let at_tip = contacts[a].1 > 0 || contacts[c].1 > 0;
                    if !at_tip {
                        if starts == 0 {
                            continue;
                        }
                        starts -= 1;
                    }
                    snapped.push(k);
                }
                snapped.into_iter()
            })
            .collect();

        if breaks.is_empty() {
            return false;
        }
        let mut gone = vec![false; self.bonds.len()];
        for k in breaks {
            gone[k as usize] = true;
        }
        if self.sound.listening() {
            let snapped: Vec<(usize, usize)> = self.bonds.iter().zip(&gone).filter(|(_, x)| **x).map(|(b, _)| (b.a as usize, b.b as usize)).collect();
            for (a, b) in snapped {
                self.snap_sound(a, b);
            }
        }
        let mut k = gone.iter();
        self.bonds.retain(|_| !*k.next().unwrap());
        self.bodies_dirty = true;
        true
    }

    /// True for ice that is part of a solid body; loose ice particles and tiny chunks count
    /// as snow (they're drawn differently).
    pub fn is_solid_ice(&self, i: usize) -> bool {
        self.mat[i] == Material::Ice && self.is_solid(i)
    }

    /// True for a particle of a bondable material (ice, stone, glass) that is part of a solid
    /// body, rather than a loose bit (snow, rubble).
    pub fn is_solid(&self, i: usize) -> bool {
        let m = self.mat[i];
        m.is_bondable() && !self.bodies.is_loose(i, m)
    }

    /// For drawing: which particles show as snow. Loose ice does, except bits sealed inside
    /// solid ice (see `SEALED`), which show as the ice around them.
    pub fn snow_mask(&self) -> Vec<bool> {
        let sp = self.space();
        let n = self.len();
        let lists = self.neighbor_count.len() == n && self.bodies.body_of.len() == n;
        let touch2 = (CRACK_TOUCH * DIAMETER).powi(2);
        (0..n)
            .into_par_iter()
            .with_min_len(crate::sim::CHEAP_CHUNK)
            .map(|i| {
                if self.mat[i] != Material::Ice || self.is_solid_ice(i) {
                    return false;
                }
                if !lists {
                    return true;
                }
                let solid = self.neighbors[i * MAX_NEIGHBORS..i * MAX_NEIGHBORS + self.neighbor_count[i] as usize]
                    .iter()
                    .filter(|&&j| {
                        let j = j as usize;
                        j < n && self.is_solid_ice(j) && sp.d(self.pos[i] - self.pos[j]).length_squared() < touch2
                    })
                    .count() as u32;
                solid < SEALED
            })
            .collect()
    }

    /// Every bonded pair as (lower index, higher index), sorted for binary search. Reuses the
    /// list made at the last body rebuild when no bond has changed since (`bodies_dirty` is
    /// set by every change to the bonds); the stress rounds, welding, sintering and crack
    /// drawing each needed it, and sorting tens of thousands of bonds each time added up.
    fn bonded_pairs(&self) -> std::borrow::Cow<'_, [(u32, u32)]> {
        if !self.bodies_dirty && self.bond_pairs.len() == self.bonds.len() {
            std::borrow::Cow::Borrowed(&self.bond_pairs)
        } else {
            std::borrow::Cow::Owned(self.sort_bond_pairs())
        }
    }

    fn sort_bond_pairs(&self) -> Vec<(u32, u32)> {
        let mut pairs: Vec<(u32, u32)> = self.bonds.iter().map(|b| (b.a.min(b.b), b.a.max(b.b))).collect();
        pairs.par_sort_unstable();
        pairs
    }

    /// For every particle, (particles of its own bondable material touching it, of which solid
    /// ones it is not bonded to). The second is non-zero along crack faces: where a body has split, or where two
    /// pieces rest against each other. Uses the last substep's neighbour lists.
    fn crack_contacts(&self, pairs: &[(u32, u32)]) -> Vec<(u8, u8)> {
        let sp = self.space();
        let n = self.len();
        if self.neighbor_count.len() != n || self.bodies.body_of.len() != n {
            return vec![(0, 0); n];
        }
        let touch2 = (CRACK_TOUCH * DIAMETER).powi(2);
        (0..n)
            .into_par_iter()
            .with_min_len(crate::sim::CHEAP_CHUNK)
            .map(|i| {
                let m = self.mat[i];
                if !m.is_bondable() {
                    return (0, 0);
                }
                let solid = self.is_solid(i);
                let (mut touching, mut open) = (0u8, 0u8);
                for &j in &self.neighbors[i * MAX_NEIGHBORS..i * MAX_NEIGHBORS + self.neighbor_count[i] as usize] {
                    let j = j as usize;
                    if j >= n || self.mat[j] != m || sp.d(self.pos[i] - self.pos[j]).length_squared() > touch2 {
                        continue;
                    }
                    touching += 1;
                    let key = (i.min(j) as u32, i.max(j) as u32);
                    if solid && self.is_solid(j) && pairs.binary_search(&key).is_err() {
                        open += 1;
                    }
                }
                (touching, open)
            })
            .collect()
    }

    /// The faces of cracks in solid ice, stone and glass, as line segments for drawing (with
    /// the material): for every touching pair of solid particles of one material without a
    /// bond between them, the stretch of boundary between
    /// the two (the edge of their cells in the packing, square to the line joining them).
    pub fn crack_faces(&self) -> Vec<(Vec2, Vec2, Material)> {
        let sp = self.space();
        let n = self.len();
        if self.bonds.is_empty() || self.neighbor_count.len() != n || self.bodies.body_of.len() != n {
            return Vec::new();
        }
        let pairs = self.bonded_pairs();
        let touch2 = (CRACK_TOUCH * DIAMETER).powi(2);
        // A hexagonal cell's edge is D / sqrt(3) long; a little longer so the pieces join up.
        let half = 0.33 * DIAMETER;
        (0..n)
            .into_par_iter()
            .with_min_len(crate::sim::CHEAP_CHUNK)
            .flat_map_iter(|i| {
                let mut out = Vec::new();
                if self.is_solid(i) {
                    for &j in &self.neighbors[i * MAX_NEIGHBORS..i * MAX_NEIGHBORS + self.neighbor_count[i] as usize] {
                        let j = j as usize;
                        if j <= i || j >= n || self.mat[j] != self.mat[i] || !self.is_solid(j) {
                            continue;
                        }
                        let d = sp.d(self.pos[j] - self.pos[i]);
                        if d.length_squared() > touch2 || pairs.binary_search(&(i as u32, j as u32)).is_ok() {
                            continue;
                        }
                        let mid = self.pos[i] + d * 0.5;
                        let side = Vec2::new(-d.y, d.x).normalize_or_zero() * half;
                        out.push((mid - side, mid + side, self.mat[i]));
                    }
                }
                out.into_iter()
            })
            .collect()
    }

    /// For drawing: each particle's grain direction (from its fibre bonds, averaged as an
    /// orientation, since a fibre has no front or back), or zero if it has no grain.
    pub fn grain_dirs(&self) -> Vec<Vec2> {
        let sp = self.space();
        let n = self.len();
        let mut acc = vec![Vec2::ZERO; n];
        for b in self.bonds.iter().filter(|b| b.along) {
            let (a, c) = (b.a as usize, b.b as usize);
            if a >= n || c >= n {
                continue;
            }
            let d = sp.d(self.pos[c] - self.pos[a]).normalize_or_zero();
            // Doubled angle: d and -d count as the same direction.
            let o = Vec2::new(d.x * d.x - d.y * d.y, 2.0 * d.x * d.y);
            acc[a] += o;
            acc[c] += o;
        }
        acc.into_iter()
            .map(|o| if o.length_squared() < 1e-8 { Vec2::ZERO } else { Vec2::from_angle(o.y.atan2(o.x) * 0.5) })
            .collect()
    }

    /// How far each bonded particle has turned from its rest shape (radians; 0 if unbonded),
    /// from the bonds around it, so a texture drawn at that angle turns with its piece and
    /// follows a bend.
    pub fn turns(&self) -> Vec<f32> {
        let sp = self.space();
        let n = self.len();
        let mut acc = vec![Vec2::ZERO; n];
        for b in &self.bonds {
            let (a, c) = (b.a as usize, b.b as usize);
            if a >= n || c >= n {
                continue;
            }
            let now = sp.d(self.pos[c] - self.pos[a]);
            let was = self.rest[c] - self.rest[a];
            // The turn from `was` to `now`, as a unit complex number.
            let t = Vec2::new(was.dot(now), was.perp_dot(now)).normalize_or_zero();
            acc[a] += t;
            acc[c] += t;
        }
        acc.into_iter().map(|t| if t.length_squared() < 1e-8 { 0.0 } else { t.y.atan2(t.x) }).collect()
    }

    /// Every bond as (particle a, particle b, load fraction: + tension, - compression).
    pub fn bond_loads(&self) -> impl Iterator<Item = (usize, usize, f32)> + '_ {
        self.bonds.iter().map(|b| (b.a as usize, b.b as usize, b.stress))
    }

    /// Number of rigid ice bodies and bonds (for the overlay).
    pub fn ice_stats(&self) -> (usize, usize) {
        (self.bodies.ranges.len(), self.bonds.len())
    }

    /// For debugging the stress solve: (total weight, total measured outside force) of all
    /// body particles over the last frame, as vectors (y down).
    pub fn body_force_totals(&self, dt: f32) -> (Vec2, Vec2) {
        let h = dt / self.params.substeps.max(1) as f32;
        let (mut weight, mut push) = (Vec2::ZERO, Vec2::ZERO);
        for i in 0..self.len() {
            if self.bodies.body_of.get(i).copied().unwrap_or(u32::MAX) == u32::MAX {
                continue;
            }
            let props = self.mat[i].props();
            let m = 1.0 / props.inv_mass;
            weight += self.params.gravity * props.gravity_scale * m;
            push += self.outside.get(i).copied().unwrap_or(Vec2::ZERO) * (m / (h * dt));
        }
        (weight, push)
    }

    /// The most loaded bond, as a fraction of its breaking load (for tests and the overlay).
    pub fn max_bond_load(&self) -> f32 {
        self.bonds.iter().map(|b| b.stress.abs()).fold(0.0, f32::max)
    }
}
