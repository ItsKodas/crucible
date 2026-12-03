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
}

/// A link between two particles, at rest `rest` apart.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Link {
    pub a: u32,
    pub b: u32,
    pub rest: f32,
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

/// Whether a particle of `m` can be the other end of a link (anything solid, but not a liquid
/// or a gas).
fn holds(m: Material) -> bool {
    !m.is_fluid() && !m.is_gas()
}

impl World {
    /// Tie the freshly added particles of flexible materials (from `first` on) to each other and
    /// to the solids they touch, by their materials' weaves.
    pub fn link_new(&mut self, first: usize) {
        let n = self.len();
        if (first..n).all(|i| self.mat[i].props().link.is_none()) {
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
        for i in first..n {
            let Some(kind) = self.mat[i].props().link else { continue };
            let mut near: Vec<(f32, usize)> = Vec::new();
            self.grid.for_each_near(self.pos[i], |j| {
                if j == i || j >= n {
                    return;
                }
                let d2 = sp.d(self.pos[j] - self.pos[i]).length_squared();
                let reach = if self.mat[j] == self.mat[i] { r2 } else { anchor2 };
                if d2 < reach && (self.mat[j] == self.mat[i] || holds(self.mat[j])) {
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
                self.links.push(Link { a: i as u32, b: j as u32, rest: d.length().max(DIAMETER) });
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
        let n_links = self.links.len();
        for pass in 0..PASSES {
            for step in 0..n_links {
                let k = if pass % 2 == 0 { step } else { n_links - 1 - step };
                let Link { a, b, rest } = self.links[k];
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
                if pass == 0 && len > rest * kind.snaps_at {
                    self.links[k].rest = -1.0;
                    snapped = true;
                    continue;
                }
                // String and fabric only hold against stretching: slack, a rope doesn't push.
                // (Rubber pushes back too: that is its spring.)
                if rest < 0.0 || (len < rest && kind.weave != Weave::Solid) {
                    continue;
                }
                let fix = d / len * ((len - rest) * kind.stiffness / (wa + wb));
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
        if snapped {
            if self.sound.listening() {
                let gone: Vec<(usize, usize)> = self.links.iter().filter(|l| l.rest < 0.0).map(|l| (l.a as usize, l.b as usize)).collect();
                for (a, b) in gone {
                    self.snap_sound(a, b);
                }
            }
            self.links.retain(|l| l.rest >= 0.0);
        }
        self.hang_from_anchors();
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
