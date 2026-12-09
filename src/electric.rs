//! Electricity. Metals, molten metal, water and plasma conduct; everything else insulates.
//! Current moves as sparks: a conductor sparked stays live for a few frames, then rests a
//! few more before it can be sparked again, and while live it sparks the idle conductors it
//! touches. So a spark runs down a wire as a pulse, and a battery (which sparks what it
//! touches every frame) sends a train of them. At high voltage a spark also jumps a small
//! gap to a conductor nearby, as an arc.
//!
//! While live, a conductor heats (by its resistance, and the fewer conductors around it to
//! share the current, the more: a thin wire glows where a thick bar only warms), lights what
//! burns beside it (setting off gunpowder and TNT; not live water, which doesn't spark), and
//! water splits into hydrogen and
//! oxygen, two to one. Sparks are kept by particle id (they last through the reordering of
//! particles), and are not part of undo.

use crate::brush::Area;
use crate::sim::{DIAMETER, MAX_NEIGHBORS, Material, World};
use glam::Vec2;

/// A conductor's spark: frames left live, then frames resting, and its voltage.
#[derive(Clone, Copy, Debug)]
pub struct Spark {
    pub life: u8,
    pub rest: u8,
    pub volts: f32,
}

/// An arc drawn this frame: a spark jumping a gap (from, to).
#[derive(Clone, Copy, Debug)]
pub struct Arc {
    pub a: Vec2,
    pub b: Vec2,
}

/// A lightning bolt to draw: its path (top down) and how long ago it struck (s).
#[derive(Clone, Debug)]
pub struct Bolt {
    pub pts: Vec<Vec2>,
    pub age: f32,
}

/// How long a bolt shows (s).
pub const BOLT_SHOW: f32 = 0.35;
/// Lightning strikes the highest conductor within this far (world units) of where it was
/// aimed, if there is one.
const STRIKE_REACH: f32 = 20.0;
/// Heat it leaves along its path, and where it strikes (enough to fuse sand into glass), within
/// `STRIKE_RADIUS` of that.
const PATH_HEAT: f32 = 1500.0;
const STRIKE_HEAT: f32 = 3200.0;
const STRIKE_RADIUS: f32 = 3.5;
/// The thunderclap: a blast of air where it strikes.
const THUNDER: f32 = 25000.0;

/// Frames a spark stays live, then rests.
pub const LIFE: u8 = 3;
const REST: u8 = 8;
/// How many conductors along a spark runs per frame.
const HOPS: usize = 10;
/// Conductors this close (diameters) touch.
const TOUCH: f32 = 1.4;
/// Above this voltage a spark jumps gaps, `JUMP_PER_VOLT` diameters further per volt, up to
/// `JUMP_MAX` (the most voltage is 10).
const JUMP_FROM: f32 = 4.0;
const JUMP_PER_VOLT: f32 = 0.45;
const JUMP_MAX: f32 = 3.6;
/// Heat a live conductor takes each frame per volt (deg C), times its resistance, shared
/// with the conductors touching it.
const JOULE: f32 = 6.0;
/// Chance each frame that a live conductor lights something that burns beside it, and how far
/// past its lighting point a spark heats it (well past: a metal beside it soaks heat away).
const IGNITE: f32 = 0.5;
const IGNITE_HEAT: f32 = 300.0;
/// Chance each frame that live water splits.
const SPLIT: f32 = 0.01;
/// Most and least voltage.
pub const MAX_VOLTS: f32 = 10.0;
pub const MIN_VOLTS: f32 = 1.0;

impl Material {
    /// How hard a conductor makes it for current (its heating), or None: an insulator.
    pub fn resistance(self) -> Option<f32> {
        use Material::*;
        Some(match self {
            Copper => 0.3,
            MoltenCopper => 0.5,
            Bronze => 0.7,
            MoltenBronze => 1.0,
            Tin => 0.9,
            MoltenTin => 1.2,
            Iron => 1.0,
            MoltenIron => 1.4,
            Steel => 1.2,
            MoltenSteel => 1.5,
            Water => 2.0,
            // (Salt water, acid and lye carry current better than plain water (much lower, and
            // a battery in salt water boils it in a flash); sodium is a good metal.)
            SaltWater | Acid | Lye => 1.5,
            Sodium => 0.6,
            MoltenSodium => 0.8,
            Plasma => 0.2,
            _ => return None,
        })
    }

    pub fn conducts(self) -> bool {
        self.resistance().is_some()
    }
}

impl World {
    /// Whether particle `i` is carrying current this frame.
    #[cfg(test)]
    pub fn is_live(&self, i: usize) -> bool {
        self.ids.get(i).and_then(|id| self.sparks.get(id)).is_some_and(|s| s.life > 0)
    }

    /// Spark conductor `i` at `volts`, if it is idle (not live, not resting). Whether it was.
    fn spark(&mut self, i: usize, volts: f32) -> bool {
        // (The GPU engine's electricity is voltages, not sparks: see power.rs.)
        if crate::gpu::active() {
            return self.charge(i, volts.clamp(MIN_VOLTS, MAX_VOLTS));
        }
        if !self.mat[i].conducts() {
            return false;
        }
        let Some(&id) = self.ids.get(i) else { return false };
        if self.sparks.contains_key(&id) {
            return false;
        }
        self.sparks.insert(id, Spark { life: LIFE, rest: REST, volts: volts.clamp(MIN_VOLTS, MAX_VOLTS) });
        true
    }

    /// The spark tool on `area`: conductors there are sparked; what burns there is lit.
    pub fn spark_in(&mut self, area: &Area, volts: f32) {
        for i in 0..self.len() {
            if !area.contains(self.pos[i]) {
                continue;
            }
            if self.mat[i].conducts() {
                self.spark(i, volts);
            } else if let Some(b) = self.mat[i].props().burn {
                self.temp[i] = self.temp[i].max(b.ignite + IGNITE_HEAT);
            }
        }
    }

    /// Particles touching `i` (within `TOUCH` diameters), from its neighbour list.
    fn touching(&self, i: usize) -> Vec<usize> {
        let n = self.len();
        let sp = self.space();
        let reach2 = (TOUCH * DIAMETER).powi(2);
        self.neighbors[i * MAX_NEIGHBORS..i * MAX_NEIGHBORS + self.neighbor_count[i] as usize]
            .iter()
            .map(|&j| j as usize)
            .filter(|&j| j < n && sp.d(self.pos[j] - self.pos[i]).length_squared() < reach2)
            .collect()
    }

    /// Idle conductors a spark at `i` with `volts` can jump to across a gap (beyond touching).
    fn jumps(&self, i: usize, volts: f32) -> Vec<usize> {
        let reach = (TOUCH + (volts - JUMP_FROM) * JUMP_PER_VOLT).min(JUMP_MAX);
        if volts <= JUMP_FROM || !self.grid_valid {
            return Vec::new();
        }
        let (n, sp, p) = (self.len(), self.space(), self.pos[i]);
        let (reach2, touch2) = ((reach * DIAMETER).powi(2), (TOUCH * DIAMETER).powi(2));
        let mut out = Vec::new();
        // (The grid's near search reaches about two diameters; look around a ring of points
        // too, to reach across the gap.)
        let ring = 2.0 * DIAMETER;
        for off in [Vec2::ZERO, Vec2::X, -Vec2::X, Vec2::Y, -Vec2::Y] {
            self.grid.for_each_near(p + off * ring, |j| {
                if j < n && j != i && self.mat[j].conducts() {
                    let d2 = sp.d(self.pos[j] - p).length_squared();
                    if d2 >= touch2 && d2 < reach2 && !out.contains(&j) {
                        out.push(j);
                    }
                }
            });
        }
        out
    }

    /// A jagged line from `a` to `b`: `levels` rounds of splitting each piece and pushing its
    /// middle sideways (by `sway` of its length, then less each round).
    fn jagged(&mut self, a: Vec2, b: Vec2, levels: usize, sway: f32) -> Vec<Vec2> {
        let mut pts = vec![a, b];
        let mut k = sway;
        for _ in 0..levels {
            let mut next = Vec::with_capacity(pts.len() * 2);
            for w in 0..pts.len() - 1 {
                let (p, q) = (pts[w], pts[w + 1]);
                next.push(p);
                let side = (q - p).perp().normalize_or_zero() * (self.rand() - 0.5) * k * p.distance(q);
                next.push((p + q) * 0.5 + side);
            }
            next.push(*pts.last().unwrap());
            pts = next;
            k *= 0.8;
        }
        let (w, h) = (self.width, self.height);
        pts.iter().map(|p| Vec2::new(p.x.clamp(0.5, w - 0.5), p.y.clamp(0.5, h - 0.5))).collect()
    }

    /// Lightning, aimed at `target`: a bolt from the top of the world to the highest conductor
    /// near it (metal draws it), or to the target. Everything along its path is heated and what
    /// burns there is lit; where it strikes it is far hotter (sand fuses into glass), current
    /// runs into what it hit at the most voltage, and a thunderclap of air goes out.
    pub fn lightning(&mut self, target: Vec2) {
        let reach2 = STRIKE_REACH * STRIKE_REACH;
        let mut end = target;
        let mut best = f32::MAX;
        for i in 0..self.len() {
            if self.mat[i].conducts() && self.mat[i] != Material::Water && self.pos[i].distance_squared(target) < reach2 && self.pos[i].y < best {
                best = self.pos[i].y;
                end = self.pos[i];
            }
        }
        let start = Vec2::new((end.x + (self.rand() - 0.5) * 30.0).clamp(1.0, self.width - 1.0), 0.5);
        let pts = self.jagged(start, end, 6, 0.5);
        // What is along the path, and at the strike.
        let segs: Vec<(Vec2, Vec2)> = pts.windows(2).map(|w| (w[0], w[1])).collect();
        let near = |p: Vec2| segs.iter().any(|&(a, b)| {
            let ab = b - a;
            let t = ((p - a).dot(ab) / ab.length_squared().max(1e-6)).clamp(0.0, 1.0);
            (a + ab * t).distance_squared(p) < 1.5 * 1.5
        });
        for i in 0..self.len() {
            let p = self.pos[i];
            let struck = p.distance(end) < STRIKE_RADIUS;
            if !struck && !near(p) {
                continue;
            }
            let heat = if struck { STRIKE_HEAT } else { PATH_HEAT };
            self.temp[i] = self.temp[i].max(heat);
            if struck {
                if crate::gpu::active() {
                    self.charge(i, crate::power::LIGHTNING_VOLTS);
                } else {
                    self.spark(i, MAX_VOLTS);
                }
            }
        }
        self.blast(end, 3.0, THUNDER);
        // A fork or two off the bolt, to see.
        let mut bolts = vec![Bolt { pts: pts.clone(), age: 0.0 }];
        for _ in 0..2 {
            let from = pts[(pts.len() / 4) + (self.rand() * pts.len() as f32 * 0.5) as usize];
            let dir = Vec2::new((self.rand() - 0.5) * 2.0, 0.6 + self.rand()).normalize() * (8.0 + 12.0 * self.rand());
            let fork = self.jagged(from, from + dir, 4, 0.5);
            bolts.push(Bolt { pts: fork, age: 0.0 });
        }
        self.bolts.extend(bolts);
    }

    /// Run the electricity for a frame (see the module's notes).
    pub(crate) fn electricity(&mut self, dt: f32) {
        self.arcs.clear();
        self.bolts.retain_mut(|b| {
            b.age += dt;
            b.age < BOLT_SHOW
        });
        let n = self.len();
        if n == 0 || self.neighbor_count.len() != n {
            return;
        }
        let batteries: Vec<usize> = (0..n).filter(|&i| self.mat[i] == Material::Battery).collect();
        if self.sparks.is_empty() && batteries.is_empty() {
            return;
        }
        let index: std::collections::HashMap<u32, usize> = self.ids.iter().enumerate().map(|(i, &id)| (id, i)).collect();
        // Sparks on particles that are gone, or that no longer conduct, go.
        self.sparks.retain(|id, _| index.get(id).is_some());
        // Batteries spark what they touch.
        let volts = self.params.voltage;
        for &b in &batteries {
            for j in self.touching(b) {
                self.spark(j, volts);
            }
        }
        // The sparks run on through what they touch (and jump gaps at high voltage).
        let mut frontier: Vec<usize> = self.sparks.iter().filter(|(_, s)| s.life > 0).filter_map(|(id, _)| index.get(id).copied()).collect();
        for _ in 0..HOPS {
            let mut next = Vec::new();
            for &i in &frontier {
                let Some(volts) = self.ids.get(i).and_then(|id| self.sparks.get(id)).map(|s| s.volts) else { continue };
                for j in self.touching(i) {
                    if self.spark(j, volts) {
                        next.push(j);
                    }
                }
                for j in self.jumps(i, volts) {
                    if self.spark(j, volts) {
                        self.arcs.push(Arc { a: self.pos[i], b: self.pos[j] });
                        next.push(j);
                    }
                }
            }
            if next.is_empty() {
                break;
            }
            frontier = next;
        }
        // What live current does: heat, light what burns beside it, split water.
        let live: Vec<(usize, f32)> = self.sparks.iter().filter(|(_, s)| s.life > 0).filter_map(|(id, s)| index.get(id).map(|&i| (i, s.volts))).collect();
        let mut split = Vec::new();
        for &(i, volts) in &live {
            let m = self.mat[i];
            let Some(r) = m.resistance() else { continue };
            let near = self.touching(i);
            let sharing = near.iter().filter(|&&j| self.mat[j].conducts()).count() as f32;
            self.temp[i] = (self.temp[i] + JOULE * volts * r / (1.0 + sharing)).min(crate::sim::HOTTEST);
            // (Current through water doesn't spark: the gas it splits off isn't lit by it.)
            for &j in near.iter().filter(|_| m != Material::Water) {
                if let Some(b) = self.mat[j].props().burn {
                    if !self.mat[j].conducts() && self.rand() < IGNITE {
                        self.temp[j] = self.temp[j].max(b.ignite + IGNITE_HEAT);
                    }
                }
            }
            if m == Material::Water && self.rand() < SPLIT * volts / 5.0 {
                split.push(i);
            }
        }
        for i in split {
            // Two hydrogen to every oxygen.
            self.mat[i] = if self.rand() < 2.0 / 3.0 { Material::Hydrogen } else { Material::Oxygen };
            self.still[i] = 0;
            if let Some(id) = self.ids.get(i) {
                self.sparks.remove(id);
            }
        }
        // Live sparks burn down, then rest, then go.
        self.sparks.retain(|_, s| {
            if s.life > 0 {
                s.life -= 1;
                true
            } else if s.rest > 1 {
                s.rest -= 1;
                true
            } else {
                false
            }
        });
    }
}
