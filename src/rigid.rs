//! Ice as breakable rigid bodies, with internal stress.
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

use crate::sim::{DIAMETER, MAX_NEIGHBORS, Material, RADIUS, SharedSlice, World};
use glam::Vec2;
use rayon::prelude::*;

/// Bodies with fewer particles than this look like snow rather than solid ice.
pub const MIN_SOLID: u32 = 6;

/// Ice particles closer than this when they freeze (or are painted) get bonded.
pub const BOND_RANGE: f32 = 1.2 * DIAMETER;

#[derive(Clone, Copy, Debug)]
pub struct Bond {
    pub a: u32,
    pub b: u32,
    pub rest: f32,
    /// This bond's strength relative to the material's (0.7..1.3).
    pub strength: f32,
    /// Load as a fraction of what breaks it: positive = tension, negative = compression.
    pub stress: f32,
}

impl Bond {
    fn new(a: usize, b: usize, rest: f32) -> Self {
        // A fixed pseudo-random strength per pair, so cracks have weak paths to follow.
        let mut h = (a as u32).wrapping_mul(0x9E37_79B9) ^ (b as u32).wrapping_mul(0x85EB_CA6B);
        h ^= h >> 15;
        h = h.wrapping_mul(0x2C1B_3C6D);
        h ^= h >> 12;
        let r = (h & 0xFFFF) as f32 / 65535.0;
        Bond { a: a as u32, b: b as u32, rest: rest.max(0.5 * DIAMETER), strength: 0.7 + 0.6 * r, stress: 0.0 }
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
    /// True if particle `i` (of material `m`) is loose ice: not in a body of at least
    /// `MIN_SOLID` particles. Loose ice behaves and looks like snow.
    #[inline]
    pub fn is_snow(&self, i: usize, m: Material) -> bool {
        if m != Material::Ice {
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
        self.rebase.retain_mut(|i| {
            let n = new_index[*i as usize];
            *i = n;
            n != u32::MAX
        });
        self.bodies_dirty = true;
    }

    /// Bond freshly added ice particles (indices from `first` on) to every ice particle they
    /// touch, old or new. Used when ice is painted.
    pub(crate) fn bond_new_ice(&mut self, first: usize) {
        self.grid.build(&self.pos);
        self.grid_valid = true;
        let r2 = BOND_RANGE * BOND_RANGE;
        let mut fresh = Vec::new();
        for i in first..self.len() {
            if self.mat[i] != Material::Ice {
                continue;
            }
            let pi = self.pos[i];
            self.grid.for_each_near(pi, |j| {
                // Pairs of new particles are bonded once, from the lower index.
                if j == i || self.mat[j] != Material::Ice || (j >= first && j < i) {
                    return;
                }
                let d2 = pi.distance_squared(self.pos[j]);
                if d2 < r2 {
                    fresh.push(Bond::new(i, j, d2.sqrt()));
                }
            });
            self.rebase.push(i as u32);
        }
        self.bonds.extend(fresh);
        self.bodies_dirty = true;
    }

    /// Bond particles that just froze to the ice around them, using the current neighbour
    /// lists. `frozen` must be sorted.
    pub(crate) fn bond_frozen(&mut self, frozen: &[usize]) {
        let r2 = BOND_RANGE * BOND_RANGE;
        let mut is_new = vec![false; self.len()];
        for &i in frozen {
            is_new[i] = true;
        }
        for &i in frozen {
            let list = &self.neighbors[i * MAX_NEIGHBORS..i * MAX_NEIGHBORS + self.neighbor_count[i] as usize];
            for &j in list {
                let j = j as usize;
                if self.mat[j] != Material::Ice || (is_new[j] && j < i) {
                    continue;
                }
                let d2 = self.pos[i].distance_squared(self.pos[j]);
                if d2 < r2 {
                    self.bonds.push(Bond::new(i, j, d2.sqrt()));
                }
            }
            self.rebase.push(i as u32);
        }
        self.bodies_dirty = true;
    }

    /// Drop every bond that has a particle which is no longer ice (it melted).
    pub(crate) fn drop_melted_bonds(&mut self) {
        let mat = &self.mat;
        self.bonds.retain(|b| mat[b.a as usize] == Material::Ice && mat[b.b as usize] == Material::Ice);
        self.bodies_dirty = true;
    }

    /// Group bonded particles into bodies (union-find over the bonds). Bodies that gained
    /// particles take their current shape as the new rest shape; bodies that only split keep
    /// their rest shapes.
    pub(crate) fn rebuild_bodies(&mut self) {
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
                for &i in &members[s as usize..e as usize] {
                    self.rest[i as usize] = self.pos[i as usize];
                }
            }
        }
        self.rebase.clear();
        self.bodies = Bodies { members, ranges, body_of, local, bond_order, bond_ranges };
        self.bodies_dirty = false;
    }

    /// Backstop for extreme distortion within one substep: snap bonds stretched or squashed
    /// by more than `ice_strength` of their rest length. Normal breaking is stress-based (see
    /// `solve_stress`). Returns true if any broke.
    pub(crate) fn break_bonds(&mut self) -> bool {
        let limit = self.params.ice_strength;
        let pos = &self.pos;
        let broken: Vec<bool> = self
            .bonds
            .par_iter()
            .with_min_len(4096)
            .map(|b| {
                let d = pos[b.a as usize].distance(pos[b.b as usize]);
                ((d - b.rest) / b.rest).abs() > limit
            })
            .collect();
        if !broken.iter().any(|&x| x) {
            return false;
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
        (&mut self.outside, &self.pos, &self.free)
            .into_par_iter()
            .enumerate()
            .with_min_len(crate::sim::CHEAP_CHUNK)
            .for_each(|(i, (o, p, f))| {
                if body_of.get(i).copied().unwrap_or(u32::MAX) != u32::MAX {
                    *o += *p - *f;
                }
            });
    }

    /// Pull every body's particles towards its best-fit rigid placement of the rest shape.
    ///
    /// The placement is shifted as a whole so that no particle ends up outside the box.
    /// Without that, the box walls and the shape fought every substep (the walls squash the
    /// bottom row up, the shape pushes it back down) and the body bounced off the floor like
    /// a spring. That shift is the floor (or wall) holding the whole body up, so it is
    /// recorded as an outside push on the particles actually touching the box.
    pub(crate) fn match_shapes(&mut self) {
        let stiffness = self.params.ice_stiffness;
        let (members, rest) = (&self.bodies.members, &self.rest);
        let lo = Vec2::splat(RADIUS);
        let hi = Vec2::new(self.width, self.height) - lo;
        let pos = SharedSlice::new(&mut self.pos);
        let outside = SharedSlice::new(&mut self.outside);
        self.bodies.ranges.par_iter().for_each(|&(s, e)| {
            let m = &members[s as usize..e as usize];
            if m.len() < 2 {
                return;
            }
            // Centres are averaged relative to the body's first particle, in f64: summing raw
            // world positions of a large body in f32 loses about as much precision as one
            // substep of falling, which held long bodies in mid-air.
            // SAFETY: bodies are disjoint sets of particles, so each task owns its own.
            let (o, o0) = (unsafe { pos.get(m[0] as usize) }, rest[m[0] as usize]);
            let (mut sx, mut sy, mut rx, mut ry) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
            for &i in m {
                let p = unsafe { pos.get(i as usize) } - o;
                let q = rest[i as usize] - o0;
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
                let p = unsafe { pos.get(i as usize) } - c;
                let q = rest[i as usize] - c0;
                dot += (p.x * q.x + p.y * q.y) as f64;
                cross += (p.y * q.x - p.x * q.y) as f64;
            }
            let (sin, cos) = (cross.atan2(dot) as f32).sin_cos();
            let rotate = |q: Vec2| Vec2::new(cos * q.x - sin * q.y, sin * q.x + cos * q.y);
            // Shift needed to keep the rigid placement inside the box.
            let (mut below, mut above) = (Vec2::ZERO, Vec2::ZERO);
            for &i in m {
                let goal = c + rotate(rest[i as usize] - c0);
                below = below.max(lo - goal);
                above = above.max(goal - hi);
            }
            let shift = below - above;
            if shift != Vec2::ZERO {
                // Spread the whole body's support over the particles touching the box.
                let touching = m
                    .iter()
                    .filter(|&&i| {
                        let g = c + rotate(rest[i as usize] - c0) + shift;
                        g.x <= lo.x + 0.05 || g.y <= lo.y + 0.05 || g.x >= hi.x - 0.05 || g.y >= hi.y - 0.05
                    })
                    .count()
                    .max(1);
                let share = shift * (m.len() as f32 / touching as f32);
                for &i in m {
                    let g = c + rotate(rest[i as usize] - c0) + shift;
                    if g.x <= lo.x + 0.05 || g.y <= lo.y + 0.05 || g.x >= hi.x - 0.05 || g.y >= hi.y - 0.05 {
                        // SAFETY: as above.
                        unsafe { outside.set(i as usize, outside.get(i as usize) + share) };
                    }
                }
            }
            for &i in m {
                let goal = c + rotate(rest[i as usize] - c0) + shift;
                // SAFETY: as above.
                unsafe {
                    let x = pos.get(i as usize);
                    pos.set(i as usize, x + (goal - x) * stiffness);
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
        let (members, pos, prev, free) = (&self.bodies.members, &self.pos, &self.prev, &self.free);
        let (mat, body_of) = (&self.mat, &self.bodies.body_of);
        let (nbrs, counts) = (&self.neighbors, &self.neighbor_count);
        let lo = Vec2::splat(RADIUS) + Vec2::splat(0.05);
        let hi = Vec2::new(self.width, self.height) - lo;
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
                c += pos[i as usize] - o;
                // SAFETY: bodies are disjoint sets of particles, so each task owns its own.
                v += unsafe { vel.get(i as usize) };
            }
            c = o + c * inv;
            v *= inv;
            let (mut spin, mut inertia) = (0.0f32, 0.0f32);
            for &i in m {
                let r = pos[i as usize] - c;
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
            let mut contacts: Vec<(usize, Vec2, Vec2)> = Vec::new();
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
                        contacts.push((i, n, Vec2::ZERO));
                    }
                }
                for &j in &nbrs[i * MAX_NEIGHBORS..i * MAX_NEIGHBORS + counts[i] as usize] {
                    let j = j as usize;
                    if body_of[j] == body || mat[j].is_fluid() || mat[j].is_gas() {
                        continue;
                    }
                    let d = p - pos[j];
                    let dist = d.length();
                    if dist < 1e-6 || dist > DIAMETER * 1.02 {
                        continue;
                    }
                    contacts.push((i, d / dist, (free[j] - prev[j]) * inv_h));
                }
            }
            if !contacts.is_empty() && inertia > 1e-6 {
                let mass = m.len() as f32;
                for _ in 0..4 {
                    for &(i, n, other) in &contacts {
                        // Only undo separation the solve created: the two were closing in
                        // before it.
                        let before = (free[i] - prev[i]) * inv_h - other;
                        if before.dot(n) >= 0.0 {
                            continue;
                        }
                        let r = pos[i] - c;
                        let vn = (v + Vec2::new(-w * r.y, w * r.x) - other).dot(n);
                        if vn <= 0.0 {
                            continue;
                        }
                        let rn = r.x * n.y - r.y * n.x;
                        let j = -vn / (1.0 / mass + rn * rn / inertia);
                        v += n * (j / mass);
                        w += rn * j / inertia;
                    }
                }
            }
            for &i in m {
                let r = pos[i as usize] - c;
                // SAFETY: as above.
                unsafe { vel.set(i as usize, v + Vec2::new(-w * r.y, w * r.x)) };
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
    pub(crate) fn solve_stress(&mut self, dt: f32, h: f32) -> bool {
        let n = self.len();
        if self.bonds.is_empty() || self.bodies.body_of.len() != n {
            return false;
        }
        let g = self.params.gravity;
        let tensile = self.params.ice_tensile;
        let compressive = self.params.ice_compressive;
        let iterations = self.params.stress_iterations;
        let crack_rate = self.params.crack_rate;
        let _ = (dt, h);
        let (pos, mat, load) = (&self.pos, &self.mat, &self.load);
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
                if count < 3 || order.is_empty() {
                    for &k in order {
                        // SAFETY: bonds are grouped by body, so each task writes its own.
                        let mut b = unsafe { bonds.get(k as usize) };
                        b.stress = 0.0;
                        unsafe { bonds.set(k as usize, b) };
                    }
                    return snapped.into_iter();
                }

                // 1. Outside force on every particle, and the rigid motion they produce.
                let mut force = Vec::with_capacity(count);
                let mut mass = Vec::with_capacity(count);
                let o = pos[m[0] as usize];
                let (mut c, mut total_m, mut total_f) = (Vec2::ZERO, 0.0f32, Vec2::ZERO);
                for &i in m {
                    let i = i as usize;
                    let props = mat[i].props();
                    let mi = 1.0 / props.inv_mass;
                    let f = mi * (g * props.gravity_scale + load[i]);
                    force.push(f);
                    mass.push(mi);
                    c += (pos[i] - o) * mi;
                    total_m += mi;
                    total_f += f;
                }
                c = o + c / total_m;
                let accel = total_f / total_m;
                let (mut torque, mut inertia) = (0.0f32, 0.0f32);
                for (k, &i) in m.iter().enumerate() {
                    let r = pos[i as usize] - c;
                    torque += r.x * force[k].y - r.y * force[k].x;
                    inertia += mass[k] * r.length_squared();
                }
                let spin_accel = if inertia > 1e-6 { torque / inertia } else { 0.0 };

                // 2. The force each particle must get from its bonds to move rigidly; the
                //    bond problem K u = -f_internal is solved for spring displacements u.
                let mut rhs = Vec::with_capacity(count);
                for (k, &i) in m.iter().enumerate() {
                    let r = pos[i as usize] - c;
                    let a = accel + Vec2::new(-spin_accel * r.y, spin_accel * r.x);
                    rhs.push(-(mass[k] * a - force[k]));
                }
                // The springs can't resist sliding or turning the whole body, so any leftover
                // net force or torque in the right-hand side (rounding) would make the solve
                // drift without bound. Remove it, and the same motions from the solution.
                let offsets: Vec<Vec2> = m.iter().map(|&i| pos[i as usize] - c).collect();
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
                        let d = pos[b.b as usize] - pos[b.a as usize];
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
                for _ in 0..iterations {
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
                remove_rigid(&mut u);
                for (k, &i) in m.iter().enumerate() {
                    unsafe { guess.set(i as usize, u[k]) };
                }

                // 4. Bond forces, as fractions of what breaks them; collect the overloaded.
                let mut over: Vec<(f32, u32)> = Vec::new();
                for (k, &bi) in order.iter().enumerate() {
                    let (a, b, e) = dirs[k];
                    let t = e.dot(u[b] - u[a]); // > 0: stretched (tension)
                    let mut bond = unsafe { bonds.get(bi as usize) };
                    let ratio = if t > 0.0 { t / (tensile * bond.strength) } else { t / (compressive * bond.strength) };
                    bond.stress = ratio;
                    unsafe { bonds.set(bi as usize, bond) };
                    if ratio.abs() > 1.0 {
                        over.push((ratio.abs(), bi));
                    }
                }
                // Only the worst few snap per frame, so cracks run instead of the body crumbling.
                over.sort_by(|x, y| y.0.total_cmp(&x.0));
                let limit = ((order.len() as f32 * crack_rate).ceil() as usize).max(1);
                snapped.extend(over.iter().take(limit).map(|&(_, k)| k));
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
        let mut k = gone.iter();
        self.bonds.retain(|_| !*k.next().unwrap());
        self.bodies_dirty = true;
        true
    }

    /// True for ice that is part of a solid body; loose ice particles and tiny chunks count
    /// as snow (they're drawn differently).
    pub fn is_solid_ice(&self, i: usize) -> bool {
        self.mat[i] == Material::Ice && !self.bodies.is_snow(i, Material::Ice)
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
