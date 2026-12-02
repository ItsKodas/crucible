//! Temperature: heat conduction between touching particles, cooling to the air, and phase
//! changes.
//!
//! Heat flows between neighbours in proportion to their temperature difference and a pair
//! conductance (the harmonic mean of the two materials' conductivities), and each particle's
//! temperature changes by that heat over its heat capacity. Every exchange is equal and
//! opposite, so heat is conserved apart from the slow exchange with the air at exposed
//! surfaces.
//!
//! Phase changes come from each material's table entry (`MaterialProps::melt` / `freeze`):
//! above its melting point a material becomes its molten (or gaseous) form, below its
//! freezing point its solid (or liquid) form. Each pair has a gap so nothing flickers:
//!   water -> ice below 0 deg C, but only where ice can start (`seeded`): next to a solid or
//!            the box wall, or anywhere below -10 deg C. Ice therefore grows inward from cold
//!            surfaces and seed crystals as a freezing front.
//!   ice   -> water once it has absorbed its latent heat (it holds at 0 deg C meanwhile)
//!   water -> steam above 100 deg C,   steam -> water below 90 deg C
//!   sand  -> molten glass above 1700, molten glass -> glass below 1400, glass -> molten
//!            glass above 1500
//!   lava  -> stone below 1100,        stone -> lava above 1200
//! Anything that sets into a bondable solid (ice, stone, glass) bonds to the same solid it
//! touches (see rigid.rs), and bonds go when a particle changes material.
use crate::sim::{
    AMBIENT_TEMP, DIAMETER, MAX_NEIGHBORS, Material, NEIGHBOR_CHUNK, RADIUS, WATER_H, World,
};
use glam::Vec2;
use rayon::prelude::*;

/// Heat conduction is integrated in this many small steps per frame, for stability.
const HEAT_STEPS: usize = 8;
/// A liquid that freezes from a seed (water) freezes anywhere once this far below its
/// freezing point.
const SEED_FREE_COLD: f32 = 10.0;

/// The temperature a particle shows to its neighbours. A melting solid with latent heat
/// (ice) holds at its melting point while it takes the heat in, though the heat it takes in
/// still raises its stored temperature; it only melts once that reaches the latent heat. So an
/// iceberg in warm water or air lasts, instead of melting as soon as it touches 0 deg C.
#[inline]
fn felt(m: Material, t: f32) -> f32 {
    let p = m.props();
    match p.melt {
        Some(melt) if p.latent > 0.0 => t.min(melt.at),
        _ => t,
    }
}

/// A neighbour this close counts as touching, for nucleating ice.
const TOUCH: f32 = 1.3 * DIAMETER;

impl World {
    pub(crate) fn conduct_heat(&mut self, dt: f32) {
        let n = self.len();
        if n == 0 || self.neighbor_count.len() != n {
            return;
        }
        let k_scale = self.params.conduction;
        let air = self.params.air_cooling;
        let h = dt / HEAT_STEPS as f32;
        let h2 = WATER_H * WATER_H;
        let mut next = vec![0.0f32; n];
        for _ in 0..HEAT_STEPS {
            let (pos, mat, temp) = (&self.pos, &self.mat, &self.temp);
            let (nbrs, counts) = (&self.neighbors, &self.neighbor_count);
            next.par_iter_mut().enumerate().with_min_len(NEIGHBOR_CHUNK).for_each(|(i, out)| {
                let pi = mat[i].props();
                let ti = felt(mat[i], temp[i]);
                let mut flow = 0.0;
                let mut near = 0.0f32;
                for &j in &nbrs[i * MAX_NEIGHBORS..i * MAX_NEIGHBORS + counts[i] as usize] {
                    let j = j as usize;
                    let r2 = (pos[i] - pos[j]).length_squared();
                    if r2 >= h2 {
                        continue;
                    }
                    let w = 1.0 - r2.sqrt() / WATER_H;
                    let (ki, kj) = (pi.conductivity, mat[j].props().conductivity);
                    let k = 2.0 * ki * kj / (ki + kj).max(1e-6);
                    flow += k_scale * k * w * (felt(mat[j], temp[j]) - ti);
                    near += 1.0;
                }
                // Exposed surfaces (few neighbours) also trade heat with the air. A gas is thin
                // by nature, so it would always count as exposed; it trades heat with the air
                // much more slowly, so a steam cloud lasts a few seconds before it rains out.
                let exposure = (1.0 - near / 10.0).clamp(0.0, 1.0) * pi.air;
                flow += air * exposure * pi.heat_capacity * (AMBIENT_TEMP - ti);
                *out = temp[i] + flow * h / pi.heat_capacity;
            });
            std::mem::swap(&mut self.temp, &mut next);
        }
    }

    pub(crate) fn change_phases(&mut self) {
        let n = self.len();
        if n == 0 || self.neighbor_count.len() != n {
            return;
        }
        // Decide everything from the state at the start of the pass, so a supercooled pool
        // freezes as a front over several frames instead of all at once in index order.
        let before = self.mat.clone();
        let (lo, hi) = (RADIUS + 0.6, (self.width - RADIUS - 0.6, self.height - RADIUS - 0.6));
        let touch2 = TOUCH * TOUCH;
        let mut set = Vec::new();
        let mut unset = false;
        for i in 0..n {
            let t = self.temp[i];
            let m = before[i];
            let p = m.props();
            let next = if let Some(melt) = p.melt.filter(|ph| t > ph.at + p.latent) {
                // Any stored latent heat went into melting: it starts just above the point.
                if p.latent > 0.0 {
                    self.temp[i] = melt.at + 0.5;
                }
                melt.to
            } else if let Some(freeze) = p.freeze.filter(|ph| t < ph.at) {
                if p.seeded && t >= freeze.at - SEED_FREE_COLD {
                    let x = self.pos[i];
                    let at_box = x.x < lo || x.y < lo || x.x > hi.0 || x.y > hi.1;
                    let list = &self.neighbors[i * MAX_NEIGHBORS..i * MAX_NEIGHBORS + self.neighbor_count[i] as usize];
                    let touches_solid = list.iter().any(|&j| {
                        let j = j as usize;
                        !before[j].is_fluid() && !before[j].is_gas() && self.pos[j].distance_squared(x) < touch2
                    });
                    if !at_box && !touches_solid {
                        continue;
                    }
                }
                freeze.to
            } else {
                continue;
            };
            if m.is_bondable() {
                unset = true;
            }
            if next.is_bondable() {
                set.push(i);
            }
            self.mat[i] = next;
            self.still[i] = 0;
            if let Some(p) = self.progress.get_mut(i) {
                *p = 0.0;
            }
        }
        if unset {
            self.drop_stale_bonds();
        }
        if !set.is_empty() {
            self.bond_set(&set);
        }
    }
}
/// A burning particle counts as touching the air if fewer than this many solid or liquid
/// neighbours surround it (a packed one has six), or nothing sits just above it.
const AIR_NEIGHBOURS: u32 = 6;

impl World {
    /// Fire. A flammable particle (`MaterialProps::burn`) hotter than its ignition point burns
    /// where it touches air: it heats itself towards its burning temperature, uses up its fuel
    /// (kept in `progress`) and, where there is room above it, throws off flames. Burnt
    /// through, it becomes its `into` form (wood: ash, oil: smoke). Buried or underwater it
    /// gets no air and doesn't burn, so fire eats into a log from the outside; water around it
    /// cools it below ignition and puts it out. Flames are hot, light gas that rise and fade to
    /// smoke (a phase change), and smoke thins out and is gone after a few seconds (`fades`). Runs
    /// once per frame on the last substep's neighbour lists.
    pub(crate) fn burn(&mut self, dt: f32) {
        let n = self.len();
        if n == 0 || self.neighbor_count.len() != n || self.progress.len() != n {
            return;
        }
        if !self.mat.iter().any(|m| m.props().burn.is_some() || m.props().fades.is_some()) {
            return;
        }
        let near2 = (1.3 * DIAMETER).powi(2);
        let room2 = (0.8 * DIAMETER).powi(2);
        let warm = 1.0 - (-1.5 * dt).exp();
        let mut flames = Vec::new();
        let mut burnt = Vec::new();
        for i in 0..n {
            let Some(b) = self.mat[i].props().burn else { continue };
            if self.temp[i] < b.ignite {
                continue;
            }
            let up = self.pos[i] - Vec2::new(0.0, DIAMETER);
            let (mut near, mut room_above, mut quenched) = (0u32, true, false);
            for &j in &self.neighbors[i * MAX_NEIGHBORS..i * MAX_NEIGHBORS + self.neighbor_count[i] as usize] {
                let j = j as usize;
                // Wet: touching water quenches it (held below boiling, and it can't burn).
                if j < n && self.mat[j] == Material::Water && self.pos[j].distance_squared(self.pos[i]) < near2 {
                    quenched = true;
                }
                // Gas and porous ash let air through.
                if j >= n || self.mat[j].is_gas() || self.mat[j].props().porous {
                    continue;
                }
                if self.pos[j].distance_squared(self.pos[i]) < near2 {
                    near += 1;
                }
                if self.pos[j].distance_squared(up) < room2 {
                    room_above = false;
                }
            }
            // (Liquid fuel floats on water and burns on its top, so only solids are quenched.)
            if quenched && !self.mat[i].is_fluid() {
                self.temp[i] = self.temp[i].min(95.0);
                continue;
            }
            if near >= AIR_NEIGHBOURS && !room_above {
                continue; // no air: it only smoulders, heated by what burns around it
            }
            self.progress[i] += dt / b.seconds;
            self.temp[i] += (b.heat - self.temp[i]).max(0.0) * warm;
            if room_above && self.rand() < b.flames * dt {
                let jitter = Vec2::new(self.rand() - 0.5, self.rand() - 0.5) * (0.4 * DIAMETER);
                flames.push(up + jitter);
            }
            if self.progress[i] >= 1.0 {
                burnt.push((i, b.into));
            }
        }
        let mut unbond = false;
        for &(i, into) in &burnt {
            unbond |= self.mat[i].is_bondable();
            self.mat[i] = into;
            self.progress[i] = 0.0;
            self.still[i] = 0;
        }
        if unbond {
            self.drop_stale_bonds();
        }
        // Flames die down into smoke after their lifetime, and smoke thins out and is gone
        // after its own (both kept in `progress`).
        for i in 0..n {
            let p = self.mat[i].props();
            if let Some((life, into)) = p.lifetime {
                self.progress[i] += dt / (life * (0.6 + 0.8 * self.tint[i]));
                if self.progress[i] >= 1.0 {
                    self.mat[i] = into;
                    self.progress[i] = 0.0;
                }
            } else if let Some(life) = p.fades {
                self.progress[i] += dt / (life * (0.6 + 0.8 * self.tint[i]));
            }
        }
        let keep: Vec<bool> = (0..n).map(|i| self.mat[i].props().fades.is_none() || self.progress[i] < 1.0).collect();
        self.retain_particles(&keep);
        for p in flames {
            if p.x > RADIUS && p.y > RADIUS && p.x < self.width - RADIUS && p.y < self.height - RADIUS {
                self.add(p, Material::Fire, Vec2::new(0.0, -15.0));
            }
        }
    }
}
