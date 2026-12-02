//! Temperature: heat conduction between touching particles, cooling to the air, and phase
//! changes.
//!
//! Heat flows between neighbours in proportion to their temperature difference and a pair
//! conductance (the harmonic mean of the two materials' conductivities), and each particle's
//! temperature changes by that heat over its heat capacity. Every exchange is equal and
//! opposite, so heat is conserved apart from the slow exchange with the air at exposed
//! surfaces.
//!
//! Phase changes (each with a small gap so they don't flicker back and forth):
//!   water -> ice below 0 deg C, but only where ice can start: next to existing ice, a cold
//!            solid or the box wall, or anywhere below -10 deg C. Ice therefore grows inward
//!            from cold surfaces and seed crystals as a freezing front, and new ice bonds to
//!            the ice it grew from (see rigid.rs).
//!   ice   -> water once it has absorbed its latent heat (it holds at 0 deg C meanwhile)
//!   water -> steam above 100 deg C,   steam -> water below 90 deg C
//!   sand  -> lava above 1700 deg C,   lava  -> sand below 1400 deg C

use crate::sim::{
    AMBIENT_TEMP, DIAMETER, MAX_NEIGHBORS, Material, NEIGHBOR_CHUNK, RADIUS, WATER_H, World,
};
use rayon::prelude::*;

/// Heat conduction is integrated in this many small steps per frame, for stability.
const HEAT_STEPS: usize = 8;
/// Latent heat of melting, in degrees of the ice's own heat capacity. While melting, ice
/// stays at 0 deg C for heat flow, but the heat it takes in still raises its stored
/// temperature; it only turns to water once that reaches this many degrees. So an iceberg
/// in warm water or air lasts, instead of melting as soon as it touches 0 deg C.
const ICE_LATENT: f32 = 60.0;

/// The temperature a particle shows to its neighbours (melting ice holds at 0 deg C).
#[inline]
fn felt(m: Material, t: f32) -> f32 {
    if m == Material::Ice { t.min(0.0) } else { t }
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
                let exposure = (1.0 - near / 10.0).clamp(0.0, 1.0) * if mat[i].is_gas() { 0.06 } else { 1.0 };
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
        let mut frozen = Vec::new();
        let mut melted = false;
        for i in 0..n {
            let t = self.temp[i];
            let next = match before[i] {
                Material::Water if t < 0.0 => {
                    let p = self.pos[i];
                    let at_box = p.x < lo || p.y < lo || p.x > hi.0 || p.y > hi.1;
                    let list = &self.neighbors[i * MAX_NEIGHBORS..i * MAX_NEIGHBORS + self.neighbor_count[i] as usize];
                    let seeded = list.iter().any(|&j| {
                        let j = j as usize;
                        matches!(before[j], Material::Ice | Material::Wall | Material::Sand)
                            && self.pos[j].distance_squared(p) < touch2
                    });
                    if t < -10.0 || at_box || seeded {
                        Material::Ice
                    } else {
                        continue;
                    }
                }
                Material::Ice if t > ICE_LATENT => Material::Water,
                Material::Water if t > 100.0 => Material::Steam,
                Material::Steam if t < 90.0 => Material::Water,
                Material::Sand if t > 1700.0 => Material::Lava,
                Material::Lava if t < 1400.0 => Material::Sand,
                _ => continue,
            };
            if before[i] == Material::Ice {
                melted = true;
                // The stored latent heat went into melting; the new water is just above 0.
                self.temp[i] = 0.5;
            }
            if next == Material::Ice {
                frozen.push(i);
            }
            self.mat[i] = next;
            self.still[i] = 0;
        }
        if melted {
            self.drop_melted_bonds();
        }
        if !frozen.is_empty() {
            self.bond_frozen(&frozen);
        }
    }
}
