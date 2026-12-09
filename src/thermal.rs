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
use crate::sim::{CHEAP_CHUNK, 
    DIAMETER, MAX_NEIGHBORS, Material, NEIGHBOR_CHUNK, RADIUS, WATER_H, World,
};
use glam::Vec2;
use rayon::prelude::*;

/// The share of what burns to ash (wood, fabric) that is left as ash.
const ASH_LEFT: f32 = 0.15;
/// Heat conduction is integrated in this many small steps per frame, for stability.
const HEAT_STEPS: usize = 8;
/// A liquid that freezes from a seed (water) freezes anywhere once this far below its
/// freezing point.
const SEED_FREE_COLD: f32 = 10.0;

/// The temperature a particle shows to its neighbours. A melting solid with latent heat
/// (ice) holds at its melting point while it takes the heat in, though the heat it takes in
/// still raises its stored temperature; it only melts once that reaches the latent heat. So an
/// iceberg in warm water or air lasts, instead of melting as soon as it touches 0 deg C.
/// (Not fuel hot enough to burn: burning oil shows its flame's heat, not its boiling point.)
#[inline]
pub(crate) fn felt(m: Material, t: f32) -> f32 {
    let p = m.props();
    match p.melt {
        Some(melt) if p.latent > 0.0 && !p.burn.is_some_and(|b| t >= b.ignite) => t.min(melt.at),
        _ => t,
    }
}

/// What a particle is doing while it holds at its melting or boiling point taking in latent heat
/// (see `felt`): "boiling" or "melting", or None.
pub(crate) fn changing(m: Material, t: f32) -> Option<&'static str> {
    let p = m.props();
    let melt = p.melt?;
    if p.latent > 0.0 && t > melt.at && felt(m, t) < t {
        Some(if melt.to.is_gas() { "boiling" } else { "melting" })
    } else {
        None
    }
}

/// A neighbour this close counts as touching, for nucleating ice.
const TOUCH: f32 = 1.3 * DIAMETER;
/// Pressure one particle of liquid makes when it boils into gas (and takes away when the gas
/// condenses back): steam takes up far more room than the water it came from, so water
/// boiling in a sealed space builds up pressure until something gives.
const BOIL_GAS: f32 = 1500.0;

impl World {
    pub(crate) fn conduct_heat(&mut self, dt: f32) {
        let sp = self.space();
        let n = self.len();
        if n == 0 || self.neighbor_count.len() != n {
            return;
        }
        let k_scale = self.params.conduction;
        let air = self.params.air_cooling;
        let ambient = self.params.ambient;
        let h = dt / HEAT_STEPS as f32;
        let h2 = WATER_H * WATER_H;
        // Nothing moves during the heat steps, so what each pair passes per degree of
        // difference (its weight by distance and their conductivities), each particle's
        // coupling to its neighbours and the air, and the air's share, are worked out once
        // here; each step then only weighs up temperature differences.
        let (pos, mat) = (&self.pos, &self.mat);
        let (nbrs, counts) = (&self.neighbors, &self.neighbor_count);
        let mut pass = vec![0.0f32; n * MAX_NEIGHBORS];
        // Per particle: (coupling to everything, the air's share of it).
        let mut couple = vec![(0.0f32, 0.0f32); n];
        (pass.par_chunks_mut(MAX_NEIGHBORS), &mut couple).into_par_iter().enumerate().with_min_len(NEIGHBOR_CHUNK).for_each(|(i, (row, out))| {
            let pi = mat[i].props();
            let mut near = 0.0f32;
            // How strongly it is coupled to everything it trades heat with, per step: the
            // update is only stable while this stays under about one half (a particle can't
            // give or take more heat than it holds). Flames hold little heat but conduct well,
            // so without a limit their temperature overshot, flipped and ran off to infinity,
            // and the NaN then spread into the water.
            let mut coupling = 0.0f32;
            for (k, &j) in nbrs[i * MAX_NEIGHBORS..i * MAX_NEIGHBORS + counts[i] as usize].iter().enumerate() {
                let j = j as usize;
                let r2 = sp.d(pos[i] - pos[j]).length_squared();
                if r2 >= h2 {
                    continue;
                }
                let w = 1.0 - r2.sqrt() / WATER_H;
                let (ki, kj) = (pi.conductivity, mat[j].props().conductivity);
                let kk = 2.0 * ki * kj / (ki + kj).max(1e-6);
                row[k] = k_scale * kk * w;
                coupling += k_scale * kk * w;
                near += 1.0;
            }
            // Exposed surfaces (few neighbours) also trade heat with the air. A gas is thin by
            // nature, so it would always count as exposed; it trades heat with the air much
            // more slowly, so a steam cloud lasts a few seconds before it rains out.
            let exposure = (1.0 - near / 10.0).clamp(0.0, 1.0) * pi.air;
            let to_air = air * exposure * pi.heat_capacity;
            *out = (coupling + to_air, to_air);
        });
        let mut felt_t = vec![0.0f32; n];
        let mut next = vec![0.0f32; n];
        for _ in 0..HEAT_STEPS {
            let temp = &self.temp;
            felt_t.par_iter_mut().enumerate().with_min_len(CHEAP_CHUNK).for_each(|(i, f)| *f = felt(mat[i], temp[i]));
            let felt_t = &felt_t;
            let (pass, couple) = (&pass, &couple);
            next.par_iter_mut().enumerate().with_min_len(NEIGHBOR_CHUNK).for_each(|(i, out)| {
                let pi = mat[i].props();
                let ti = felt_t[i];
                let mut flow = 0.0;
                let row = &pass[i * MAX_NEIGHBORS..];
                for (k, &j) in nbrs[i * MAX_NEIGHBORS..i * MAX_NEIGHBORS + counts[i] as usize].iter().enumerate() {
                    flow += row[k] * (felt_t[j as usize] - ti);
                }
                let (coupling, to_air) = couple[i];
                flow += to_air * (ambient - ti);
                let step = coupling * h / pi.heat_capacity;
                let limit = if step > 0.45 { 0.45 / step } else { 1.0 };
                let t = temp[i] + flow * limit * h / pi.heat_capacity;
                // Last line of defence: a temperature that is not a number becomes room
                // temperature instead of poisoning its neighbours.
                *out = if t.is_finite() { t.clamp(crate::sim::ABSOLUTE_ZERO, crate::sim::HOTTEST) } else { ambient };
            });
            std::mem::swap(&mut self.temp, &mut next);
        }
    }

    pub(crate) fn change_phases(&mut self) {
        let sp = self.space();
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
        let mut relink = Vec::new();
        let mut unset = false;
        for i in 0..n {
            let t = self.temp[i];
            let m = before[i];
            let p = m.props();
            let id = self.ids.get(i).copied().unwrap_or(u32::MAX);
            // (Pressure moves boiling and condensing points: see pressure.rs.)
            let atm = self.atm_at(i);
            let normal = (atm - 1.0).abs() < 1e-3;
            let boil = |ph: &crate::sim::Phase| if normal || !ph.to.is_gas() { ph.at } else { crate::pressure::boil_point(m, atm).unwrap_or(ph.at) };
            let condense = |ph: &crate::sim::Phase| if normal || !m.is_gas() { ph.at } else { crate::pressure::condense_at(m, atm).unwrap_or(ph.at) };
            // Squeezed hard enough, water freezes into pressure ice even warm; let go, that
            // melts (see pressure.rs).
            let next = if let Some(to) = crate::pressure::pressed_ice(m, t, atm) {
                to
            } else if let Some(to) = crate::pressure::pressed_helium(m, t, atm) {
                to
            } else if m == Material::SolidHelium {
                continue;
            } else if m != Material::Plasma && t >= crate::sim::PLASMA_AT && p.inv_mass > 0.0 {
                // So hot it comes apart: plasma (remembering what it was).
                self.plasma_of.insert(id, m);
                Material::Plasma
            } else if m == Material::Plasma {
                if t >= crate::sim::PLASMA_RECOMBINES {
                    continue;
                }
                // Cooled enough to come together again: what it was (painted plasma: smoke).
                self.plasma_of.remove(&id).unwrap_or(Material::Smoke)
            } else if let Some(melt) = p.melt.filter(|ph| t > boil(ph) + p.latent && !(ph.to.is_gas() && self.burns_in_air(i, &before))) {
                // Any stored latent heat went into melting: it starts just above the point.
                if p.latent > 0.0 {
                    self.temp[i] = boil(&melt) + 0.5;
                }
                melt.to
            } else if let Some(freeze) = p.freeze.filter(|ph| t < condense(ph)) {
                if p.seeded && t >= freeze.at - SEED_FREE_COLD {
                    let x = self.pos[i];
                    let at_box = sp.edges == crate::sim::Edges::Walls && (x.x < lo || x.y < lo || x.x > hi.0 || x.y > hi.1);
                    let list = &self.neighbors[i * MAX_NEIGHBORS..i * MAX_NEIGHBORS + self.neighbor_count[i] as usize];
                    let touches_solid = list.iter().any(|&j| {
                        let j = j as usize;
                        !before[j].is_fluid() && !before[j].is_gas() && sp.d(self.pos[j] - x).length_squared() < touch2
                    });
                    if !at_box && !touches_solid {
                        continue;
                    }
                }
                freeze.to
            } else if let Some(to) = self.flash_boil(i, m, atm, &before) {
                to
            } else {
                continue;
            };
            // Salt water boiled off leaves its salt behind (its steam into the air).
            let next = if m == Material::SaltWater && next.is_gas() {
                if crate::gpu::active() {
                    let t = self.temp[i];
                    self.gas.emit(self.pos[i], Material::Steam, 1.0, t);
                }
                Material::Salt
            } else {
                next
            };
            // (On the GPU engine, only into what it does so far.)
            if !crate::gpu::usable(next) {
                continue;
            }
            if m.is_bondable() || m.props().link.is_some() {
                unset = true;
            }
            if next.is_bondable() {
                set.push(i);
            }
            if next.props().link.is_some() {
                relink.push(i);
            }
            if next.is_gas() != m.is_gas() {
                let gas = if next.is_gas() { BOIL_GAS } else { -BOIL_GAS };
                self.air.add_pressure(self.pos[i], gas);
                // A liquid boiling hisses.
                if next.is_gas() && m.is_fluid() {
                    self.boil_sound(self.pos[i]);
                }
            }
            self.mat[i] = next;
            self.still[i] = 0;
            // (Melted and set again, it is whole: no longer on a break.)
            if let Some(id) = self.ids.get(i) {
                self.torn.remove(id);
            }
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
        // Melted rubber setting is tied together again.
        if !relink.is_empty() {
            self.link_these(&relink);
        }
    }
}
impl World {
    /// Boiling in thin air: a liquid above its (lowered) boiling point that hasn't the heat
    /// stored to boil on its own (`latent`) gives a share of what it has over the point to its
    /// patch of the world (`FLASH_PATCH` units square); once a patch has banked a whole bit's
    /// worth, the bit giving it boils off. So a warm pool in a vacuum boils a little at a time
    /// and chills as it does, down to its boiling point there. (Only below one atmosphere: at
    /// normal pressure nothing changes.)
    fn flash_boil(&mut self, i: usize, m: Material, atm: f32, _before: &[Material]) -> Option<Material> {
        let p = m.props();
        let ph = p.melt.filter(|ph| ph.to.is_gas())?;
        if atm >= 1.0 - 1e-3 || p.latent <= 0.0 {
            return None;
        }
        let b = crate::pressure::boil_point(m, atm)?;
        let excess = self.temp[i] - b;
        if excess <= 0.0 {
            return None;
        }
        let take = excess * crate::pressure::FLASH_SHARE;
        self.temp[i] -= take;
        let at = self.pos[i] / crate::pressure::FLASH_PATCH;
        let patch = (at.y.max(0.0) as u32) << 16 | at.x.max(0.0) as u32;
        let bank = self.flash_bank.entry((m as u8, patch)).or_insert(0.0);
        *bank += take;
        if *bank < p.latent {
            return None;
        }
        *bank -= p.latent;
        self.temp[i] = b + 0.5;
        Some(ph.to)
    }

    /// A flammable particle past its lighting point and out in the air: it burns (see `burn`)
    /// rather than boils, as oil lights well before it boils.
    fn burns_in_air(&self, i: usize, mat: &[Material]) -> bool {
        let Some(b) = mat[i].props().burn else { return false };
        if !self.params.atmosphere {
            return false;
        }
        if self.temp[i] < b.ignite * MIST_IGNITE {
            return false;
        }
        let sp = self.space();
        let near2 = (1.3 * DIAMETER).powi(2);
        let n = mat.len();
        let crowd = self.neighbors[i * MAX_NEIGHBORS..i * MAX_NEIGHBORS + self.neighbor_count[i] as usize]
            .iter()
            .filter(|&&j| (j as usize) < n && !mat[j as usize].is_gas() && !mat[j as usize].props().porous && sp.d(self.pos[j as usize] - self.pos[i]).length_squared() < near2)
            .count() as u32;
        crowd < AIR_NEIGHBOURS
    }
}

/// A burning particle counts as touching the air if fewer than this many solid or liquid
/// neighbours surround it (a packed one has six), or nothing sits just above it.
const AIR_NEIGHBOURS: u32 = 6;

/// Liquid fuel spread out as a mist (a droplet with at most `MIST_CROWD` others touching it,
/// out in the air) catches at `MIST_IGNITE` of its usual ignition heat, burns `MIST_FAST`
/// times as fast and gives off `MIST_GAS` times the gas (fuel mixed through air goes up all
/// at once, like a dust explosion), and sets off the mist within `MIST_REACH` diameters of it.
const MIST_CROWD: u32 = 1;
const MIST_IGNITE: f32 = 0.4;
const MIST_FAST: f32 = 20.0;
const MIST_GAS: f32 = 150.0;
const MIST_REACH: f32 = 4.0;

/// A burning gas lights the same gas within this many diameters of it.
const GAS_FLAME_REACH: f32 = 3.5;
/// How far past its lighting point a burning gas heats the gas it lights (deg C).
const GAS_FLAME_HEAT: f32 = 400.0;
/// Oxygen beside a burning particle makes it burn `OXYGEN_FAST` times as fast and
/// `OXYGEN_HOT` times as hot (and it burns even shut off from the air), using up one bit of
/// the oxygen about `OXYGEN_USE` times a second.
const OXYGEN_FAST: f32 = 4.0;
const OXYGEN_HOT: f32 = 1.3;
const OXYGEN_USE: f32 = 6.0;
/// A burning particle with this many bits of carbon dioxide (or dry ice) within
/// `SMOTHER_REACH` diameters is smothered (a gas is thin: a little around it is enough).
const SMOTHER: u32 = 1;
const SMOTHER_REACH: f32 = 2.0;

/// Soot put into the air per second by each burning particle (it shows as smoke).
const SOOT: f32 = 0.6;
/// Particles hotter than this (deg C) warm the air above them, and how fast hot air heats a
/// particle (per second, over its heat capacity).
const AIR_WARM_ABOVE: f32 = 350.0;
const AIR_HEATING: f32 = 1.5;
/// How much faster still where flames lick it, at full flame.
const FLAME_HEATING: f32 = 12.0;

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
        let sp = self.space();
        let n = self.len();
        if n == 0 || self.neighbor_count.len() != n || self.progress.len() != n {
            return;
        }
        if !self.mat.iter().any(|m| m.props().burn.is_some() || m.props().fades.is_some()) {
            return;
        }
        let near2 = (1.3 * DIAMETER).powi(2);
        let smother2 = (SMOTHER_REACH * DIAMETER).powi(2);
        let room2 = (0.8 * DIAMETER).powi(2);
        let warm = 1.0 - (-1.5 * dt).exp();
        let mut sparks = Vec::new();
        let mut burnt = Vec::new();
        // Liquid fuel spread out through the air: a mist (see `MIST_CROWD`).
        let mist: Vec<bool> = (0..n)
            .map(|i| {
                if !(self.mat[i].props().burn.is_some() && self.mat[i].is_fluid()) {
                    return false;
                }
                let crowd = self.neighbors[i * MAX_NEIGHBORS..i * MAX_NEIGHBORS + self.neighbor_count[i] as usize]
                    .iter()
                    .filter(|&&j| (j as usize) < n && !self.mat[j as usize].is_gas() && sp.d(self.pos[j as usize] - self.pos[i]).length_squared() < near2)
                    .count() as u32;
                crowd <= MIST_CROWD
            })
            .collect();
        let mut lit_mist = Vec::new();
        let mut breathed: Vec<(usize, Option<Material>, f32)> = Vec::new();
        let mut lit_gas: Vec<(usize, f32)> = Vec::new();
        for i in 0..n {
            let Some(mut b) = self.mat[i].props().burn else { continue };
            if mist[i] {
                b.ignite *= MIST_IGNITE;
                b.seconds /= MIST_FAST;
                b.gas *= MIST_GAS;
            }
            // A blast strong enough sets off a charge, cold or not.
            if b.shock.is_finite() && self.air.peak_pressure_near(self.pos[i]) >= b.shock {
                self.temp[i] = self.temp[i].max(b.ignite);
            }
            if self.temp[i] < b.ignite {
                continue;
            }
            let rise = sp.up_at(self.pos[i]);
            let up = self.pos[i] + rise * DIAMETER;
            let (mut near, mut room_above, mut quenched) = (0u32, true, false);
            // Oxygen beside it feeds it; carbon dioxide around it smothers it.
            let (mut oxygen, mut smother) = (None, 0u32);
            // Which way the open air is: away from the solid and liquid around it.
            let mut away = Vec2::ZERO;
            for &j in &self.neighbors[i * MAX_NEIGHBORS..i * MAX_NEIGHBORS + self.neighbor_count[i] as usize] {
                let j = j as usize;
                // Wet: touching water quenches it (held below boiling, and it can't burn).
                if j < n && self.mat[j] == Material::Water && sp.d(self.pos[j] - self.pos[i]).length_squared() < near2 {
                    quenched = true;
                }
                if j < n {
                    let d2 = sp.d(self.pos[j] - self.pos[i]).length_squared();
                    match self.mat[j] {
                        Material::Oxygen | Material::LiquidOxygen if d2 < smother2 => oxygen = Some(j),
                        Material::CarbonDioxide | Material::DryIce if d2 < smother2 => smother += 1,
                        _ => {}
                    }
                }
                // Gas and porous ash let air through.
                if j >= n || self.mat[j].is_gas() || self.mat[j].props().porous {
                    continue;
                }
                if sp.d(self.pos[j] - self.pos[i]).length_squared() < near2 {
                    near += 1;
                    away += sp.d(self.pos[i] - self.pos[j]);
                }
                if sp.d(self.pos[j] - up).length_squared() < room2 {
                    room_above = false;
                }
            }
            // (Liquid fuel floats on water and burns on its top, so only solids are quenched.)
            if quenched && !self.mat[i].is_fluid() {
                self.temp[i] = self.temp[i].min(95.0);
                continue;
            }
            // (With no air in the world at all, only oxygen beside it will do.)
            if oxygen.is_none() && !b.own_air && (!self.params.atmosphere || (near >= AIR_NEIGHBOURS && !room_above) || smother >= SMOTHER) {
                continue; // no air: it only smoulders, heated by what burns around it
            }
            if let Some(j) = oxygen {
                // Fed oxygen, it burns fiercely and uses it up (hydrogen and oxygen: steam).
                b.seconds /= OXYGEN_FAST;
                b.heat *= OXYGEN_HOT;
                // Hydrogen takes one oxygen for every two of it (2 H2 + O2 -> 2 H2O) over its
                // burn; anything else breathes it at a steady rate.
                let chance = if self.mat[i] == Material::Hydrogen { 0.5 * dt / b.seconds } else { OXYGEN_USE * dt };
                if self.rand() < chance {
                    breathed.push((j, if self.mat[i] == Material::Hydrogen { Some(Material::Steam) } else { None }, b.heat));
                }
            }
            // The gas it gives off as it burns goes into the air as pressure.
            let before = self.progress[i];
            self.progress[i] += dt / b.seconds;
            let released = b.gas * (self.progress[i].min(1.0) - before.min(1.0));
            self.air.add_pressure(self.pos[i], released);
            self.burn_sound(i, b.own_air || mist[i], released);
            if mist[i] {
                lit_mist.push(i);
            }
            // A burning gas (hydrogen) lights the same gas it touches: a flame front runs
            // through the cloud.
            if self.mat[i].is_gas() {
                lit_gas.push((i, b.ignite));
            }
            if b.own_air {
                // An explosive burns at full heat at once, so the burning runs on through it.
                self.temp[i] = self.temp[i].max(b.heat);
            } else {
                self.temp[i] += (b.heat - self.temp[i]).max(0.0) * warm;
            }
            {
                // Flame and heat into the air on its open side (the air field carries them up
                // as flames, and a little soot as smoke), and now and then a spark.
                let skyward = if rise == Vec2::ZERO { Vec2::new(0.0, -1.0) } else { rise };
                let open = if room_above { skyward } else { away.normalize_or(skyward) };
                // (The more gas it gives off, the bigger the fireball.)
                let r = 1.2 * DIAMETER * (1.0 + b.gas / 5000.0);
                self.flame.feed(self.pos[i] + open * DIAMETER, r, 1.0, b.heat - self.params.ambient, SOOT * dt);
                if room_above && self.rand() < b.flames * dt {
                    let jitter = Vec2::new(self.rand() - 0.5, self.rand() - 0.5) * (0.4 * DIAMETER);
                    sparks.push(up + jitter);
                }
            }
            if self.progress[i] >= 1.0 {
                burnt.push((i, b.into));
            }
        }
        // Burning mist sets off the mist around it: the flame runs through the cloud.
        if !lit_mist.is_empty() {
            let reach = MIST_REACH * DIAMETER;
            let cell = |p: Vec2| ((p.x / reach).floor() as i32, (p.y / reach).floor() as i32);
            let mut cells: std::collections::HashMap<(i32, i32), Vec<usize>> = std::collections::HashMap::new();
            for j in (0..n).filter(|&j| mist[j]) {
                cells.entry(cell(self.pos[j])).or_default().push(j);
            }
            let mut catch = Vec::new();
            for &i in &lit_mist {
                let (cx, cy) = cell(self.pos[i]);
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        for &j in cells.get(&(cx + dx, cy + dy)).map_or(&[][..], |v| &v[..]) {
                            if sp.d(self.pos[j] - self.pos[i]).length_squared() < reach * reach {
                                catch.push(j);
                            }
                        }
                    }
                }
            }
            for j in catch {
                if let Some(b) = self.mat[j].props().burn {
                    // (Well over what lights mist, so the air cooling it a little doesn't put
                    // it out before it catches.)
                    self.temp[j] = self.temp[j].max(b.ignite);
                }
            }
        }
        // (Through the grid: a gas is often sparser than the neighbour lists reach.)
        let reach2 = (GAS_FLAME_REACH * DIAMETER).powi(2);
        let mut catch = Vec::new();
        for &(i, ignite) in &lit_gas {
            let (m, p) = (self.mat[i], self.pos[i]);
            self.grid.for_each_near(p, |j| {
                if j < n && self.mat[j] == m && sp.d(self.pos[j] - p).length_squared() < reach2 {
                    catch.push((j, ignite));
                }
            });
        }
        for (j, ignite) in catch {
            // (Well past lighting, so cold gas mixed in can't put it straight out again.)
            self.temp[j] = self.temp[j].max(ignite + GAS_FLAME_HEAT);
        }
        let mut unbond = false;
        let mut gone = vec![false; n];
        // Oxygen used up by what burnt beside it.
        for &(j, into, heat) in &breathed {
            if !matches!(self.mat[j], Material::Oxygen | Material::LiquidOxygen) {
                continue;
            }
            match into {
                Some(m) => {
                    self.mat[j] = m;
                    self.temp[j] = self.temp[j].max(heat);
                }
                None => gone[j] = true,
            }
        }
        for &(i, into) in &burnt {
            unbond |= self.mat[i].is_bondable() || self.mat[i].props().link.is_some();
            match into {
                // Only a little of what burns is left as ash; the rest goes up as smoke and gas.
                Some(Material::Ash) if self.rand() > ASH_LEFT => gone[i] = true,
                Some(m) => self.mat[i] = m,
                None => gone[i] = true,
            }
            self.progress[i] = 0.0;
            self.still[i] = 0;
        }
        if unbond {
            self.drop_stale_bonds();
        }
        // Sparks and smoke die out after their lifetime (kept in `progress`).
        for i in 0..n {
            if let Some(life) = self.mat[i].props().fades {
                self.progress[i] += dt / (life * (0.6 + 0.8 * self.tint[i]));
            }
        }
        let keep: Vec<bool> =
            (0..n).map(|i| !gone[i] && (self.mat[i].props().fades.is_none() || self.progress[i] < 1.0)).collect();
        self.retain_particles(&keep);
        for p in sparks {
            if sp.edges != crate::sim::Edges::Walls || (p.x > RADIUS && p.y > RADIUS && p.x < self.width - RADIUS && p.y < self.height - RADIUS) {
                let p = sp.wrap(p);
                let v = Vec2::new((self.rand() - 0.5) * 30.0, (self.rand() - 0.5) * 30.0) + skyward_at(sp, p) * (30.0 + 30.0 * self.rand());
                self.add(p, Material::Fire, v);
            }
        }
    }

    /// The air (see flame.rs): mark what blocks it, feed it from sparks and hot particles,
    /// step it, and let it heat the particles it washes over, so flames climb what is above
    /// them and lava sends up a plume of hot air.
    pub(crate) fn update_air(&mut self, dt: f32) {
        let sp = self.space();
        let n = self.len();
        let hot = |m: Material, t: f32| !m.is_gas() && t > AIR_WARM_ABOVE;
        if !self.flame.active && !(0..n).any(|i| matches!(self.mat[i], Material::Fire | Material::Plasma) || hot(self.mat[i], self.temp[i])) {
            return;
        }
        // Obstacles: every cell a solid or liquid particle covers.
        self.flame.solid.iter_mut().for_each(|s| *s = false);
        let (cell, nx, ny) = (self.flame.cell, self.flame.nx, self.flame.ny);
        for i in 0..n {
            if self.mat[i].is_gas() {
                continue;
            }
            let p = self.pos[i];
            let (x0, y0) = (((p.x - RADIUS) / cell).floor().max(0.0) as usize, ((p.y - RADIUS) / cell).floor().max(0.0) as usize);
            let (x1, y1) = ((((p.x + RADIUS) / cell) as usize).min(nx - 1), (((p.y + RADIUS) / cell) as usize).min(ny - 1));
            for y in y0..=y1 {
                for x in x0..=x1 {
                    self.flame.solid[y * nx + x] = true;
                }
            }
        }
        // Sources: sparks carry a little flame; hot particles warm the air just above them.
        for i in 0..n {
            let (m, t, p) = (self.mat[i], self.temp[i], self.pos[i]);
            if m == Material::Fire {
                self.flame.feed(p, 0.6 * DIAMETER, 0.6, t - self.params.ambient, 0.0);
            } else if m == Material::Plasma {
                // Plasma burns as a flame of its own colour, carried up by the air like fire.
                // (Just above it, as a fire feeds its flame on its open side.)
                self.flame.feed_plasma(p + skyward_at(sp, p) * (0.8 * DIAMETER), 0.8 * DIAMETER, 0.6, t - self.params.ambient);
            } else if hot(m, t) {
                self.flame.warm(p + skyward_at(sp, p) * DIAMETER, (t - self.params.ambient) * 0.3);
            }
        }
        self.flame.step(dt);
        // The air heats what it washes over (only heating: the air is thin).
        if self.flame.active {
            for i in 0..n {
                let m = self.mat[i];
                if m.is_gas() || m.props().inv_mass == 0.0 {
                    continue;
                }
                let air = self.flame.heat_around(self.pos[i]) + self.params.ambient;
                if air > self.temp[i] {
                    // Flames licking it heat it far faster than hot air alone.
                    let rate = AIR_HEATING + FLAME_HEATING * self.flame.flame_around(self.pos[i]).min(1.0);
                    let k = 1.0 - (-rate * dt / m.props().heat_capacity).exp();
                    self.temp[i] += (air - self.temp[i]) * k;
                }
            }
        }
    }
}

/// Which way sparks fly and hot air leaves a surface: up, or straight up without gravity.
fn skyward_at(sp: crate::sim::Space, p: Vec2) -> Vec2 {
    let up = sp.up_at(p);
    if up == Vec2::ZERO { Vec2::new(0.0, -1.0) } else { up }
}

impl World {
    /// Chemistry, once a frame (see chem.rs): each particle that starts a reaction, with what
    /// it needs beside it, tries the first such reaction on the list.
    pub(crate) fn react(&mut self, dt: f32) {
        use crate::chem::{Out, With, REACTIONS};
        let n = self.len();
        if n == 0 || self.neighbor_count.len() != n || self.progress.len() != n {
            return;
        }
        if !self.mat.iter().any(|&m| crate::chem::reacts(m)) {
            return;
        }
        let sp = self.space();
        let touch2 = (1.3 * DIAMETER).powi(2);
        let gpu = crate::gpu::active();
        // (Each particle reacts at most once a frame; used-up ones go at the end.)
        let mut done = vec![false; n];
        let mut gone = vec![false; n];
        let mut changed = false;
        for i in 0..n {
            let m = self.mat[i];
            if done[i] || !crate::chem::reacts(m) {
                continue;
            }
            let list: Vec<usize> = self.neighbors[i * MAX_NEIGHBORS..i * MAX_NEIGHBORS + self.neighbor_count[i] as usize]
                .iter()
                .map(|&j| j as usize)
                .filter(|&j| j < n && !done[j] && sp.d(self.pos[j] - self.pos[i]).length_squared() < touch2)
                .collect();
            let air = self.gas.cell(self.pos[i]);
            // The first reaction this particle starts that has what it needs here.
            let found = REACTIONS.iter().filter(|r| r.a == m && self.temp[i] >= r.min_temp).find_map(|r| match r.b {
                With::Touch(b) => list.iter().find(|&&j| self.mat[j] == b).map(|&j| (r, Some(j))),
                With::Air(g) => {
                    let have = air.and_then(|k| crate::gas::richest_near(&self.gas, g, k)).map_or(0.0, |c| c.1);
                    (gpu && have > 0.05).then_some((r, None))
                }
            });
            let Some((r, j)) = found else { continue };
            if r.steady {
                self.progress[i] += r.rate * dt;
                if self.progress[i] < 1.0 {
                    continue;
                }
            } else if self.rand() >= r.rate * dt {
                continue;
            }
            // It goes. What it makes (and what is spent a little at a time) warms to the hotter
            // one's heat plus the reaction's; a side left as it was (lye that sodium reacts
            // through) doesn't, or it would warm again with every bit.
            // (A partner left as it was, lye that sodium reacts through, lends no heat: else each
            // layer of a lump came out hotter than the last.)
            let t = match j {
                Some(j) if r.b_to != Out::Same => self.temp[i].max(self.temp[j]),
                _ => self.temp[i],
            } + r.heat;
            let spent = if r.steady || r.uses <= 1 {
                true
            } else {
                self.progress[i] += 1.0;
                self.progress[i] >= r.uses as f32
            };
            let mut apply = |w: &mut World, k: usize, out: Out, takes: bool, own: bool| {
                done[k] = true;
                if out != Out::Same || own {
                    w.temp[k] = t;
                }
                match out {
                    Out::Same => {}
                    _ if !takes => {}
                    Out::Gone => gone[k] = true,
                    Out::Into(to) => {
                        w.mat[k] = to;
                        w.progress[k] = 0.0;
                        w.still[k] = 0;
                        changed = true;
                    }
                }
            };
            apply(self, i, r.a_to, spent, r.uses > 1);
            if let Some(j) = j {
                apply(self, j, r.b_to, true, false);
            }
            if r.kick > 0.0 {
                let up = sp.up_at(self.pos[i]);
                let side = Vec2::new(-up.y, up.x) * (self.rand() * 2.0 - 1.0);
                self.vel[i] += (up + side).normalize_or_zero() * r.kick;
                self.still[i] = 0;
            }
            // What it gives off, into the air (GPU engine).
            let at = j.map_or(self.pos[i], |j| (self.pos[i] + self.pos[j]) * 0.5);
            if gpu {
                if let Some((g, amount)) = r.gas {
                    self.gas.emit(at, g, amount, t);
                }
                if let (With::Air(g), Some(k)) = (r.b, air) {
                    if let Some((k, _)) = crate::gas::richest_near(&self.gas, g, k) {
                        crate::gas::take(&mut self.gas, g, k, crate::chem::CHLORINE_TAKEN);
                    }
                }
                if r.flash > 0.0 || r.puff > 0.0 {
                    self.gas.deposit(at, 2, 0.0, r.flash);
                    if r.puff > 0.0 {
                        self.gas.blast(at, 3.0, r.puff);
                    }
                }
            }
        }
        if gone.iter().any(|&g| g) {
            let keep: Vec<bool> = gone.iter().map(|&g| !g).collect();
            self.retain_particles(&keep);
            changed = true;
        }
        if changed {
            self.drop_stale_bonds();
        }
    }
}
