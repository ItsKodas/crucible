//! Pressure and matter's state: boiling points that move with the pressure (thin air boils
//! water cold, squeezed it boils hot), water frozen by squeezing, and helium's pressure-only
//! solid. Pressure is in atmospheres: the air's (see `gas::atmospheres`) or a particle's own
//! contact pressure, whichever is higher (see `World::atm_at`).

use crate::sim::Material;

/// How far pressure moves boiling points: `1/T = 1/T0 - k ln P` (T in kelvin, P in
/// atmospheres), with `k = BOIL_SHIFT * 373.15 / T0` (so each material moves by about the
/// same share of its own boiling point). Water: about 45 C at 0.1 atm, 180 C at 10.
pub const BOIL_SHIFT: f32 = 0.000204;
/// The same below one atmosphere, game-tuned stronger than real (0.000204) so the thinnest air
/// a vacuum box reaches (about 0.1 atm) boils room-temperature water: 0.1 atm, about 15 C.
pub const BOIL_SHIFT_THIN: f32 = 0.000343;
/// A boiling point never drops below this much over the melting point: it melts first.
pub const BOIL_ABOVE_MELT: f32 = 5.0;
/// The thinnest pressure counted (atm): no air at all still boils at a finite point.
pub const THINNEST: f32 = 0.01;

/// Boiling in thin air (see `World::flash_boil`): the share of a liquid's heat over its
/// boiling point that goes into boiling a frame, and the patches (world units square) that
/// heat is pooled over.
pub const FLASH_SHARE: f32 = 0.1;
pub const FLASH_PATCH: f32 = 16.0;

const KELVIN: f32 = 273.15;

/// The boiling point (deg C) of something that boils at `boil` at one atmosphere, at `atm`.
pub fn boil_at(boil: f32, melt: Option<f32>, atm: f32) -> f32 {
    // (Close enough to one atmosphere: just the point, unrounded.)
    if (atm - 1.0).abs() < 1e-4 {
        return boil;
    }
    let t0 = boil + KELVIN;
    if t0 <= 1.0 {
        return boil;
    }
    let shift = if atm < 1.0 { knob("BOIL_SHIFT_THIN", BOIL_SHIFT_THIN) } else { knob("BOIL_SHIFT", BOIL_SHIFT) };
    let k = shift * 373.15 / t0;
    let inv = 1.0 / t0 - k * atm.max(THINNEST).ln();
    let t = if inv > 1e-6 { 1.0 / inv - KELVIN } else { f32::MAX };
    match melt {
        // (Or half the gap, for something like helium that boils only a few degrees above.)
        Some(m) => t.max(m + BOIL_ABOVE_MELT.min((boil - m) * 0.5)),
        None => t,
    }
}

/// What melts into liquid `m` melts at (deg C), if anything does.
pub fn melt_of(m: Material) -> Option<f32> {
    static MELTS: std::sync::OnceLock<Vec<Option<f32>>> = std::sync::OnceLock::new();
    let all = MELTS.get_or_init(|| {
        Material::ALL
            .iter()
            .map(|&l| Material::ALL.iter().find_map(|&s| s.props().melt.filter(|ph| ph.to == l && !s.is_gas()).map(|ph| ph.at)))
            .collect()
    });
    all.get(m as usize).copied().flatten()
}

/// Liquid `m`'s boiling point at `atm` (None: it doesn't boil).
pub fn boil_point(m: Material, atm: f32) -> Option<f32> {
    let ph = m.props().melt.filter(|ph| ph.to.is_gas())?;
    Some(boil_at(ph.at, melt_of(m), atm))
}

/// Where gas `g` condenses at `atm`: its liquid's boiling point there, less the gap it
/// keeps below boiling at one atmosphere (so it doesn't flick back and forth).
pub fn condense_at(g: Material, atm: f32) -> Option<f32> {
    let ph = g.props().freeze?;
    match ph.to.props().melt.filter(|b| b.to == g) {
        Some(b) => Some(boil_at(b.at, melt_of(ph.to), atm) - (b.at - ph.at)),
        None => Some(ph.at),
    }
}

/// Water squeezed past `ICE_PRESSURE` atmospheres freezes into pressure ice even warm (up to
/// `ICE_WARMEST` deg C). Pressure ice melts above `ICE_WARMEST + ICE_GAP` (the gap: it doesn't
/// flick between the two at the line), or once the pressure drops below `ICE_RELEASE` of
/// `ICE_PRESSURE`.
pub const ICE_PRESSURE: f32 = 20.0;
pub const ICE_WARMEST: f32 = 40.0;
pub const ICE_GAP: f32 = 5.0;
pub const ICE_RELEASE: f32 = 0.8;

/// What `m` at `t` deg C becomes squeezed to `atm`, if the pressure decides it: water squeezed
/// hard freezes into pressure ice; pressure ice let go melts (or, below 0 C, is plain ice).
pub fn pressed_ice(m: Material, t: f32, atm: f32) -> Option<Material> {
    match m {
        Material::Water if atm >= ICE_PRESSURE && t <= ICE_WARMEST => Some(Material::PressedIce),
        Material::PressedIce if atm < ICE_PRESSURE * ICE_RELEASE => Some(if t <= 0.0 { Material::Ice } else { Material::Water }),
        _ => None,
    }
}

/// Helium never freezes at ordinary pressure: only squeezed past `HELIUM_SOLID_PRESSURE`
/// atmospheres and colder than `HELIUM_SOLID_WARMEST` deg C does liquid (or superfluid) helium
/// set. Made that way, it holds while the pressure stays above `HELIUM_RELEASE` of that.
pub const HELIUM_SOLID_PRESSURE: f32 = 25.0;
pub const HELIUM_SOLID_WARMEST: f32 = -270.0;
pub const HELIUM_RELEASE: f32 = 0.9;

/// What helium `m` at `t` deg C squeezed to `atm` becomes, if its state is the pressure's to
/// say: liquid or superfluid squeezed hard and cold enough sets solid; solid let go melts.
pub fn pressed_helium(m: Material, t: f32, atm: f32) -> Option<Material> {
    use Material::*;
    match m {
        LiquidHelium | SuperfluidHelium if atm >= HELIUM_SOLID_PRESSURE && t < HELIUM_SOLID_WARMEST => Some(SolidHelium),
        SolidHelium if atm < HELIUM_SOLID_PRESSURE * HELIUM_RELEASE || t >= HELIUM_SOLID_WARMEST + 1.0 => Some(LiquidHelium),
        _ => None,
    }
}

/// Rubbing and squashing (see `World::contact_work`): degrees (times heat capacity) per unit
/// of a frame's work sliding against friction (pressed together times how far, times mass)
/// past `SLIDE_MIN`, and of being squashed (overlap times closing distance, times mass) past
/// `SQUASH_MIN`. (The floors keep the solver's small corrections in things at rest, even a
/// heavy block on a cup, from ever warming them.) Env vars of the same names override them.
pub const FRICTION_HEAT: f32 = 20.0;
pub const SLIDE_MIN: f32 = 0.4;
pub const SQUEEZE_HEAT: f32 = 2.0;
pub const SQUASH_MIN: f32 = 2.0;
/// Weight as pressure (see `World::weigh`): the weight on a bit (mass per unit of width) an
/// ordinary pile or pool puts on its bottom counts as nothing up to `LOAD_REST`; past it,
/// each `LOAD_ATMOSPHERE` more is one more atmosphere. (A 65-deep steel block, 510, on a pool
/// freezes it; a 100-deep pool is still 1 atm at the bottom.) Columns `LOAD_COLUMN` wide; a
/// gap of `LOAD_GAP` diameters of air between bits breaks a stack. Env vars override.
pub const LOAD_REST: f32 = 100.0;
pub const LOAD_ATMOSPHERE: f32 = 20.0;
pub const LOAD_COLUMN: f32 = 2.0;
pub const LOAD_GAP: f32 = 2.0;

/// A knob's value: its env var if set (read once, at first use), else `default`.
pub(crate) fn knob(name: &'static str, default: f32) -> f32 {
    static SET: std::sync::OnceLock<std::sync::Mutex<std::collections::HashMap<&'static str, f32>>> = std::sync::OnceLock::new();
    let mut set = SET.get_or_init(Default::default).lock().unwrap();
    *set.entry(name).or_insert_with(|| std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default))
}

impl crate::sim::World {
    /// The pressure particle `i` feels (atm): the air's where it is, plus how much harder it
    /// is pressed by what's around and on it (a weight on a pool in a vacuum still squeezes it).
    pub(crate) fn atm_at(&self, i: usize) -> f32 {
        let air = self.gas.cell(self.pos[i]).and_then(|k| self.gas.felt.get(k)).map_or(1.0, |&p| crate::gas::felt_atmospheres(p));
        air + (self.crush_atm(i) - 1.0).max(0.0)
    }

    /// How hard particle `i` is pressed, in atmospheres (1: not at all beyond the air's): the
    /// weight on it past an ordinary pile's (`LOAD_REST`), `LOAD_ATMOSPHERE` to one more.
    pub(crate) fn crush_atm(&self, i: usize) -> f32 {
        let c = self.crush.get(i).copied().unwrap_or(0.0);
        if c <= LOAD_REST.min(knob("LOAD_REST", LOAD_REST)) {
            return 1.0;
        }
        1.0 + (c - knob("LOAD_REST", LOAD_REST)).max(0.0) / knob("LOAD_ATMOSPHERE", LOAD_ATMOSPHERE)
    }

    /// The weight resting on each particle (`crush`): the mass stacked above it in its
    /// column (`LOAD_COLUMN` units wide, per unit of width), down to the first gap of air
    /// (what is above that rests on something else) or anything fixed (which carries what is
    /// on it). So a heavy block on a pool squeezes it, a block resting on the floor beside it
    /// doesn't, and the bottom of a deep pool is pressed by the water over it.
    pub(crate) fn weigh(&mut self) {
        let n = self.len();
        self.crush.clear();
        self.crush.resize(n, 0.0);
        if self.params.gravity_mode != crate::sim::GravityMode::Down || self.params.gravity.y <= 0.0 {
            return;
        }
        let w = LOAD_COLUMN;
        let cols = (self.width / w).ceil().max(1.0) as usize + 1;
        let mut by: Vec<Vec<usize>> = vec![Vec::new(); cols];
        for i in 0..n {
            let m = self.mat[i];
            if m.is_gas() {
                continue;
            }
            let c = (self.pos[i].x / w).floor().clamp(0.0, (cols - 1) as f32) as usize;
            by[c].push(i);
        }
        let gap = LOAD_GAP * crate::sim::DIAMETER;
        for col in &mut by {
            col.sort_by(|&a, &b| self.pos[a].y.total_cmp(&self.pos[b].y));
            let (mut load, mut last) = (0.0f32, f32::MIN);
            for &i in col.iter() {
                let y = self.pos[i].y;
                if y - last > gap {
                    load = 0.0;
                }
                last = y;
                self.crush[i] = load / w;
                let p = self.mat[i].props();
                if p.inv_mass <= 0.0 {
                    load = 0.0;
                } else {
                    load += p.gravity_scale.max(0.0) / p.inv_mass;
                }
            }
        }
    }

    /// After a GPU frame: what each particle's contacts did (`work`, summed over `substeps`
    /// substeps; see gpu.wgsl). Sliding against friction and being squashed heat it (by its
    /// heat capacity). Then the weight on each is taken (`weigh`).
    pub(crate) fn contact_work(&mut self, work: &[[f32; 4]], substeps: u32, dt: f32) {
        let n = self.len().min(work.len());
        self.contact.clear();
        self.contact.extend_from_slice(&work[..n]);
        let _ = (substeps, dt);
        let (friction, slide_min) = (knob("FRICTION_HEAT", FRICTION_HEAT), knob("SLIDE_MIN", SLIDE_MIN));
        let (squeeze, squash_min) = (knob("SQUEEZE_HEAT", SQUEEZE_HEAT), knob("SQUASH_MIN", SQUASH_MIN));
        for i in 0..n {
            let [slid, _pressed, squashed, _] = work[i];
            let heat = friction * (slid - slide_min).max(0.0) + squeeze * (squashed - squash_min).max(0.0);
            if heat > 0.0 {
                self.temp[i] += heat / self.mat[i].props().heat_capacity.max(0.05);
            }
        }
        self.weigh();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn squeezed_water_freezes_warm() {
        use Material::*;
        assert_eq!(pressed_ice(Water, 25.0, 21.0), Some(PressedIce));
        assert_eq!(pressed_ice(Water, 25.0, 19.0), None);
        assert_eq!(pressed_ice(Water, 50.0, 30.0), None, "too warm");
        assert_eq!(pressed_ice(PressedIce, 25.0, 17.0), None, "in the gap it stays ice");
        assert_eq!(pressed_ice(PressedIce, 25.0, 15.0), Some(Water), "let go, it melts");
        assert_eq!(pressed_ice(PressedIce, -5.0, 15.0), Some(Ice), "or below 0, it's plain ice");
    }

    #[test]
    fn pressure_ice_is_as_warm_as_it_feels_and_melts_above_the_gap() {
        use Material::*;
        // (No latent band: its neighbours feel its real heat, so it doesn't soak theirs up.)
        assert_eq!(crate::thermal::felt(PressedIce, 25.0), 25.0);
        let melt = PressedIce.props().melt.unwrap();
        assert_eq!(melt.to, Water);
        assert!(melt.at > ICE_WARMEST, "melted water isn't squeezed straight back");
    }

    #[test]
    fn helium_sets_only_squeezed() {
        use Material::*;
        assert_eq!(pressed_helium(SuperfluidHelium, -271.5, 30.0), Some(SolidHelium));
        assert_eq!(pressed_helium(LiquidHelium, -271.5, 30.0), Some(SolidHelium));
        assert_eq!(pressed_helium(SuperfluidHelium, -271.5, 1.0), None, "at 1 atm it stays");
        assert_eq!(pressed_helium(SolidHelium, -271.5, 24.0), None, "in the gap it holds");
        assert_eq!(pressed_helium(SolidHelium, -271.5, 20.0), Some(LiquidHelium), "let go, it melts");
    }

    #[test]
    fn helium_condenses_and_turns_superfluid() {
        use Material::*;
        let cold = Helium.props().freeze.unwrap();
        assert_eq!(cold.to, LiquidHelium);
        assert!(-275.0 < cold.at);
        let sf = LiquidHelium.props().freeze.unwrap();
        assert_eq!(sf.to, SuperfluidHelium);
        assert!(-271.5 < sf.at && sf.at < -270.0);
        assert!(SuperfluidHelium.props().melt.unwrap().at > sf.at, "a gap, so it doesn't flicker");
        assert_eq!(boil_point(LiquidHelium, 1.0), Some(crate::sim::HELIUM_BOILS));
        let thin = boil_point(LiquidHelium, 0.1).unwrap();
        assert!(thin < crate::sim::HELIUM_BOILS, "thin air boils it colder: {thin}");
    }

    #[test]
    fn one_atmosphere_changes_nothing() {
        assert!((boil_at(100.0, Some(0.0), 1.0) - 100.0).abs() < 0.01);
    }

    #[test]
    fn water_boils_cool_in_thin_air_and_hot_when_squeezed() {
        // (A vacuum box gets to about 0.1 atm: room-temperature water boils in it.)
        let thin = boil_at(100.0, Some(0.0), 0.1);
        let squeezed = boil_at(100.0, Some(0.0), 10.0);
        assert!((10.0..19.0).contains(&thin), "0.1 atm: {thin}");
        assert!((172.0..188.0).contains(&squeezed), "10 atm: {squeezed}");
    }

    #[test]
    fn it_never_boils_below_melting() {
        assert!(boil_at(100.0, Some(0.0), 0.0001) >= 5.0);
    }

    #[test]
    fn metals_move_by_a_share_of_their_own_point() {
        let iron = boil_at(2862.0, Some(1538.0), 0.1);
        assert!(iron > 1543.0 && iron < 2862.0, "iron at 0.1 atm: {iron}");
        // (About the same share of its kelvin as water's.)
        let share = (2862.0 - iron) / (2862.0 + KELVIN);
        let water = (100.0 - boil_at(100.0, Some(0.0), 0.1)) / (100.0 + KELVIN);
        assert!((share - water).abs() < 0.05, "iron's share {share}, water's {water}");
    }
}
