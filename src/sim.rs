//! 2D position-based particle simulation.
//!
//! Every particle has the same radius. Each frame is split into substeps; each substep:
//!   1. integrate:  v += g*h, x_prev = x, x += v*h
//!   2. project constraints on positions (Jacobi-style, in parallel):
//!        - contacts (non-penetration + Coulomb friction) for any pair involving a solid
//!        - a density constraint per water particle (Position Based Fluids, Macklin & MÃƒÆ’Ã‚Â¼ller
//!          2013). Sand and wall particles count towards water density, so water cannot
//!          squeeze into solids and pushes back on them.
//!   3. derive velocity from the position change: v = (x - x_prev) / h
//!
//! Every correction is distributed by inverse mass and the gradients of each constraint sum
//! to zero, so total momentum is unchanged. That is what lets a heavy grain of sand push
//! water aside and sink, and lets a stream of water shove a sand pile.

use crate::grid::{COLORS, Grid};
use glam::Vec2;
use rayon::prelude::*;
use std::time::Instant;

pub const RADIUS: f32 = 0.5;
pub const DIAMETER: f32 = 2.0 * RADIUS;
/// Interaction radius for water pressure, in world units.
pub const WATER_H: f32 = 2.0 * DIAMETER;
/// Neighbour list capacity. A resting hex packing has 12 within `WATER_H`.
pub(crate) const MAX_NEIGHBORS: usize = 32;
/// Minimum items per task for trivially cheap per-particle passes.
pub(crate) const CHEAP_CHUNK: usize = 8192;
/// Minimum particles per task for passes that walk neighbour lists. Small scenes then run
/// on one thread instead of paying to wake the others.
pub(crate) const NEIGHBOR_CHUNK: usize = 1024;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum Material {
    Sand = 0,
    Water = 1,
    Wall = 2,
    Ice = 3,
    Steam = 4,
    Lava = 5,
    Stone = 6,
    Glass = 7,
    MoltenGlass = 8,
}

impl Material {
    pub const ALL: [Material; 9] = [
        Material::Sand,
        Material::Water,
        Material::Wall,
        Material::Ice,
        Material::Steam,
        Material::Lava,
        Material::Stone,
        Material::Glass,
        Material::MoltenGlass,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Material::Sand => "Sand",
            Material::Water => "Water",
            Material::Wall => "Wall",
            Material::Ice => "Ice",
            Material::Steam => "Steam",
            Material::Lava => "Lava",
            Material::Stone => "Stone",
            Material::Glass => "Glass",
            Material::MoltenGlass => "Molten glass",
        }
    }

    /// Solids that bond into rigid, breakable bodies (see rigid.rs).
    #[inline]
    pub fn is_bondable(self) -> bool {
        self.props().strength.is_some()
    }

    #[inline]
    pub fn props(self) -> &'static MaterialProps {
        &PROPS[self as usize]
    }

    /// Liquids get the PBF density constraint; everything else is a solid (or, for steam, a
    /// light gas made of frictionless particles).
    #[inline]
    pub fn is_fluid(self) -> bool {
        self.props().liquid.is_some()
    }

    /// Gases spread out under a soft pressure instead of stacking up in hard contact.
    #[inline]
    pub fn is_gas(self) -> bool {
        self.props().gas
    }

    /// Temperature (deg C) a freshly painted particle starts at.
    pub fn spawn_temp(self) -> f32 {
        self.props().spawn_temp
    }
}

/// Room temperature, deg C. Exposed particles drift towards it.
pub const AMBIENT_TEMP: f32 = 20.0;

/// A phase change: become `to` when the temperature passes `at` (deg C).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Phase {
    pub to: Material,
    pub at: f32,
}

/// A liquid's XSPH viscosity against temperature: `thin` at `hot` deg C and above, rising
/// to `thick` at `set` (where it freezes). `curve` shapes the rise: above 1 it stays runny
/// until close to setting, below 1 it thickens early and stays stringy for longer.
#[derive(Clone, Copy, Debug)]
pub struct Viscosity {
    pub set: f32,
    pub hot: f32,
    pub thick: f32,
    pub thin: f32,
    pub curve: f32,
}

/// How much a bond in a rigid body of this material takes before it snaps (see rigid.rs).
#[derive(Clone, Copy, Debug)]
pub struct Strength {
    pub tensile: f32,
    pub compressive: f32,
    /// How fast cracks run, relative to ice (1): brittle glass shatters in an instant, where
    /// a crack in ice or stone creeps through over a few frames.
    pub crack_speed: f32,
}

/// Everything that makes a material what it is. Phase changes, viscosity and strength are
/// data here, so a new material is a new entry rather than new rules in the code.
pub struct MaterialProps {
    /// 1 / mass. Zero means immovable.
    pub inv_mass: f32,
    /// Static and kinetic friction coefficients (position-based Coulomb friction).
    pub mu_static: f32,
    pub mu_kinetic: f32,
    /// A supported particle slower than this (world units/s) falls asleep and is held
    /// still. It wakes when it loses support or is pushed faster than `Params::wake_ratio`
    /// times this.
    pub sleep_speed: f32,
    /// Heat conduction (relative units) and heat capacity (energy per degree, per particle).
    pub conductivity: f32,
    pub heat_capacity: f32,
    /// Multiplier on gravity (negative rises) and velocity damping per second.
    pub gravity_scale: f32,
    pub drag: f32,
    /// A gas: spreads out under a soft pressure instead of stacking up in hard contact.
    pub gas: bool,
    /// Temperature (deg C) a freshly painted particle starts at. A molten material must start
    /// above its freezing point, or it would set the moment it is painted.
    pub spawn_temp: f32,
    /// Becomes another material above (`melt`) or below (`freeze`) a temperature.
    pub melt: Option<Phase>,
    pub freeze: Option<Phase>,
    /// Latent heat of melting, in degrees of its own heat capacity: while melting it holds at
    /// the melting point for heat flow, and only changes once it has taken in this much.
    pub latent: f32,
    /// Freezing needs a seed: something solid to grow from, the box, or deep cold.
    pub seeded: bool,
    /// Liquids: viscosity against temperature. `None` for everything else.
    pub liquid: Option<Viscosity>,
    /// Bonds into rigid, breakable bodies with this strength (see rigid.rs).
    pub strength: Option<Strength>,
    /// Bits of a broken body too small to be a solid piece become this material. With `None`
    /// they stay as loose grains of this material, using `loose_mu` and `loose_sleep`
    /// instead of the solid's friction and sleep speed (snow, rubble).
    pub loose_to: Option<Material>,
    pub loose_mu: (f32, f32),
    pub loose_sleep: f32,
    /// A bondable solid hotter than this is too soft to crack (it has only just set, like
    /// glass before it is annealed or rock fresh from lava), and its loose bits don't crumble.
    pub soft_above: f32,
}

const BASE: MaterialProps = MaterialProps {
    inv_mass: 1.0, mu_static: 0.0, mu_kinetic: 0.0, sleep_speed: 0.0,
    conductivity: 1.0, heat_capacity: 2.0, gravity_scale: 1.0, drag: 0.0,
    gas: false, spawn_temp: AMBIENT_TEMP,
    melt: None, freeze: None, latent: 0.0, seeded: false,
    liquid: None, strength: None, loose_to: None, loose_mu: (0.0, 0.0), loose_sleep: 0.0,
    soft_above: f32::INFINITY,
};

const fn phase(to: Material, at: f32) -> Option<Phase> {
    Some(Phase { to, at })
}

/// Masses are relative to water: sand, lava and stone ~2.6x, steam very light, ice 0.8x. (Real
/// ice is 0.92x, but at that density buoyancy here is too weak to beat the water's drag and
/// icebergs barely rise; at 0.8x they float up within a couple of seconds.) Thermal values are
/// loosely based on the real materials, scaled for gameplay. Each phase change has a gap to
/// its reverse (water boils at 100, steam condenses at 90), so nothing flickers back and forth.
const PROPS: [MaterialProps; 9] = [
    // Sand: melts into molten glass.
    MaterialProps {
        inv_mass: 1.0 / 2.6, mu_static: 0.75, mu_kinetic: 0.55, sleep_speed: 2.0,
        conductivity: 0.25, heat_capacity: 2.0,
        melt: phase(Material::MoltenGlass, 1700.0),
        ..BASE
    },
    // Water: freezes from a seed, boils into steam.
    MaterialProps {
        inv_mass: 1.0, conductivity: 0.6, heat_capacity: 4.2,
        melt: phase(Material::Steam, 100.0),
        freeze: phase(Material::Ice, 0.0),
        seeded: true,
        liquid: Some(Viscosity { set: 0.0, hot: 100.0, thick: 0.1, thin: 0.1, curve: 1.0 }),
        ..BASE
    },
    // Wall: the static building material; never moves, melts or breaks.
    MaterialProps { inv_mass: 0.0, mu_static: 0.6, mu_kinetic: 0.45, conductivity: 1.5, ..BASE },
    // Ice: slippery; bonded into rigid bodies. Loose ice is snow: grippy like packed snow,
    // and it can settle, so it piles up instead of sliding about like the solid it came from.
    MaterialProps {
        inv_mass: 1.0 / 0.8, mu_static: 0.3, mu_kinetic: 0.15, conductivity: 2.2, heat_capacity: 2.1,
        spawn_temp: -20.0,
        melt: phase(Material::Water, 0.0),
        latent: 60.0,
        strength: Some(Strength { tensile: 4000.0, compressive: 60000.0, crack_speed: 1.0 }),
        loose_mu: (0.8, 0.6),
        loose_sleep: 2.0,
        ..BASE
    },
    // Steam: a light, frictionless gas that rises and is slowed by the air.
    MaterialProps {
        inv_mass: 1.0 / 0.05, conductivity: 0.05, heat_capacity: 0.3, gravity_scale: -0.3, drag: 3.0,
        gas: true,
        spawn_temp: 150.0,
        freeze: phase(Material::Water, 90.0),
        ..BASE
    },
    // Lava: heavy; runny when hot, a slow crawl just before it sets into stone.
    MaterialProps {
        inv_mass: 1.0 / 2.6, conductivity: 1.0, heat_capacity: 2.5,
        spawn_temp: 1900.0,
        freeze: phase(Material::Stone, 1100.0),
        liquid: Some(Viscosity { set: 1100.0, hot: 1900.0, thick: 0.97, thin: 0.35, curve: 1.5 }),
        ..BASE
    },
    // Stone: tough rigid rock. Broken down to single bits, it is rubble: coarse and grippy.
    MaterialProps {
        inv_mass: 1.0 / 2.6, mu_static: 0.8, mu_kinetic: 0.6, conductivity: 1.2, heat_capacity: 2.0,
        melt: phase(Material::Lava, 1200.0),
        strength: Some(Strength { tensile: 20000.0, compressive: 200000.0, crack_speed: 1.0 }),
        loose_mu: (0.85, 0.65),
        loose_sleep: 2.0,
        soft_above: 900.0,
        ..BASE
    },
    // Glass: rigid and brittle; its smallest fragments are sand again.
    MaterialProps {
        inv_mass: 1.0 / 2.5, mu_static: 0.4, mu_kinetic: 0.3, conductivity: 1.0, heat_capacity: 2.0,
        melt: phase(Material::MoltenGlass, 1500.0),
        strength: Some(Strength { tensile: 700.0, compressive: 80000.0, crack_speed: 4.0 }),
        loose_to: Some(Material::Sand),
        loose_mu: (0.75, 0.55),
        loose_sleep: 2.0,
        soft_above: 1100.0,
        ..BASE
    },
    // Molten glass: thick and stringy over a wide range, setting into glass.
    MaterialProps {
        inv_mass: 1.0 / 2.4, conductivity: 1.0, heat_capacity: 2.2,
        spawn_temp: 2000.0,
        freeze: phase(Material::Glass, 1400.0),
        liquid: Some(Viscosity { set: 1400.0, hot: 2000.0, thick: 0.98, thin: 0.5, curve: 0.6 }),
        ..BASE
    },
];

/// A liquid's XSPH viscosity coefficient at temperature `t` (deg C); 0 for non-liquids.
pub(crate) fn liquid_viscosity(m: Material, t: f32) -> f32 {
    let Some(v) = m.props().liquid else { return 0.0 };
    // A broken temperature (NaN) reads as just setting: thick, but finite.
    let t = if t.is_nan() { v.set } else { t };
    let s = if v.hot > v.set { ((v.hot - t) / (v.hot - v.set)).clamp(0.0, 1.0) } else { 0.0 };
    (v.thin + (v.thick - v.thin) * s.powf(v.curve)).clamp(0.0, 0.98)
}

/// Static and kinetic friction of one particle at temperature `t` (a pair uses the lower of
/// the two). Loose bits of a bondable material (snow, rubble) use the material's loose
/// friction. Thick liquids grip what they flow over, in proportion to how thick they are at
/// this heat: their own viscosity only evens out speeds within the liquid, so without this
/// cooling lava slid across the floor as freely as water instead of crawling.
#[inline]
fn friction_of(m: Material, loose: bool, t: f32) -> (f32, f32) {
    if loose {
        m.props().loose_mu
    } else if m.is_fluid() {
        let v = liquid_viscosity(m, t);
        let grip = ((v - 0.3) / 0.68).clamp(0.0, 1.0) * LIQUID_GRIP;
        (grip, grip * 0.8)
    } else {
        (m.props().mu_static, m.props().mu_kinetic)
    }
}

/// Friction of the thickest liquid against a surface (see `friction_of`).
const LIQUID_GRIP: f32 = 1.2;

#[derive(Clone, Debug)]
pub struct Params {
    pub gravity: Vec2,
    pub substeps: u32,
    pub iterations: u32,
    /// Contact distance between water and solids, as a fraction of the diameter.
    pub wet_contact: f32,
    /// Multiplier on all friction coefficients.
    pub friction_scale: f32,
    /// Constraint softening for water (PBF epsilon), relative to a resting particle's
    /// gradient sum. Higher is softer and more stable; lower is less compressible.
    pub water_softness: f32,
    /// Multiplier on every liquid's XSPH viscosity.
    pub viscosity_scale: f32,
    /// Largest distance a particle may travel in one substep, as a fraction of its diameter.
    pub max_step: f32,
    /// Multiplier on every material's `sleep_speed` (0 disables sleeping).
    pub sleep_scale: f32,
    /// Hysteresis: a sleeping particle wakes only above `sleep_speed * wake_ratio`. Small
    /// numerical jitter can then never restart a pile that has settled.
    pub wake_ratio: f32,
    /// Seconds a particle has to stay slow and supported before it falls asleep.
    pub sleep_delay: f32,
    /// A particle counts as supported (allowed to sleep) when the constraints pushed it back
    /// against gravity by at least this fraction of gravity's pull in the substep.
    pub support_fraction: f32,
    /// Bounciness of contacts with solids and the box (0 = none). Below 1, separation that the
    /// position solve added beyond this bounce is removed; 1 or more turns that off.
    pub restitution: f32,
    /// Heat conduction rate multiplier, and how fast exposed surfaces cool to the air.
    pub conduction: f32,
    pub air_cooling: f32,
    /// Ice bonds snap when stretched or squashed by more than this fraction of their rest
    /// length in one substep.
    pub ice_strength: f32,
    /// How strongly shape matching pulls ice back to its rigid shape each substep (1 = fully).
    pub ice_stiffness: f32,
    /// Gas: strength of the soft pressure between gas particles (position push per substep at
    /// zero distance), and the size of the random thermal kicks (velocity change per second).
    pub gas_pressure: f32,
    /// Multiplier on every bondable material's tensile and compressive strength (see
    /// `MaterialProps::strength`; force units, one ice particle weighs 200).
    pub strength_scale: f32,
    /// Conjugate-gradient iterations per body per frame for the stress solve.
    pub stress_iterations: u32,
    /// At most this fraction of a body's bonds snap per frame, so cracks run.
    pub crack_rate: f32,
    /// Stress solves per frame once bonds start snapping (lets impact cracks run through).
    pub crack_rounds: u32,
    /// Outside forces on ice are averaged over this many seconds before the stress solve.
    /// The solver stops bodies dead in one frame (nothing flexes), which would turn every
    /// gentle landing into a huge force; real ice and supports give a little and spread it.
    pub load_smoothing: f32,
    /// Most separation speed (world units/s) the solver's corrections may add to a particle
    /// in one substep (see `update_velocities`).
    pub max_separation_speed: f32,
    /// Rounds of rigid fit and box push-back per substep for ice bodies (see `match_shapes`).
    pub box_fit_rounds: u32,
    pub gas_jitter: f32,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            gravity: Vec2::new(0.0, 250.0),
            substeps: 12,
            iterations: 1,
            wet_contact: 0.7,
            friction_scale: 1.0,
            water_softness: 1.0,
            viscosity_scale: 1.0,
            max_step: 0.9,
            sleep_scale: 1.0,
            wake_ratio: 4.0,
            sleep_delay: 0.5,
            support_fraction: 0.1,
            restitution: 1.0,
            conduction: 25.0,
            air_cooling: 0.5,
            ice_strength: 0.35,
            ice_stiffness: 1.0,
            gas_pressure: 0.12,
            strength_scale: 1.0,
            stress_iterations: 60,
            crack_rate: 0.02,
            crack_rounds: 4,
            load_smoothing: 0.08,
            max_separation_speed: 40.0,
            box_fit_rounds: 3,
            gas_jitter: 400.0,
        }
    }
}

#[derive(Clone, Copy, Default, Debug)]
pub struct Stats {
    pub total_ms: f32,
    pub grid_ms: f32,
    pub neighbors_ms: f32,
    pub density_ms: f32,
    pub solve_ms: f32,
    pub integrate_ms: f32,
    pub heat_ms: f32,
}

pub struct World {
    pub width: f32,
    pub height: f32,
    pub params: Params,

    pub pos: Vec<Vec2>,
    pub prev: Vec<Vec2>,
    pub vel: Vec<Vec2>,
    pub mat: Vec<Material>,
    /// Per-particle colour variation in 0..1.
    pub tint: Vec<f32>,
    /// Temperature in deg C.
    pub temp: Vec<f32>,

    /// Ice bonds and rigid bodies (see rigid.rs). `rest` is each bonded particle's position
    /// in its body's rest shape.
    pub(crate) bonds: Vec<crate::rigid::Bond>,
    pub(crate) rest: Vec<Vec2>,
    pub(crate) bodies: crate::rigid::Bodies,
    /// Particles that gained bonds since the bodies were last rebuilt; their bodies take the
    /// current shape as their new rest shape.
    pub(crate) rebase: Vec<u32>,
    pub(crate) bodies_dirty: bool,
    /// Per particle, for ice stress (see rigid.rs): position right after integration this
    /// substep, the outside pushes summed over the frame, and last frame's spring
    /// displacements (the warm start for the stress solve).
    pub(crate) free: Vec<Vec2>,
    pub(crate) outside: Vec<Vec2>,
    /// This substep's outside pushes on body particles (before scaling, see`
    /// `commit_outside_push`), and every particle's velocity at the start of the substep.
    pub(crate) sub_push: Vec<Vec2>,
    pub(crate) v_start: Vec<Vec2>,
    pub(crate) stress_u: Vec<Vec2>,
    /// Outside force per unit mass on each body particle, smoothed over `Params::load_smoothing`
    /// seconds (see `smooth_loads`).
    pub(crate) load: Vec<Vec2>,

    delta: Vec<Vec2>,
    /// PBF Lagrange multiplier per water particle.
    lambda: Vec<f32>,
    /// Where each particle would be after this substep in free fall (before constraints).
    /// Comparing it with the solved position tells us whether something is holding the
    /// particle up.
    predicted: Vec<Vec2>,
    /// How many substeps in a row each particle has been slow and supported. It sleeps (its
    /// position is held) once this reaches the delay in `Params::sleep_delay`.
    pub(crate) still: Vec<u16>,
    /// Per-particle progress (0..1) of a slow change: snow towards sintering back into ice,
    /// glass grit towards wearing down into sand.
    pub(crate) progress: Vec<f32>,
    /// Sorted bonded pairs as of the last body rebuild (see `bonded_pairs`).
    pub(crate) bond_pairs: Vec<(u32, u32)>,
    /// Fixed-size neighbour lists, `MAX_NEIGHBORS` slots per particle.
    pub(crate) neighbors: Vec<u32>,
    pub(crate) neighbor_count: Vec<u8>,
    /// How far each contact was pushed apart this substep (its normal "impulse" in position
    /// units), stored in the neighbour-list slot of the particle that handled the pair.
    /// Friction is limited by it.
    pair_push: Vec<f32>,
    /// How far each particle was pushed back by the box walls this substep (x: side walls,
    /// y: floor/ceiling), for wall friction.
    pub(crate) wall_push: Vec<Vec2>,
    pub(crate) grid: Grid,
    pub(crate) grid_valid: bool,

    /// Water's number density when packed one diameter apart.
    rest_density: f32,
    /// Constraint gradient sum for a resting particle, used to scale `water_softness`.
    rest_grad_sum: f32,
    rng: u64,
    /// Counts frames, to vary the gas's random thermal motion.
    frame: u32,
    pub stats: Stats,
}

/// Unchecked shared access to a slice, for the coloured Gauss-Seidel pass where the colouring
/// (not the borrow checker) guarantees that parallel tasks touch disjoint elements.
pub(crate) struct SharedSlice<T> {
    ptr: *mut T,
    len: usize,
}

unsafe impl<T: Send> Send for SharedSlice<T> {}
unsafe impl<T: Send> Sync for SharedSlice<T> {}

impl<T: Copy> SharedSlice<T> {
    pub(crate) fn new(s: &mut [T]) -> Self {
        Self { ptr: s.as_mut_ptr(), len: s.len() }
    }
    /// Caller guarantees no other thread writes element `i` concurrently.
    #[inline]
    pub(crate) unsafe fn get(&self, i: usize) -> T {
        assert!(i < self.len);
        unsafe { *self.ptr.add(i) }
    }
    /// Caller guarantees no other thread reads or writes element `i` concurrently.
    #[inline]
    pub(crate) unsafe fn set(&self, i: usize, v: T) {
        assert!(i < self.len);
        unsafe { *self.ptr.add(i) = v }
    }
}

#[inline]
fn ms(t: Instant) -> f32 {
    t.elapsed().as_secs_f32() * 1000.0
}

/// Unit vector for two coincident particles; opposite for (i, j) and (j, i).
#[inline]
fn fallback_normal(i: usize, j: usize) -> Vec2 {
    let (a, b) = if i < j { (i, j) } else { (j, i) };
    let angle = ((a as u32).wrapping_mul(2654435761) ^ (b as u32).wrapping_mul(40503)) as f32
        * (std::f32::consts::TAU / u32::MAX as f32);
    let n = Vec2::new(angle.cos(), angle.sin());
    if i < j { n } else { -n }
}

/// Pair rule for the coloured Gauss-Seidel passes. Each pair is handled from exactly one side:
/// from the cell that has the other particle in its "forward" half (same cell with a higher
/// index, the cell to the right, or one of the three cells below). That keeps a cell's writes
/// inside x-1..x+1, y..y+1, so cells of one colour (3 apart in x, 2 apart in y) never touch
/// the same particles. Pairs further apart than one cell are picked up next substep.
#[inline]
fn forward_pair(grid: &Grid, cx: usize, cy: usize, i: usize, j: usize) -> bool {
    let (jx, jy) = grid.cell_xy(grid.cell_of(j));
    match (jx as isize - cx as isize, jy as isize - cy as isize) {
        (0, 0) => j > i,
        (1, 0) | (-1, 1) | (0, 1) | (1, 1) => true,
        _ => false,
    }
}

/// 2D poly6 kernel (density), taking squared distance.
#[inline]
fn poly6(r2: f32) -> f32 {
    let h2 = WATER_H * WATER_H;
    if r2 >= h2 {
        return 0.0;
    }
    let x = h2 - r2;
    4.0 / (std::f32::consts::PI * WATER_H.powi(8)) * x * x * x
}

/// Derivative of the 2D spiky kernel along the separation direction (negative).
#[inline]
fn spiky_grad(r: f32) -> f32 {
    let x = WATER_H - r;
    -30.0 / (std::f32::consts::PI * WATER_H.powi(5)) * x * x
}

/// Density and constraint-gradient sum for one particle in a perfect hexagonal lattice.
fn lattice_density(spacing: f32) -> (f32, f32) {
    let row = spacing * 3f32.sqrt() * 0.5;
    let mut rho = poly6(0.0);
    let mut grad_sq = 0.0;
    for j in -4i32..=4 {
        for i in -4i32..=4 {
            let x = (i as f32 + 0.5 * (j.rem_euclid(2) as f32)) * spacing;
            let y = j as f32 * row;
            let r = (x * x + y * y).sqrt();
            if r > 1e-6 && r < WATER_H {
                rho += poly6(r * r);
                grad_sq += spiky_grad(r).powi(2);
            }
        }
    }
    // In a symmetric lattice the particle's own gradient cancels, leaving the neighbours'.
    (rho, grad_sq / (rho * rho))
}

impl World {
    pub fn new(width: f32, height: f32) -> Self {
        let (rest_density, rest_grad_sum) = lattice_density(DIAMETER);
        Self {
            width,
            height,
            params: Params::default(),
            pos: Vec::new(),
            prev: Vec::new(),
            vel: Vec::new(),
            mat: Vec::new(),
            tint: Vec::new(),
            temp: Vec::new(),
            bonds: Vec::new(),
            rest: Vec::new(),
            bodies: Default::default(),
            rebase: Vec::new(),
            bodies_dirty: false,
            free: Vec::new(),
            outside: Vec::new(),
            sub_push: Vec::new(),
            v_start: Vec::new(),
            stress_u: Vec::new(),
            load: Vec::new(),
            delta: Vec::new(),
            lambda: Vec::new(),
            predicted: Vec::new(),
            still: Vec::new(),
            progress: Vec::new(),
            bond_pairs: Vec::new(),
            neighbors: Vec::new(),
            neighbor_count: Vec::new(),
            pair_push: Vec::new(),
            wall_push: Vec::new(),
            grid: Grid::new(width, height, WATER_H),
            grid_valid: false,
            rest_density,
            rest_grad_sum,
            rng: 0x9E37_79B9_7F4A_7C15,
            frame: 0,
            stats: Stats::default(),
        }
    }

    pub fn len(&self) -> usize {
        self.pos.len()
    }

    pub fn count(&self, m: Material) -> usize {
        self.mat.iter().filter(|&&x| x == m).count()
    }

    pub fn clear(&mut self) {
        self.pos.clear();
        self.prev.clear();
        self.vel.clear();
        self.mat.clear();
        self.tint.clear();
        self.temp.clear();
        self.rest.clear();
        self.still.clear();
        self.progress.clear();
        self.stress_u.clear();
        self.load.clear();
        self.bonds.clear();
        self.rebase.clear();
        self.bodies_dirty = true;
        self.grid_valid = false;
    }

    fn rand(&mut self) -> f32 {
        // xorshift64*
        self.rng ^= self.rng >> 12;
        self.rng ^= self.rng << 25;
        self.rng ^= self.rng >> 27;
        (self.rng.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32 / (1u64 << 24) as f32
    }

    pub fn add(&mut self, p: Vec2, m: Material, v: Vec2) {
        let t = self.rand();
        self.pos.push(p);
        self.prev.push(p);
        self.vel.push(v);
        self.mat.push(m);
        self.tint.push(t);
        self.temp.push(m.spawn_temp());
        self.rest.push(p);
        self.still.push(0);
        self.progress.push(0.0);
        self.stress_u.push(Vec2::ZERO);
        self.load.push(Vec2::ZERO);
        self.grid_valid = false;
    }

    /// Positions of a fixed world-space hexagonal lattice inside a rectangle.
    fn lattice_points(min: Vec2, max: Vec2) -> impl Iterator<Item = Vec2> {
        let row = DIAMETER * 3f32.sqrt() * 0.5;
        let j0 = ((min.y - RADIUS) / row).ceil() as i32;
        let j1 = ((max.y - RADIUS) / row).floor() as i32;
        (j0..=j1).flat_map(move |j| {
            let off = RADIUS + 0.5 * DIAMETER * (j.rem_euclid(2) as f32);
            let i0 = ((min.x - off) / DIAMETER).ceil() as i32;
            let i1 = ((max.x - off) / DIAMETER).floor() as i32;
            (i0..=i1).map(move |i| Vec2::new(off + i as f32 * DIAMETER, RADIUS + j as f32 * row))
        })
    }

    /// Hexagonal lattice sites inside a rectangle (for building test scenes).
    pub fn lattice_points_pub(min: Vec2, max: Vec2) -> Vec<Vec2> {
        Self::lattice_points(min, max).collect()
    }

    fn in_bounds(&self, p: Vec2) -> bool {
        p.x >= RADIUS && p.y >= RADIUS && p.x <= self.width - RADIUS && p.y <= self.height - RADIUS
    }

    /// Fill a rectangle with no occupancy check (for building scenes).
    pub fn fill_rect(&mut self, min: Vec2, max: Vec2, m: Material) {
        let first = self.len();
        for p in Self::lattice_points(min, max).collect::<Vec<_>>() {
            if self.in_bounds(p) {
                self.add(p, m, Vec2::ZERO);
            }
        }
        if m.is_bondable() {
            self.bond_new(first);
        }
    }

    /// Fill a rectangle with loose (unbonded) ice, i.e. snow.
    pub fn fill_snow(&mut self, min: Vec2, max: Vec2) {
        for p in Self::lattice_points(min, max).collect::<Vec<_>>() {
            if self.in_bounds(p) {
                let jitter = Vec2::new(self.rand() - 0.5, self.rand() - 0.5) * (0.1 * DIAMETER);
                self.add(p + jitter, Material::Ice, Vec2::ZERO);
            }
        }
    }

    /// A thick line of particles (for building scenes).
    pub fn add_segment(&mut self, a: Vec2, b: Vec2, thickness: f32, m: Material) {
        let min = a.min(b) - Vec2::splat(thickness);
        let max = a.max(b) + Vec2::splat(thickness);
        let ab = b - a;
        let len2 = ab.length_squared().max(1e-6);
        for p in Self::lattice_points(min, max).collect::<Vec<_>>() {
            let t = ((p - a).dot(ab) / len2).clamp(0.0, 1.0);
            if (a + ab * t).distance(p) <= thickness * 0.5 && self.in_bounds(p) {
                self.add(p, m, Vec2::ZERO);
            }
        }
    }

    fn ensure_grid(&mut self) {
        if !self.grid_valid {
            self.grid.build(&self.pos);
            self.grid_valid = true;
        }
    }

    /// Spawn particles on empty lattice sites inside a circle. Returns how many were added.
    pub fn spawn_circle(&mut self, c: Vec2, r: f32, m: Material) -> usize {
        self.ensure_grid();
        let min_d2 = (DIAMETER * 0.85).powi(2);
        let candidates: Vec<Vec2> = Self::lattice_points(c - Vec2::splat(r), c + Vec2::splat(r))
            .filter(|p| p.distance_squared(c) <= r * r && self.in_bounds(*p))
            .filter(|&p| {
                let mut free = true;
                self.grid.for_each_near(p, |j| {
                    if self.pos[j].distance_squared(p) < min_d2 {
                        free = false;
                    }
                });
                free
            })
            .collect();
        let first = self.len();
        for &p in &candidates {
            let jitter = Vec2::new(self.rand() - 0.5, self.rand() - 0.5) * (0.05 * DIAMETER);
            self.add(p + jitter, m, Vec2::ZERO);
        }
        if m.is_bondable() && !candidates.is_empty() {
            self.bond_new(first);
        }
        candidates.len()
    }

    pub fn erase_circle(&mut self, c: Vec2, r: f32) {
        let r2 = r * r;
        let keep: Vec<bool> = self.pos.iter().map(|p| p.distance_squared(c) > r2).collect();
        fn retain<T>(v: &mut Vec<T>, keep: &[bool]) {
            let mut k = keep.iter();
            v.retain(|_| *k.next().unwrap());
        }
        retain(&mut self.pos, &keep);
        retain(&mut self.prev, &keep);
        retain(&mut self.vel, &keep);
        retain(&mut self.mat, &keep);
        retain(&mut self.tint, &keep);
        retain(&mut self.temp, &keep);
        retain(&mut self.rest, &keep);
        retain(&mut self.still, &keep);
        if self.progress.len() == keep.len() {
            retain(&mut self.progress, &keep);
        } else {
            self.progress.clear();
        }
        retain(&mut self.stress_u, &keep);
        retain(&mut self.load, &keep);
        // Bonds follow their particles to the new indices; bonds to erased particles go.
        let mut new_index = vec![u32::MAX; keep.len()];
        let mut next = 0u32;
        for (i, &k) in keep.iter().enumerate() {
            if k {
                new_index[i] = next;
                next += 1;
            }
        }
        self.remap_bonds(&new_index);
        self.grid_valid = false;
    }

    /// Raise or lower the temperature of everything in a circle by up to `amount` degrees,
    /// fading towards the edge, within -100..3000 deg C.
    pub fn heat_circle(&mut self, c: Vec2, r: f32, amount: f32) {
        for i in 0..self.pos.len() {
            let d = self.pos[i].distance(c);
            if d < r {
                self.temp[i] = (self.temp[i] + amount * (1.0 - 0.7 * d / r)).clamp(-100.0, 3000.0);
            }
        }
    }

    /// Add velocity to movable particles in a circle, fading towards the edge.
    pub fn push_circle(&mut self, c: Vec2, r: f32, dv: Vec2) {
        for i in 0..self.pos.len() {
            if self.mat[i].props().inv_mass == 0.0 {
                continue;
            }
            let d = self.pos[i].distance(c);
            if d < r {
                self.vel[i] += dv * (1.0 - d / r);
            }
        }
    }

    /// Permute all particle arrays into grid-cell order so neighbours sit close in memory.
    fn reorder(&mut self) {
        fn permute<T: Copy + Send + Sync>(v: &mut Vec<T>, order: &[u32]) {
            *v = order.par_iter().map(|&i| v[i as usize]).collect();
        }
        let order = std::mem::take(&mut self.grid.sorted);
        permute(&mut self.pos, &order);
        permute(&mut self.prev, &order);
        permute(&mut self.vel, &order);
        permute(&mut self.mat, &order);
        permute(&mut self.tint, &order);
        permute(&mut self.still, &order);
        self.progress.resize(order.len(), 0.0);
        permute(&mut self.progress, &order);
        permute(&mut self.temp, &order);
        permute(&mut self.rest, &order);
        permute(&mut self.stress_u, &order);
        permute(&mut self.load, &order);
        // Bonds store particle indices, so point them at the new positions in the arrays.
        let mut new_index = vec![0u32; order.len()];
        for (k, &old) in order.iter().enumerate() {
            new_index[old as usize] = k as u32;
        }
        self.remap_bonds(&new_index);
        self.grid.sorted = order;
        self.grid.mark_identity();
    }


    /// (mean neighbours, max neighbours, particles at list capacity) from the last substep.
    pub fn neighbor_stats(&self) -> (f32, u8, usize) {
        let n = self.neighbor_count.len().max(1);
        let sum: usize = self.neighbor_count.iter().map(|&c| c as usize).sum();
        let max = self.neighbor_count.iter().copied().max().unwrap_or(0);
        let full = self.neighbor_count.iter().filter(|&&c| c as usize == MAX_NEIGHBORS).count();
        (sum as f32 / n as f32, max, full)
    }

    /// Mean and 99th-percentile water density relative to rest (1.0 = incompressible).
    pub fn water_density_ratio(&self) -> (f32, f32) {
        let h2 = WATER_H * WATER_H;
        let mut ratios: Vec<f32> = (0..self.len())
            .filter(|&i| self.mat[i] == Material::Water && i < self.neighbor_count.len())
            .map(|i| {
                let xi = self.pos[i];
                let list = &self.neighbors[i * MAX_NEIGHBORS..i * MAX_NEIGHBORS + self.neighbor_count[i] as usize];
                let rho: f32 = poly6(0.0)
                    + list.iter().map(|&j| (xi - self.pos[j as usize]).length_squared()).filter(|&r2| r2 < h2).map(poly6).sum::<f32>();
                rho / self.rest_density
            })
            .collect();
        if ratios.is_empty() {
            return (0.0, 0.0);
        }
        ratios.sort_by(f32::total_cmp);
        let mean = ratios.iter().sum::<f32>() / ratios.len() as f32;
        (mean, ratios[ratios.len() * 99 / 100])
    }

    pub fn step(&mut self, dt: f32) {
        // Run inside the thread pool so each short parallel pass below starts on a worker
        // thread, instead of being handed over from the main thread and waited on.
        rayon::scope(|_| self.step_inner(dt));
    }

    fn step_inner(&mut self, dt: f32) {
        let t_total = Instant::now();
        self.stats = Stats::default();
        let n = self.pos.len();
        if n == 0 {
            return;
        }
        self.delta.resize(n, Vec2::ZERO);
        self.lambda.resize(n, 0.0);
        self.neighbors.resize(n * MAX_NEIGHBORS, 0);
        self.neighbor_count.resize(n, 0);
        self.pair_push.resize(n * MAX_NEIGHBORS, 0.0);
        self.wall_push.resize(n, Vec2::ZERO);
        self.predicted.resize(n, Vec2::ZERO);
        self.still.resize(n, 0);
        self.progress.resize(n, 0.0);
        self.stress_u.resize(n, Vec2::ZERO);
        self.load.resize(n, Vec2::ZERO);
        self.free.resize(n, Vec2::ZERO);
        self.outside.clear();
        self.outside.resize(n, Vec2::ZERO);

        let t = Instant::now();
        self.grid.build(&self.pos);
        self.reorder();
        // Reordering moved every particle's index, so body membership is rebuilt.
        self.rebuild_bodies();
        self.stats.grid_ms += ms(t);

        let substeps = self.params.substeps.max(1);
        let h = dt / substeps as f32;
        for _ in 0..substeps {
            let t = Instant::now();
            if !self.bonds.is_empty() {
                self.v_start.clone_from(&self.vel);
                self.sub_push.clear();
                self.sub_push.resize(n, Vec2::ZERO);
            }
            self.integrate(h);
            self.stats.integrate_ms += ms(t);

            let t = Instant::now();
            self.grid.build(&self.pos);
            self.stats.grid_ms += ms(t);
            let t = Instant::now();
            self.build_neighbors();
            self.pair_push.par_iter_mut().with_min_len(CHEAP_CHUNK).for_each(|p| *p = 0.0);
            self.wall_push.par_iter_mut().with_min_len(CHEAP_CHUNK).for_each(|p| *p = Vec2::ZERO);
            self.stats.neighbors_ms += ms(t);

            for _ in 0..self.params.iterations.max(1) {
                let t = Instant::now();
                self.compute_lambda();
                self.stats.density_ms += ms(t);

                let t = Instant::now();
                self.solve_fluid();
                self.solve_gas();
                self.solve_contacts();
                self.enforce_bounds();
                // Ice: snap bonds that the contacts and walls strained too far (a hard hit
                // squashes the part that hit), then pull every body back to its rigid shape,
                // which spreads each push over the whole body.
                if !self.bonds.is_empty() {
                    self.record_outside_push();
                    if self.break_bonds() {
                        self.rebuild_bodies();
                    }
                    self.match_shapes();
                }
                self.stats.solve_ms += ms(t);
            }

            let t = Instant::now();
            self.update_velocities(h);
            if !self.bonds.is_empty() {
                self.rigidify_velocities(h);
                self.commit_outside_push(h);
            }
            self.apply_friction(h);
            self.settle(h);
            self.stats.integrate_ms += ms(t);
        }

        // Stress inside the ice bodies, from this frame's outside forces; overloaded bonds snap.
        // After bonds snap the load moves to their neighbours, so the stress is solved again
        // (a few rounds): a hard hit can send a crack right through the ice in one frame,
        // while a slow overload still cracks a little at a time.
        self.smooth_loads(dt, h);
        // Brittle materials get more rounds (see `solve_stress`).
        let fastest = Material::ALL.iter().filter_map(|m| m.props().strength).fold(1.0f32, |a, s| a.max(s.crack_speed));
        let rounds = (self.params.crack_rounds as f32 * fastest).ceil() as u32;
        for round in 0..rounds {
            if !self.solve_stress(dt, h, round) {
                break;
            }
            self.rebuild_bodies();
        }
        // Grit too small to be a solid piece wears down as it rubs (glass grit into sand).
        self.wear_loose(dt);

        // Heat flow and phase changes, once per frame on the last substep's neighbour lists.
        let t = Instant::now();
        self.conduct_heat(dt);
        self.change_phases();
        self.weld_hot();
        self.sinter_snow(dt);
        self.stats.heat_ms = ms(t);

        self.grid_valid = true;
        self.stats.total_ms = ms(t_total);
    }

    fn integrate(&mut self, h: f32) {
        let g = self.params.gravity;
        let vmax = self.params.max_step * DIAMETER / h;
        self.frame = self.frame.wrapping_add(1);
        let seed = self.frame;
        let jitter = self.params.gas_jitter * h;
        (&mut self.pos, &mut self.prev, &mut self.vel, &self.mat, &mut self.predicted, &mut self.free)
            .into_par_iter()
            .enumerate()
            .with_min_len(CHEAP_CHUNK)
            .for_each(|(i, (p, prev, v, m, predicted, free))| {
                *prev = *p;
                let props = m.props();
                if props.inv_mass == 0.0 {
                    *v = Vec2::ZERO;
                } else {
                    *v = (*v + g * (props.gravity_scale * h)) / (1.0 + props.drag * h);
                    if m.is_gas() {
                        // Thermal motion: a small random kick each substep keeps a gas
                        // churning and spreading instead of settling into a lattice.
                        let r = (i as u32).wrapping_mul(0x9E37_79B9) ^ seed.wrapping_mul(0x85EB_CA6B);
                        let r = r ^ (r >> 15);
                        let r = r.wrapping_mul(0x2C1B_3C6D);
                        let a = (r & 0xFFFF) as f32 / 65535.0 - 0.5;
                        let b = (r >> 16) as f32 / 65535.0 - 0.5;
                        *v += Vec2::new(a, b) * (2.0 * jitter);
                    }
                    *v = v.clamp_length_max(vmax);
                    *p += *v * h;
                }
                *predicted = *p;
                *free = *p;
            });
    }

    /// Collect every particle within the water kernel radius (which also covers contacts)
    /// once per substep; the density, solve and viscosity passes all reuse the list.
    fn build_neighbors(&mut self) {
        let (pos, grid) = (&self.pos, &self.grid);
        let h2 = WATER_H * WATER_H;
        (self.neighbors.par_chunks_mut(MAX_NEIGHBORS), &mut self.neighbor_count)
            .into_par_iter()
            .enumerate()
            .with_min_len(NEIGHBOR_CHUNK)
            .for_each(|(i, (list, count))| {
                let xi = pos[i];
                let mut c = 0;
                grid.for_each_near(xi, |j| {
                    if j != i && c < MAX_NEIGHBORS && (xi - pos[j]).length_squared() < h2 {
                        list[c] = j as u32;
                        c += 1;
                    }
                });
                *count = c as u8;
            });
    }

    /// PBF: lambda_i = -C_i / (sum_k w_k |grad_k C_i|^2 + eps), with C_i = rho_i/rho0 - 1.
    /// The constraint only pushes (C clamped at zero), so free surfaces don't clump.
    /// Inverse mass of a particle in the liquid's density solve and in its contacts with a
    /// liquid. Steam counts as heavy as water there. At its real weight (20 times lighter) it
    /// soaked up nearly all of every density correction around it, so a bubble deep down,
    /// where the water is most compressed and corrections are largest, was shoved about at
    /// random (often downwards) instead of rising. At water's weight, the pressure that holds
    /// the water up lifts the bubble the same way, and the steam's own lift makes it rise:
    /// buoyancy.
    #[inline]
    fn liquid_inv_mass(m: Material) -> f32 {
        if m.is_gas() { Material::Water.props().inv_mass } else { m.props().inv_mass }
    }

    fn compute_lambda(&mut self) {
        let (pos, mat) = (&self.pos, &self.mat);
        let (nbrs, counts) = (&self.neighbors, &self.neighbor_count);
        let inv_rho0 = 1.0 / self.rest_density;
        let eps = self.params.water_softness * self.rest_grad_sum;
        let h2 = WATER_H * WATER_H;
        self.lambda
            .par_iter_mut()
            .enumerate()
            .with_min_len(NEIGHBOR_CHUNK)
            .for_each(|(i, lambda)| {
                *lambda = 0.0;
                if !mat[i].is_fluid() {
                    return;
                }
                let wi = mat[i].props().inv_mass;
                let xi = pos[i];
                let mut rho = poly6(0.0);
                let mut grad_i = Vec2::ZERO;
                let mut grad_sq = 0.0f32;
                for &j in &nbrs[i * MAX_NEIGHBORS..i * MAX_NEIGHBORS + counts[i] as usize] {
                    let j = j as usize;
                    let r = xi - pos[j];
                    let r2 = r.length_squared();
                    if r2 >= h2 {
                        continue;
                    }
                    rho += poly6(r2);
                    let dist = r2.sqrt();
                    let n = if dist > 1e-6 { r / dist } else { fallback_normal(i, j) };
                    let g = n * (spiky_grad(dist) * inv_rho0);
                    grad_i += g;
                    grad_sq += Self::liquid_inv_mass(mat[j]) * g.length_squared();
                }
                let c = rho * inv_rho0 - 1.0;
                if c > 0.0 {
                    *lambda = -c / (wi * grad_i.length_squared() + grad_sq + eps);
                }
            });
    }

    /// Water density constraints, solved Jacobi-style in parallel. Each particle gathers
    /// dx_i = w_i * sum_j (lambda_i + lambda_j) * grad W_ij / rho0. Lambda is zero for solids,
    /// so sand and walls only feel the constraints of neighbouring water.
    fn solve_fluid(&mut self) {
        let (pos, mat, lambda) = (&self.pos, &self.mat, &self.lambda);
        let (nbrs, counts) = (&self.neighbors, &self.neighbor_count);
        let inv_rho0 = 1.0 / self.rest_density;
        let h2 = WATER_H * WATER_H;
        self.delta
            .par_iter_mut()
            .enumerate()
            .with_min_len(NEIGHBOR_CHUNK)
            .for_each(|(i, out)| {
                *out = Vec2::ZERO;
                let mi = mat[i];
                let wi = Self::liquid_inv_mass(mi);
                if wi == 0.0 {
                    return;
                }
                let i_fluid = mi.is_fluid();
                let xi = pos[i];
                let mut dx = Vec2::ZERO;
                for &j in &nbrs[i * MAX_NEIGHBORS..i * MAX_NEIGHBORS + counts[i] as usize] {
                    let j = j as usize;
                    if !i_fluid && !mat[j].is_fluid() {
                        continue;
                    }
                    let r = xi - pos[j];
                    let r2 = r.length_squared();
                    if r2 >= h2 {
                        continue;
                    }
                    let dist = r2.sqrt();
                    let n = if dist > 1e-6 { r / dist } else { fallback_normal(i, j) };
                    dx += n * (wi * (lambda[i] + lambda[j]) * spiky_grad(dist) * inv_rho0);
                }
                *out = dx.clamp_length_max(0.5 * DIAMETER);
            });
        // The water push also moves `predicted`, so it counts as free motion rather than
        // support: only solids (contacts, walls, floor) can hold a particle up enough to
        // sleep. Otherwise buoyancy put slowly sinking sand to sleep in mid-water.
        //
        // It is also kept inside the box right here, without recording a wall push. Water
        // can't fit between a grain and the box wall, so it presses grains against the wall
        // harder than real pressure would; counted as a wall push, that gave enough wall
        // friction to hold sand up the side of the box underwater.
        let lo = Vec2::splat(RADIUS);
        let hi = Vec2::new(self.width - RADIUS, self.height - RADIUS);
        (&mut self.pos, &mut self.predicted, &self.delta)
            .into_par_iter()
            .with_min_len(CHEAP_CHUNK)
            .for_each(|(p, predicted, d)| {
                let before = *p;
                *p = (*p + *d).clamp(lo.min(before), hi.max(before));
                *predicted += *p - before;
            });
    }

    /// Gas pressure: steam particles push each other apart softly over the whole neighbour
    /// range (like an ideal gas) rather than colliding at one diameter, so a cloud expands
    /// to fill space thinly and slides out from under overhangs instead of packing into a
    /// dense upside-down pile. Jacobi-style, each pair's push split equally.
    fn solve_gas(&mut self) {
        if !self.mat.iter().any(|m| m.is_gas()) {
            return;
        }
        let (pos, mat) = (&self.pos, &self.mat);
        let (nbrs, counts) = (&self.neighbors, &self.neighbor_count);
        let k = self.params.gas_pressure;
        let h2 = WATER_H * WATER_H;
        self.delta
            .par_iter_mut()
            .enumerate()
            .with_min_len(NEIGHBOR_CHUNK)
            .for_each(|(i, out)| {
                *out = Vec2::ZERO;
                if !mat[i].is_gas() {
                    return;
                }
                let xi = pos[i];
                for &j in &nbrs[i * MAX_NEIGHBORS..i * MAX_NEIGHBORS + counts[i] as usize] {
                    let j = j as usize;
                    if !mat[j].is_gas() {
                        continue;
                    }
                    let r = xi - pos[j];
                    let r2 = r.length_squared();
                    if r2 >= h2 {
                        continue;
                    }
                    let dist = r2.sqrt();
                    let n = if dist > 1e-6 { r / dist } else { fallback_normal(i, j) };
                    let q = 1.0 - dist / WATER_H;
                    *out += n * (0.5 * k * q * q);
                }
            });
        (&mut self.pos, &self.delta)
            .into_par_iter()
            .with_min_len(CHEAP_CHUNK)
            .for_each(|(p, d)| *p += d.clamp_length_max(0.25 * DIAMETER));
    }

    /// Contacts for every pair involving a solid, solved Gauss-Seidel style: each overlap is
    /// pushed apart immediately, so support travels up a pile within a pass instead of
    /// seeping through it over many frames. This pass only separates particles; friction is
    /// applied afterwards to velocities (`apply_friction`), limited by how hard each pair was
    /// pushed apart here. Grid cells are coloured in a 3x2 pattern so every cell of one colour
    /// can be processed in parallel (see the pair rule below).
    fn solve_contacts(&mut self) {
        let grid = &self.grid;
        let bodies = &self.bodies;
        let mat = &self.mat;
        let (nbrs, counts) = (&self.neighbors, &self.neighbor_count);
        let wet_d = self.params.wet_contact * DIAMETER;
        // Keep every correction inside the box, so contacts and walls agree within the pass
        // instead of fighting each other (which showed up as jitter along the walls).
        let lo = Vec2::splat(RADIUS);
        let hi = Vec2::new(self.width - RADIUS, self.height - RADIUS);
        let pos = SharedSlice::new(&mut self.pos);
        let pair_push = SharedSlice::new(&mut self.pair_push);
        let wall_push = SharedSlice::new(&mut self.wall_push);

        for color in 0..COLORS {
            grid.cells_of_color(color).par_iter().with_min_len(32).for_each(|&cell| {
                let (cx, cy) = grid.cell_xy(cell as usize);
                for &i in grid.particles_in(cell as usize) {
                    let i = i as usize;
                    let mi = mat[i];
                    let wi = mi.props().inv_mass;
                    let i_water = mi.is_fluid();
                    let list = &nbrs[i * MAX_NEIGHBORS..i * MAX_NEIGHBORS + counts[i] as usize];
                    for (k, &j) in list.iter().enumerate() {
                        let j = j as usize;
                        let mj = mat[j];
                        let j_water = mj.is_fluid();
                        let wj = mj.props().inv_mass;
                        // Steam on steam is handled by the soft gas pressure in `solve_gas`.
                        if (i_water && j_water) || (mi.is_gas() && mj.is_gas()) || wi + wj == 0.0 || bodies.same(i, j) {
                            continue;
                        }
                        if !forward_pair(grid, cx, cy, i, j) {
                            continue;
                        }
                        // Steam against liquid uses its liquid weight (see `liquid_inv_mass`).
                        let (wi, wj) = if i_water || j_water {
                            (Self::liquid_inv_mass(mi), Self::liquid_inv_mass(mj))
                        } else {
                            (wi, wj)
                        };
                        // SAFETY: i and j are both inside this cell's write footprint, and no
                        // other cell of the current colour reads or writes particles there.
                        // `i`'s neighbour slots are only touched while `i`'s cell is processed.
                        let (xi, xj) = unsafe { (pos.get(i), pos.get(j)) };
                        // Water already keeps its distance from solids through its density
                        // constraint; the contact here only stops tunnelling, so it uses a
                        // shorter distance rather than fighting the fluid solve.
                        let contact_d = if i_water || j_water { wet_d } else { DIAMETER };
                        let r = xi - xj;
                        let r2 = r.length_squared();
                        if r2 >= contact_d * contact_d {
                            continue;
                        }
                        let dist = r2.sqrt();
                        let n = if dist > 1e-6 { r / dist } else { fallback_normal(i, j) };
                        let pen = contact_d - dist;
                        let wsum = wi + wj;
                        let ti = xi + n * (pen * wi / wsum);
                        let tj = xj - n * (pen * wj / wsum);
                        let (ci, cj) = (ti.clamp(lo, hi), tj.clamp(lo, hi));
                        // SAFETY: as above.
                        unsafe {
                            pos.set(i, ci);
                            pos.set(j, cj);
                            pair_push.set(i * MAX_NEIGHBORS + k, pair_push.get(i * MAX_NEIGHBORS + k) + pen);
                            wall_push.set(i, wall_push.get(i) + (ci - ti).abs());
                            wall_push.set(j, wall_push.get(j) + (cj - tj).abs());
                        }
                    }
                }
            });
        }
    }

    /// Keep particles inside the box, recording how far each was pushed back for friction.
    fn enforce_bounds(&mut self) {
        let lo = Vec2::splat(RADIUS);
        let hi = Vec2::new(self.width - RADIUS, self.height - RADIUS);
        (&mut self.pos, &self.mat, &mut self.wall_push)
            .into_par_iter()
            .with_min_len(CHEAP_CHUNK)
            .for_each(|(p, m, push)| {
                if m.props().inv_mass == 0.0 {
                    return;
                }
                let c = p.clamp(lo, hi);
                *push += (c - *p).abs();
                *p = c;
            });
    }

    /// v = dx / h, plus XSPH viscosity for liquids: nudge each liquid particle towards the
    /// mean velocity of neighbours of the same liquid (thin for water, thick for lava).
    /// Written to a scratch buffer, then swapped in.
    fn update_velocities(&mut self, h: f32) {
        let inv_h = 1.0 / h;
        let vmax = self.params.max_step * DIAMETER * inv_h;
        let scale = self.params.viscosity_scale;
        let (pos, prev, mat, free, temp) = (&self.pos, &self.prev, &self.mat, &self.free, &self.temp);
        let (nbrs, counts) = (&self.neighbors, &self.neighbor_count);
        let h2 = WATER_H * WATER_H;
        let max_push = self.params.max_separation_speed;
        // v = dx / h, except that the solver's corrections this substep may stop a particle
        // and then add at most `max_separation_speed` in the direction they pushed. Pushing a
        // deep overlap apart (after a fast impact) still moves the particles, but no longer
        // launches them: without this, colliding ice bodies flew apart at hundreds of
        // units/s.
        let vel = |k: usize| {
            let before = (free[k] - prev[k]) * inv_h;
            let mut v = (pos[k] - prev[k]) * inv_h;
            let push = v - before;
            let len = push.length();
            if len > 1e-6 {
                let d = push / len;
                let allowed = before.dot(d).max(0.0) + max_push;
                let along = v.dot(d);
                if along > allowed {
                    v -= d * (along - allowed);
                }
            }
            v.clamp_length_max(vmax)
        };
        self.delta
            .par_iter_mut()
            .enumerate()
            .with_min_len(NEIGHBOR_CHUNK)
            .for_each(|(i, out)| {
                let vi = vel(i);
                *out = vi;
                let mi = mat[i];
                let c = (liquid_viscosity(mi, temp[i]) * scale).min(1.0);
                if c <= 0.0 || !mi.is_fluid() {
                    return;
                }
                let xi = pos[i];
                let mut sum = Vec2::ZERO;
                let mut wsum = 0.0;
                for &j in &nbrs[i * MAX_NEIGHBORS..i * MAX_NEIGHBORS + counts[i] as usize] {
                    let j = j as usize;
                    if mat[j] != mi {
                        continue;
                    }
                    let r2 = (xi - pos[j]).length_squared();
                    if r2 < h2 {
                        let w = 1.0 - r2.sqrt() / WATER_H;
                        sum += (vel(j) - vi) * w;
                        wsum += w;
                    }
                }
                if wsum > 0.0 {
                    *out = vi + sum * (c / wsum);
                }
            });
        std::mem::swap(&mut self.vel, &mut self.delta);
    }

    /// Coulomb friction on velocities, after the position solve (the approach of Müller et
    /// al. 2020, "Detailed Rigid Body Simulation with Extended Position Based Dynamics").
    /// For each contact, the sliding speed between the two particles is reduced by at most
    /// mu * push / h, where `push` is how far the position solve pushed the pair apart this
    /// substep (the normal force, in position units). If that is enough to stop the slide,
    /// it stops (static friction); otherwise it is slowed by the kinetic amount. Doing this
    /// on velocities means friction never drags a particle into neighbours that have already
    /// been solved, which is what made friction pump energy into resting sand.
    fn apply_friction(&mut self, h: f32) {
        let inv_h = 1.0 / h;
        let fric = self.params.friction_scale;
        let e = self.params.restitution;
        let mid = Vec2::new(self.width, self.height) * 0.5;

        // Particle pairs, with the same colouring and pair rule as `solve_contacts`, so each
        // pair reads the push that was recorded for it there.
        let grid = &self.grid;
        let bodies = &self.bodies;
        let (pos, mat, pair_push, temp) = (&self.pos, &self.mat, &self.pair_push, &self.temp);
        let (prev, predicted) = (&self.prev, &self.predicted);
        let (nbrs, counts) = (&self.neighbors, &self.neighbor_count);
        let vel = SharedSlice::new(&mut self.vel);
        for color in 0..COLORS {
            grid.cells_of_color(color).par_iter().with_min_len(32).for_each(|&cell| {
                let (cx, cy) = grid.cell_xy(cell as usize);
                for &i in grid.particles_in(cell as usize) {
                    let i = i as usize;
                    let mi = mat[i];
                    let wi = mi.props().inv_mass;
                    let list = &nbrs[i * MAX_NEIGHBORS..i * MAX_NEIGHBORS + counts[i] as usize];
                    for (k, &j) in list.iter().enumerate() {
                        let push = pair_push[i * MAX_NEIGHBORS + k];
                        if push <= 0.0 {
                            continue;
                        }
                        let j = j as usize;
                        let mj = mat[j];
                        let wj = mj.props().inv_mass;
                        let (fi, fj) = (friction_of(mi, bodies.is_loose(i, mi), temp[i]), friction_of(mj, bodies.is_loose(j, mj), temp[j]));
                        let (mu_s, mu_k) = (fi.0.min(fj.0), fi.1.min(fj.1));
                        if wi + wj == 0.0 || (mi.is_gas() && mj.is_gas()) || bodies.same(i, j) || !forward_pair(grid, cx, cy, i, j) {
                            continue;
                        }
                        let r = pos[i] - pos[j];
                        let dist = r.length();
                        let n = if dist > 1e-6 { r / dist } else { fallback_normal(i, j) };
                        // SAFETY: same footprint argument as in `solve_contacts`.
                        let (vi, vj) = unsafe { (vel.get(i), vel.get(j)) };
                        let rel = vi - vj;
                        let vn = rel.dot(n);
                        let mut dv = Vec2::ZERO;

                        // Normal: pushing the overlap apart also launched the pair apart. Keep
                        // only the bounce earned from how fast they were approaching before the
                        // solve; anything beyond that is removed.
                        let approach = -n.dot((predicted[i] - prev[i]) - (predicted[j] - prev[j])) * inv_h;
                        let bounce = e * approach.max(0.0);
                        if e < 1.0 && vn > bounce {
                            dv += n * (vn - bounce);
                        }

                        // Tangential: Coulomb friction limited by the push.
                        let vt = rel - n * vn;
                        let s = vt.length();
                        if mu_s > 0.0 && s > 1e-9 {
                            dv += if s <= fric * mu_s * push * inv_h {
                                vt
                            } else {
                                vt * ((fric * mu_k * push * inv_h) / s).min(1.0)
                            };
                        }
                        let wsum = wi + wj;
                        // SAFETY: as above.
                        unsafe {
                            vel.set(i, vi - dv * (wi / wsum));
                            vel.set(j, vj + dv * (wj / wsum));
                        }
                    }
                }
            });
        }

        let temp = &self.temp;
        // Box walls, after the pairs (removing a pair's separation can nudge a floor grain
        // upward, so the floor gets the last word): limit the bounce off the wall the same way
        // as for pairs, then the floor and ceiling resist sliding along x, the walls along y.
        let bodies = &self.bodies;
        (&mut self.vel, &self.wall_push, &self.mat, &self.pos, &self.prev, &self.predicted)
            .into_par_iter()
            .enumerate()
            .with_min_len(CHEAP_CHUNK)
            .for_each(|(i, (v, push, m, p, prev, predicted))| {
                let props = m.props();
                if props.inv_mass == 0.0 {
                    return;
                }
                let (mu_s, mu_k) = friction_of(*m, bodies.is_loose(i, *m), temp[i]);
                // `into` is +1 if the wall is on the positive side of this axis.
                let bounce = |normal: &mut f32, into: f32, approach: f32| {
                    let allowed = e * (approach * into).max(0.0);
                    if -*normal * into > allowed {
                        *normal = -allowed * into;
                    }
                };
                let slow = |along: &mut f32, push: f32| {
                    let s = along.abs();
                    if mu_s == 0.0 {
                    } else if s <= fric * mu_s * push * inv_h {
                        *along = 0.0;
                    } else {
                        *along -= along.signum() * (fric * mu_k * push * inv_h).min(s);
                    }
                };
                let pre = (*predicted - *prev) * inv_h;
                if push.y > 0.0 {
                    if e < 1.0 {
                        bounce(&mut v.y, if p.y > mid.y { 1.0 } else { -1.0 }, pre.y);
                    }
                    slow(&mut v.x, push.y);
                }
                if push.x > 0.0 {
                    if e < 1.0 {
                        bounce(&mut v.x, if p.x > mid.x { 1.0 } else { -1.0 }, pre.x);
                    }
                    slow(&mut v.y, push.x);
                }
            });
    }

    /// Sleeping: a supported particle that is barely moving is stopped and put back where it
    /// started the substep, so tiny corrections can't add up into creep. A particle counts as
    /// supported when the constraints pushed it back against gravity by at least
    /// `support_fraction` of gravity's pull this substep; a falling clump of touching grains
    /// is not supported (they fall together), so it can't fall asleep mid-air. A particle
    /// only falls asleep after staying slow and supported for `sleep_delay` seconds, so
    /// anything that is starting to topple (which begins slowly, accelerating from rest)
    /// gets moving before it can be frozen in an unstable shape. Sleepers only wake above
    /// `wake_ratio` times the sleep speed, or when they lose support.
    fn settle(&mut self, h: f32) {
        let delay = ((self.params.sleep_delay / h).ceil() as u32).clamp(1, u16::MAX as u32 - 1) as u16;
        let sleep_scale = self.params.sleep_scale;
        let bodies = &self.bodies;
        let wake2 = self.params.wake_ratio.max(1.0).powi(2);
        let g = self.params.gravity;
        let g_len = g.length().max(1e-6);
        let up = -g / g_len;
        let min_support = self.params.support_fraction * g_len * h * h;
        let mat = &self.mat;
        let (nbrs, counts) = (&self.neighbors, &self.neighbor_count);
        let wet2 = (1.5 * DIAMETER) * (1.5 * DIAMETER);
        let positions = self.pos.clone();
        (&mut self.vel, &mut self.still, &mut self.pos, &self.prev, &self.predicted)
            .into_par_iter()
            .enumerate()
            .with_min_len(CHEAP_CHUNK)
            .for_each(|(i, (v, still, p, prev, predicted))| {
                let speed = if bodies.is_loose(i, mat[i]) { mat[i].props().loose_sleep } else { mat[i].props().sleep_speed };
                let sleep2 = (speed * sleep_scale).powi(2);
                if sleep2 == 0.0 {
                    *still = 0;
                    return;
                }
                // Grains touching water never sleep: underwater sand has to keep sinking and
                // slumping, and the water around it can't hold it in place the way the
                // sleep rule assumes.
                let wet = nbrs[i * MAX_NEIGHBORS..i * MAX_NEIGHBORS + counts[i] as usize]
                    .iter()
                    .any(|&j| {
                        let j = j as usize;
                        mat[j].is_fluid() && positions[j].distance_squared(*p) < wet2
                    });
                let supported = !wet && (*p - *predicted).dot(up) >= min_support;
                let asleep = *still >= delay;
                let limit2 = if asleep { sleep2 * wake2 } else { sleep2 };
                if supported && v.length_squared() < limit2 {
                    *still = (*still + 1).min(delay);
                    if *still >= delay {
                        *v = Vec2::ZERO;
                        *p = *prev;
                    }
                } else {
                    *still = 0;
                }
            });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lava_runs_hot_and_thickens_as_it_cools() {
        assert!(liquid_viscosity(Material::Lava, 1900.0) < 0.4);
        assert!(liquid_viscosity(Material::Lava, 1110.0) > 0.9);
        let mut last = 0.0;
        for t in (1100..=2000).rev().step_by(50) {
            let v = liquid_viscosity(Material::Lava, t as f32);
            assert!(v >= last, "lava viscosity must rise as it cools ({t} C: {v} < {last})");
            assert!((0.0..=0.98).contains(&v));
            last = v;
        }
    }

    #[test]
    fn molten_glass_is_thicker_than_lava_at_the_same_heat() {
        assert!(liquid_viscosity(Material::MoltenGlass, 1700.0) > liquid_viscosity(Material::Lava, 1700.0));
        assert!(liquid_viscosity(Material::MoltenGlass, 1410.0) > 0.9);
        assert!(liquid_viscosity(Material::MoltenGlass, 3000.0) <= 0.98);
    }

    #[test]
    fn water_viscosity_does_not_depend_on_heat() {
        assert_eq!(liquid_viscosity(Material::Water, 5.0), liquid_viscosity(Material::Water, 95.0));
        assert!((liquid_viscosity(Material::Water, 50.0) - 0.1).abs() < 1e-6);
    }

    #[test]
    fn every_material_but_wall_has_a_molten_or_frozen_form() {
        for m in Material::ALL {
            let p = m.props();
            if m == Material::Wall {
                assert!(p.melt.is_none() && p.freeze.is_none(), "walls stay put");
            } else {
                assert!(p.melt.is_some() || p.freeze.is_some(), "{} has no phase change", m.name());
            }
        }
    }

    #[test]
    fn phase_table_matches_the_design() {
        let phase = |p: Option<Phase>| p.map(|p| (p.to, p.at));
        assert_eq!(phase(Material::Sand.props().melt), Some((Material::MoltenGlass, 1700.0)));
        assert_eq!(phase(Material::MoltenGlass.props().freeze), Some((Material::Glass, 1400.0)));
        assert_eq!(phase(Material::Glass.props().melt), Some((Material::MoltenGlass, 1500.0)));
        assert_eq!(phase(Material::Lava.props().freeze), Some((Material::Stone, 1100.0)));
        assert_eq!(phase(Material::Stone.props().melt), Some((Material::Lava, 1200.0)));
        assert_eq!(phase(Material::Water.props().freeze), Some((Material::Ice, 0.0)));
        assert_eq!(phase(Material::Water.props().melt), Some((Material::Steam, 100.0)));
        assert_eq!(phase(Material::Steam.props().freeze), Some((Material::Water, 90.0)));
        assert_eq!(phase(Material::Ice.props().melt), Some((Material::Water, 0.0)));
        // Every phase change leads somewhere that can change back (no one-way traps).
        for m in Material::ALL {
            if let Some(p) = m.props().melt {
                assert!(p.to.props().freeze.is_some(), "{} melts into {}, which never freezes", m.name(), p.to.name());
            }
            if let Some(p) = m.props().freeze {
                assert!(p.to.props().melt.is_some(), "{} freezes into {}, which never melts", m.name(), p.to.name());
            }
        }
    }

    #[test]
    fn stone_and_glass_bond_into_rigid_bodies_glass_is_brittle() {
        let (stone, glass) = (Material::Stone.props().strength.unwrap(), Material::Glass.props().strength.unwrap());
        assert!(Material::Ice.props().strength.is_some());
        assert!(glass.tensile < stone.tensile);
        assert!(Material::Sand.props().strength.is_none());
        assert_eq!(Material::Glass.props().loose_to, Some(Material::Sand));
        assert_eq!(Material::Stone.props().loose_to, None);
    }

    #[test]
    fn spawn_temperature_and_gas_come_from_the_table() {
        for m in Material::ALL {
            assert_eq!(m.spawn_temp(), m.props().spawn_temp, "{}", m.name());
            assert_eq!(m.is_gas(), m.props().gas, "{}", m.name());
        }
        assert!(Material::MoltenGlass.spawn_temp() > 1400.0, "molten glass must not spawn frozen");
        assert!(Material::Lava.spawn_temp() > 1100.0, "lava must not spawn frozen");
        assert!(Material::Steam.is_gas() && !Material::Water.is_gas());
    }

    #[test]
    fn viscosity_and_friction_survive_bad_temperatures() {
        for m in Material::ALL {
            for t in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let v = liquid_viscosity(m, t);
                assert!(v.is_finite() && (0.0..=0.98).contains(&v), "{} at {t}: {v}", m.name());
                let (s, k) = friction_of(m, false, t);
                assert!(s.is_finite() && k.is_finite(), "{} friction at {t}", m.name());
            }
        }
    }

    #[test]
    fn snow_sintering_never_bonds_other_materials() {
        let mut w = World::new(40.0, 40.0);
        // A small solid ice block on the floor with a loose glass bit resting against it.
        w.fill_rect(Vec2::new(10.0, 30.0), Vec2::new(20.0, 40.0), Material::Ice);
        // Exactly one diameter from the block's bottom-right particle (20.0, 39.47).
        w.add(Vec2::new(21.0, 39.47), Material::Glass, Vec2::ZERO);
        w.step(1.0 / 60.0);
        let glass = (0..w.len()).find(|&i| w.mat[i] == Material::Glass).unwrap();
        // Put it right against its nearest ice neighbour (still in its neighbour list).
        let list = &w.neighbors[glass * MAX_NEIGHBORS..glass * MAX_NEIGHBORS + w.neighbor_count[glass] as usize];
        let ice = list
            .iter()
            .map(|&j| j as usize)
            .filter(|&j| w.mat[j] == Material::Ice)
            .min_by(|&a, &b| w.pos[a].distance(w.pos[glass]).total_cmp(&w.pos[b].distance(w.pos[glass])))
            .unwrap_or_else(|| panic!("glass at {:?}, {} neighbours, ice count {}, nearest ice {:?}", w.pos[glass], w.neighbor_count[glass], w.count(Material::Ice), (0..w.len()).filter(|&j| w.mat[j] == Material::Ice).map(|j| w.pos[j].distance(w.pos[glass])).fold(f32::MAX, f32::min)));
        let dir = (w.pos[glass] - w.pos[ice]).normalize_or(Vec2::X);
        w.pos[glass] = w.pos[ice] + dir * DIAMETER;
        w.progress[glass] = 1.0;
        w.sinter_snow(1.0 / 60.0);
        for b in &w.bonds {
            assert_eq!(w.mat[b.a as usize], w.mat[b.b as usize], "bond between different materials");
        }
    }
}
