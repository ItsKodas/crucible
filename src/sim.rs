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

use crate::brush::Area;
use crate::grid::{COLORS, Grid};
use glam::Vec2;
use rayon::prelude::*;
use std::time::Instant;

pub const RADIUS: f32 = 0.5;
pub const DIAMETER: f32 = 2.0 * RADIUS;
/// Interaction radius for water pressure, in world units.
pub const WATER_H: f32 = 2.0 * DIAMETER;
/// The margin on neighbour candidates (see `World::cand`), and how many a particle keeps.
const SKIN: f32 = 0.3 * DIAMETER;
const MAX_CANDIDATES: usize = 48;
/// The grid's cell size: neighbours' candidates, out to `WATER_H + SKIN`, are all in the 3x3
/// cells around a particle.
pub(crate) const GRID_CELL: f32 = WATER_H + SKIN;
/// How far apart new gas particles are placed (see `World::spacing`).
pub const GAS_SPACING: f32 = 1.8 * DIAMETER;
/// The coldest anything gets: absolute zero (deg C), and the hottest: the heat at the core of
/// the Sun.
pub const ABSOLUTE_ZERO: f32 = -273.15;
pub const HOTTEST: f32 = 15_000_000.0;

/// Anything that moves, heated past this (deg C), comes apart into plasma; plasma cooling
/// below `PLASMA_RECOMBINES` turns back into what it was (see `change_phases`).
pub const PLASMA_AT: f32 = 8_000.0;
pub const PLASMA_RECOMBINES: f32 = 7_000.0;

/// The temperature tool: how fast it brings what it is held on to its target (a share of the
/// way a second, from wherever it is: so a star's heat is seconds away, as is absolute zero).
pub(crate) const TEMPERING: f32 = 2.0;

/// A temperature tool's target as a place on its gauge (0 at the bottom, 1 at the top): the
/// lower half from absolute zero to room temperature, the upper half up to `HOTTEST` by powers
/// of ten (so both ends are as easy to reach).
pub fn gauge_temperature(s: f32) -> f32 {
    let s = s.clamp(0.0, 1.0);
    if s <= 0.5 {
        ABSOLUTE_ZERO + (AMBIENT_TEMP - ABSOLUTE_ZERO) * s / 0.5
    } else {
        AMBIENT_TEMP * (HOTTEST / AMBIENT_TEMP).powf((s - 0.5) / 0.5)
    }
}

/// Where a temperature is on the gauge (the inverse of `gauge_temperature`).
pub fn gauge_place(t: f32) -> f32 {
    if t <= AMBIENT_TEMP {
        0.5 * (t - ABSOLUTE_ZERO) / (AMBIENT_TEMP - ABSOLUTE_ZERO)
    } else {
        0.5 + 0.5 * (t / AMBIENT_TEMP).ln() / (HOTTEST / AMBIENT_TEMP).ln()
    }
    .clamp(0.0, 1.0)
}

/// Bricks are this long (world units; see `lay_bricks`).
pub const BRICK_LONG: f32 = 8.0;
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
    Wood = 9,
    Oil = 10,
    Fire = 11,
    Smoke = 12,
    Ash = 13,
    Gunpowder = 14,
    Tnt = 15,
    Pump = 16,
    Vacuum = 17,
    String = 18,
    Fabric = 19,
    Rubber = 20,
    Wax = 21,
    MoltenWax = 22,
    Iron = 23,
    MoltenIron = 24,
    Steel = 25,
    MoltenSteel = 26,
    Copper = 27,
    MoltenCopper = 28,
    Tin = 29,
    MoltenTin = 30,
    Bronze = 31,
    MoltenBronze = 32,
    Rust = 33,
    MoltenRubber = 34,
    Clone = 35,
    Void = 36,
    Brick = 37,
    Mortar = 38,
    Plasma = 39,
    GlassVapour = 40,
    RockVapour = 41,
    IronVapour = 42,
    SteelVapour = 43,
    CopperVapour = 44,
    TinVapour = 45,
    BronzeVapour = 46,
    WaxVapour = 47,
    OilVapour = 48,
    FrozenOil = 49,
    Ceramic = 50,
    MoltenCeramic = 51,
    CeramicVapour = 52,
    Oxygen = 53,
    LiquidOxygen = 54,
    SolidOxygen = 55,
    Hydrogen = 56,
    LiquidHydrogen = 57,
    SolidHydrogen = 58,
    Coal = 59,
    DryIce = 60,
    CarbonDioxide = 61,
    Battery = 62,
    Lamp = 63,
    Laser = 64,
    Photon = 65,
    CoalDust = 66,
    CarbonVapour = 67,
    Gravel = 68,
    Helium = 69,
    LiquidHelium = 70,
    SuperfluidHelium = 71,
    SolidHelium = 72,
    Acid = 73,
    Sodium = 74,
    MoltenSodium = 75,
    Lye = 76,
    Salt = 77,
    SaltWater = 78,
    Chlorine = 79,
    PressedIce = 80,
}

impl Material {
    pub const ALL: [Material; 81] = [
        Material::Sand,
        Material::Water,
        Material::Wall,
        Material::Ice,
        Material::Steam,
        Material::Lava,
        Material::Stone,
        Material::Glass,
        Material::MoltenGlass,
        Material::Wood,
        Material::Oil,
        Material::Fire,
        Material::Smoke,
        Material::Ash,
        Material::Gunpowder,
        Material::Tnt,
        Material::Pump,
        Material::Vacuum,
        Material::String,
        Material::Fabric,
        Material::Rubber,
        Material::Wax,
        Material::MoltenWax,
        Material::Iron,
        Material::MoltenIron,
        Material::Steel,
        Material::MoltenSteel,
        Material::Copper,
        Material::MoltenCopper,
        Material::Tin,
        Material::MoltenTin,
        Material::Bronze,
        Material::MoltenBronze,
        Material::Rust,
        Material::MoltenRubber,
        Material::Clone,
        Material::Void,
        Material::Brick,
        Material::Mortar,
        Material::Plasma,
        Material::GlassVapour,
        Material::RockVapour,
        Material::IronVapour,
        Material::SteelVapour,
        Material::CopperVapour,
        Material::TinVapour,
        Material::BronzeVapour,
        Material::WaxVapour,
        Material::OilVapour,
        Material::FrozenOil,
        Material::Ceramic,
        Material::MoltenCeramic,
        Material::CeramicVapour,
        Material::Oxygen,
        Material::LiquidOxygen,
        Material::SolidOxygen,
        Material::Hydrogen,
        Material::LiquidHydrogen,
        Material::SolidHydrogen,
        Material::Coal,
        Material::DryIce,
        Material::CarbonDioxide,
        Material::Battery,
        Material::Lamp,
        Material::Laser,
        Material::Photon,
        Material::CoalDust,
        Material::CarbonVapour,
        Material::Gravel,
        Material::Helium,
        Material::LiquidHelium,
        Material::SuperfluidHelium,
        Material::SolidHelium,
        Material::Acid,
        Material::Sodium,
        Material::MoltenSodium,
        Material::Lye,
        Material::Salt,
        Material::SaltWater,
        Material::Chlorine,
        Material::PressedIce,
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
            Material::Wood => "Wood",
            Material::Oil => "Oil",
            Material::Fire => "Fire",
            Material::Smoke => "Smoke",
            Material::Ash => "Ash",
            Material::Gunpowder => "Gunpowder",
            Material::Tnt => "TNT",
            Material::Pump => "Pump",
            Material::Vacuum => "Vacuum",
            Material::String => "String",
            Material::Fabric => "Fabric",
            Material::Rubber => "Rubber",
            Material::Wax => "Wax",
            Material::MoltenWax => "Melted wax",
            Material::Iron => "Iron",
            Material::MoltenIron => "Molten iron",
            Material::Steel => "Steel",
            Material::MoltenSteel => "Molten steel",
            Material::Copper => "Copper",
            Material::MoltenCopper => "Molten copper",
            Material::Tin => "Tin",
            Material::MoltenTin => "Molten tin",
            Material::Bronze => "Bronze",
            Material::MoltenBronze => "Molten bronze",
            Material::Rust => "Rust",
            Material::MoltenRubber => "Melted rubber",
            Material::Clone => "Clone",
            Material::Void => "Void",
            Material::Brick => "Brick",
            Material::Mortar => "Mortar",
            Material::Plasma => "Plasma",
            Material::GlassVapour => "Glass vapour",
            Material::RockVapour => "Rock vapour",
            Material::IronVapour => "Iron vapour",
            Material::SteelVapour => "Steel vapour",
            Material::CopperVapour => "Copper vapour",
            Material::TinVapour => "Tin vapour",
            Material::BronzeVapour => "Bronze vapour",
            Material::WaxVapour => "Wax vapour",
            Material::OilVapour => "Oil vapour",
            Material::FrozenOil => "Frozen oil",
            Material::Ceramic => "Ceramic",
            Material::MoltenCeramic => "Molten ceramic",
            Material::CeramicVapour => "Ceramic vapour",
            Material::Oxygen => "Oxygen",
            Material::LiquidOxygen => "Liquid oxygen",
            Material::SolidOxygen => "Solid oxygen",
            Material::Hydrogen => "Hydrogen",
            Material::LiquidHydrogen => "Liquid hydrogen",
            Material::SolidHydrogen => "Solid hydrogen",
            Material::Coal => "Coal",
            Material::DryIce => "Dry ice",
            Material::CarbonDioxide => "Carbon dioxide",
            Material::Battery => "Battery",
            Material::Lamp => "Lamp",
            Material::Laser => "Laser",
            Material::Photon => "Photon",
            Material::CoalDust => "Coal dust",
            Material::CarbonVapour => "Carbon vapour",
            Material::Gravel => "Gravel",
            Material::Helium => "Helium",
            Material::LiquidHelium => "Liquid helium",
            Material::SuperfluidHelium => "Superfluid helium",
            Material::SolidHelium => "Solid helium",
            Material::Acid => "Acid",
            Material::Sodium => "Sodium",
            Material::MoltenSodium => "Molten sodium",
            Material::Lye => "Lye",
            Material::Salt => "Salt",
            Material::SaltWater => "Salt water",
            Material::Chlorine => "Chlorine",
            Material::PressedIce => "Pressure ice",
        }
    }

    /// What it is drawn and joined with: mortar goes with brick (they bond to each other, and
    /// a wall of both is one mesh); everything else is its own.
    pub fn family(self) -> Material {
        match self {
            Material::Mortar => Material::Brick,
            m => m,
        }
    }

    /// Whether a solid of this material bonds to (and draws joined with) one of `other`.
    pub fn joins(self, other: Material) -> bool {
        self.family() == other.family()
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

/// How a flammable material burns (see `World::burn`).
#[derive(Clone, Copy, Debug)]
pub struct Burn {
    /// It catches fire above this temperature (deg C), where it touches air.
    pub ignite: f32,
    /// While burning, it heats itself towards this temperature.
    pub heat: f32,
    /// Seconds of fuel; burnt through, it becomes `into` (`None`: it is gone).
    pub seconds: f32,
    pub into: Option<Material>,
    /// Sparks (embers) thrown off per second while burning. The flames themselves are in the
    /// air field (see flame.rs).
    pub flames: f32,
    /// Gas it gives off over its whole burn, as pressure put into the air (see air.rs): a
    /// little for wood and oil, a blast for explosives.
    pub gas: f32,
    /// Carries its own oxygen (explosives): burns buried, packed, anywhere, not only where
    /// it touches air.
    pub own_air: bool,
    /// Sets off when the air pressure around it reaches this, even cold (a detonation that
    /// runs through a charge, and sets off charges nearby).
    pub shock: f32,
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
    /// Latent heat of melting (or boiling), in degrees of its own heat capacity: while melting
    /// it holds at the melting point for heat flow, and only changes once it has taken in this
    /// much.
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
    /// Erosion by flowing liquid: how far liquid must flow past a particle (world units,
    /// counting only flow faster than a trickle) to wear it through, or 0 if it doesn't erode.
    /// A worn-through particle of a solid piece breaks off as a loose bit; a worn-through
    /// loose bit becomes `erodes_to` (stone: rubble, then sand).
    pub erosion: f32,
    pub erodes_to: Option<Material>,
    /// Flammable: how it burns.
    pub burn: Option<Burn>,
    /// Thins out and is gone after about this many seconds (smoke mixing into the air; each
    /// particle's lifetime varies by +-40%).
    pub fades: Option<f32>,
    /// Air passes through it (ash): it doesn't smother a fire it covers.
    pub porous: bool,
    /// How fast an exposed particle trades heat with the air, relative to a solid: a gas is
    /// thin and always exposed, so it is slower (steam lasts a few seconds before it rains
    /// out), while a flame is gone in a moment.
    pub air: f32,
    /// Gases: how hard the random thermal kicks are, relative to steam. Flames are calmer so
    /// they stay together as a flame instead of scattering like sparks.
    pub jitter: f32,
    /// Not matter that pushes: a flame. It doesn't collide with anything or count towards a
    /// liquid's density (water poured on a fire reaches the fuel through the flames), but it
    /// still heats what it touches.
    pub ghost: bool,
    /// A grained solid (wood): bonds along the grain are this many times stronger, bonds
    /// across it this many times (along, across). See rigid.rs.
    pub grain: Option<(f32, f32)>,
    /// How hard the wind (air.rs) pulls a solid or liquid particle along, per second. Gases
    /// use their `drag` instead, which slows them relative to the air rather than to the box.
    /// Inside a solid piece the air moves with the piece, so only its surface feels the wind.
    pub air_drag: f32,
    /// A pump: holds the air around it at this pressure (positive pumps air in, negative
    /// sucks it out). See air.rs.
    pub pressure: Option<f32>,
    /// Flexible: its particles are tied by links (string, fabric, rubber; see soft.rs) rather
    /// than bonded into rigid bodies.
    pub link: Option<crate::soft::Linkage>,
    /// Liquids: how strongly it holds together at its surface (relative to water's 1), so it
    /// beads into drops and breaks into droplets instead of spraying apart.
    pub tension: f32,
}

const BASE: MaterialProps = MaterialProps {
    inv_mass: 1.0, mu_static: 0.0, mu_kinetic: 0.0, sleep_speed: 0.0,
    conductivity: 1.0, heat_capacity: 2.0, gravity_scale: 1.0, drag: 0.0,
    gas: false, spawn_temp: AMBIENT_TEMP,
    melt: None, freeze: None, latent: 0.0, seeded: false,
    liquid: None, strength: None, loose_to: None, loose_mu: (0.0, 0.0), loose_sleep: 0.0,
    soft_above: f32::INFINITY,
    erosion: 0.0,
    erodes_to: None,
    burn: None,
    fades: None,
    porous: false,
    air: 1.0,
    jitter: 1.0,
    ghost: false,
    grain: None,
    air_drag: 0.05,
    pressure: None,
    link: None,
    tension: 0.0,
};

const fn phase(to: Material, at: f32) -> Option<Phase> {
    Some(Phase { to, at })
}

/// A liquid boiled into a gas at `boils` (deg C): light and hot, it rises, cools in the air
/// and condenses back into `liquid` a little below its boiling point. `mass` per particle.
const fn vapour(liquid: Material, boils: f32, mass: f32) -> MaterialProps {
    MaterialProps {
        inv_mass: 1.0 / mass, conductivity: 0.1, heat_capacity: 0.4, gravity_scale: -0.2, drag: 3.0,
        gas: true,
        spawn_temp: boils + 300.0,
        air: 0.08,
        freeze: phase(liquid, boils - 100.0),
        ..BASE
    }
}

/// Masses are relative to water: sand, lava and stone ~2.6x, steam very light, ice 0.8x. (Real
/// ice is 0.92x, but at that density buoyancy here is too weak to beat the water's drag and
/// icebergs barely rise; at 0.8x they float up within a couple of seconds.) Thermal values are
/// loosely based on the real materials, scaled for gameplay. Each phase change has a gap to
/// its reverse (water boils at 100, steam condenses at 90), so nothing flickers back and forth.
/// A metal's links: stiff, giving past `yield_strain` (copper and tin soonest, steel last),
/// tearing once drawn out past `ductility`.
const fn metal_link(yield_strain: f32, ductility: f32) -> Option<crate::soft::Linkage> {
    Some(crate::soft::Linkage {
        weave: crate::soft::Weave::Solid,
        stiffness: 1.0,
        snaps_at: f32::INFINITY,
        creep: 0.0,
        plastic: Some(crate::soft::Plastic { yield_strain, ductility }),
    })
}

const PROPS: [MaterialProps; 81] = [
    // Sand: melts into molten glass.
    MaterialProps {
        inv_mass: 1.0 / 2.6, mu_static: 0.75, mu_kinetic: 0.55, sleep_speed: 2.0,
        conductivity: 0.25, heat_capacity: 2.0,
        melt: phase(Material::MoltenGlass, 1700.0),
        air_drag: 0.8,
        ..BASE
    },
    // Water: freezes from a seed, boils into steam. Boiling takes a lot of heat (it holds at
    // 100 deg C while it soaks it up), which is what makes water good at putting fires out.
    MaterialProps {
        inv_mass: 1.0, conductivity: 0.6, heat_capacity: 4.2,
        melt: phase(Material::Steam, 100.0),
        latent: 250.0,
        freeze: phase(Material::Ice, 0.0),
        seeded: true,
        liquid: Some(Viscosity { set: 0.0, hot: 100.0, thick: 0.1, thin: 0.1, curve: 1.0 }),
        air_drag: 0.15,
        tension: 1.0,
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
        air_drag: 3.0,
        ..BASE
    },
    // Steam: a light, frictionless gas that rises and is slowed by the air.
    MaterialProps {
        inv_mass: 1.0 / 0.05, conductivity: 0.05, heat_capacity: 0.3, gravity_scale: -0.3, drag: 3.0,
        gas: true,
        spawn_temp: 150.0,
        air: 0.06,
        freeze: phase(Material::Water, 90.0),
        ..BASE
    },
    // Lava: heavy; runny when hot, a slow crawl just before it sets into stone.
    MaterialProps {
        inv_mass: 1.0 / 2.6, conductivity: 1.0, heat_capacity: 2.5,
        spawn_temp: 1900.0,
        melt: phase(Material::RockVapour, 2230.0),
        freeze: phase(Material::Stone, 1100.0),
        liquid: Some(Viscosity { set: 1100.0, hot: 1900.0, thick: 0.97, thin: 0.35, curve: 1.5 }),
        tension: 0.8,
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
        erosion: 250.0,
        erodes_to: Some(Material::Sand),
        air_drag: 0.3,
        ..BASE
    },
    // Glass: rigid and brittle; its smallest fragments are sand again.
    MaterialProps {
        inv_mass: 1.0 / 2.5, mu_static: 0.4, mu_kinetic: 0.3, conductivity: 1.0, heat_capacity: 2.0,
        melt: phase(Material::MoltenGlass, 1500.0),
        strength: Some(Strength { tensile: 3000.0, compressive: 80000.0, crack_speed: 4.0 }),
        loose_to: Some(Material::Sand),
        loose_mu: (0.75, 0.55),
        loose_sleep: 2.0,
        soft_above: 1100.0,
        air_drag: 0.5,
        ..BASE
    },
    // Molten glass: thick and stringy over a wide range, setting into glass.
    MaterialProps {
        inv_mass: 1.0 / 2.4, conductivity: 1.0, heat_capacity: 2.2,
        spawn_temp: 2000.0,
        melt: phase(Material::GlassVapour, 2230.0),
        freeze: phase(Material::Glass, 1400.0),
        liquid: Some(Viscosity { set: 1400.0, hot: 2000.0, thick: 0.98, thin: 0.5, curve: 0.6 }),
        tension: 0.8,
        ..BASE
    },
    // Wood: a light rigid solid (it floats) that conducts heat poorly, so it catches slowly,
    // and burns for a long while from its surface inwards into ash, weakening as it chars.
    MaterialProps {
        inv_mass: 1.0 / 0.6, mu_static: 0.6, mu_kinetic: 0.45, conductivity: 0.15, heat_capacity: 1.7,
        strength: Some(Strength { tensile: 15000.0, compressive: 40000.0, crack_speed: 1.0 }),
        loose_mu: (0.6, 0.45),
        loose_sleep: 2.0,
        burn: Some(Burn {
            ignite: 300.0, heat: 950.0, seconds: 4.0, into: Some(Material::Ash), flames: 0.25,
            gas: 40.0, own_air: false, shock: f32::INFINITY,
        }),
        grain: Some((3.0, 0.3)),
        air_drag: 0.5,
        ..BASE
    },
    // Oil: a light liquid that floats on water, catches easily and burns away fast.
    MaterialProps {
        inv_mass: 1.0 / 0.85, conductivity: 0.15, heat_capacity: 2.0,
        melt: phase(Material::OilVapour, 300.0),
        freeze: phase(Material::FrozenOil, -40.0),
        // (Boiling takes a lot of heat, as much as its own flame gives: oil lights long before
        // it boils away, and a burning slick doesn't boil under itself.)
        latent: 600.0,
        liquid: Some(Viscosity { set: -50.0, hot: 400.0, thick: 0.35, thin: 0.15, curve: 1.0 }),
        // (No surface tension to speak of: oil spreads out thin over what it is on.)
        burn: Some(Burn {
            ignite: 220.0, heat: 900.0, seconds: 3.0, into: None, flames: 0.4,
            gas: 60.0, own_air: false, shock: f32::INFINITY,
        }),
        air_drag: 0.15,
        ..BASE
    },
    // Fire: a spark, or fire painted by hand. A hot, light point that rises and is gone in about
    // half a second, feeding flame and heat into the air as it goes (the flames themselves are
    // the air field's, see flame.rs).
    MaterialProps {
        inv_mass: 1.0 / 0.03, conductivity: 1.5, heat_capacity: 0.12, gravity_scale: -0.9, drag: 5.0,
        gas: true,
        spawn_temp: 1100.0,
        fades: Some(0.5),
        air: 2.5,
        jitter: 0.25,
        ghost: true,
        ..BASE
    },
    // Smoke: a dark gas that rises and thins out until it is gone.
    MaterialProps {
        inv_mass: 1.0 / 0.04, conductivity: 0.1, heat_capacity: 0.3, gravity_scale: -0.4, drag: 2.5,
        gas: true,
        spawn_temp: 300.0,
        fades: Some(5.0),
        air: 0.35,
        ..BASE
    },
    // Ash: a light, fine grey powder; it melts into glass if heated hard enough.
    MaterialProps {
        inv_mass: 1.0 / 0.9, mu_static: 0.7, mu_kinetic: 0.5, sleep_speed: 2.0, conductivity: 0.1, heat_capacity: 1.0,
        melt: phase(Material::MoltenGlass, 1500.0),
        porous: true,
        air_drag: 8.0,
        ..BASE
    },
    // Gunpowder: a dark powder that carries its own oxygen. Lit, a pile burns through in a
    // fast fizzing rush from where it was lit, with a burst of gas that throws what is around it.
    MaterialProps {
        inv_mass: 1.0 / 1.7, mu_static: 0.7, mu_kinetic: 0.5, sleep_speed: 2.0, conductivity: 0.8, heat_capacity: 1.0,
        burn: Some(Burn {
            ignite: 220.0, heat: 1800.0, seconds: 0.12, into: None, flames: 4.0,
            gas: 8000.0, own_air: true, shock: f32::INFINITY,
        }),
        air_drag: 1.0,
        ..BASE
    },
    // TNT: a solid block of high explosive. Heat or a strong enough blast sets it off, and the
    // detonation runs through the whole charge in a moment (and sets off TNT nearby).
    MaterialProps {
        inv_mass: 1.0 / 1.6, mu_static: 0.6, mu_kinetic: 0.45, conductivity: 0.3, heat_capacity: 1.5,
        strength: Some(Strength { tensile: 3000.0, compressive: 30000.0, crack_speed: 1.0 }),
        loose_mu: (0.6, 0.45),
        loose_sleep: 2.0,
        burn: Some(Burn {
            ignite: 400.0, heat: 3000.0, seconds: 0.02, into: None, flames: 8.0,
            gas: 40000.0, own_air: true, shock: 4000.0,
        }),
        air_drag: 0.3,
        ..BASE
    },
    // Pump: a fixed block that pumps air into the space around it.
    MaterialProps {
        inv_mass: 0.0, mu_static: 0.6, mu_kinetic: 0.45, conductivity: 1.5,
        pressure: Some(15000.0),
        ..BASE
    },
    // Vacuum: a fixed block that sucks the air out of the space around it.
    MaterialProps {
        inv_mass: 0.0, mu_static: 0.6, mu_kinetic: 0.45, conductivity: 1.5,
        // (Down to about a hundredth of an atmosphere: a real vacuum, so water in it boils
        // at room temperature. See pressure.rs.)
        pressure: Some(-89000.0),
        ..BASE
    },
    // String: a strand of fibre (each bit tied to at most two others, see soft.rs). It hangs,
    // swings, drapes and holds up a weight, snaps when pulled too hard, and burns.
    MaterialProps {
        inv_mass: 1.0 / 0.5, mu_static: 0.6, mu_kinetic: 0.5, conductivity: 0.2, heat_capacity: 1.5,
        burn: Some(Burn {
            ignite: 250.0, heat: 800.0, seconds: 1.5, into: None, flames: 0.3,
            gas: 10.0, own_air: false, shock: f32::INFINITY,
        }),
        link: Some(crate::soft::Linkage { weave: crate::soft::Weave::Chain, stiffness: 1.0, snaps_at: 1.4, creep: 0.0, plastic: None }),
        // (No wind: a rope is thin and barely catches it, and with any drag, the air moving
        // with a weight hung on a rope dragged the rope along with the weight, which fed on
        // itself until the rope flailed and snapped.)
        air_drag: 0.0,
        ..BASE
    },
    // Fabric: a woven sheet that drapes and folds, catches the wind, tears under a hard pull
    // and burns quickly to ash.
    MaterialProps {
        inv_mass: 1.0 / 0.4, mu_static: 0.7, mu_kinetic: 0.6, conductivity: 0.15, heat_capacity: 1.5,
        burn: Some(Burn {
            ignite: 230.0, heat: 800.0, seconds: 1.2, into: Some(Material::Ash), flames: 0.3,
            gas: 10.0, own_air: false, shock: f32::INFINITY,
        }),
        link: Some(crate::soft::Linkage { weave: crate::soft::Weave::Cloth, stiffness: 0.9, snaps_at: 1.5, creep: 0.0, plastic: None }),
        air_drag: 2.0,
        ..BASE
    },
    // Rubber: a springy solid that squashes when hit and springs back (so it bounces), grips
    // what it touches, and burns slowly with a lot of smoke.
    MaterialProps {
        inv_mass: 1.0 / 1.1, mu_static: 0.95, mu_kinetic: 0.85, conductivity: 0.15, heat_capacity: 2.0,
        burn: Some(Burn {
            ignite: 350.0, heat: 900.0, seconds: 8.0, into: None, flames: 0.2,
            gas: 30.0, own_air: false, shock: f32::INFINITY,
        }),
        link: Some(crate::soft::Linkage { weave: crate::soft::Weave::Solid, stiffness: 0.25, snaps_at: 2.2, creep: 0.0, plastic: None }),
        // Softens as it warms, and slumps into a goo well before it would burn.
        melt: phase(Material::MoltenRubber, 220.0),
        latent: 30.0,
        air_drag: 0.3,
        ..BASE
    },
    // Wax: a soft, light solid (it floats) that melts at a low heat.
    MaterialProps {
        inv_mass: 1.0 / 0.9, mu_static: 0.4, mu_kinetic: 0.3, conductivity: 0.25, heat_capacity: 2.5,
        melt: phase(Material::MoltenWax, 62.0),
        latent: 40.0,
        strength: Some(Strength { tensile: 1500.0, compressive: 8000.0, crack_speed: 1.0 }),
        loose_mu: (0.5, 0.4),
        loose_sleep: 2.0,
        soft_above: 50.0,
        burn: Some(Burn {
            ignite: 300.0, heat: 700.0, seconds: 10.0, into: None, flames: 0.1,
            gas: 20.0, own_air: false, shock: f32::INFINITY,
        }),
        air_drag: 0.3,
        ..BASE
    },
    // Molten wax: an oily liquid that sets again just below its melting point, and once lit
    // burns slowly at its surface, like a candle.
    MaterialProps {
        inv_mass: 1.0 / 0.85, conductivity: 0.25, heat_capacity: 2.5,
        spawn_temp: 90.0,
        melt: phase(Material::WaxVapour, 370.0),
        freeze: phase(Material::Wax, 55.0),
        liquid: Some(Viscosity { set: 55.0, hot: 150.0, thick: 0.6, thin: 0.15, curve: 1.0 }),
        burn: Some(Burn {
            ignite: 250.0, heat: 700.0, seconds: 10.0, into: None, flames: 0.1,
            gas: 20.0, own_air: false, shock: f32::INFINITY,
        }),
        tension: 0.6,
        ..BASE
    },
    // Iron: heavy, strong, conducts heat well; dents and bends rather than shatters, and rusts in water.
    MaterialProps {
        inv_mass: 1.0 / 7.9, mu_static: 0.6, mu_kinetic: 0.45, conductivity: 3.0, heat_capacity: 1.4,
        melt: phase(Material::MoltenIron, 1538.0),
        latent: 80.0,
        link: metal_link(0.03, 0.2),
        loose_mu: (0.6, 0.45),
        loose_sleep: 2.0,
        soft_above: 1100.0,
        ..BASE
    },
    // Molten iron: a white-hot liquid that casts back into iron.
    MaterialProps {
        inv_mass: 1.0 / 7.27, conductivity: 2.40, heat_capacity: 1.54,
        spawn_temp: 1700.0,
        melt: phase(Material::IronVapour, 2862.0),
        freeze: phase(Material::Iron, 1500.0),
        liquid: Some(Viscosity { set: 1500.0, hot: 1800.0, thick: 0.5, thin: 0.15, curve: 1.0 }),
        tension: 2.5,
        ..BASE
    },
    // Steel: iron with carbon in it (see `react`): far stronger and stiffer, and it doesn't rust.
    MaterialProps {
        inv_mass: 1.0 / 7.85, mu_static: 0.55, mu_kinetic: 0.4, conductivity: 2.0, heat_capacity: 1.4,
        melt: phase(Material::MoltenSteel, 1450.0),
        latent: 80.0,
        link: metal_link(0.04, 0.25),
        loose_mu: (0.55, 0.4),
        loose_sleep: 2.0,
        soft_above: 1000.0,
        ..BASE
    },
    // Molten steel.
    MaterialProps {
        inv_mass: 1.0 / 7.22, conductivity: 1.60, heat_capacity: 1.54,
        spawn_temp: 1600.0,
        melt: phase(Material::SteelVapour, 2860.0),
        freeze: phase(Material::Steel, 1420.0),
        liquid: Some(Viscosity { set: 1420.0, hot: 1750.0, thick: 0.5, thin: 0.15, curve: 1.0 }),
        tension: 2.5,
        ..BASE
    },
    // Copper: soft (it bends easily) and conducts heat better than anything else.
    MaterialProps {
        inv_mass: 1.0 / 8.9, mu_static: 0.5, mu_kinetic: 0.4, conductivity: 8.0, heat_capacity: 1.2,
        melt: phase(Material::MoltenCopper, 1085.0),
        latent: 80.0,
        link: metal_link(0.015, 0.45),
        loose_mu: (0.5, 0.4),
        loose_sleep: 2.0,
        soft_above: 800.0,
        ..BASE
    },
    // Molten copper.
    MaterialProps {
        inv_mass: 1.0 / 8.19, conductivity: 6.40, heat_capacity: 1.32,
        spawn_temp: 1250.0,
        melt: phase(Material::CopperVapour, 2562.0),
        freeze: phase(Material::Copper, 1060.0),
        liquid: Some(Viscosity { set: 1060.0, hot: 1400.0, thick: 0.4, thin: 0.1, curve: 1.0 }),
        tension: 2.5,
        ..BASE
    },
    // Tin: a soft metal that melts at a low heat.
    MaterialProps {
        inv_mass: 1.0 / 7.3, mu_static: 0.5, mu_kinetic: 0.4, conductivity: 2.5, heat_capacity: 1.0,
        melt: phase(Material::MoltenTin, 232.0),
        latent: 80.0,
        link: metal_link(0.01, 0.5),
        loose_mu: (0.5, 0.4),
        loose_sleep: 2.0,
        soft_above: 180.0,
        ..BASE
    },
    // Molten tin: a silvery liquid.
    MaterialProps {
        inv_mass: 1.0 / 6.72, conductivity: 2.00, heat_capacity: 1.10,
        spawn_temp: 300.0,
        melt: phase(Material::TinVapour, 2602.0),
        freeze: phase(Material::Tin, 220.0),
        liquid: Some(Viscosity { set: 220.0, hot: 600.0, thick: 0.3, thin: 0.08, curve: 1.0 }),
        tension: 2.5,
        ..BASE
    },
    // Bronze: copper and tin melted together (see `react`): much harder than either.
    MaterialProps {
        inv_mass: 1.0 / 8.8, mu_static: 0.5, mu_kinetic: 0.4, conductivity: 2.5, heat_capacity: 1.3,
        melt: phase(Material::MoltenBronze, 950.0),
        latent: 80.0,
        link: metal_link(0.035, 0.15),
        loose_mu: (0.5, 0.4),
        loose_sleep: 2.0,
        soft_above: 700.0,
        ..BASE
    },
    // Molten bronze.
    MaterialProps {
        inv_mass: 1.0 / 8.10, conductivity: 2.00, heat_capacity: 1.43,
        spawn_temp: 1100.0,
        melt: phase(Material::BronzeVapour, 2300.0),
        freeze: phase(Material::Bronze, 930.0),
        liquid: Some(Viscosity { set: 930.0, hot: 1250.0, thick: 0.4, thin: 0.12, curve: 1.0 }),
        tension: 2.5,
        ..BASE
    },
    // Rust: what iron becomes after long enough in water; a crumbly orange powder.
    MaterialProps {
        inv_mass: 1.0 / 3.0, mu_static: 0.75, mu_kinetic: 0.55, sleep_speed: 2.0, conductivity: 0.3, heat_capacity: 1.0,
        melt: phase(Material::MoltenIron, 1550.0),
        air_drag: 1.5,
        ..BASE
    },
    // Melted rubber: a thick, sticky goo that rubber slumps into when hot (before it burns),
    // and that sets back into springy rubber as it cools. Not a liquid (a liquid's pressure
    // spreads it out however thick it is): putty, still tied together but with ties that give
    // way, so it sags and spreads slowly, stays in one sticky mass and pulls out into strands.
    MaterialProps {
        inv_mass: 1.0 / 1.1, mu_static: 1.2, mu_kinetic: 1.0, conductivity: 0.15, heat_capacity: 2.0,
        spawn_temp: 260.0,
        freeze: phase(Material::Rubber, 180.0),
        link: Some(crate::soft::Linkage { weave: crate::soft::Weave::Solid, stiffness: 0.05, snaps_at: 3.0, creep: 0.02, plastic: None }),
        burn: Some(Burn {
            ignite: 350.0, heat: 900.0, seconds: 8.0, into: None, flames: 0.2,
            gas: 30.0, own_air: false, shock: f32::INFINITY,
        }),
        air_drag: 0.3,
        ..BASE
    },
    // Clone: a fixed block that makes particles (from its list) into the open space beside it.
    MaterialProps {
        inv_mass: 0.0, mu_static: 0.6, mu_kinetic: 0.45, conductivity: 1.5,
        ..BASE
    },
    // Void: a fixed block that removes the particles (on its list) that touch it.
    MaterialProps {
        inv_mass: 0.0, mu_static: 0.6, mu_kinetic: 0.45, conductivity: 1.5,
        ..BASE
    },
    // Brick: fired clay laid in courses with mortar between (see `lay_bricks`). Rigid and
    // heavy, a little lighter than stone, and each brick tough: it is the mortar that gives,
    // so a wall cracks along its joints and comes apart into whole bricks. Insulates; melts
    // only very hot.
    MaterialProps {
        inv_mass: 1.0 / 2.0, mu_static: 0.85, mu_kinetic: 0.65, conductivity: 0.5, heat_capacity: 2.0,
        melt: phase(Material::Lava, 1600.0),
        strength: Some(Strength { tensile: 45000.0, compressive: 400000.0, crack_speed: 1.0 }),
        loose_mu: (0.85, 0.65),
        loose_sleep: 2.0,
        soft_above: 1300.0,
        air_drag: 0.3,
        ..BASE
    },
    // Mortar: the cement between bricks (painting brick lays it in the joints, see
    // `lay_bricks`; it can be painted on its own too). Weak pulled apart, but it holds a wall up:
    // squeezed, it is as strong as brick. Bonds to brick as well as to itself.
    MaterialProps {
        inv_mass: 1.0 / 1.9, mu_static: 0.8, mu_kinetic: 0.6, conductivity: 0.6, heat_capacity: 2.0,
        melt: phase(Material::Lava, 1500.0),
        strength: Some(Strength { tensile: 10000.0, compressive: 300000.0, crack_speed: 1.0 }),
        loose_mu: (0.85, 0.65),
        loose_sleep: 2.0,
        soft_above: 1200.0,
        erosion: 120.0,
        erodes_to: Some(Material::Sand),
        air_drag: 0.3,
        ..BASE
    },
    // Plasma: matter so hot its atoms come apart (see `PLASMA_AT`): a light, glowing gas that
    // rises fast and sheds its heat quickly, recombining into what it was as it cools.
    MaterialProps {
        inv_mass: 1.0 / 0.02, conductivity: 0.4, heat_capacity: 0.3, gravity_scale: -0.6, drag: 2.0,
        gas: true,
        spawn_temp: 20_000.0,
        air: 0.5,
        ..BASE
    },
    // Vapours: liquids boiled into a gas (see `vapour`), each condensing back into its liquid.
    vapour(Material::MoltenGlass, 2230.0, 0.12),
    vapour(Material::Lava, 2230.0, 0.12),
    vapour(Material::MoltenIron, 2862.0, 0.2),
    vapour(Material::MoltenSteel, 2860.0, 0.2),
    vapour(Material::MoltenCopper, 2562.0, 0.2),
    vapour(Material::MoltenTin, 2602.0, 0.2),
    vapour(Material::MoltenBronze, 2300.0, 0.2),
    // Wax and oil vapour: cooler, and they burn, flashing through the cloud once lit. They
    // light below their liquid's boiling point (fresh vapour in the air catches at once, as
    // the vapour off a burning pool does); painted, they start just cooler than that.
    MaterialProps {
        spawn_temp: 290.0,
        burn: Some(Burn {
            ignite: 300.0, heat: 900.0, seconds: 0.4, into: None, flames: 0.4,
            gas: 60.0, own_air: false, shock: f32::INFINITY,
        }),
        ..vapour(Material::MoltenWax, 370.0, 0.08)
    },
    MaterialProps {
        spawn_temp: 240.0,
        burn: Some(Burn {
            ignite: 250.0, heat: 950.0, seconds: 0.4, into: None, flames: 0.4,
            gas: 60.0, own_air: false, shock: f32::INFINITY,
        }),
        ..vapour(Material::Oil, 300.0, 0.08)
    },
    // Frozen oil: oil set into a soft, waxy solid in deep cold.
    MaterialProps {
        inv_mass: 1.0 / 0.9, mu_static: 0.5, mu_kinetic: 0.4, conductivity: 0.2, heat_capacity: 1.8,
        spawn_temp: -60.0,
        melt: phase(Material::Oil, -35.0),
        strength: Some(Strength { tensile: 1000.0, compressive: 6000.0, crack_speed: 1.0 }),
        loose_mu: (0.4, 0.3),
        loose_sleep: 2.0,
        soft_above: -45.0,
        air_drag: 0.3,
        ..BASE
    },
    // Ceramic: fired clay, hard and heat-proof; it keeps heat in, and brittle, it cracks and
    // shatters into shards rather than bending.
    MaterialProps {
        inv_mass: 1.0 / 2.3, mu_static: 0.8, mu_kinetic: 0.6, conductivity: 0.3, heat_capacity: 2.0,
        melt: phase(Material::MoltenCeramic, 1800.0),
        latent: 60.0,
        strength: Some(Strength { tensile: 30000.0, compressive: 300000.0, crack_speed: 3.0 }),
        loose_mu: (0.8, 0.6),
        loose_sleep: 2.0,
        soft_above: 1500.0,
        air_drag: 0.3,
        ..BASE
    },
    // Molten ceramic: thick and glowing white, setting back into ceramic.
    MaterialProps {
        inv_mass: 1.0 / 2.2, conductivity: 0.5, heat_capacity: 2.2,
        spawn_temp: 2200.0,
        melt: phase(Material::CeramicVapour, 2980.0),
        freeze: phase(Material::Ceramic, 1750.0),
        liquid: Some(Viscosity { set: 1750.0, hot: 2500.0, thick: 0.97, thin: 0.45, curve: 1.0 }),
        tension: 0.9,
        ..BASE
    },
    vapour(Material::MoltenCeramic, 2980.0, 0.12),
    // Oxygen: a gas a little heavier than air. It doesn't burn, but feeds what does: a fire
    // with oxygen beside it burns faster and hotter and uses the oxygen up (see `burn`).
    MaterialProps {
        inv_mass: 1.0 / 0.07, conductivity: 0.15, heat_capacity: 0.4, gravity_scale: 0.1, drag: 3.0,
        gas: true,
        air: 0.08,
        freeze: phase(Material::LiquidOxygen, -183.0),
        ..BASE
    },
    // Liquid oxygen: pale blue and runny, boiling away at anything warmer than -183 C.
    MaterialProps {
        inv_mass: 1.0 / 1.14, conductivity: 0.3, heat_capacity: 1.7,
        spawn_temp: -190.0,
        melt: phase(Material::Oxygen, -183.0),
        freeze: phase(Material::SolidOxygen, -218.0),
        liquid: Some(Viscosity { set: -218.0, hot: -183.0, thick: 0.12, thin: 0.06, curve: 1.0 }),
        tension: 0.3,
        ..BASE
    },
    // Solid oxygen: pale blue crystals, below -218 C.
    MaterialProps {
        inv_mass: 1.0 / 1.4, mu_static: 0.4, mu_kinetic: 0.3, conductivity: 0.3, heat_capacity: 1.5,
        spawn_temp: -225.0,
        melt: phase(Material::LiquidOxygen, -218.0),
        strength: Some(Strength { tensile: 2000.0, compressive: 10000.0, crack_speed: 2.0 }),
        loose_mu: (0.3, 0.2),
        loose_sleep: 2.0,
        soft_above: -222.0,
        air_drag: 0.3,
        ..BASE
    },
    // Hydrogen: the lightest gas, rising fast. Lit, it burns into steam where it meets air or
    // oxygen, all at once through a cloud: a bang.
    MaterialProps {
        inv_mass: 1.0 / 0.01, conductivity: 0.4, heat_capacity: 0.5, gravity_scale: -1.0, drag: 2.0,
        gas: true,
        air: 0.1,
        freeze: phase(Material::LiquidHydrogen, -253.0),
        burn: Some(Burn {
            ignite: 560.0, heat: 2100.0, seconds: 0.15, into: Some(Material::Steam), flames: 0.3,
            gas: 600.0, own_air: false, shock: f32::INFINITY,
        }),
        ..BASE
    },
    // Liquid hydrogen: so light it floats on anything, boiling away above -253 C.
    MaterialProps {
        inv_mass: 1.0 / 0.07, conductivity: 0.3, heat_capacity: 1.5,
        spawn_temp: -255.0,
        melt: phase(Material::Hydrogen, -253.0),
        freeze: phase(Material::SolidHydrogen, -259.0),
        liquid: Some(Viscosity { set: -259.0, hot: -253.0, thick: 0.1, thin: 0.05, curve: 1.0 }),
        tension: 0.2,
        ..BASE
    },
    // Solid hydrogen: a soft white ice, below -259 C.
    MaterialProps {
        inv_mass: 1.0 / 0.086, mu_static: 0.3, mu_kinetic: 0.2, conductivity: 0.3, heat_capacity: 1.2,
        spawn_temp: -262.0,
        melt: phase(Material::LiquidHydrogen, -259.0),
        strength: Some(Strength { tensile: 500.0, compressive: 3000.0, crack_speed: 1.0 }),
        loose_mu: (0.3, 0.2),
        loose_sleep: 2.0,
        soft_above: -260.0,
        air_drag: 0.3,
        ..BASE
    },
    // Coal: a hard, brittle black solid of carbon. Hard to light, but it burns a long time,
    // far hotter than wood, to a little ash. Smashed, it breaks into lumps and its smallest
    // crumbs are coal dust. Carbon has no liquid at everyday pressure: it turns straight to
    // vapour at 3,642 C (so, burning in air long before, only without air). Its carbon makes
    // steel of molten iron.
    MaterialProps {
        inv_mass: 1.0 / 1.4, mu_static: 0.85, mu_kinetic: 0.6, conductivity: 0.3, heat_capacity: 1.3,
        melt: phase(Material::CarbonVapour, CARBON_SUBLIMES),
        latent: 200.0,
        strength: Some(Strength { tensile: 5000.0, compressive: 50000.0, crack_speed: 2.0 }),
        loose_to: Some(Material::CoalDust),
        loose_mu: (0.8, 0.6),
        loose_sleep: 2.0,
        burn: Some(Burn {
            ignite: 450.0, heat: 1300.0, seconds: 30.0, into: Some(Material::Ash), flames: 0.15,
            gas: 30.0, own_air: false, shock: f32::INFINITY,
        }),
        air_drag: 0.5,
        ..BASE
    },
    // Dry ice: frozen carbon dioxide at -78.5 C, turning straight into gas as it warms (it has
    // no liquid at everyday pressure).
    MaterialProps {
        inv_mass: 1.0 / 1.6, mu_static: 0.3, mu_kinetic: 0.2, conductivity: 0.4, heat_capacity: 1.5,
        spawn_temp: -80.0,
        melt: phase(Material::CarbonDioxide, -78.5),
        latent: 30.0,
        strength: Some(Strength { tensile: 6000.0, compressive: 40000.0, crack_speed: 1.5 }),
        loose_mu: (0.3, 0.2),
        loose_sleep: 2.0,
        soft_above: -79.0,
        air_drag: 0.3,
        ..BASE
    },
    // Carbon dioxide: a heavy gas that sinks and pools along the floor, and smothers a fire it
    // covers (see `burn`). Cooled below -80 C it freezes back into dry ice.
    MaterialProps {
        inv_mass: 1.0 / 0.1, conductivity: 0.1, heat_capacity: 0.4, gravity_scale: 0.6, drag: 3.0,
        gas: true,
        air: 0.08,
        freeze: phase(Material::DryIce, -80.0),
        ..BASE
    },
    // Battery: a fixed block that keeps sparking the conductors it touches (see electric.rs),
    // at the voltage set for the Spark tool.
    MaterialProps {
        inv_mass: 0.0, mu_static: 0.6, mu_kinetic: 0.45, conductivity: 1.0,
        ..BASE
    },
    // Lamp: a fixed block that shines white light every way (see light.rs).
    MaterialProps {
        inv_mass: 0.0, mu_static: 0.6, mu_kinetic: 0.45, conductivity: 1.0,
        ..BASE
    },
    // Laser: a fixed block that shines a straight beam of white light the way the brush was
    // dragged when it was painted.
    MaterialProps {
        inv_mass: 0.0, mu_static: 0.6, mu_kinetic: 0.45, conductivity: 1.0,
        ..BASE
    },
    // Photon: light, painted (it is never a particle: see `spawn_in` and light.rs).
    MaterialProps {
        inv_mass: 1.0 / 0.01, gas: true, ghost: true,
        fades: Some(0.1),
        ..BASE
    },
    // Coal dust: coal ground fine, a black powder that drifts in the wind. With so much
    // surface to the air it catches sooner and burns in a quick flash, not a slow glow: a
    // cloud of it goes up all at once.
    MaterialProps {
        inv_mass: 1.0 / 1.1, mu_static: 0.75, mu_kinetic: 0.55, sleep_speed: 2.0, conductivity: 0.2, heat_capacity: 1.0,
        melt: phase(Material::CarbonVapour, CARBON_SUBLIMES),
        latent: 200.0,
        burn: Some(Burn {
            ignite: 380.0, heat: 1500.0, seconds: 0.5, into: None, flames: 1.2,
            gas: 400.0, own_air: false, shock: f32::INFINITY,
        }),
        air_drag: 4.0,
        ..BASE
    },
    // Carbon vapour: carbon boiled off at 3,642 C. It condenses straight back into a fine
    // soot of coal dust as it cools.
    MaterialProps {
        freeze: phase(Material::CoalDust, CARBON_SUBLIMES - 150.0),
        ..vapour(Material::CoalDust, CARBON_SUBLIMES, 0.1)
    },
    // Gravel: broken stone, loose. Heavy, coarse and grippy like stone's rubble; it melts into
    // lava with the stone and wears down to sand in flowing water.
    MaterialProps {
        inv_mass: 1.0 / 2.6, mu_static: 0.85, mu_kinetic: 0.65, sleep_speed: 2.0,
        conductivity: 1.2, heat_capacity: 2.0,
        melt: phase(Material::Lava, 1200.0),
        erosion: 250.0,
        erodes_to: Some(Material::Sand),
        air_drag: 0.3,
        ..BASE
    },
    // Helium: the second lightest gas, shooting up; it never burns. Game-tuned to last (see the
    // design): it takes on heat very slowly, and stores a lot of it before it boils.
    MaterialProps {
        inv_mass: 1.0 / 0.02, conductivity: 0.02, heat_capacity: 3.0, gravity_scale: -1.0, drag: 2.0,
        gas: true,
        spawn_temp: 20.0,
        air: 0.1,
        freeze: phase(Material::LiquidHelium, HELIUM_BOILS - 0.5),
        ..BASE
    },
    // Liquid helium: boils at -268.9 C, and turns superfluid below -270.97 C.
    MaterialProps {
        inv_mass: 1.0 / 0.125, conductivity: 0.012, heat_capacity: 3.0,
        spawn_temp: -270.0,
        melt: phase(Material::Helium, HELIUM_BOILS),
        latent: 250.0,
        freeze: phase(Material::SuperfluidHelium, HELIUM_SUPERFLUID),
        liquid: Some(Viscosity { set: -271.0, hot: -269.0, thick: 0.02, thin: 0.02, curve: 1.0 }),
        tension: 0.1,
        air_drag: 0.15,
        ..BASE
    },
    // Superfluid helium: no viscosity and no friction, and it clings to whatever solid is near
    // (gpu.wgsl, `CLING`): a film creeps up its cup's walls, over the rim and away.
    MaterialProps {
        inv_mass: 1.0 / 0.145, conductivity: 0.012, heat_capacity: 3.0,
        spawn_temp: -271.5,
        melt: phase(Material::LiquidHelium, HELIUM_SUPERFLUID + 0.3),
        latent: 250.0,
        liquid: Some(Viscosity { set: -273.0, hot: -271.0, thick: 0.0, thin: 0.0, curve: 1.0 }),
        tension: 0.05,
        air_drag: 0.15,
        ..BASE
    },
    // Solid helium: only exists squeezed past 25 atmospheres (see pressure.rs); let go, it
    // melts whatever its temperature.
    MaterialProps {
        inv_mass: 1.0 / 0.19, mu_static: 0.2, mu_kinetic: 0.1, conductivity: 0.012, heat_capacity: 3.0,
        spawn_temp: -272.0,
        melt: phase(Material::LiquidHelium, -269.5),
        strength: Some(Strength { tensile: 300.0, compressive: 2000.0, crack_speed: 1.0 }),
        loose_mu: (0.2, 0.1),
        loose_sleep: 2.0,
        air_drag: 0.3,
        ..BASE
    },
    // Acid: a heavy clear liquid that eats metals (see chem.rs); boils off as steam.
    MaterialProps {
        inv_mass: 1.0 / 1.2, conductivity: 0.6, heat_capacity: 3.5,
        melt: phase(Material::Steam, 110.0),
        latent: 200.0,
        liquid: Some(Viscosity { set: -20.0, hot: 100.0, thick: 0.15, thin: 0.12, curve: 1.0 }),
        tension: 0.9,
        air_drag: 0.15,
        ..BASE
    },
    // Sodium: a soft, light metal (it floats on water); bangs in water (see chem.rs).
    MaterialProps {
        inv_mass: 1.0 / 0.97, mu_static: 0.5, mu_kinetic: 0.4, conductivity: 1.4, heat_capacity: 1.2,
        melt: phase(Material::MoltenSodium, 98.0),
        latent: 15.0,
        strength: Some(Strength { tensile: 800.0, compressive: 4000.0, crack_speed: 1.0 }),
        loose_mu: (0.6, 0.5),
        loose_sleep: 2.0,
        burn: Some(Burn {
            ignite: 300.0, heat: 900.0, seconds: 3.0, into: Some(Material::Smoke), flames: 0.6,
            gas: 40.0, own_air: false, shock: f32::INFINITY,
        }),
        air_drag: 0.3,
        ..BASE
    },
    // Molten sodium: a runny silver liquid; sets at 97 C. (It doesn't boil off: no sodium
    // vapour.)
    MaterialProps {
        inv_mass: 1.0 / 0.93, conductivity: 1.4, heat_capacity: 1.3,
        spawn_temp: 150.0,
        freeze: phase(Material::Sodium, 97.0),
        liquid: Some(Viscosity { set: 97.0, hot: 200.0, thick: 0.2, thin: 0.1, curve: 1.0 }),
        tension: 1.2,
        burn: Some(Burn {
            ignite: 300.0, heat: 900.0, seconds: 3.0, into: Some(Material::Smoke), flames: 0.6,
            gas: 40.0, own_air: false, shock: f32::INFINITY,
        }),
        ..BASE
    },
    // Lye: sodium hydroxide in water, what sodium leaves in it. Acid and lye make salt water.
    MaterialProps {
        inv_mass: 1.0 / 1.1, conductivity: 0.6, heat_capacity: 3.8,
        melt: phase(Material::Steam, 105.0),
        latent: 220.0,
        liquid: Some(Viscosity { set: -10.0, hot: 100.0, thick: 0.15, thin: 0.12, curve: 1.0 }),
        tension: 1.0,
        air_drag: 0.15,
        ..BASE
    },
    // Salt: a white powder; it dissolves into water (see chem.rs).
    MaterialProps {
        inv_mass: 1.0 / 2.2, mu_static: 0.7, mu_kinetic: 0.5, sleep_speed: 2.0,
        conductivity: 0.5, heat_capacity: 0.9,
        air_drag: 0.8,
        ..BASE
    },
    // Salt water: like water, but freezes colder, carries current, and leaves its salt behind
    // when it boils dry (thermal.rs).
    MaterialProps {
        inv_mass: 1.0 / 1.03, conductivity: 0.6, heat_capacity: 4.0,
        melt: phase(Material::Steam, 101.0),
        latent: 250.0,
        freeze: phase(Material::Ice, -10.0),
        seeded: true,
        liquid: Some(Viscosity { set: -10.0, hot: 100.0, thick: 0.1, thin: 0.1, curve: 1.0 }),
        air_drag: 0.15,
        tension: 1.0,
        ..BASE
    },
    // Chlorine: a heavy green gas; it sinks and pools.
    MaterialProps {
        inv_mass: 1.0 / 0.032, conductivity: 0.1, heat_capacity: 0.5, gravity_scale: 0.3, drag: 2.0,
        gas: true,
        spawn_temp: 20.0,
        air: 0.1,
        ..BASE
    },
    // Pressure ice: water squeezed solid (see pressure.rs). Unlike ice it holds no melting
    // heat (no latent band), so it is as warm as the water it was and warms or cools its
    // neighbours by that; it melts back above `ICE_WARMEST` (plus a gap), or when let go.
    MaterialProps {
        inv_mass: 1.0 / 1.1, mu_static: 0.3, mu_kinetic: 0.15, conductivity: 2.2, heat_capacity: 2.1,
        spawn_temp: 20.0,
        melt: phase(Material::Water, crate::pressure::ICE_WARMEST + crate::pressure::ICE_GAP),
        strength: Some(Strength { tensile: 4000.0, compressive: 60000.0, crack_speed: 1.0 }),
        loose_mu: (0.8, 0.6),
        loose_sleep: 2.0,
        air_drag: 3.0,
        ..BASE
    },
];

/// Helium boils at this (deg C), and turns superfluid below this.
pub const HELIUM_BOILS: f32 = -268.9;
pub const HELIUM_SUPERFLUID: f32 = -270.97;

/// Carbon (coal) turns straight from solid to vapour here, deg C: it has no liquid at
/// everyday pressure.
const CARBON_SUBLIMES: f32 = 3642.0;

/// A liquid's viscosity coefficient at room temperature (see `liquid_viscosity`).
pub(crate) fn water_viscosity(m: Material) -> f32 {
    liquid_viscosity(m, AMBIENT_TEMP)
}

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

/// What a drag holds: each grabbed particle's id and its place relative to the cursor, sorted
/// by id.
pub type Grab = Vec<(u32, Vec2)>;

/// The world at one moment, for undo (see `World::snapshot`).
#[derive(Clone)]
pub struct Snapshot {
    pos: Vec<Vec2>,
    prev: Vec<Vec2>,
    vel: Vec<Vec2>,
    mat: Vec<Material>,
    tint: Vec<f32>,
    temp: Vec<f32>,
    rest: Vec<Vec2>,
    progress: Vec<f32>,
    bonds: Vec<crate::rigid::Bond>,
    links: Vec<crate::soft::Link>,
    ids: Vec<u32>,
    kits: std::collections::HashMap<u32, crate::machines::Setting>,
    pub(crate) beams: std::collections::HashMap<u32, Vec2>,
    pins: std::collections::HashMap<u32, Vec2>,
    torn: std::collections::HashSet<u32>,
    plasma_of: std::collections::HashMap<u32, Material>,
    wave: Option<WavePaddle>,
    breeze: Option<Breeze>,
    rng: u64,
}

impl Snapshot {
    /// Number of particles.
    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.pos.len()
    }

    #[cfg(test)]
    pub fn bonds_len(&self) -> usize {
        self.bonds.len()
    }

    /// Roughly how much memory it holds.
    pub fn bytes(&self) -> usize {
        let n = self.pos.len();
        n * (4 * std::mem::size_of::<Vec2>() + std::mem::size_of::<Material>() + 4 * 4)
            + self.bonds.len() * std::mem::size_of::<crate::rigid::Bond>()
    }

    /// True if both hold exactly the same particles and bonds.
    #[cfg(test)]
    pub fn same_as(&self, o: &Snapshot) -> bool {
        self.pos == o.pos
            && self.prev == o.prev
            && self.vel == o.vel
            && self.mat == o.mat
            && self.temp == o.temp
            && self.rest == o.rest
            && self.bonds.len() == o.bonds.len()
            && self.bonds.iter().zip(&o.bonds).all(|(a, b)| a.a == b.a && a.b == b.b && a.rest == b.rest)
            && self.links == o.links
    }
}

/// What happens at the edges of the world (see `Space`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Edges {
    /// A solid box: particles are held in; the air is open to the sky at the sides and top.
    Walls,
    /// Nothing: whatever leaves the world is gone, and the air is open all round.
    Void,
    /// The world wraps round: leave one side and come back on the other. Air, heat and
    /// everything that touches carries on across the join.
    Loop,
}

/// Which way things fall.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum GravityMode {
    Down,
    Off,
    /// Towards the middle of the world.
    Radial,
}

/// The shape of the world, for everything that needs to know where it ends, which way is
/// down, and how far apart two points are (across the join, in a looped world).
#[derive(Clone, Copy, Debug)]
pub struct Space {
    pub size: Vec2,
    pub edges: Edges,
    pub gravity: GravityMode,
    /// Gravity when it is `Down`; its strength otherwise.
    pub g: Vec2,
}

impl Space {
    /// The shortest offset that `v` stands for: in a looped world, the way round the join if
    /// that is shorter.
    #[inline]
    pub fn d(self, v: Vec2) -> Vec2 {
        if self.edges == Edges::Loop { v - self.size * (v / self.size).round() } else { v }
    }

    /// A point brought back inside a looped world.
    #[inline]
    pub fn wrap(self, p: Vec2) -> Vec2 {
        if self.edges == Edges::Loop { p.rem_euclid(self.size) } else { p }
    }

    /// The box particles are held in, `r` in from the edges (everything, without walls).
    #[inline]
    pub fn inner(self, r: f32) -> (Vec2, Vec2) {
        if self.edges == Edges::Walls {
            (Vec2::splat(r), self.size - Vec2::splat(r))
        } else {
            (Vec2::splat(f32::NEG_INFINITY), Vec2::splat(f32::INFINITY))
        }
    }

    /// Gravity at `p`.
    #[inline]
    pub fn gravity_at(self, p: Vec2) -> Vec2 {
        match self.gravity {
            GravityMode::Down => self.g,
            GravityMode::Off => Vec2::ZERO,
            GravityMode::Radial => {
                let to = self.size * 0.5 - p;
                let d = to.length();
                // Easing off over the last few units, so nothing flips back and forth across
                // the very middle.
                if d < 1e-4 { Vec2::ZERO } else { to / d * self.g.length() * (d / 4.0).min(1.0) }
            }
        }
    }

    /// Which way is up at `p` (against gravity; zero without it).
    #[inline]
    pub fn up_at(self, p: Vec2) -> Vec2 {
        -self.gravity_at(p).normalize_or_zero()
    }
}

#[derive(Clone, Debug)]
pub struct Params {
    pub gravity: Vec2,
    /// What happens at the world's edges, which way things fall, and how hard pumps work
    /// (a multiplier on their pressure and speed).
    pub edges: Edges,
    pub gravity_mode: GravityMode,
    pub pump_power: f32,
    /// The environment's temperature (deg C): what exposed surfaces drift to, what the air is
    /// when nothing heats it, and what anything painted starts at (unless it has a heat of its
    /// own, as lava and fire do).
    pub ambient: f32,
    /// Whether the air (wind and pressure, see air.rs) acts on particles at all.
    pub air: bool,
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
    /// The same for liquids, much smaller. A liquid's density solve pushes deep overlaps
    /// apart too (water landing hard squeezes to half again its rest density), and at the
    /// solids' allowance, added up over a frame's substeps, a dropped blob of water burst
    /// across the floor at half again the speed it fell and jittered there for a second. The
    /// overlap is still pushed apart just as fast; it only no longer turns into launch speed.
    pub liquid_separation_speed: f32,
    /// How strong surface tension is (see `surface_tension`; each liquid's own is a multiple).
    pub surface_tension: f32,
    /// Rounds of rigid fit and box push-back per substep for ice bodies (see `match_shapes`).
    pub box_fit_rounds: u32,
    pub gas_jitter: f32,
    /// The voltage batteries and the Spark tool give (1-10; see electric.rs).
    pub voltage: f32,
    /// Air has weight, so a gas floats or sinks by how heavy it is beside it (its
    /// `gravity_scale`). Off: gases neither float nor sink, they just spread.
    pub air_density: bool,
    /// Walls leak air (GPU engine): solids are open to the air outside, as a world with no
    /// edge is (`gas::WALL_OPEN`), so pressure passes out through them and a wave doesn't echo
    /// off them. Off: walls are airtight.
    pub leaky: bool,
    /// The world is full of air (a fifth of it oxygen), so things burn where they touch it.
    /// Off: no air at all. Nothing burns unless oxygen is painted beside it (explosives, which
    /// carry their own, still go off), and with no air to be lighter or heavier than, gases
    /// neither float nor sink.
    pub atmosphere: bool,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            gravity: Vec2::new(0.0, 250.0),
            edges: Edges::Walls,
            gravity_mode: GravityMode::Down,
            pump_power: 1.0,
            ambient: AMBIENT_TEMP,
            air: true,
            substeps: 12,
            iterations: 1,
            wet_contact: 1.0,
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
            liquid_separation_speed: 3.0,
            surface_tension: 15000.0,
            box_fit_rounds: 3,
            gas_jitter: 400.0,
            voltage: 5.0,
            air_density: true,
            leaky: false,
            atmosphere: true,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Stats {
    pub total_ms: f32,
    pub grid_ms: f32,
    pub neighbors_ms: f32,
    pub density_ms: f32,
    pub solve_ms: f32,
    pub integrate_ms: f32,
    pub heat_ms: f32,
    /// The wind (air.rs), part of `heat_ms`.
    pub air_ms: f32,
    /// Finer timings of the step's parts (ms), named by `PROFILE` (for `--bench-scenes`).
    pub prof: [f32; PROFILE.len()],
}

impl Default for Stats {
    fn default() -> Self {
        Self {
            total_ms: 0.0,
            grid_ms: 0.0,
            neighbors_ms: 0.0,
            density_ms: 0.0,
            solve_ms: 0.0,
            integrate_ms: 0.0,
            heat_ms: 0.0,
            air_ms: 0.0,
            prof: [0.0; PROFILE.len()],
        }
    }
}

/// The parts of a step timed in `Stats::prof`.
pub const PROFILE: [&str; 34] = [
    "reorder", "lambda", "fluid", "gas", "contacts", "links", "bounds", "bonds", "shapes", "velocities",
    "tension", "rigidify", "push", "friction", "settle", "impacts+weld", "stress", "wear+erode", "heat", "rest",
    "links: soft", "links: metal", "links: anchors", "metal: pieces+squeeze", "metal: pack", "metal: passes",
    "heat: conduct", "heat: phases", "heat: weld+sinter", "heat: burn", "heat: react", "heat: electricity", "heat: light", "heat: air",
];

/// A wave maker (the wave tank): the left wall is a paddle that swings out to `base + reach`
/// and back every `period` seconds, pushing the water ahead of it (the GPU engine only).
/// `reach`, `period` and `on` are the controls; changing them mid-swing eases the paddle into
/// its new swing rather than jumping it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WavePaddle {
    pub base: f32,
    pub reach: f32,
    pub period: f32,
    pub on: bool,
    /// How far through a swing it is (0..1), and how far it swings now (easing towards
    /// `reach`, or to nothing while off).
    pub phase: f32,
    pub swing: f32,
}

impl WavePaddle {
    pub fn new(base: f32, reach: f32, period: f32) -> Self {
        Self { base, reach, period, on: true, phase: 0.0, swing: 0.0 }
    }

    /// Where its face is now.
    pub fn x(&self) -> f32 {
        self.base + self.swing * 0.5 * (1.0 - (std::f32::consts::TAU * self.phase).cos())
    }

    /// On `dt` seconds.
    pub fn advance(&mut self, dt: f32) {
        self.phase = (self.phase + dt / self.period.max(0.1)).fract();
        let target = if self.on { self.reach } else { 0.0 };
        self.swing += (target - self.swing) * (1.0 - (-1.5 * dt).exp());
    }
}

/// A steady wind (the wind wave tank): while `on`, the air from `gap` above the still water's
/// surface (`sea`, a y) up is kept blowing right at `speed` (the GPU engine only). Below that
/// the air is left to itself, so the water drags on it as real wind over water does. Where the
/// world's edges let air through (no edge, or leaky walls), all the air above is driven and it
/// blows straight through; in an airtight world only a band `BAND` deep is, and the air above
/// is left free to flow back, like a wind tunnel's (driving it all, there'd be nowhere for it to
/// come from, and the low pressure left at the upwind end sucked the water up).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Breeze {
    pub speed: f32,
    pub gap: f32,
    pub sea: f32,
    pub on: bool,
}

impl Breeze {
    /// How hard the air is held to the wind's speed (a share of the way each frame).
    pub const GRIP: f32 = 0.2;
    /// How far (units) from each end the wind eases up to full speed (where it turns). (Env
    /// BREEZE_RAMP.)
    pub const RAMP: f32 = 60.0;
    /// How deep the driven band is (units). (Env BREEZE_BAND.)
    pub const BAND: f32 = 30.0;

    pub fn new(sea: f32, speed: f32, gap: f32) -> Self {
        Self { speed, gap, sea, on: true }
    }

    /// Hold the air to it for a frame.
    pub fn blow(&self, gas: &mut crate::gas::Gas, width: f32, open: bool) {
        if !self.on || self.speed <= 0.0 {
            return;
        }
        let ramp = crate::pressure::knob("BREEZE_RAMP", Self::RAMP).max(1.0);
        let grip = crate::pressure::knob("BREEZE_GRIP", Self::GRIP);
        let low = self.sea - self.gap;
        let high = if open { 0.0 } else { (low - crate::pressure::knob("BREEZE_BAND", Self::BAND)).max(0.0) };
        let mut x = 0.0;
        while x < width {
            // (Through open edges it needn't turn: full speed right across.)
            let t = if open { 1.0 } else { ((x + 0.5).min(width - x - 0.5) / ramp).clamp(0.0, 1.0) };
            let ease = t * t * (3.0 - 2.0 * t);
            gas.steer(Vec2::new(x, high), Vec2::new(x + 1.0, low), Vec2::new(self.speed * ease, 0.0), grip);
            x += 1.0;
        }
    }
}

pub struct World {
    /// The wave paddle, if this world has one.
    pub wave: Option<WavePaddle>,
    /// The steady wind, if this world has one.
    pub breeze: Option<Breeze>,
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
    /// Links tying flexible materials together (see soft.rs), and the tied pairs that don't
    /// collide (refreshed each frame).
    pub(crate) links: Vec<crate::soft::Link>,
    pub(crate) ties: std::collections::HashSet<(u32, u32)>,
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
    /// Per particle: whether its piece's last stress solve found nothing near breaking,
    /// and the force it was solved with (pieces at rest skip the solve; see `solve_stress`).
    pub(crate) stress_calm: Vec<(Vec2, bool)>,
    /// The bond count when the calm flags were last valid (an edit since clears them).
    pub(crate) stress_bonds: usize,
    /// Each particle's crack contacts (see `crack_contacts`), kept through a frame's rounds.
    pub(crate) crack_cache: Vec<(u8, u8)>,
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
    /// The weight resting on each particle (see `World::weigh`): how hard it is pressed.
    /// GPU engine only.
    pub(crate) crush: Vec<f32>,
    /// The last GPU frame's contact work per particle, as read back (see gpu.wgsl `work`).
    pub(crate) contact: Vec<[f32; 4]>,
    /// Sorted bonded pairs as of the last body rebuild (see `bonded_pairs`).
    pub(crate) bond_pairs: Vec<(u32, u32)>,
    /// A permanent id per particle (indices change every step when particles are reordered),
    /// and the next one to hand out.
    pub(crate) ids: Vec<u32>,
    next_id: u32,
    /// What each clone and void block particle makes or eats, by particle id (see machines.rs).
    pub(crate) kits: std::collections::HashMap<u32, crate::machines::Setting>,
    /// Particles (by id) that a bond or link has torn off: the edge they are on is a break,
    /// drawn jagged (see mesh.rs).
    pub(crate) torn: std::collections::HashSet<u32>,
    /// What each plasma particle (by id) was before it came apart: it turns back into that
    /// when it cools (see `PLASMA_AT`). Painted plasma has none, and cools into smoke.
    pub(crate) plasma_of: std::collections::HashMap<u32, Material>,
    /// Boiling in thin air: heat banked toward the next bit to boil off, by liquid and patch
    /// of the world (see `World::flash_boil`).
    pub(crate) flash_bank: std::collections::HashMap<(u8, u32), f32>,
    /// Conductors carrying current, by particle id (see electric.rs).
    pub(crate) sparks: std::collections::HashMap<u32, crate::electric::Spark>,
    /// The GPU engine's electricity (see power.rs): each charged conductor's voltage, and how
    /// brightly each conductor carrying current glows this frame (0 to 1), by particle id.
    pub(crate) potential: std::collections::HashMap<u32, f32>,
    pub current: std::collections::HashMap<u32, f32>,
    /// The GPU engine's laser beams this frame (see beam.rs), for drawing.
    pub rays: Vec<crate::beam::Ray>,
    /// Arcs jumped this frame, and lightning bolts still showing (for drawing).
    pub arcs: Vec<crate::electric::Arc>,
    pub bolts: Vec<crate::electric::Bolt>,
    /// Light flying about (see light.rs), and which way each laser shines (by particle id).
    pub photons: Vec<crate::light::Photon>,
    /// Flares where light struck or bounced (for drawing).
    pub glints: Vec<crate::light::Glint>,
    /// Counts frames of light, to vary how white light splits.
    pub(crate) photons_split: u32,
    pub(crate) beams: std::collections::HashMap<u32, Vec2>,
    /// What is pinned where (by particle id; see pins.rs), and this step's pins by index.
    pub(crate) pins: std::collections::HashMap<u32, Vec2>,
    pub(crate) pin_at: Vec<Option<Vec2>>,
    /// `STONE_TRACE`: this frame's snapped bonds by why (see `solve_stress`).
    pub(crate) trace_why: [usize; 8],
    pub(crate) trace_frame: u32,
    /// Which way the brush is going (painted light flies this way; lasers shine it).
    pub paint_dir: Vec2,
    /// The lists newly painted clones make and voids eat, and how fast new clones make it
    /// (particles a second from each open side).
    pub makes: crate::machines::Kit,
    pub eats: crate::machines::Kit,
    pub flow: f32,
    /// A drag in progress: what is held and where the cursor is (see `hold`). Applied
    /// before every step, so a frame that runs two steps still carries it right.
    pub drag: Option<(Grab, Vec2)>,
    /// The air: a grid fluid carrying heat, flame and smoke (see flame.rs).
    pub flame: crate::flame::Flame,
    /// The GPU engine's air: gases, fire and plasma (see gas.rs).
    pub gas: crate::gas::Gas,
    /// The wind: a coarse grid of air over the whole world (see air.rs), and per particle the
    /// air velocity it feels this frame and how hard it is pulled along.
    pub air: crate::air::Air,
    pub(crate) wind: Vec<crate::air::Wind>,
    /// Sound, and the microphone listening to it (see sound.rs), and each particle's velocity
    /// at the start of the frame (only while listening: what it lost by the end is an impact).
    pub sound: crate::sound::Sound,
    pub(crate) sound_v0: Vec<Vec2>,
    /// Where everything was when the last step began (in the order the arrays are in now), to
    /// draw in between steps in slow motion.
    step_start: Vec<Vec2>,
    /// Fixed-size neighbour lists, `MAX_NEIGHBORS` slots per particle.
    pub(crate) neighbors: Vec<u32>,
    pub(crate) neighbor_count: Vec<u8>,
    /// Each particle's candidates for its neighbour list: everything within `WATER_H` plus a
    /// margin (`SKIN`) when they were found, and where everything was then. While nothing has
    /// moved half the margin since, the neighbours are among the candidates, so each substep
    /// only sorts out which are in reach instead of searching the grid (see `build_neighbors`).
    cand: Vec<u32>,
    cand_count: Vec<u8>,
    /// Sleeping metal (see sleep.rs), and which particles it holds fixed this step (empty:
    /// none): to everything else they are as fixed as walls.
    pub(crate) sleep: crate::sleep::Sleep,
    pub(crate) fixed: Vec<bool>,
    cand_at: Vec<Vec2>,
    cand_valid: bool,
    /// How far each contact was pushed apart this substep (its normal "impulse" in position
    /// units), stored in the neighbour-list slot of the particle that handled the pair.
    /// Friction is limited by it.
    pub(crate) pair_push: Vec<f32>,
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
    pub(crate) frame: u32,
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
    match (grid.step_between(cx, jx, grid.nx), grid.step_between(cy, jy, grid.ny)) {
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
            wave: None,
            breeze: None,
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
            links: Vec::new(),
            ties: Default::default(),
            rest: Vec::new(),
            bodies: Default::default(),
            rebase: Vec::new(),
            bodies_dirty: false,
            free: Vec::new(),
            outside: Vec::new(),
            sub_push: Vec::new(),
            v_start: Vec::new(),
            stress_u: Vec::new(),
            stress_calm: Vec::new(),
            stress_bonds: 0,
            crack_cache: Vec::new(),
            load: Vec::new(),
            delta: Vec::new(),
            lambda: Vec::new(),
            predicted: Vec::new(),
            still: Vec::new(),
            progress: Vec::new(),
            crush: Vec::new(),
            contact: Vec::new(),
            bond_pairs: Vec::new(),
            ids: Vec::new(),
            next_id: 0,
            kits: Default::default(),
            torn: Default::default(),
            plasma_of: Default::default(),
            flash_bank: Default::default(),
            sparks: Default::default(),
            potential: Default::default(),
            current: Default::default(),
            rays: Vec::new(),
            arcs: Vec::new(),
            bolts: Vec::new(),
            photons: Vec::new(),
            glints: Vec::new(),
            photons_split: 0,
            beams: Default::default(),
            pins: Default::default(),
            pin_at: Vec::new(),
            trace_why: [0; 8],
            trace_frame: 0,
            paint_dir: Vec2::X,
            makes: crate::machines::bit(Material::Water),
            eats: crate::machines::ALL,
            flow: crate::machines::FLOW,
            drag: None,
            flame: crate::flame::Flame::new(width, height),
            gas: crate::gas::Gas::new(width, height),
            air: crate::air::Air::new(width, height),
            wind: Vec::new(),
            sound: crate::sound::Sound::new(width, height),
            sound_v0: Vec::new(),
            step_start: Vec::new(),
            neighbors: Vec::new(),
            neighbor_count: Vec::new(),
            cand: Vec::new(),
            cand_count: Vec::new(),
            sleep: Default::default(),
            fixed: Vec::new(),
            cand_at: Vec::new(),
            cand_valid: false,
            pair_push: Vec::new(),
            wall_push: Vec::new(),
            grid: Grid::new(width, height, GRID_CELL),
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

    /// The shape of the world: its edges and its gravity.
    #[inline]
    /// Everything `t` (0..1) of the way through the last step, from where it began to where it
    /// is now; none if particles came or went since (then draw them where they are).
    pub fn between_steps(&self, t: f32) -> Option<Vec<Vec2>> {
        if self.step_start.len() != self.pos.len() || self.pos.is_empty() {
            return None;
        }
        let sp = self.space();
        let t = t.clamp(0.0, 1.0);
        Some(self.step_start.iter().zip(&self.pos).map(|(&a, &b)| sp.wrap(a + sp.d(b - a) * t)).collect())
    }

    pub fn space(&self) -> Space {
        Space { size: Vec2::new(self.width, self.height), edges: self.params.edges, gravity: self.params.gravity_mode, g: self.params.gravity }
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
        self.crush.clear();
        self.ids.clear();
        self.drag = None;
        self.flame.clear();
        self.gas.clear();
        self.air.clear();
        self.stress_u.clear();
        self.stress_calm.clear();
        self.load.clear();
        self.bonds.clear();
        self.links.clear();
        self.rebase.clear();
        self.sparks.clear();
        self.potential.clear();
        self.current.clear();
        self.rays.clear();
        self.arcs.clear();
        self.bolts.clear();
        self.photons.clear();
        self.glints.clear();
        self.pins.clear();
        self.wave = None;
        self.breeze = None;
        self.bodies_dirty = true;
        self.grid_valid = false;
    }

    /// Everything that defines the world as it is now (for undo). Scratch state (neighbour
    /// lists, sleep counters, stress warm starts, smoothed loads) is left out and rebuilt.
    pub fn snapshot(&self) -> Snapshot {
        Snapshot {
            pos: self.pos.clone(),
            prev: self.prev.clone(),
            vel: self.vel.clone(),
            mat: self.mat.clone(),
            tint: self.tint.clone(),
            temp: self.temp.clone(),
            rest: self.rest.clone(),
            progress: self.progress.clone(),
            bonds: self.bonds.clone(),
            links: self.links.clone(),
            ids: self.ids.clone(),
            kits: self.kits.clone(),
            beams: self.beams.clone(),
            pins: self.pins.clone(),
            torn: self.torn.clone(),
            plasma_of: self.plasma_of.clone(),
            wave: self.wave,
            breeze: self.breeze,
            rng: self.rng,
        }
    }

    /// Put the world back as it was in `s`. Everything rebuilt each step starts fresh: sleeping
    /// particles wake, and the neighbour lists are dropped until the next step rebuilds them.
    pub fn restore(&mut self, s: &Snapshot) {
        let n = s.pos.len();
        self.pos.clone_from(&s.pos);
        self.prev.clone_from(&s.prev);
        self.vel.clone_from(&s.vel);
        self.mat.clone_from(&s.mat);
        self.tint.clone_from(&s.tint);
        self.temp.clone_from(&s.temp);
        self.rest.clone_from(&s.rest);
        self.progress.clone_from(&s.progress);
        self.progress.resize(n, 0.0);
        self.crush.clear();
        self.bonds.clone_from(&s.bonds);
        self.links.clone_from(&s.links);
        self.ids.clone_from(&s.ids);
        self.kits.clone_from(&s.kits);
        self.beams.clone_from(&s.beams);
        self.pins.clone_from(&s.pins);
        self.photons.clear();
        self.glints.clear();
        self.torn.clone_from(&s.torn);
        self.plasma_of.clone_from(&s.plasma_of);
        self.wave = s.wave;
        self.breeze = s.breeze;
        self.sparks.clear();
        self.potential.clear();
        self.current.clear();
        self.rays.clear();
        self.arcs.clear();
        self.bolts.clear();
        self.next_id = self.next_id.max(s.ids.iter().copied().max().map_or(0, |m| m + 1));
        self.drag = None;
        self.flame.clear();
        self.gas.clear();
        self.air.clear();
        self.rng = s.rng;
        self.still = vec![0; n];
        self.stress_u = vec![Vec2::ZERO; n];
        self.stress_calm = vec![(Vec2::ZERO, false); n];
        self.load = vec![Vec2::ZERO; n];
        self.rebase.clear();
        self.neighbor_count.clear();
        self.grid_valid = false;
        self.stats = Stats::default();
        self.rebuild_bodies();
    }

    pub(crate) fn rand(&mut self) -> f32 {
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
        // (At the environment's temperature, unless it comes with a heat of its own.)
        let t = m.spawn_temp();
        self.temp.push(if t == AMBIENT_TEMP { self.params.ambient } else { t });
        self.rest.push(p);
        self.still.push(0);
        self.progress.push(0.0);
        if self.crush.len() + 1 == self.progress.len() {
            self.crush.push(0.0);
        }
        self.ids.push(self.next_id);
        self.next_id = self.next_id.wrapping_add(1);
        self.stress_u.push(Vec2::ZERO);
        self.stress_calm.push((Vec2::ZERO, false));
        self.load.push(Vec2::ZERO);
        self.grid_valid = false;
    }

    /// Positions of a fixed world-space hexagonal lattice inside a rectangle.
    fn lattice_points(min: Vec2, max: Vec2) -> impl Iterator<Item = Vec2> {
        Self::lattice_spaced(min, max, DIAMETER)
    }

    /// A hexagonal lattice with sites `d` apart.
    fn lattice_spaced(min: Vec2, max: Vec2, d: f32) -> impl Iterator<Item = Vec2> {
        let row = d * 3f32.sqrt() * 0.5;
        let j0 = ((min.y - RADIUS) / row).ceil() as i32;
        let j1 = ((max.y - RADIUS) / row).floor() as i32;
        (j0..=j1).flat_map(move |j| {
            let off = RADIUS + 0.5 * d * (j.rem_euclid(2) as f32);
            let i0 = ((min.x - off) / d).ceil() as i32;
            let i1 = ((max.x - off) / d).floor() as i32;
            (i0..=i1).map(move |i| Vec2::new(off + i as f32 * d, RADIUS + j as f32 * row))
        })
    }

    /// How far apart new particles of `m` are placed. A gas is placed spread out, about as
    /// far apart as its own pressure pushes it: packed as tight as a liquid, a freshly painted
    /// puff of steam or smoke burst apart at nearly 200 units/s.
    pub(crate) fn spacing(m: Material) -> f32 {
        if m.is_gas() { GAS_SPACING } else { DIAMETER }
    }

    /// Hexagonal lattice sites inside a rectangle (for building test scenes).
    pub fn lattice_points_pub(min: Vec2, max: Vec2) -> Vec<Vec2> {
        Self::lattice_points(min, max).collect()
    }

    pub(crate) fn in_bounds(&self, p: Vec2) -> bool {
        p.x >= RADIUS && p.y >= RADIUS && p.x <= self.width - RADIUS && p.y <= self.height - RADIUS
    }

    /// Lay the brick particles from `first` on in courses: each brick about `BRICK_LONG` long
    /// and four rows of particles high, with a row of mortar above, every other course offset
    /// by half a brick, by where they are in the world (so strokes next to each other carry on
    /// the same courses). The rows and columns between bricks become mortar; each brick's
    /// particles get its own shade (their tone, which goes wherever they go).
    pub(crate) fn lay_bricks(&mut self, first: usize) {
        let row = DIAMETER * 3f32.sqrt() * 0.5;
        for i in first..self.len() {
            if self.mat[i] != Material::Brick {
                continue;
            }
            let p = self.pos[i];
            let j = ((p.y - RADIUS) / row).round() as i32;
            let course = j.div_euclid(5);
            let x = p.x + if course.rem_euclid(2) == 1 { BRICK_LONG * 0.5 } else { 0.0 };
            let col = (x / BRICK_LONG).floor();
            let mortar = j.rem_euclid(5) == 4 || x - col * BRICK_LONG < 0.9 * DIAMETER;
            if mortar {
                self.mat[i] = Material::Mortar;
                self.temp[i] = Material::Mortar.spawn_temp();
            } else {
                // The brick's shade, the same all through it.
                let h = (course as u32).wrapping_mul(0x9e37_79b9) ^ (col as i32 as u32).wrapping_mul(0x85eb_ca6b);
                let h = (h ^ (h >> 15)).wrapping_mul(0x2c1b_3c6d);
                self.tint[i] = ((h >> 8) & 0xffff) as f32 / 65535.0;
            }
        }
    }

    /// Fill a rectangle with no occupancy check (for building scenes).
    pub fn fill_rect(&mut self, min: Vec2, max: Vec2, m: Material) {
        let first = self.len();
        for p in Self::lattice_spaced(min, max, Self::spacing(m)).collect::<Vec<_>>() {
            if self.in_bounds(p) {
                self.add(p, m, Vec2::ZERO);
            }
        }
        self.lay_bricks(first);
        if m.is_bondable() {
            self.bond_new(first);
        }
        self.link_new(first);
        self.give_kits(first);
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

    /// Before a step on the GPU (see gpu.rs): what the CPU still does first (the Drag tool
    /// pulls on what it holds), and where everything starts (for drawing in between in slow
    /// motion).
    pub(crate) fn gpu_begin(&mut self, dt: f32) {
        self.stats = Stats::default();
        let n = self.len();
        self.vel.resize(n, Vec2::ZERO);
        // (Rigid pieces as their bonds make them now: painted, erased or cracked since.)
        if self.bodies_dirty || self.bodies.body_of.len() != n {
            self.rebuild_bodies();
        }
        if let Some((grab, c)) = self.drag.take() {
            self.hold(&grab, c, dt);
            self.drag = Some((grab, c));
        }
        self.step_start.clone_from(&self.pos);
    }

    /// After a step on the GPU: the grid and neighbour lists for where everything is now (the
    /// GPU keeps its own; the stress solve finds crack faces with these, and the drawing finds
    /// heaps of rubble).
    pub(crate) fn gpu_end(&mut self, ms: f32) {
        self.refresh_neighbors();
        self.stats.total_ms = ms;
    }

    /// The grid and neighbour lists for where everything is now.
    pub(crate) fn refresh_neighbors(&mut self) {
        let n = self.len();
        self.grid.build(&self.pos);
        self.grid_valid = true;
        self.neighbors.resize(n * MAX_NEIGHBORS, 0);
        self.neighbor_count.resize(n, 0);
        self.cand_valid = false;
        self.build_neighbors();
    }

    /// After a step on the GPU, the cracking (on the CPU, as in `step`): the outside pushes
    /// on each rigid piece's particles summed over the frame (`raw`, from the GPU), scaled per
    /// piece to the force that changed its motion (see `commit_outside_push`; here over the
    /// whole frame, against how everything was moving as it began, `v0`), then the stress
    /// solve, cracking the most overloaded bonds and splitting pieces along them. `h` is the
    /// GPU's substep.
    pub(crate) fn gpu_crack(&mut self, dt: f32, h: f32, raw: &[Vec2], v0: &[Vec2]) {
        let n = self.len();
        if self.bonds.is_empty() || raw.len() != n || v0.len() != n {
            return;
        }
        if self.bodies_dirty || self.bodies.body_of.len() != n {
            self.rebuild_bodies();
        }
        self.outside.clear();
        self.outside.resize(n, Vec2::ZERO);
        self.load.resize(n, Vec2::ZERO);
        self.stress_u.resize(n, Vec2::ZERO);
        self.stress_calm.resize(n, (Vec2::ZERO, false));
        self.progress.resize(n, 0.0);
        let sp = self.space();
        for &(s, e) in &self.bodies.ranges {
            let m = &self.bodies.members[s as usize..e as usize];
            let Some(&first) = m.first() else { continue };
            let scale = self.mat[first as usize].props().gravity_scale;
            let (mut dv, mut sum, mut g) = (Vec2::ZERO, Vec2::ZERO, Vec2::ZERO);
            for &i in m {
                let i = i as usize;
                g += sp.gravity_at(self.pos[i]) * scale;
                dv += self.vel[i] - v0[i];
                sum += raw[i];
            }
            // Summed over the frame's substeps: each substep's change in velocity times its
            // length, less gravity's pull over it.
            let wanted = dv * h - g * (h * dt);
            let r2 = sum.length_squared();
            // (Up as well as down: the GPU's averaged contact passes push less than the CPU's one
            // full pass, so its pushes give where the force acts, and the momentum how much.)
            let k = if r2 > 1e-12 { (wanted.dot(sum) / r2).clamp(0.0, 50.0) } else { 0.0 };
            for &i in m {
                self.outside[i as usize] = raw[i as usize] * k;
            }
        }
        // The air's pressure on each bit, over the frame (a box of boiling water bursts).
        if self.gas.active {
            for i in 0..n {
                let p = self.air_load(i) * (dt * h);
                self.outside[i] += p;
            }
        }
        self.spread_loads();
        self.smooth_loads(dt, h);
        let fastest = Material::ALL.iter().filter_map(|m| m.props().strength).fold(1.0f32, |a, s| a.max(s.crack_speed));
        let rounds = (self.params.crack_rounds as f32 * fastest).ceil() as u32;
        // `STONE_TRACE`: each frame, the bonds that snapped and why, and the bits that came
        // loose (gravel) by how big a piece they came from.
        let trace = std::env::var("STONE_TRACE").is_ok();
        let before: Vec<u32> = if trace {
            self.trace_why = [0; 8];
            (0..n).map(|i| match self.bodies.body_of.get(i) { Some(&b) if b != u32::MAX => { let (s, e) = self.bodies.ranges[b as usize]; e - s } _ => 0 }).collect()
        } else {
            Vec::new()
        };
        let bonds_before = self.bonds.len();
        let old = (self.bodies.body_of.clone(), self.bodies.ranges.clone(), self.bodies.members.clone());
        let old_bonds = bonds_in_pieces(&self.bonds, &old.0, old.1.len());
        let mut rounds_run = 0;
        for round in 0..rounds {
            if !self.solve_stress(dt, h, round) {
                break;
            }
            rounds_run += 1;
            self.rebuild_bodies();
        }
        if self.bonds.len() < bonds_before {
            self.keep_momentum(dt, raw, v0, &old, &old_bonds);
            // Coal smashed: the crumbs knocked off a piece are coal dust.
            let mut crumbs = false;
            for i in 0..self.len() {
                if self.mat[i] != Material::Coal || !self.bodies.is_loose(i, Material::Coal) {
                    continue;
                }
                let was = match old.0.get(i) {
                    Some(&b) if b != u32::MAX => { let (s, e) = old.1[b as usize]; e - s }
                    _ => 0,
                };
                if was >= crate::rigid::MIN_SOLID {
                    self.mat[i] = Material::CoalDust;
                    crumbs = true;
                }
            }
            if crumbs {
                self.drop_stale_bonds();
                self.bodies_dirty = true;
            }
        }
        if trace {
            self.trace_frame += 1;
            let mut from = [0usize; 4];
            for i in 0..n {
                if before[i] >= crate::rigid::MIN_SOLID && self.bodies.is_loose(i, self.mat[i]) {
                    from[match before[i] { 0..30 => 0, 30..300 => 1, 300..3000 => 2, _ => 3 }] += 1;
                }
            }
            let w = self.trace_why;
            if w.iter().sum::<usize>() > 0 || from.iter().sum::<usize>() > 0 {
                eprintln!(
                    "frame {:4} rounds {rounds_run}: snapped pulled tip {} face {} new {} | crushed tip {} face {} new {} || came loose from pieces <30: {} 30-300: {} 300-3000: {} 3000+: {}",
                    self.trace_frame, w[0], w[1], w[2], w[4], w[5], w[6], from[0], from[1], from[2], from[3]
                );
            }
        }
    }

    /// A stone stopped this frame by a piece that broke under it keeps most of the speed it lost.
    /// The frame's contacts treat every piece as unbreakable, so a falling stone is stopped dead
    /// before the cracks are worked out; but what gives way can only push back as hard as it
    /// is strong, so a heavy stone smashes on through instead.
    fn keep_momentum(&mut self, dt: f32, raw: &[Vec2], v0: &[Vec2], old: &(Vec<u32>, Vec<(u32, u32)>, Vec<u32>), old_bonds: &[u32]) {
        let (old_body, old_ranges, old_members) = old;
        let keep = std::env::var("STONE_KEEP").ok().and_then(|v| v.parse().ok()).unwrap_or(IMPACT_KEEP);
        if keep <= 0.0 {
            return;
        }
        // Which pieces (as they were before this frame's cracks) lost bonds.
        let after = bonds_in_pieces(&self.bonds, old_body, old_ranges.len());
        let broke: Vec<bool> = after.iter().zip(old_bonds).map(|(a, b)| a < b).collect();
        self.grid_valid = false;
        self.ensure_grid();
        let sp = self.space();
        let reach2 = (Self::spacing(Material::Stone) * 1.6).powi(2);
        for (b, &(s, e)) in old_ranges.iter().enumerate() {
            let m = &old_members[s as usize..e as usize];
            let Some(&first) = m.first() else { continue };
            let scale = self.mat[first as usize].props().gravity_scale;
            let (mut was, mut dv) = (Vec2::ZERO, Vec2::ZERO);
            for &i in m {
                let i = i as usize;
                was += v0[i];
                dv += self.vel[i] - v0[i] - sp.gravity_at(self.pos[i]) * scale * dt;
            }
            let k = 1.0 / m.len() as f32;
            let (was, dv) = (was * k, dv * k);
            let speed = was.length();
            if speed < IMPACT_SPEED {
                continue;
            }
            let dir = was / speed;
            let lost = -dv.dot(dir);
            if lost < IMPACT_SPEED * 0.25 {
                continue;
            }
            // Stopped by a piece that broke: one of its pushed bits touches it.
            let hit = m.iter().any(|&i| {
                let i = i as usize;
                if raw[i] == Vec2::ZERO {
                    return false;
                }
                let mut found = false;
                self.grid.for_each_near(self.pos[i], |j| {
                    let o = old_body[j];
                    if !found && o != u32::MAX && o as usize != b && broke[o as usize] && self.pos[j].distance_squared(self.pos[i]) < reach2 {
                        found = true;
                    }
                });
                found
            });
            if hit {
                let back = dir * lost.min(speed) * keep;
                for &i in m {
                    self.vel[i as usize] += back;
                }
            }
        }
    }

    /// After a frame on the GPU: the air's side (heat and wind on the particles, gas
    /// condensing), then heat flowing between touching particles and their states changing, as
    /// on the CPU (the air stands in for the CPU's cooling to the room).
    pub(crate) fn gpu_heat(&mut self, dt: f32) {
        self.gas_out(dt);
        self.gpu_burn(dt);
        // (Iron rusting in water, molten metals mixing into alloys.)
        self.progress.resize(self.len(), 0.0);
        self.react(dt);
        let ambient = self.params.ambient;
        let hot = self.temp.iter().any(|&t| (t - ambient).abs() > 0.5);
        // (Pressure alone changes states too: squeezed water freezes, thin air boils.)
        // (Pressure ice that was let go melts even at room temperature.)
        let pressed = self.crush.iter().any(|&c| c > crate::pressure::LOAD_REST) || self.gas.felt.iter().any(|&p| p != 0.0) || self.mat.contains(&Material::PressedIce);
        if !hot && !pressed {
            return;
        }
        if self.neighbor_count.len() != self.len() {
            self.refresh_neighbors();
        }
        if hot {
            let air = self.params.air_cooling;
            self.params.air_cooling = 0.0;
            self.conduct_heat(dt);
            self.params.air_cooling = air;
        }
        self.change_phases();
    }

    /// No walls: what has left the world is gone.
    pub(crate) fn drop_outside(&mut self) {
        if self.params.edges != Edges::Void {
            return;
        }
        let (w, h) = (self.width, self.height);
        let out = |p: Vec2| p.x < -DIAMETER || p.y < -DIAMETER || p.x > w + DIAMETER || p.y > h + DIAMETER;
        if self.pos.iter().any(|&p| out(p)) {
            let keep: Vec<bool> = self.pos.iter().map(|&p| !out(p)).collect();
            self.retain_particles(&keep);
        }
    }

    /// After each GPU frame: clone and void blocks at work (heat or not).
    pub(crate) fn gpu_machines(&mut self, dt: f32) {
        self.clone_and_void(dt);
        // Electricity and light.
        self.ensure_grid();
        if self.neighbor_count.len() != self.len() {
            self.refresh_neighbors();
        }
        self.gpu_power(dt);
        self.move_light(dt);
        self.gpu_beams(dt);
    }

    /// The liquid's rest density and its constraint-gradient sum (see `lattice_density`).
    pub(crate) fn gpu_rest(&self) -> (f32, f32) {
        (self.rest_density, self.rest_grad_sum)
    }

    /// Take away every particle that isn't `wanted` (the materials an engine can't do yet).
    pub fn keep_only(&mut self, wanted: impl Fn(Material) -> bool) {
        if self.mat.iter().all(|&m| wanted(m)) {
            return;
        }
        let keep: Vec<bool> = self.mat.iter().map(|&m| wanted(m)).collect();
        self.retain_particles(&keep);
    }

    pub(crate) fn ensure_grid(&mut self) {
        if !self.grid_valid {
            self.grid.build(&self.pos);
            self.grid_valid = true;
        }
    }

    /// Spawn particles on empty lattice sites inside a circle. Returns how many were added.
    #[cfg(test)]
    pub fn spawn_circle(&mut self, c: Vec2, r: f32, m: Material) -> usize {
        self.spawn_in(&Area::circle(c, r), m)
    }

    /// Spawn particles on empty lattice sites inside `area` (a brush, line or rectangle).
    /// Returns how many were added.
    pub fn spawn_in(&mut self, area: &Area, m: Material) -> usize {
        // Light isn't particles: painting it sends photons off.
        if m == Material::Photon {
            return self.paint_light(area);
        }
        self.ensure_grid();
        let min_d2 = (Self::spacing(m) * 0.85).powi(2);
        let (lo, hi) = area.bounds();
        let candidates: Vec<Vec2> = Self::lattice_spaced(lo, hi, Self::spacing(m))
            .filter(|&p| area.contains(p) && self.in_bounds(p))
            .filter(|&p| {
                let mut free = true;
                self.grid.for_each_near(p, |j| {
                    if self.space().d(self.pos[j] - p).length_squared() < min_d2 {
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
        self.lay_bricks(first);
        if m.is_bondable() && !candidates.is_empty() {
            self.bond_new(first);
        }
        self.link_new(first);
        self.give_kits(first);
        self.aim_lasers(first);
        candidates.len()
    }

    #[cfg(test)]
    pub fn erase_circle(&mut self, c: Vec2, r: f32) {
        self.erase_in(&Area::circle(c, r));
    }

    /// Remove every particle inside `area`.
    pub fn erase_in(&mut self, area: &Area) {
        let keep: Vec<bool> = self.pos.iter().map(|&p| !area.contains(p)).collect();
        self.retain_particles(&keep);
    }

    /// Keep only the particles marked in `keep` (one flag per particle), moving bonds to the
    /// new indices and dropping bonds to removed particles.
    pub(crate) fn retain_particles(&mut self, keep: &[bool]) {
        if keep.iter().all(|&k| k) {
            return;
        }
        fn retain<T>(v: &mut Vec<T>, keep: &[bool]) {
            let mut k = keep.iter();
            v.retain(|_| *k.next().unwrap());
        }
        retain(&mut self.pos, keep);
        retain(&mut self.prev, keep);
        retain(&mut self.vel, keep);
        retain(&mut self.mat, keep);
        retain(&mut self.tint, keep);
        retain(&mut self.temp, keep);
        retain(&mut self.rest, keep);
        retain(&mut self.still, keep);
        if self.progress.len() == keep.len() {
            retain(&mut self.progress, keep);
        } else {
            self.progress.clear();
        }
        if self.crush.len() == keep.len() {
            retain(&mut self.crush, keep);
        } else {
            self.crush.clear();
        }
        retain(&mut self.stress_u, keep);
        retain(&mut self.stress_calm, keep);
        retain(&mut self.load, keep);
        retain(&mut self.ids, keep);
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
    /// fading towards the edge, between absolute zero and `HOTTEST`.
    pub fn heat_circle(&mut self, c: Vec2, r: f32, amount: f32) {
        self.heat_in(&Area::circle(c, r), amount);
    }

    /// Raise or lower the temperature of everything in `area` by up to `amount` degrees
    /// (fading towards the edge of a brush or line), between absolute zero and `HOTTEST`.
    pub fn heat_in(&mut self, area: &Area, amount: f32) {
        for i in 0..self.pos.len() {
            let p = self.pos[i];
            if area.contains(p) {
                self.temp[i] = (self.temp[i] + amount * area.strength(p)).clamp(ABSOLUTE_ZERO, HOTTEST);
            }
        }
    }

    /// The temperature tool held on `area` for `dt` seconds: everything under it heats or
    /// cools towards `target` (deg C), a share of the way a second (see `TEMPERING`).
    pub fn temper_in(&mut self, area: &Area, target: f32, dt: f32) {
        let target = target.clamp(ABSOLUTE_ZERO, HOTTEST);
        for i in 0..self.pos.len() {
            let p = self.pos[i];
            if !area.contains(p) {
                continue;
            }
            let k = 1.0 - (-TEMPERING * dt * area.strength(p)).exp();
            self.temp[i] = (self.temp[i] + (target - self.temp[i]) * k).clamp(ABSOLUTE_ZERO, HOTTEST);
        }
    }

    /// The temperature tool set to Instant: everything under it is `target` (deg C) at once.
    pub fn set_temperature_in(&mut self, area: &Area, target: f32) {
        let target = target.clamp(ABSOLUTE_ZERO, HOTTEST);
        for i in 0..self.pos.len() {
            if area.contains(self.pos[i]) {
                self.temp[i] = target;
            }
        }
    }

    /// Add velocity to movable particles in `area`, fading towards the edge of a brush.
    pub fn push_in(&mut self, area: &Area, dv: Vec2) {
        for i in 0..self.pos.len() {
            let p = self.pos[i];
            if self.mat[i].props().inv_mass == 0.0 || !area.contains(p) {
                continue;
            }
            // `strength` runs 1 at the middle to 0.3 at the edge; a push fades out fully.
            self.vel[i] += dv * ((area.strength(p) - 0.3) / 0.7);
        }
    }

    /// Pick up what is under the brush for a drag: every movable particle inside `area`, and
    /// the whole of any solid piece (ice, stone, glass; not metal) it touches, each with its place
    /// relative to the brush centre. Only these are carried; nothing else is pulled in.
    pub fn grab(&self, area: &Area) -> Grab {
        let n = self.len();
        let c = area.centre();
        let bodies_known = self.bodies.body_of.len() == n;
        let mut take = vec![false; n];
        let mut pieces = vec![false; self.bodies.ranges.len()];
        for i in 0..n {
            if self.mat[i].props().inv_mass == 0.0 || !area.contains(self.pos[i]) {
                continue;
            }
            take[i] = true;
            if bodies_known && self.bodies.body_of[i] != u32::MAX {
                pieces[self.bodies.body_of[i] as usize] = true;
            }
        }
        for (b, &(s, e)) in self.bodies.ranges.iter().enumerate() {
            if pieces[b] {
                for &i in &self.bodies.members[s as usize..e as usize] {
                    take[i as usize] = true;
                }
            }
        }
        let sp = self.space();
        let mut grab: Grab = (0..n).filter(|&i| take[i]).map(|i| (self.ids[i], sp.d(self.pos[i] - c))).collect();
        grab.sort_unstable_by_key(|g| g.0);
        grab
    }

    /// Carry a grab with the cursor at `c`: every grabbed particle gets the velocity that takes
    /// it to its place on the cursor over the next `dt`. Its momentum is whatever that takes,
    /// so a heavy block moves as readily as sand, and on release it keeps its last velocity
    /// (a quick flick throws it).
    pub fn hold(&mut self, grab: &Grab, c: Vec2, dt: f32) {
        const MAX_SPEED: f32 = 600.0;
        for i in 0..self.len() {
            if let Ok(k) = grab.binary_search_by_key(&self.ids[i], |g| g.0) {
                let target = c + grab[k].1;
                self.vel[i] = ((target - self.pos[i]) / dt.max(1e-4)).clamp_length_max(MAX_SPEED);
                if let Some(s) = self.still.get_mut(i) {
                    *s = 0;
                }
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
        self.crush.resize(order.len(), 0.0);
        permute(&mut self.crush, &order);
        permute(&mut self.ids, &order);
        permute(&mut self.temp, &order);
        permute(&mut self.rest, &order);
        permute(&mut self.stress_u, &order);
        permute(&mut self.stress_calm, &order);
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
        let sp = self.space();
        let h2 = WATER_H * WATER_H;
        let mut ratios: Vec<f32> = (0..self.len())
            .filter(|&i| self.mat[i] == Material::Water && i < self.neighbor_count.len())
            .map(|i| {
                let xi = self.pos[i];
                let list = &self.neighbors[i * MAX_NEIGHBORS..i * MAX_NEIGHBORS + self.neighbor_count[i] as usize];
                let rho: f32 = poly6(0.0)
                    + list.iter().map(|&j| sp.d(xi - self.pos[j as usize]).length_squared()).filter(|&r2| r2 < h2).map(poly6).sum::<f32>();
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
        if let Some((grab, c)) = self.drag.take() {
            self.hold(&grab, c, dt);
            self.drag = Some((grab, c));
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
        self.stress_calm.resize(n, (Vec2::ZERO, false));
        self.load.resize(n, Vec2::ZERO);
        self.free.resize(n, Vec2::ZERO);
        self.outside.clear();
        self.outside.resize(n, Vec2::ZERO);

        let t = Instant::now();
        // The grid wraps in a looped world.
        let wrap = self.params.edges == Edges::Loop;
        if self.grid.wrap != wrap {
            self.grid = Grid::with_wrap(self.width, self.height, GRID_CELL, wrap);
            self.grid_valid = false;
        }
        self.grid.build(&self.pos);
        // (Particles were added, taken away or moved by hand since the last step, and are about
        // to be renumbered: the neighbour candidates are found afresh.)
        self.cand_valid = false;
        let tp = Instant::now();
        self.reorder();
        // Reordering moved every particle's index, so body membership is rebuilt.
        self.rebuild_bodies();
        self.stats.prof[0] += ms(tp);
        // (Ties to something else, a wall or a weight, and along a string. The bits of a cloth
        // or of rubber go on colliding with each other, or the weave would fold into itself.)
        let mat = &self.mat;
        let chain = |m: Material| m.props().link.is_some_and(|k| k.weave == crate::soft::Weave::Chain);
        self.ties = self
            .links
            .iter()
            .filter(|l| {
                let (a, b) = (mat[l.a as usize], mat[l.b as usize]);
                a != b || chain(a)
            })
            .map(|l| (l.a.min(l.b), l.a.max(l.b)))
            .collect();
        self.stats.grid_ms += ms(t);
        // Where everything starts this step, to draw in between in slow motion.
        self.step_start.clone_from(&self.pos);
        // Remember how fast everything is going, to find what hits something (it pushes the air,
        // and is heard).
        self.sound_v0.clone_from(&self.vel);

        // The wind for this frame (it changes slowly next to the substeps).
        let t = Instant::now();
        self.update_wind(dt);
        self.stats.air_ms = ms(t);

        let substeps = self.params.substeps.max(1);
        let h = dt / substeps as f32;
        self.update_sleep(dt);
        self.place_pins();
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
            // (Sound until something is added or taken away: burning, clone and void, and the
            // rest after the substeps mark it stale again.)
            self.grid_valid = true;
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
                self.stats.prof[1] += ms(t);

                let t = Instant::now();
                let tp = Instant::now();
                self.solve_fluid();
                self.stats.prof[2] += ms(tp);
                let tp = Instant::now();
                self.solve_gas();
                self.stats.prof[3] += ms(tp);
                let tp = Instant::now();
                self.solve_contacts();
                self.stats.prof[4] += ms(tp);
                let tp = Instant::now();
                self.solve_links();
                self.stats.prof[5] += ms(tp);
                let tp = Instant::now();
                self.enforce_bounds();
                self.stats.prof[6] += ms(tp);
                // Ice: snap bonds that the contacts and walls strained too far (a hard hit
                // squashes the part that hit), then pull every body back to its rigid shape,
                // which spreads each push over the whole body.
                if !self.bonds.is_empty() {
                    let tp = Instant::now();
                    self.record_outside_push();
                    if self.break_bonds() {
                        self.rebuild_bodies();
                    }
                    self.stats.prof[7] += ms(tp);
                    let tp = Instant::now();
                    self.match_shapes();
                    self.stats.prof[8] += ms(tp);
                }
                self.hold_pins(false);
                self.hold_fixed();
                self.stats.solve_ms += ms(t);
            }
            let t = Instant::now();
            let tp = Instant::now();
            self.update_velocities(h);
            self.stats.prof[9] += ms(tp);
            if !self.bonds.is_empty() {
                let tp = Instant::now();
                self.rigidify_velocities(h);
                self.stats.prof[11] += ms(tp);
                let tp = Instant::now();
                self.commit_outside_push(h);
                self.stats.prof[12] += ms(tp);
            }
            self.hold_pins(true);
            self.hold_fixed();
            let tp = Instant::now();
            self.apply_friction(h);
            self.stats.prof[13] += ms(tp);
            let tp = Instant::now();
            self.settle(h);
            self.stats.prof[14] += ms(tp);
            // A looped world: what went out one side comes back in the other.
            if self.params.edges == Edges::Loop {
                let sp = self.space();
                self.pos.par_iter_mut().with_min_len(CHEAP_CHUNK).for_each(|p| *p = sp.wrap(*p));
            }
            self.stats.integrate_ms += ms(t);
        }

        // What hit something this frame, by how much movement it lost.
        let tp = Instant::now();
        self.hear_impacts();
        // Metal slammed into metal (or pressed together white hot) welds.
        self.weld_metal();
        self.stats.prof[15] += ms(tp);
        let tp = Instant::now();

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
        self.stats.prof[16] += ms(tp);
        // Grit too small to be a solid piece wears down as it rubs (glass grit into sand),
        // and flowing water erodes stone.
        let tp = Instant::now();
        self.wear_loose(dt);
        self.erode(dt);
        self.stats.prof[17] += ms(tp);

        // Heat flow and phase changes, once per frame on the last substep's neighbour lists.
        let t = Instant::now();
        let tp = Instant::now();
        self.conduct_heat(dt);
        self.stats.prof[26] += ms(tp);
        let tp = Instant::now();
        self.change_phases();
        self.stats.prof[27] += ms(tp);
        let tp = Instant::now();
        self.weld_hot();
        self.sinter_snow(dt);
        self.stats.prof[28] += ms(tp);
        let tp = Instant::now();
        self.burn(dt);
        self.stats.prof[29] += ms(tp);
        let tp = Instant::now();
        self.react(dt);
        self.stats.prof[30] += ms(tp);
        let tp = Instant::now();
        self.electricity(dt);
        self.stats.prof[31] += ms(tp);
        let tp = Instant::now();
        self.move_light(dt);
        self.stats.prof[32] += ms(tp);
        let tp = Instant::now();
        self.update_air(dt);
        self.stats.prof[33] += ms(tp);
        self.stats.heat_ms = ms(t);
        self.stats.prof[18] += ms(t);
        let tp = Instant::now();
        // Clone blocks make particles, void blocks take them away.
        self.clone_and_void(dt);
        // Forget breaks on particles that are gone (now and then).
        if self.torn.len() + self.plasma_of.len() > self.len() / 2 + 1024 {
            let alive: std::collections::HashSet<u32> = self.ids.iter().copied().collect();
            self.torn.retain(|id| alive.contains(id));
            self.plasma_of.retain(|id, _| alive.contains(id));
        }
        self.drop_outside();

        // Sound travels on to the mic.
        self.update_sound(dt);
        self.stats.prof[19] += ms(tp);

        self.stats.total_ms = ms(t_total);
    }

    fn integrate(&mut self, h: f32) {
        let sp = self.space();
        let vmax = self.params.max_step * DIAMETER / h;
        self.frame = self.frame.wrapping_add(1);
        let seed = self.frame;
        let jitter = self.params.gas_jitter * h;
        let buoyant = self.params.air_density && self.params.atmosphere;
        let wind = &self.wind;
        let fixed = &self.fixed;
        (&mut self.pos, &mut self.prev, &mut self.vel, &self.mat, &mut self.predicted, &mut self.free)
            .into_par_iter()
            .enumerate()
            .with_min_len(CHEAP_CHUNK)
            .for_each(|(i, (p, prev, v, m, predicted, free))| {
                *prev = *p;
                let props = m.props();
                if props.inv_mass == 0.0 || (!fixed.is_empty() && fixed[i]) {
                    *v = Vec2::ZERO;
                } else {
                    // Drag pulls towards the air's velocity (still air: towards rest), and the
                    // air's pressure pushes.
                    let w = wind.get(i).copied().unwrap_or(crate::air::Wind { k: props.drag, ..Default::default() });
                    // (A gas floats or sinks only in air that has weight.)
                    let scale = if m.is_gas() && !buoyant { 0.0 } else { props.gravity_scale };
                    *v = w.air + (*v + (sp.gravity_at(*p) * scale + w.push) * h - w.air) / (1.0 + w.k * h);
                    if m.is_gas() {
                        // Thermal motion: a small random kick each substep keeps a gas
                        // churning and spreading instead of settling into a lattice.
                        let r = (i as u32).wrapping_mul(0x9E37_79B9) ^ seed.wrapping_mul(0x85EB_CA6B);
                        let r = r ^ (r >> 15);
                        let r = r.wrapping_mul(0x2C1B_3C6D);
                        let a = (r & 0xFFFF) as f32 / 65535.0 - 0.5;
                        let b = (r >> 16) as f32 / 65535.0 - 0.5;
                        *v += Vec2::new(a, b) * (2.0 * jitter * m.props().jitter);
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
        let sp = self.space();
        let n = self.pos.len();
        let h2 = WATER_H * WATER_H;
        // The candidates still hold while nothing has moved half the margin since they were
        // found (two particles closing in can then have closed at most the whole margin).
        let still_good = self.cand_valid && self.cand_at.len() == n && {
            let (pos, at) = (&self.pos, &self.cand_at);
            let limit = (0.5 * SKIN) * (0.5 * SKIN);
            pos.par_iter().zip(at.par_iter()).with_min_len(CHEAP_CHUNK).all(|(p, a)| sp.d(*p - *a).length_squared() < limit)
        };
        if !still_good {
            self.cand.resize(n * MAX_CANDIDATES, 0);
            self.cand_count.resize(n, 0);
            let (pos, grid) = (&self.pos, &self.grid);
            let reach2 = (WATER_H + SKIN) * (WATER_H + SKIN);
            (self.cand.par_chunks_mut(MAX_CANDIDATES), &mut self.cand_count)
                .into_par_iter()
                .enumerate()
                .with_min_len(NEIGHBOR_CHUNK)
                .for_each(|(i, (list, count))| {
                    let xi = pos[i];
                    let mut c = 0;
                    grid.for_each_near(xi, |j| {
                        if j != i && c < MAX_CANDIDATES && sp.d(xi - pos[j]).length_squared() < reach2 {
                            list[c] = j as u32;
                            c += 1;
                        }
                    });
                    *count = c as u8;
                });
            self.cand_at.clone_from(&self.pos);
            self.cand_valid = true;
        }
        // The neighbours: the candidates in reach now.
        let (pos, cand, cand_count) = (&self.pos, &self.cand, &self.cand_count);
        (self.neighbors.par_chunks_mut(MAX_NEIGHBORS), &mut self.neighbor_count)
            .into_par_iter()
            .enumerate()
            .with_min_len(NEIGHBOR_CHUNK)
            .for_each(|(i, (list, count))| {
                let xi = pos[i];
                let mut c = 0;
                for &j in &cand[i * MAX_CANDIDATES..i * MAX_CANDIDATES + cand_count[i] as usize] {
                    if c < MAX_NEIGHBORS && sp.d(xi - pos[j as usize]).length_squared() < h2 {
                        list[c] = j;
                        c += 1;
                    }
                }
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
        let sp = self.space();
        let fixed = &self.fixed;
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
                    let r = sp.d(xi - pos[j]);
                    let r2 = r.length_squared();
                    if r2 >= h2 || mat[j].props().ghost {
                        continue;
                    }
                    rho += poly6(r2);
                    let dist = r2.sqrt();
                    let n = if dist > 1e-6 { r / dist } else { fallback_normal(i, j) };
                    let g = n * (spiky_grad(dist) * inv_rho0);
                    grad_i += g;
                    // (Sleeping metal is as fixed as a wall: it takes none of the correction.)
                    let wj = if !fixed.is_empty() && fixed[j] { 0.0 } else { Self::liquid_inv_mass(mat[j]) };
                    grad_sq += wj * g.length_squared();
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
        let fixed = &self.fixed;
        let sp = self.space();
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
                let wi = if !fixed.is_empty() && fixed[i] { 0.0 } else { Self::liquid_inv_mass(mi) };
                if wi == 0.0 {
                    return;
                }
                let i_fluid = mi.is_fluid();
                let xi = pos[i];
                let mut dx = Vec2::ZERO;
                for &j in &nbrs[i * MAX_NEIGHBORS..i * MAX_NEIGHBORS + counts[i] as usize] {
                    let j = j as usize;
                    if (!i_fluid && !mat[j].is_fluid()) || mat[j].props().ghost {
                        continue;
                    }
                    let r = sp.d(xi - pos[j]);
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
        let (lo, hi) = sp.inner(RADIUS);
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
        let sp = self.space();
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
                    let r = sp.d(xi - pos[j]);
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
        let fixed = &self.fixed;
        let sp = self.space();
        let grid = &self.grid;
        let bodies = &self.bodies;
        let mat = &self.mat;
        let (nbrs, counts) = (&self.neighbors, &self.neighbor_count);
        let wet_d = self.params.wet_contact * DIAMETER;
        // Keep every correction inside the box, so contacts and walls agree within the pass
        // instead of fighting each other (which showed up as jitter along the walls).
        let (lo, hi) = sp.inner(RADIUS);
        // Along a string, and where a string or cloth is tied to something else (see soft.rs),
        // the tied pair doesn't also collide: the link alone keeps them in place, or contacts
        // shoving a rope's bits apart and the rope hauling them back in ratcheted energy into
        // it, flinging the weight it held up past where it hung from.
        let ties = &self.ties;
        let tied = |i: usize, j: usize| !ties.is_empty() && ties.contains(&(i.min(j) as u32, i.max(j) as u32));
        let pos = SharedSlice::new(&mut self.pos);
        let pair_push = SharedSlice::new(&mut self.pair_push);
        let wall_push = SharedSlice::new(&mut self.wall_push);

        for color in 0..COLORS {
            grid.cells_of_color(color).par_iter().with_min_len(32).for_each(|&cell| {
                let (cx, cy) = grid.cell_xy(cell as usize);
                for &i in grid.particles_in(cell as usize) {
                    let i = i as usize;
                    let mi = mat[i];
                    // (Sleeping metal is as fixed as a wall: see sleep.rs.)
                    let fixed_i = !fixed.is_empty() && fixed[i];
                    let wi = if fixed_i { 0.0 } else { mi.props().inv_mass };
                    let i_water = mi.is_fluid();
                    let list = &nbrs[i * MAX_NEIGHBORS..i * MAX_NEIGHBORS + counts[i] as usize];
                    for (k, &j) in list.iter().enumerate() {
                        let j = j as usize;
                        let mj = mat[j];
                        let j_water = mj.is_fluid();
                        let fixed_j = !fixed.is_empty() && fixed[j];
                        let wj = if fixed_j { 0.0 } else { mj.props().inv_mass };
                        // Steam on steam is handled by the soft gas pressure in `solve_gas`.
                        if (i_water && j_water) || (mi.is_gas() && mj.is_gas()) || mi.props().ghost || mj.props().ghost || wi + wj == 0.0 || bodies.same(i, j) || tied(i, j) {
                            continue;
                        }
                        if !forward_pair(grid, cx, cy, i, j) {
                            continue;
                        }
                        // Steam against liquid uses its liquid weight (see `liquid_inv_mass`).
                        let (wi, wj) = if i_water || j_water {
                            (if fixed_i { 0.0 } else { Self::liquid_inv_mass(mi) }, if fixed_j { 0.0 } else { Self::liquid_inv_mass(mj) })
                        } else {
                            (wi, wj)
                        };
                        // SAFETY: i and j are both inside this cell's write footprint, and no
                        // other cell of the current colour reads or writes particles there.
                        // `i`'s neighbour slots are only touched while `i`'s cell is processed.
                        let (xi, xj) = unsafe { (pos.get(i), pos.get(j)) };
                        // Water also keeps its distance from solids through its density
                        // constraint, but the contact is a full diameter too: any shorter and
                        // water slammed against a solid could be squeezed into the gap
                        // between two of its particles, where their pushes (along the lines
                        // between centres) cancel instead of pushing it back out, so it was
                        // left stuck inside metal plates dropped onto water.
                        let contact_d = if i_water || j_water { wet_d } else { DIAMETER };
                        let r = sp.d(xi - xj);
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
        let sp = self.space();
        if sp.edges != Edges::Walls {
            return;
        }
        let (lo, hi) = sp.inner(RADIUS);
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
        let sp = self.space();
        let inv_h = 1.0 / h;
        let vmax = self.params.max_step * DIAMETER * inv_h;
        let scale = self.params.viscosity_scale;
        let (pos, prev, mat, free, temp) = (&self.pos, &self.prev, &self.mat, &self.free, &self.temp);
        let (nbrs, counts) = (&self.neighbors, &self.neighbor_count);
        let h2 = WATER_H * WATER_H;
        let (max_push, liquid_push) = (self.params.max_separation_speed, self.params.liquid_separation_speed);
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
                let extra = if mat[k].is_fluid() { liquid_push } else { max_push };
                let allowed = before.dot(d).max(0.0) + extra;
                let along = v.dot(d);
                if along > allowed {
                    v -= d * (along - allowed);
                }
            }
            v.clamp_length_max(vmax)
        };
        // Every particle's velocity first (each is read by all its neighbours below, so working
        // it out once here instead of per neighbour saves most of this pass).
        self.delta.par_iter_mut().enumerate().with_min_len(CHEAP_CHUNK).for_each(|(i, out)| *out = vel(i));
        let base = &self.delta;
        // Surface tension, as cohesion (Akinci et al. 2013, "Versatile Surface Tension and
        // Adhesion for SPH Fluids"): each liquid particle is drawn towards its neighbours of the
        // same liquid, most at about a particle's width apart, gently pushed off when very
        // close. In the middle of a pool the pulls cancel; at the surface they pull inwards, so
        // a liquid holds together: spray gathers into drops, drops that touch merge, a thin
        // stream breaks into droplets. How strongly is each liquid's `tension` (water 1).
        // (Akinci's second part, a curvature force that rounds surfaces off, set a still pool's
        // surface churning under gravity here, so it is left out.) It walks the same
        // neighbours as the viscosity, so it is worked out in the same pass.
        let tension_scale = self.params.surface_tension * h;
        let r = WATER_H;
        let norm = 32.0 / (std::f32::consts::PI * r.powi(9));
        let r6 = r.powi(6) / 64.0;
        self.vel
            .par_iter_mut()
            .enumerate()
            .with_min_len(NEIGHBOR_CHUNK)
            .for_each(|(i, out)| {
                let vi = base[i];
                *out = vi;
                let mi = mat[i];
                if !mi.is_fluid() {
                    return;
                }
                let c = (liquid_viscosity(mi, temp[i]) * scale).min(1.0);
                let g = mi.props().tension;
                if c <= 0.0 && g <= 0.0 {
                    return;
                }
                let xi = pos[i];
                let mut sum = Vec2::ZERO;
                let mut wsum = 0.0;
                let mut pull = Vec2::ZERO;
                for &j in &nbrs[i * MAX_NEIGHBORS..i * MAX_NEIGHBORS + counts[i] as usize] {
                    let j = j as usize;
                    if mat[j] != mi {
                        continue;
                    }
                    let d = sp.d(pos[j] - xi);
                    let r2 = d.length_squared();
                    if r2 >= h2 {
                        continue;
                    }
                    let l = r2.sqrt();
                    let w = 1.0 - l / WATER_H;
                    sum += (base[j] - vi) * w;
                    wsum += w;
                    if l >= 1e-6 {
                        let (a, b) = ((r - l).powi(3), l.powi(3));
                        let k = if 2.0 * l > r { a * b } else { 2.0 * a * b - r6 };
                        pull += d / l * (k * norm);
                    }
                }
                let mut v = vi;
                if c > 0.0 && wsum > 0.0 {
                    v = vi + sum * (c / wsum);
                }
                if g > 0.0 {
                    v += pull * (g * tension_scale);
                }
                *out = v;
            });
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
        let fixed = &self.fixed;
        // The world's edges grip this many times harder than plain friction would (see below).
        const BOX_GRIP: f32 = 5.0;
        let sp = self.space();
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
        let ties = &self.ties;
        let tied = |i: usize, j: usize| !ties.is_empty() && ties.contains(&(i.min(j) as u32, i.max(j) as u32));
        let vel = SharedSlice::new(&mut self.vel);
        for color in 0..COLORS {
            grid.cells_of_color(color).par_iter().with_min_len(32).for_each(|&cell| {
                let (cx, cy) = grid.cell_xy(cell as usize);
                for &i in grid.particles_in(cell as usize) {
                    let i = i as usize;
                    let mi = mat[i];
                    let wi = if !fixed.is_empty() && fixed[i] { 0.0 } else { mi.props().inv_mass };
                    let list = &nbrs[i * MAX_NEIGHBORS..i * MAX_NEIGHBORS + counts[i] as usize];
                    for (k, &j) in list.iter().enumerate() {
                        let push = pair_push[i * MAX_NEIGHBORS + k];
                        if push <= 0.0 {
                            continue;
                        }
                        let j = j as usize;
                        let mj = mat[j];
                        let wj = if !fixed.is_empty() && fixed[j] { 0.0 } else { mj.props().inv_mass };
                        let (fi, fj) = (friction_of(mi, bodies.is_loose(i, mi), temp[i]), friction_of(mj, bodies.is_loose(j, mj), temp[j]));
                        let (mu_s, mu_k) = (fi.0.min(fj.0), fi.1.min(fj.1));
                        if wi + wj == 0.0 || (mi.is_gas() && mj.is_gas()) || mi.props().ghost || mj.props().ghost || bodies.same(i, j) || tied(i, j) || !forward_pair(grid, cx, cy, i, j) {
                            continue;
                        }
                        let r = sp.d(pos[i] - pos[j]);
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
                if props.inv_mass == 0.0 || (!fixed.is_empty() && fixed[i]) {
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
                // The box is perfectly flat, where a floor of wall is a row of particles that
                // things catch on: it grips harder, so the two stop things about alike.
                let slow = |along: &mut f32, push: f32| {
                    let s = along.abs();
                    let push = push * BOX_GRIP;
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
        let sp = self.space();
        // How hard (relative to gravity) the wind must pull on a grain to keep it awake.
        const WIND_WAKE: f32 = 0.3;
        let delay = ((self.params.sleep_delay / h).ceil() as u32).clamp(1, u16::MAX as u32 - 1) as u16;
        let sleep_scale = self.params.sleep_scale;
        let bodies = &self.bodies;
        let wake2 = self.params.wake_ratio.max(1.0).powi(2);
        let g_len = self.params.gravity.length().max(1e-6);
        let support_fraction = self.params.support_fraction;
        let mat = &self.mat;
        let (nbrs, counts) = (&self.neighbors, &self.neighbor_count);
        let wet2 = (1.5 * DIAMETER) * (1.5 * DIAMETER);
        let positions = self.pos.clone();
        let wind = &self.wind;
        let gusty2 = (WIND_WAKE * g_len).powi(2);
        (&mut self.vel, &mut self.still, &mut self.pos, &self.prev, &self.predicted)
            .into_par_iter()
            .enumerate()
            .with_min_len(CHEAP_CHUNK)
            .for_each(|(i, (v, still, p, prev, predicted))| {
                // A grain in a wind that pulls on it with a good share of gravity's strength
                // stays awake, so the wind can pick it up (friction still holds it if it can).
                if let Some(w) = wind.get(i) {
                    if ((w.air - *v) * w.k + w.push).length_squared() > gusty2 {
                        *still = 0;
                        return;
                    }
                }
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
                        mat[j].is_fluid() && sp.d(positions[j] - *p).length_squared() < wet2
                    });
                // Held up against gravity here (with none, anything slow counts as resting).
                let g = sp.gravity_at(*p);
                let up = -g.normalize_or_zero();
                let min_support = support_fraction * g.length() * h * h;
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
    use crate::light::Photon;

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
            if p.inv_mass == 0.0 {
                assert!(p.melt.is_none() && p.freeze.is_none(), "walls and pumps stay put");
            } else if m == Material::Plasma {
                // (Plasma's change is its own: back into what it was, see `PLASMA_AT`.)
            } else if matches!(m, Material::Salt | Material::Chlorine) {
                // (Chemistry's products: they change by reacting, see chem.rs.)
            } else {
                assert!(p.melt.is_some() || p.freeze.is_some() || p.burn.is_some() || p.fades.is_some(), "{} has no phase change", m.name());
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
                assert!(p.to.props().freeze.is_some() || p.to.props().fades.is_some(), "{} melts into {}, which never freezes", m.name(), p.to.name());
            }
            if let Some(p) = m.props().freeze {
                assert!(p.to.props().melt.is_some() || p.to.props().fades.is_some(), "{} freezes into {}, which never melts", m.name(), p.to.name());
            }
        }
    }

    #[test]
    fn every_liquid_boils_into_a_vapour_that_condenses_back() {
        use Material::*;
        let phase = |p: Option<Phase>| p.map(|p| (p.to, p.at));
        let boils = [
            (Water, Steam, 100.0),
            (MoltenGlass, GlassVapour, 2230.0),
            (Lava, RockVapour, 2230.0),
            (MoltenIron, IronVapour, 2862.0),
            (MoltenSteel, SteelVapour, 2860.0),
            (MoltenCopper, CopperVapour, 2562.0),
            (MoltenTin, TinVapour, 2602.0),
            (MoltenBronze, BronzeVapour, 2300.0),
            (MoltenWax, WaxVapour, 370.0),
            (Oil, OilVapour, 300.0),
            (MoltenCeramic, CeramicVapour, 2980.0),
        ];
        for (liquid, vapour, at) in boils {
            assert_eq!(phase(liquid.props().melt), Some((vapour, at)), "{} boils", liquid.name());
            assert!(vapour.is_gas(), "{} is a gas", vapour.name());
            let back = vapour.props().freeze.expect("vapour condenses");
            assert_eq!(back.to, liquid, "{} condenses into {}", vapour.name(), liquid.name());
            assert!(back.at < at, "{} condenses below its boiling point", vapour.name());
        }
        // Every liquid boils (melted rubber breaks down and burns rather than boils; superfluid
        // helium warms into liquid helium first; molten sodium burns, there's no sodium vapour).
        for m in Material::ALL {
            if m.is_fluid() && !matches!(m, MoltenRubber | SuperfluidHelium | MoltenSodium) {
                assert!(m.props().melt.is_some_and(|p| p.to.is_gas()), "{} never boils", m.name());
            }
        }
    }

    #[test]
    fn a_thin_cool_haze_rains_far_less_than_a_thick_cloud_of_the_same_steam() {
        // The same 64 units of cool steam: spread thin over 1600 cells, or packed into 160.
        let rain = |cells: usize, each: f32| {
            let mut w = World::new(200.0, 200.0);
            w.gas.active = true;
            let nx = w.gas.nx;
            for j in 0..cells {
                let k = (5 + j / 40) * nx + 5 + j % 40;
                w.gas.a[k][0] = each;
            }
            let before = w.len();
            for _ in 0..600 {
                w.gas_out(1.0 / 60.0);
            }
            w.len() - before
        };
        let (thin, thick) = (rain(1600, 0.04), rain(160, 0.4));
        assert!(thick >= 8, "a thick cloud rains ({thick} drops)");
        assert!(thin * 4 < thick, "a thin haze rains far less ({thin} drops against {thick})");
    }

    #[test]
    fn molten_tin_boils_into_tin_vapour_and_condenses_back() {
        let mut w = World::new(120.0, 100.0);
        w.fill_rect(Vec2::new(50.0, 80.0), Vec2::new(70.0, 100.0), Material::MoltenTin);
        let n = w.len();
        w.temp.iter_mut().for_each(|t| *t = 2900.0);
        run(&mut w, 3);
        assert!(w.count(Material::TinVapour) > n / 2, "boiled ({} of {n})", w.count(Material::TinVapour));
        run(&mut w, 1200);
        assert!(w.count(Material::TinVapour) < n / 10, "condensed again ({} of {n} still vapour)", w.count(Material::TinVapour));
        assert!(w.count(Material::MoltenTin) + w.count(Material::Tin) > n / 2, "back to tin");
    }

    #[test]
    fn oil_freezes_solid_below_minus_40_and_thaws() {
        assert_eq!(Material::Oil.props().freeze.map(|p| (p.to, p.at)), Some((Material::FrozenOil, -40.0)));
        let mut w = World::new(80.0, 80.0);
        w.fill_rect(Vec2::new(30.0, 70.0), Vec2::new(50.0, 80.0), Material::Oil);
        let n = w.len();
        w.temp.iter_mut().for_each(|t| *t = -60.0);
        run(&mut w, 2);
        assert!(w.count(Material::FrozenOil) > n / 2, "froze ({} of {n})", w.count(Material::FrozenOil));
        w.temp.iter_mut().for_each(|t| *t = 20.0);
        run(&mut w, 2);
        assert!(w.count(Material::Oil) > n / 2, "thawed ({} of {n})", w.count(Material::Oil));
    }

    #[test]
    fn ceramic_is_a_brittle_heatproof_solid_that_melts_and_sets_again() {
        use Material::*;
        let (ceramic, brick) = (Ceramic.props().strength.expect("ceramic is rigid"), Brick.props().strength.unwrap());
        assert!(ceramic.crack_speed > brick.crack_speed, "ceramic is brittle");
        assert_eq!(Ceramic.props().melt.map(|p| (p.to, p.at)), Some((MoltenCeramic, 1800.0)));
        assert_eq!(MoltenCeramic.props().freeze.map(|p| (p.to, p.at)), Some((Ceramic, 1750.0)));
        assert!(Ceramic.props().conductivity < Brick.props().conductivity, "it keeps heat in");
        let mut w = World::new(80.0, 80.0);
        w.fill_rect(Vec2::new(30.0, 70.0), Vec2::new(50.0, 80.0), Ceramic);
        let n = w.len();
        w.temp.iter_mut().for_each(|t| *t = 2100.0);
        run(&mut w, 2);
        assert!(w.count(MoltenCeramic) > n / 2, "melted ({} of {n})", w.count(MoltenCeramic));
        w.temp.iter_mut().for_each(|t| *t = 1500.0);
        run(&mut w, 2);
        assert!(w.count(Ceramic) > n / 2, "set again ({} of {n})", w.count(Ceramic));
    }

    /// A cloud of hydrogen (every `oxygen`th particle oxygen instead, 0: none), lit at one
    /// end; how many frames until nearly all of its hydrogen has burnt, the strongest air
    /// pressure it made, the world after, and how much hydrogen there was.
    fn burn_hydrogen(oxygen: usize) -> (usize, f32, World, usize) {
        let mut w = World::new(120.0, 100.0);
        w.fill_rect(Vec2::new(40.0, 40.0), Vec2::new(80.0, 70.0), Material::Hydrogen);
        if oxygen > 0 {
            for i in (0..w.len()).step_by(oxygen) {
                w.mat[i] = Material::Oxygen;
            }
        }
        let h0 = w.count(Material::Hydrogen);
        w.heat_in(&Area::circle(Vec2::new(42.0, 55.0), 4.0), 1500.0);
        let mut peak = 0.0f32;
        let mut done = usize::MAX;
        for frame in 1..=240 {
            run(&mut w, 1);
            for y in (5..95).step_by(5) {
                for x in (5..115).step_by(5) {
                    peak = peak.max(w.air.pressure_at(Vec2::new(x as f32, y as f32)));
                }
            }
            if done == usize::MAX && w.count(Material::Hydrogen) < h0 / 10 {
                done = frame;
            }
        }
        (done, peak, w, h0)
    }

    #[test]
    fn hydrogen_burns_into_steam_and_bangs_harder_with_oxygen_which_it_uses_up() {
        let (alone, bang, w, h0) = burn_hydrogen(0);
        assert!(alone < 120, "lit hydrogen goes up through the cloud in moments ({alone} frames)");
        assert!(w.count(Material::Steam) + w.count(Material::Water) > h0 / 2, "into steam ({} steam from {h0})", w.count(Material::Steam));
        let (mixed, big_bang, w, h0) = burn_hydrogen(3);
        assert!(mixed < 120, "with oxygen too ({mixed} frames)");
        assert!(big_bang > bang * 1.3, "with oxygen it bangs harder ({big_bang} against {bang})");
        let o0 = h0 / 2;
        assert!(w.count(Material::Oxygen) < o0 * 3 / 4, "the oxygen is used up ({} of about {o0} left)", w.count(Material::Oxygen));
    }

    #[test]
    fn oxygen_hydrogen_and_carbon_dioxide_have_their_cold_states() {
        use Material::*;
        let phase = |p: Option<Phase>| p.map(|p| (p.to, p.at));
        assert_eq!(phase(Oxygen.props().freeze), Some((LiquidOxygen, -183.0)));
        assert_eq!(phase(LiquidOxygen.props().melt), Some((Oxygen, -183.0)));
        assert_eq!(phase(LiquidOxygen.props().freeze), Some((SolidOxygen, -218.0)));
        assert_eq!(phase(SolidOxygen.props().melt), Some((LiquidOxygen, -218.0)));
        assert_eq!(phase(Hydrogen.props().freeze), Some((LiquidHydrogen, -253.0)));
        assert_eq!(phase(LiquidHydrogen.props().melt), Some((Hydrogen, -253.0)));
        assert_eq!(phase(LiquidHydrogen.props().freeze), Some((SolidHydrogen, -259.0)));
        assert_eq!(phase(SolidHydrogen.props().melt), Some((LiquidHydrogen, -259.0)));
        // Dry ice goes straight to gas (no liquid at everyday pressure), and back.
        assert_eq!(phase(DryIce.props().melt), Some((CarbonDioxide, -78.5)));
        assert_eq!(phase(CarbonDioxide.props().freeze), Some((DryIce, -80.0)));
        assert!(Oxygen.is_gas() && Hydrogen.is_gas() && CarbonDioxide.is_gas());
        assert!(LiquidOxygen.is_fluid() && LiquidHydrogen.is_fluid());
    }

    #[test]
    fn with_no_air_nothing_burns_without_oxygen_but_explosives_still_go_off() {
        let mut w = World::new(160.0, 100.0);
        w.params.atmosphere = false;
        w.fill_rect(Vec2::new(20.0, 90.0), Vec2::new(40.0, 100.0), Material::Wood);
        w.fill_rect(Vec2::new(60.0, 40.0), Vec2::new(80.0, 60.0), Material::Hydrogen);
        w.fill_rect(Vec2::new(120.0, 92.0), Vec2::new(135.0, 100.0), Material::Gunpowder);
        let (wood, hydrogen, powder) = (w.count(Material::Wood), w.count(Material::Hydrogen), w.count(Material::Gunpowder));
        w.heat_in(&Area::Rect { a: Vec2::new(20.0, 88.0), b: Vec2::new(40.0, 92.0) }, 700.0);
        w.heat_in(&Area::circle(Vec2::new(62.0, 50.0), 4.0), 1500.0);
        w.heat_in(&Area::circle(Vec2::new(122.0, 96.0), 3.0), 600.0);
        run(&mut w, 300);
        assert_eq!(w.count(Material::Wood), wood, "wood doesn't burn with no air");
        assert_eq!(w.count(Material::Hydrogen), hydrogen, "nor hydrogen on its own");
        assert!(w.count(Material::Gunpowder) < powder / 2, "gunpowder carries its own oxygen ({} of {powder} left)", w.count(Material::Gunpowder));
    }

    #[test]
    fn with_no_air_hydrogen_burns_only_as_far_as_its_oxygen_goes() {
        let mut w = World::new(120.0, 100.0);
        w.params.atmosphere = false;
        w.fill_rect(Vec2::new(40.0, 40.0), Vec2::new(80.0, 70.0), Material::Hydrogen);
        // One oxygen to every four hydrogen: enough for half of it.
        for i in (0..w.len()).step_by(5) {
            w.mat[i] = Material::Oxygen;
        }
        let h0 = w.count(Material::Hydrogen);
        w.heat_in(&Area::circle(Vec2::new(60.0, 55.0), 6.0), 1500.0);
        run(&mut w, 300);
        let left = w.count(Material::Hydrogen);
        assert!(w.count(Material::Steam) + w.count(Material::Water) > h0 / 4, "where it met oxygen it burnt to steam");
        assert!(left > h0 / 4, "but not all of it: the oxygen ran out ({left} of {h0} left)");
        assert!(w.count(Material::Oxygen) < h0 / 16, "the oxygen is used up ({} left)", w.count(Material::Oxygen));
    }

    #[test]
    fn boiling_water_shows_the_point_it_holds_at() {
        use crate::thermal::{changing, felt};
        assert_eq!(felt(Material::Water, 312.0), 100.0);
        assert_eq!(changing(Material::Water, 312.0), Some("boiling"));
        assert_eq!(changing(Material::Water, 80.0), None);
        assert_eq!(changing(Material::Ice, 5.0), Some("melting"));
        assert_eq!(changing(Material::Oil, 600.0), None, "burning oil shows its flame's heat");
    }

    #[test]
    fn with_no_air_density_gases_neither_float_nor_sink() {
        let mean_y = |w: &World, m: Material| {
            let y: Vec<f32> = (0..w.len()).filter(|&i| w.mat[i] == m).map(|i| w.pos[i].y).collect();
            y.iter().sum::<f32>() / y.len().max(1) as f32
        };
        let drift = |dense: bool| {
            let mut w = World::new(160.0, 100.0);
            w.params.air_density = dense;
            w.fill_rect(Vec2::new(30.0, 40.0), Vec2::new(50.0, 60.0), Material::Hydrogen);
            w.fill_rect(Vec2::new(110.0, 40.0), Vec2::new(130.0, 60.0), Material::CarbonDioxide);
            let (h0, c0) = (mean_y(&w, Material::Hydrogen), mean_y(&w, Material::CarbonDioxide));
            run(&mut w, 90);
            (mean_y(&w, Material::Hydrogen) - h0, mean_y(&w, Material::CarbonDioxide) - c0)
        };
        let (h, c) = drift(true);
        assert!(h < -10.0 && c > 5.0, "with air, hydrogen rises and carbon dioxide sinks ({h:.1}, {c:.1})");
        let (h, c) = drift(false);
        assert!(h.abs() < 3.0 && c.abs() < 3.0, "without, they stay put and just spread ({h:.1}, {c:.1})");
    }

    #[test]
    fn dry_ice_sublimes_into_a_heavy_gas_that_sinks() {
        let mut w = World::new(120.0, 100.0);
        // A slab of dry ice on a shelf halfway up.
        w.fill_rect(Vec2::new(40.0, 48.0), Vec2::new(80.0, 50.0), Material::Wall);
        w.fill_rect(Vec2::new(50.0, 40.0), Vec2::new(70.0, 48.0), Material::DryIce);
        run(&mut w, 600);
        let gas: Vec<f32> = (0..w.len()).filter(|&i| w.mat[i] == Material::CarbonDioxide).map(|i| w.pos[i].y).collect();
        assert!(gas.len() > 10, "it sublimes ({} gas)", gas.len());
        let mean = gas.iter().sum::<f32>() / gas.len() as f32;
        assert!(mean > 50.0, "the gas sinks below the shelf (mean height {mean})");
    }

    #[test]
    fn carbon_dioxide_puts_a_fire_out() {
        let burnt = |co2: bool| {
            let mut w = World::new(80.0, 80.0);
            if co2 {
                w.fill_rect(Vec2::new(0.0, 50.0), Vec2::new(80.0, 80.0), Material::CarbonDioxide);
            }
            w.fill_rect(Vec2::new(32.0, 72.0), Vec2::new(48.0, 80.0), Material::Wood);
            let wood0 = w.count(Material::Wood);
            w.heat_in(&Area::Rect { a: Vec2::new(32.0, 70.0), b: Vec2::new(48.0, 74.0) }, 700.0);
            run(&mut w, 600);
            wood0 - w.count(Material::Wood)
        };
        let (open, smothered) = (burnt(false), burnt(true));
        assert!(smothered * 3 < open, "in carbon dioxide it hardly burns ({smothered} burnt, {open} in the open)");
    }

    #[test]
    fn coal_burns_longer_and_hotter_than_wood_and_makes_steel() {
        use Material::*;
        let (coal, wood) = (Coal.props().burn.expect("coal burns"), Wood.props().burn.unwrap());
        assert!(coal.seconds > 3.0 * wood.seconds && coal.heat > wood.heat && coal.ignite > wood.ignite);
        assert_eq!(coal.into, Some(Ash));
        let mut w = World::new(80.0, 80.0);
        w.fill_rect(Vec2::new(30.0, 70.0), Vec2::new(50.0, 80.0), MoltenIron);
        w.fill_rect(Vec2::new(30.0, 66.0), Vec2::new(50.0, 70.0), Coal);
        w.temp.iter_mut().for_each(|t| *t = 1700.0);
        run(&mut w, 60);
        assert!(w.count(MoltenSteel) > 0, "coal's carbon makes steel");
    }

    #[test]
    fn coal_is_a_brittle_solid_whose_crumbs_are_dust_that_flashes_and_carbon_sublimes() {
        use Material::*;
        assert!(Coal.is_bondable() && !CoalDust.is_bondable(), "coal is a solid lump, dust a powder");
        assert_eq!(Coal.props().loose_to, Some(CoalDust));
        let (coal, dust) = (Coal.props().burn.unwrap(), CoalDust.props().burn.expect("coal dust burns"));
        assert!(dust.seconds * 20.0 < coal.seconds && dust.ignite < coal.ignite, "dust flashes");
        // No liquid: straight to vapour, and back to dust (soot).
        assert_eq!(Coal.props().melt.map(|p| (p.to, p.at)), Some((CarbonVapour, CARBON_SUBLIMES)));
        assert_eq!(CoalDust.props().melt.map(|p| p.to), Some(CarbonVapour));
        assert_eq!(CarbonVapour.props().freeze.map(|p| p.to), Some(CoalDust));
        assert!(CarbonVapour.is_gas() && Coal.props().liquid.is_none());

        // Lit in air, a pile of dust is gone in moments while a lump of coal is still burning.
        let burnt = |m: Material| {
            let mut w = World::new(80.0, 80.0);
            w.fill_rect(Vec2::new(30.0, 72.0), Vec2::new(50.0, 80.0), m);
            let n = w.count(m);
            w.temp.iter_mut().for_each(|t| *t = 700.0);
            run(&mut w, 120);
            1.0 - w.count(m) as f32 / n as f32
        };
        let (coal_gone, dust_gone) = (burnt(Coal), burnt(CoalDust));
        assert!(dust_gone > 0.8 && coal_gone < 0.3, "dust {dust_gone}, coal {coal_gone} burnt in 2 s");

        // Without air it can't burn: heated past 3,642 C it boils straight off, and cooled the
        // vapour settles back as dust.
        let mut w = World::new(80.0, 80.0);
        w.params.atmosphere = false;
        w.fill_rect(Vec2::new(30.0, 72.0), Vec2::new(50.0, 80.0), Coal);
        let n = w.len();
        for _ in 0..20 {
            w.temp.iter_mut().for_each(|t| *t = 4200.0);
            run(&mut w, 1);
        }
        assert!(w.count(CarbonVapour) > n / 2, "sublimed ({} of {n})", w.count(CarbonVapour));
        for _ in 0..20 {
            w.temp.iter_mut().for_each(|t| *t = 3000.0);
            run(&mut w, 1);
        }
        assert!(w.count(CoalDust) > n / 2, "settled as dust ({} of {n})", w.count(CoalDust));
    }

    #[test]
    fn water_stays_out_of_a_metal_plate_dropped_onto_it() {
        // A thick steel plate slapping down onto water from high up: no water may be forced
        // in among its particles (it showed as drops of water stuck inside the metal).
        let mut w = World::new(200.0, 200.0);
        w.fill_rect(Vec2::new(0.0, 160.0), Vec2::new(200.0, 200.0), Material::Water);
        run(&mut w, 60);
        w.fill_rect(Vec2::new(70.0, 36.5), Vec2::new(130.0, 40.0), Material::Steel);
        run(&mut w, 300);
        let steel: Vec<Vec2> = (0..w.len()).filter(|&i| w.mat[i] == Material::Steel).map(|i| w.pos[i]).collect();
        let inside = (0..w.len()).filter(|&i| w.mat[i] == Material::Water && steel.iter().any(|s| s.distance(w.pos[i]) < 0.55)).count();
        assert_eq!(inside, 0, "water inside the steel");
    }

    /// A world with no gravity and a one-particle-thick wire of each (material, from x, to x)
    /// along y = 30.
    fn wires(parts: &[(Material, f32, f32)]) -> World {
        let mut w = World::new(160.0, 60.0);
        w.params.gravity_mode = GravityMode::Off;
        for &(m, a, b) in parts {
            w.fill_rect(Vec2::new(a, 30.0), Vec2::new(b, 30.9), m);
        }
        w
    }

    /// Spark the left end of `w`'s wire at `volts`; the furthest right a live spark gets over
    /// `frames` frames.
    fn spark_reach(w: &mut World, volts: f32, frames: usize) -> f32 {
        w.spark_in(&Area::circle(Vec2::new(11.0, 30.4), 2.0), volts);
        let mut reach = 0.0f32;
        for _ in 0..frames {
            run(w, 1);
            for i in 0..w.len() {
                if w.is_live(i) {
                    reach = reach.max(w.pos[i].x);
                }
            }
        }
        reach
    }

    #[test]
    fn a_spark_runs_along_a_copper_wire_and_stops_at_ceramic() {
        let mut w = wires(&[(Material::Copper, 10.0, 70.0), (Material::Ceramic, 70.0, 80.0), (Material::Copper, 80.0, 150.0)]);
        let reach = spark_reach(&mut w, 3.0, 60);
        assert!(reach > 65.0, "it runs along the wire (to x {reach})");
        assert!(reach < 75.0, "but not through the ceramic (to x {reach})");
    }

    #[test]
    fn high_voltage_jumps_a_small_gap() {
        let parts = [(Material::Copper, 10.0, 70.0), (Material::Copper, 72.5, 150.0)];
        let low = spark_reach(&mut wires(&parts), 2.0, 60);
        let high = spark_reach(&mut wires(&parts), 10.0, 60);
        assert!(low < 71.0, "low voltage stops at the gap (to x {low})");
        assert!(high > 140.0, "high voltage jumps it (to x {high})");
    }

    #[test]
    fn a_battery_heats_a_thin_iron_wire_more_than_a_thick_bar() {
        // Each lying on the floor against its battery.
        let mut w = World::new(200.0, 100.0);
        w.fill_rect(Vec2::new(5.0, 94.0), Vec2::new(9.0, 100.0), Material::Battery);
        w.fill_rect(Vec2::new(9.0, 99.0), Vec2::new(90.0, 100.0), Material::Iron);
        w.fill_rect(Vec2::new(105.0, 90.0), Vec2::new(109.0, 100.0), Material::Battery);
        w.fill_rect(Vec2::new(109.0, 90.0), Vec2::new(190.0, 100.0), Material::Iron);
        run(&mut w, 300);
        let mean = |w: &World, y0: f32, y1: f32| {
            let t: Vec<f32> = (0..w.len()).filter(|&i| w.mat[i] == Material::Iron && (y0..y1).contains(&w.pos[i].y)).map(|i| w.temp[i]).collect();
            t.iter().sum::<f32>() / t.len().max(1) as f32
        };
        let side = |w: &World, x0: f32, x1: f32| {
            let t: Vec<f32> = (0..w.len()).filter(|&i| w.mat[i] == Material::Iron && (x0..x1).contains(&w.pos[i].x)).map(|i| w.temp[i]).collect();
            t.iter().sum::<f32>() / t.len().max(1) as f32
        };
        let _ = mean;
        let (thin, thick) = (side(&w, 9.0, 95.0), side(&w, 105.0, 195.0));
        assert!(thin > 150.0, "the wire gets hot ({thin:.0} C)");
        assert!(thin > thick + 50.0, "hotter than the bar ({thin:.0} C against {thick:.0} C)");
    }

    #[test]
    fn a_spark_down_a_wire_sets_off_gunpowder_at_its_end() {
        let mut w = wires(&[(Material::Copper, 10.0, 100.0)]);
        w.fill_rect(Vec2::new(100.0, 26.0), Vec2::new(110.0, 35.0), Material::Gunpowder);
        let powder = w.count(Material::Gunpowder);
        spark_reach(&mut w, 5.0, 90);
        assert!(w.count(Material::Gunpowder) < powder / 2, "it went off ({} of {powder} left)", w.count(Material::Gunpowder));
    }

    #[test]
    fn electricity_splits_water_into_two_hydrogen_to_one_oxygen() {
        let mut w = World::new(120.0, 80.0);
        w.fill_rect(Vec2::new(0.0, 50.0), Vec2::new(120.0, 80.0), Material::Water);
        w.fill_rect(Vec2::new(56.0, 64.0), Vec2::new(64.0, 72.0), Material::Battery);
        // (Gas that bubbles up and away is counted as it goes.)
        run(&mut w, 600);
        let (h, o) = (w.count(Material::Hydrogen), w.count(Material::Oxygen));
        assert!(h > 20 && o > 10, "both gases bubble off ({h} hydrogen, {o} oxygen)");
        let ratio = h as f32 / o as f32;
        assert!((1.4..3.0).contains(&ratio), "about two to one ({h}:{o})");
    }

    #[test]
    fn lightning_melts_sand_into_glass_where_it_strikes() {
        let mut w = World::new(160.0, 100.0);
        w.fill_rect(Vec2::new(0.0, 85.0), Vec2::new(160.0, 100.0), Material::Sand);
        run(&mut w, 30);
        w.lightning(Vec2::new(80.0, 86.0));
        assert!(!w.bolts.is_empty(), "a bolt to draw");
        assert!(w.bolts[0].pts.first().unwrap().y < 5.0, "from the top of the world");
        run(&mut w, 400);
        let glass = w.count(Material::Glass) + w.count(Material::MoltenGlass);
        assert!(glass > 3, "it fused the sand into glass ({glass})");
    }

    #[test]
    fn lightning_bends_to_metal_and_runs_into_it() {
        let mut w = World::new(160.0, 100.0);
        w.fill_rect(Vec2::new(0.0, 96.0), Vec2::new(160.0, 100.0), Material::Stone);
        w.fill_rect(Vec2::new(99.0, 60.0), Vec2::new(101.0, 96.0), Material::Steel);
        run(&mut w, 20);
        w.lightning(Vec2::new(86.0, 95.0));
        let end = *w.bolts[0].pts.last().unwrap();
        assert!((end.x - 100.0).abs() < 3.0 && end.y < 96.0, "it struck the steel rod, not the ground (at {end:?})");
        run(&mut w, 1);
        assert!((0..w.len()).any(|i| w.mat[i] == Material::Steel && w.is_live(i)), "current runs into the rod");
    }

    #[test]
    fn lightning_sets_wood_alight() {
        let mut w = World::new(160.0, 100.0);
        w.fill_rect(Vec2::new(70.0, 90.0), Vec2::new(90.0, 100.0), Material::Wood);
        let wood = w.count(Material::Wood);
        run(&mut w, 20);
        w.lightning(Vec2::new(80.0, 90.0));
        run(&mut w, 600);
        assert!(w.count(Material::Wood) < wood, "it caught fire and burnt ({} of {wood} left)", w.count(Material::Wood));
    }

    /// White light: `count` photons heading along `dir` from about `at`, every colour.
    fn white_beam(w: &mut World, at: Vec2, dir: Vec2, count: usize) {
        for k in 0..count {
            let off = dir.perp() * ((k % 5) as f32 - 2.0) * 0.15;
            w.emit_photon(at + off, dir, k as f32 / (count - 1) as f32);
        }
    }

    #[test]
    fn a_glass_prism_splits_white_light_into_a_rainbow() {
        let mut w = World::new(160.0, 100.0);
        w.params.gravity_mode = GravityMode::Off;
        w.spawn_in(&Area::Brush { c: Vec2::new(80.0, 50.0), r: 16.0, shape: crate::brush::Shape::Triangle }, Material::Glass);
        run(&mut w, 2);
        white_beam(&mut w, Vec2::new(20.0, 48.0), Vec2::X, 300);
        run(&mut w, 45);
        let out: Vec<&Photon> = w.photons.iter().filter(|p| p.pos.x > 100.0).collect();
        assert!(out.len() > 100, "the light comes through the prism ({} of 300)", out.len());
        let angle = |lo: f32, hi: f32| {
            let a: Vec<f32> = out.iter().filter(|p| (lo..hi).contains(&p.wave)).map(|p| p.dir.y.atan2(p.dir.x)).collect();
            a.iter().sum::<f32>() / a.len().max(1) as f32
        };
        let (red, violet) = (angle(0.0, 0.25), angle(0.75, 1.01));
        assert!(red.abs() > 0.1, "it is bent ({:.1} degrees)", red.to_degrees());
        assert!((violet - red).abs() > 0.035 && violet.abs() > red.abs(), "violet bends more than red: a rainbow (red {:.1}, violet {:.1} degrees)", red.to_degrees(), violet.to_degrees());
    }

    #[test]
    fn metal_reflects_light_and_stone_soaks_it_up_and_warms() {
        let mut w = World::new(160.0, 100.0);
        w.params.gravity_mode = GravityMode::Off;
        w.fill_rect(Vec2::new(100.0, 30.0), Vec2::new(104.0, 70.0), Material::Steel);
        run(&mut w, 2);
        white_beam(&mut w, Vec2::new(20.0, 50.0), Vec2::X, 100);
        run(&mut w, 45);
        assert!(w.photons.len() > 80, "the light is still about ({})", w.photons.len());
        assert!(w.photons.iter().all(|p| p.dir.x < 0.0 && p.pos.x < 100.0), "all of it bounced back off the steel");

        let mut w = World::new(160.0, 100.0);
        w.params.gravity_mode = GravityMode::Off;
        w.fill_rect(Vec2::new(100.0, 30.0), Vec2::new(104.0, 70.0), Material::Stone);
        run(&mut w, 2);
        white_beam(&mut w, Vec2::new(20.0, 50.0), Vec2::X, 100);
        run(&mut w, 45);
        assert!(w.photons.is_empty(), "the stone soaks it all up ({} left)", w.photons.len());
        let hottest = (0..w.len()).map(|i| w.temp[i]).fold(0.0f32, f32::max);
        assert!(hottest > 20.5, "and warms ({hottest:.2} C)");
    }

    #[test]
    fn a_lamp_shines_every_way_and_a_laser_one_way() {
        let mut w = World::new(160.0, 100.0);
        w.params.gravity_mode = GravityMode::Off;
        w.fill_rect(Vec2::new(78.0, 48.0), Vec2::new(82.0, 52.0), Material::Lamp);
        run(&mut w, 60);
        let ways = [Vec2::X, -Vec2::X, Vec2::Y, -Vec2::Y].map(|d| w.photons.iter().filter(|p| p.dir.dot(d) > 0.7).count());
        assert!(ways.iter().all(|&n| n > 0), "light every way ({ways:?})");

        let mut w = World::new(160.0, 100.0);
        w.params.gravity_mode = GravityMode::Off;
        w.paint_dir = Vec2::new(0.0, -1.0);
        w.spawn_in(&Area::circle(Vec2::new(80.0, 80.0), 2.0), Material::Laser);
        run(&mut w, 30);
        assert!(w.photons.len() > 10, "it shines ({})", w.photons.len());
        assert!(w.photons.iter().all(|p| p.dir.y < -0.99), "straight up, the way it was painted");
    }

    /// A wooden plank in mid air from x 40 to 80, pinned at its left end or not; the world
    /// after three seconds, and the plank's particles (by id).
    fn plank(pinned: bool) -> (World, Vec<u32>) {
        let mut w = World::new(160.0, 100.0);
        w.fill_rect(Vec2::new(40.0, 30.0), Vec2::new(80.0, 32.0), Material::Wood);
        let ids: Vec<u32> = w.ids.clone();
        if pinned {
            run(&mut w, 1);
            assert!(w.toggle_pin(Vec2::new(40.5, 31.0)), "pinned");
        }
        run(&mut w, 180);
        (w, ids)
    }

    #[test]
    fn a_pinned_plank_swings_from_its_pin_instead_of_falling() {
        let (w, ids) = plank(false);
        let ys: Vec<f32> = (0..w.len()).filter(|&i| ids.contains(&w.ids[i])).map(|i| w.pos[i].y).collect();
        assert!(ys.iter().sum::<f32>() / ys.len() as f32 > 90.0, "unpinned, it falls to the floor");

        let (w, ids) = plank(true);
        let held: Vec<Vec2> = w.pins.values().copied().collect();
        assert!(!held.is_empty());
        for (id, at) in &w.pins {
            let i = w.ids.iter().position(|x| x == id).unwrap();
            assert!(w.pos[i].distance(*at) < 0.2, "the pinned bit stays where it was pinned");
        }
        let pin = held[0];
        let far = (0..w.len()).filter(|&i| ids.contains(&w.ids[i])).max_by(|&a, &b| w.pos[a].distance(pin).total_cmp(&w.pos[b].distance(pin))).unwrap();
        let p = w.pos[far];
        assert!(p.y > pin.y + 20.0, "the far end swung down ({p:?}, pin at {pin:?})");
        assert!((p.distance(pin) - 39.5).abs() < 4.0, "and it is still a plank ({:.1} long)", p.distance(pin));
    }

    #[test]
    fn alt_clicking_a_pin_again_takes_it_out_and_water_cannot_be_pinned() {
        let mut w = World::new(160.0, 100.0);
        w.params.gravity_mode = GravityMode::Off;
        w.fill_rect(Vec2::new(40.0, 30.0), Vec2::new(80.0, 32.0), Material::Stone);
        w.fill_rect(Vec2::new(40.0, 60.0), Vec2::new(80.0, 64.0), Material::Water);
        run(&mut w, 1);
        assert!(w.toggle_pin(Vec2::new(60.0, 31.0)));
        assert!(!w.toggle_pin(Vec2::new(60.0, 31.0)), "the second click takes it out");
        assert!(w.pins.is_empty());
        assert!(!w.toggle_pin(Vec2::new(60.0, 62.0)) && w.pins.is_empty(), "water can't be pinned");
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

    #[test]
    fn dragging_carries_what_was_grabbed_and_nothing_else() {
        let mut w = World::new(100.0, 100.0);
        w.fill_rect(Vec2::new(20.0, 20.0), Vec2::new(30.0, 30.0), Material::Sand);
        w.fill_rect(Vec2::new(20.0, 80.0), Vec2::new(60.0, 100.0), Material::Sand); // a pile below
        let mean = |s: &[Vec2]| s.iter().fold(Vec2::ZERO, |a, b| a + *b) / s.len().max(1) as f32;
        let in_box = |w: &World, lo: Vec2, hi: Vec2| -> Vec<Vec2> {
            (0..w.len()).map(|i| w.pos[i]).filter(|p| p.cmpge(lo).all() && p.cmple(hi).all()).collect()
        };
        let grabbed_count = in_box(&w, Vec2::new(19.0, 19.0), Vec2::new(31.0, 31.0)).len();
        let pile_count = in_box(&w, Vec2::new(0.0, 75.0), Vec2::new(100.0, 100.0)).len();
        // Grab the floating block in the middle, hold it, then carry it 30 to the right.
        let grab = w.grab(&Area::circle(Vec2::new(25.0, 25.0), 9.0));
        assert_eq!(grab.len(), grabbed_count);
        let mut c = Vec2::new(25.0, 25.0);
        for frame in 0..90 {
            if frame >= 30 {
                c.x += 0.5;
            }
            w.hold(&grab, c, 1.0 / 60.0);
            w.step(1.0 / 60.0);
        }
        let carried = in_box(&w, c - Vec2::splat(8.0), c + Vec2::splat(8.0));
        assert_eq!(carried.len(), grabbed_count, "the grabbed block moved with the cursor");
        assert!((mean(&carried) - c).length() < 2.0, "it keeps its place on the cursor");
        // Nothing else was pulled in: the pile below is untouched by the drag.
        assert_eq!(in_box(&w, Vec2::new(0.0, 75.0), Vec2::new(100.0, 100.0)).len(), pile_count);
    }

    #[test]
    fn dragging_a_corner_of_a_solid_piece_carries_the_whole_piece() {
        let mut w = World::new(120.0, 100.0);
        w.fill_rect(Vec2::new(20.0, 70.0), Vec2::new(60.0, 90.0), Material::Ice);
        w.step(1.0 / 60.0);
        let n = w.len();
        let ice_mean = |w: &World| (0..w.len()).map(|i| w.pos[i]).fold(Vec2::ZERO, |a, b| a + b) / w.len() as f32;
        let start = ice_mean(&w);
        // Grab only a small corner, then lift and move it.
        let grab = w.grab(&Area::circle(Vec2::new(22.0, 72.0), 3.0));
        assert_eq!(grab.len(), n, "the whole ice block is grabbed");
        let mut c = Vec2::new(22.0, 72.0);
        for _ in 0..60 {
            c += Vec2::new(0.4, -0.4);
            w.hold(&grab, c, 1.0 / 60.0);
            w.step(1.0 / 60.0);
        }
        let moved = ice_mean(&w) - start;
        assert!((moved - Vec2::new(24.0, -24.0)).length() < 3.0, "the block moved with the cursor: {moved:?}");
        assert_eq!(w.ice_stats().0, 1, "and stayed in one piece");
    }

    #[test]
    fn particle_ids_survive_reordering_erasing_and_undo() {
        let mut w = World::new(60.0, 60.0);
        w.fill_rect(Vec2::new(10.0, 40.0), Vec2::new(50.0, 60.0), Material::Sand);
        let snap = w.snapshot();
        let first: Vec<u32> = w.ids.clone();
        let mut seen = first.clone();
        seen.sort_unstable();
        seen.dedup();
        assert_eq!(seen.len(), first.len(), "ids are unique");
        w.step(1.0 / 60.0);
        let mut after: Vec<u32> = w.ids.clone();
        after.sort_unstable();
        assert_eq!(after, seen, "reordering keeps every id");
        w.erase_in(&Area::circle(Vec2::new(30.0, 50.0), 5.0));
        w.add(Vec2::new(5.0, 5.0), Material::Water, Vec2::ZERO);
        assert!(!seen.contains(w.ids.last().unwrap()), "new particles get new ids");
        w.restore(&snap);
        assert_eq!(w.ids, first);
    }

    /// A stone block on the floor, under water that is either still or pouring onto it.
    fn erosion_run(stream: bool, frames: usize) -> (World, usize, usize) {
        let mut w = World::new(80.0, 80.0);
        w.fill_rect(Vec2::new(30.0, 60.0), Vec2::new(50.0, 80.0), Material::Stone);
        if !stream {
            // Water all round the block (not overlapping it).
            w.fill_rect(Vec2::new(0.0, 50.0), Vec2::new(29.0, 80.0), Material::Water);
            w.fill_rect(Vec2::new(51.0, 50.0), Vec2::new(80.0, 80.0), Material::Water);
            w.fill_rect(Vec2::new(30.0, 50.0), Vec2::new(50.0, 59.0), Material::Water);
        }
        let bonds0 = w.bonds.len();
        for frame in 0..frames {
            if stream && frame % 2 == 0 {
                // A jet falling onto the block; water reaching the floor beside it is drained.
                for k in 0..6 {
                    w.add(Vec2::new(38.0 + k as f32, 20.0), Material::Water, Vec2::new(0.0, 150.0));
                }
                w.erase_in(&Area::Rect { a: Vec2::new(0.0, 76.0), b: Vec2::new(29.0, 80.0) });
                w.erase_in(&Area::Rect { a: Vec2::new(51.0, 76.0), b: Vec2::new(80.0, 80.0) });
            }
            w.step(1.0 / 60.0);
        }
        (w, bonds0, frames)
    }

    #[test]
    fn still_water_does_not_erode_stone() {
        let (w, bonds0, _) = erosion_run(false, 300);
        assert_eq!(w.bonds.len(), bonds0, "no stone broke off");
        assert_eq!(w.count(Material::Sand), 0);
    }

    #[test]
    fn flowing_water_erodes_stone_into_rubble_and_sand() {
        let (w, bonds0, _) = erosion_run(true, 900);
        assert!(w.bonds.len() < bonds0, "stone broke off the block ({} -> {})", bonds0, w.bonds.len());
        assert!(w.count(Material::Sand) > 0, "worn rubble became sand");
    }

    fn run(w: &mut World, frames: usize) {
        for _ in 0..frames {
            w.step(1.0 / 60.0);
        }
    }

    /// Oil, either spread out as a mist of droplets through the air or lying in a pool, lit at
    /// its left edge (its leftmost oil heated as by a spark): how much of it is left after
    /// `frames`, and the highest air pressure seen meanwhile.
    fn lit_oil(mist: bool, frames: usize) -> (f32, f32) {
        let mut w = World::new(160.0, 100.0);
        let first = w.len();
        if mist {
            // Droplets three units apart, floating (no gravity), a cloud 60 by 24.
            w.params.gravity_mode = GravityMode::Off;
            for gx in 0..20 {
                for gy in 0..8 {
                    w.add(Vec2::new(50.0 + 3.0 * gx as f32, 40.0 + 3.0 * gy as f32), Material::Oil, Vec2::ZERO);
                }
            }
        } else {
            w.fill_rect(Vec2::new(50.0, 96.0), Vec2::new(110.0, 100.0), Material::Oil);
        }
        let n = w.count(Material::Oil) as f32;
        for i in first..w.len() {
            if w.pos[i].x < 53.0 {
                w.temp[i] = 400.0;
            }
        }
        let mut peak = 0.0f32;
        for _ in 0..frames {
            w.step(1.0 / 60.0);
            for x in (40..120).step_by(4) {
                for y in (30..100).step_by(4) {
                    peak = peak.max(w.air.pressure_at(Vec2::new(x as f32, y as f32)));
                }
            }
        }
        (w.count(Material::Oil) as f32 / n, peak)
    }

    /// A blob of `m` held under the temperature tool set to `target` for `seconds`.
    fn held_under(m: Material, target: f32, seconds: f32) -> World {
        let mut w = World::new(120.0, 100.0);
        w.fill_rect(Vec2::new(50.0, 80.0), Vec2::new(70.0, 100.0), m);
        let area = Area::Rect { a: Vec2::new(40.0, 70.0), b: Vec2::new(80.0, 100.0) };
        let dt = 1.0 / 60.0;
        for _ in 0..(seconds / dt) as usize {
            w.temper_in(&area, target, dt);
            w.step(dt);
        }
        w
    }

    #[test]
    fn the_temperature_tool_reaches_a_stars_heat_in_seconds() {
        let w = held_under(Material::Stone, HOTTEST, 10.0);
        let hottest = w.temp.iter().cloned().fold(f32::MIN, f32::max);
        eprintln!("held under the heat for 10 s: {hottest:.0} C");
        assert!(hottest > 1.0e6, "star hot ({hottest:.0} C)");
        assert!(hottest <= HOTTEST, "but no hotter than the hottest ({hottest:.0} C)");
        assert!(w.pos.iter().all(|p| p.is_finite()) && w.temp.iter().all(|t| t.is_finite()), "and the world holds together");
        // A tap only warms it.
        let mut tap = World::new(120.0, 100.0);
        tap.fill_rect(Vec2::new(50.0, 80.0), Vec2::new(70.0, 100.0), Material::Stone);
        tap.temper_in(&Area::Rect { a: Vec2::new(40.0, 70.0), b: Vec2::new(80.0, 100.0) }, 1000.0, 1.0 / 60.0);
        assert!(tap.temp.iter().all(|&t| t < 60.0), "a tap at 1000 C warms it a little");
    }

    #[test]
    fn freezing_gets_down_to_absolute_zero_and_no_further() {
        let w = held_under(Material::Water, ABSOLUTE_ZERO, 10.0);
        let coldest = w.temp.iter().cloned().fold(f32::MAX, f32::min);
        eprintln!("held under the freeze for 10 s: {coldest:.2} C");
        assert!(coldest < ABSOLUTE_ZERO + 1.0, "next to absolute zero ({coldest:.2} C)");
        assert!(coldest >= ABSOLUTE_ZERO, "never below it ({coldest:.2} C)");
        assert!(w.count(Material::Ice) > 0, "frozen solid");
    }

    #[test]
    fn the_gauge_spans_absolute_zero_to_a_stars_heat() {
        assert!((gauge_temperature(0.0) - ABSOLUTE_ZERO).abs() < 1e-3);
        assert!((gauge_temperature(0.5) - AMBIENT_TEMP).abs() < 1e-3);
        assert!((gauge_temperature(1.0) - HOTTEST).abs() / HOTTEST < 1e-4);
        for s in [0.1, 0.3, 0.6, 0.8, 0.95] {
            assert!((gauge_place(gauge_temperature(s)) - s).abs() < 1e-4, "round trip at {s}");
        }
    }

    #[test]
    fn the_environment_sets_what_things_start_at_and_drift_to() {
        let mut w = World::new(120.0, 100.0);
        w.params.ambient = -40.0;
        w.fill_rect(Vec2::new(10.0, 90.0), Vec2::new(20.0, 100.0), Material::Sand);
        w.fill_rect(Vec2::new(30.0, 90.0), Vec2::new(40.0, 100.0), Material::Lava);
        let sand = |w: &World| (0..w.len()).filter(|&i| w.mat[i] == Material::Sand).map(|i| w.temp[i]).sum::<f32>() / w.count(Material::Sand) as f32;
        assert!((sand(&w) + 40.0).abs() < 0.01, "painted sand starts at the environment's -40 ({:.1})", sand(&w));
        assert!(w.temp.iter().any(|&t| t > 1000.0), "lava keeps its own heat");
        // A hot stone block cools further in a freezing world than in a mild one.
        let cooled = |ambient: f32| {
            let mut w = World::new(120.0, 100.0);
            w.params.ambient = ambient;
            w.fill_rect(Vec2::new(50.0, 90.0), Vec2::new(60.0, 100.0), Material::Stone);
            for t in w.temp.iter_mut() {
                *t = 200.0;
            }
            for _ in 0..1200 {
                w.step(1.0 / 60.0);
            }
            w.temp.iter().sum::<f32>() / w.len() as f32
        };
        let (mild, freezing) = (cooled(20.0), cooled(-40.0));
        eprintln!("a 200 C stone block after 20 s: {mild:.1} C in a 20 C world, {freezing:.1} C in a -40 C one");
        assert!(freezing < mild - 20.0, "it cools further towards the colder air ({mild:.1} vs {freezing:.1})");
    }

    #[test]
    fn things_heated_past_ionising_turn_to_plasma_and_back_when_they_cool() {
        let mut w = World::new(120.0, 100.0);
        w.params.gravity_mode = GravityMode::Off;
        w.fill_rect(Vec2::new(50.0, 40.0), Vec2::new(58.0, 48.0), Material::Copper);
        w.fill_rect(Vec2::new(0.0, 96.0), Vec2::new(120.0, 100.0), Material::Wall);
        let copper = w.count(Material::Copper);
        let walls = w.count(Material::Wall);
        for i in 0..w.len() {
            if w.mat[i] == Material::Copper {
                w.temp[i] = 30_000.0;
            }
        }
        w.step(1.0 / 60.0);
        w.step(1.0 / 60.0);
        assert!(w.count(Material::Plasma) > copper / 2, "copper heated to 30,000 C ionises ({} of {copper})", w.count(Material::Plasma));
        // Left to cool, it is copper again (molten at first, as copper that hot would be).
        for _ in 0..600 {
            w.step(1.0 / 60.0);
        }
        let back = w.count(Material::Copper) + w.count(Material::MoltenCopper) + w.count(Material::CopperVapour);
        eprintln!("copper: {copper}, plasma after 10 s {}, copper again {back}", w.count(Material::Plasma));
        assert_eq!(w.count(Material::Plasma), 0, "all of it recombines as it cools");
        assert!(back * 10 >= copper * 9, "back into copper ({back} of {copper})");
        // Walls don't ionise, however hot.
        for i in 0..w.len() {
            if w.mat[i] == Material::Wall {
                w.temp[i] = 100_000.0;
            }
        }
        w.step(1.0 / 60.0);
        assert_eq!(w.count(Material::Wall), walls, "walls stay walls");
    }

    #[test]
    fn painted_plasma_rises_glowing_and_cools_into_smoke() {
        let mut w = World::new(120.0, 120.0);
        w.spawn_circle(Vec2::new(60.0, 100.0), 6.0, Material::Plasma);
        let n = w.count(Material::Plasma);
        assert!(n > 20 && w.temp.iter().all(|&t| t > 10_000.0), "painted at a plasma's heat");
        let y0 = mean_y_of(&w, Material::Plasma);
        for _ in 0..30 {
            w.step(1.0 / 60.0);
        }
        assert!(mean_y_of(&w, Material::Plasma) < y0 - 3.0, "it rises");
        for _ in 0..300 {
            w.step(1.0 / 60.0);
        }
        eprintln!("painted plasma: {n}, after 5.5 s {} plasma, {} smoke", w.count(Material::Plasma), w.count(Material::Smoke));
        assert!(w.count(Material::Plasma) < n / 4, "within seconds most has cooled ({} left)", w.count(Material::Plasma));
    }

    #[test]
    fn the_instant_temperature_tool_sets_what_it_is_on_at_once() {
        let mut w = World::new(160.0, 100.0);
        w.spawn_circle(Vec2::new(40.0, 40.0), 6.0, Material::Stone);
        w.spawn_circle(Vec2::new(100.0, 40.0), 6.0, Material::Stone);
        w.set_temperature_in(&Area::circle(Vec2::new(40.0, 40.0), 8.0), 2500.0);
        for i in 0..w.len() {
            let near = w.pos[i].distance(Vec2::new(40.0, 40.0)) < 7.0;
            if near {
                assert_eq!(w.temp[i], 2500.0, "under the tool: there at once");
            } else {
                assert!((w.temp[i] - 20.0).abs() < 1.0, "elsewhere: untouched ({})", w.temp[i]);
            }
        }
        w.set_temperature_in(&Area::circle(Vec2::new(40.0, 40.0), 8.0), -1000.0);
        assert!(w.temp.iter().all(|&t| t >= ABSOLUTE_ZERO), "never below absolute zero");
    }

    #[test]
    fn painting_after_fire_burns_out_in_an_empty_world_does_not_crash() {
        // Fire on its own burns out during a step; painting afterwards must not look up the
        // particles that went.
        let mut w = World::new(160.0, 100.0);
        w.spawn_circle(Vec2::new(80.0, 60.0), 5.0, Material::Fire);
        assert!(w.len() > 0);
        for _ in 0..600 {
            w.step(1.0 / 60.0);
            w.spawn_circle(Vec2::new(40.0, 50.0), 1.0, Material::Fire);
            w.spawn_circle(Vec2::new(120.0, 50.0), 2.0, Material::Sand);
            w.erase_circle(Vec2::new(120.0, 50.0), 3.0);
        }
    }

    #[test]
    fn a_world_at_a_stars_heat_stays_sound() {
        let mut w = World::new(160.0, 100.0);
        w.fill_rect(Vec2::new(40.0, 60.0), Vec2::new(60.0, 100.0), Material::Sand);
        w.fill_rect(Vec2::new(80.0, 70.0), Vec2::new(120.0, 100.0), Material::Water);
        w.fill_rect(Vec2::new(130.0, 80.0), Vec2::new(150.0, 100.0), Material::Steel);
        for t in w.temp.iter_mut() {
            *t = HOTTEST;
        }
        for _ in 0..300 {
            w.step(1.0 / 60.0);
        }
        assert!(w.pos.iter().all(|p| p.is_finite()) && w.vel.iter().all(|v| v.is_finite()), "nothing flies off to infinity");
        assert!(w.temp.iter().all(|&t| t.is_finite() && (ABSOLUTE_ZERO..=HOTTEST).contains(&t)), "and every heat stays in range");
    }

    #[test]
    fn oil_mist_goes_up_in_a_flash_where_a_pool_burns_slowly() {
        let (mist_left, mist_peak) = lit_oil(true, 40);
        let (pool_left, pool_peak) = lit_oil(false, 40);
        eprintln!("oil after 2/3 s: mist {:.0}% left (peak pressure {mist_peak:.0}), pool {:.0}% left (peak {pool_peak:.0})", mist_left * 100.0, pool_left * 100.0);
        assert!(mist_left < 0.2, "the mist burns through at once ({:.0}% left)", mist_left * 100.0);
        assert!(pool_left > 0.8, "a pool burns slowly ({:.0}% left)", pool_left * 100.0);
        assert!(mist_peak > 3.0 * pool_peak.max(100.0), "the mist goes off with a bang ({mist_peak:.0} vs {pool_peak:.0})");
    }

    #[test]
    fn wood_and_oil_burn_fire_and_smoke_fade() {
        let burn = |m: Material| m.props().burn.expect("flammable");
        assert!(burn(Material::Oil).ignite < burn(Material::Wood).ignite, "oil catches more easily than wood");
        assert_eq!(burn(Material::Wood).into, Some(Material::Ash));
        assert_eq!(burn(Material::Oil).into, None, "oil burns away");
        assert!(Material::Fire.is_gas() && Material::Smoke.is_gas());
        assert!(Material::Fire.props().fades.is_some(), "sparks die out");
        assert!(Material::Smoke.props().fades.is_some());
        assert!(Material::Wood.is_bondable() && Material::Oil.is_fluid());
        assert!(Material::Wood.props().inv_mass > 1.0 && Material::Oil.props().inv_mass > 1.0, "both float on water");
    }

    #[test]
    fn a_lit_wooden_block_burns_down_to_ash_making_flames_and_smoke() {
        let mut w = World::new(80.0, 80.0);
        w.fill_rect(Vec2::new(30.0, 60.0), Vec2::new(50.0, 80.0), Material::Wood);
        let wood0 = w.count(Material::Wood);
        w.heat_in(&Area::Rect { a: Vec2::new(30.0, 58.0), b: Vec2::new(50.0, 62.0) }, 600.0);
        let mut saw_fire = false;
        for _ in 0..40 {
            run(&mut w, 30);
            saw_fire |= w.flame.flame.iter().any(|&f| f > 0.5);
        }
        assert!(saw_fire, "burning wood makes flames in the air");
        assert!((w.count(Material::Wood) as f32) < wood0 as f32 * 0.67, "a good part of the wood burnt ({} of {wood0} left)", w.count(Material::Wood));
        assert!(w.count(Material::Ash) > 0, "it left ash");
    }

    #[test]
    fn burnt_wood_leaves_only_a_little_ash() {
        let mut w = World::new(80.0, 80.0);
        w.fill_rect(Vec2::new(30.0, 60.0), Vec2::new(50.0, 80.0), Material::Wood);
        let wood0 = w.count(Material::Wood);
        w.heat_in(&Area::Rect { a: Vec2::new(30.0, 58.0), b: Vec2::new(50.0, 62.0) }, 600.0);
        run(&mut w, 1500);
        let burnt = wood0 - w.count(Material::Wood);
        let ash = w.count(Material::Ash);
        assert!(burnt > wood0 / 3, "a good part of it burnt ({burnt} of {wood0})");
        assert!(ash > 0, "some ash is left");
        assert!((ash as f32) < burnt as f32 * 0.25, "most of what burnt is gone, not ash ({ash} ash from {burnt} burnt)");
    }

    #[test]
    fn flames_licking_a_plank_set_it_alight() {
        let mut w = World::new(160.0, 100.0);
        w.fill_rect(Vec2::new(30.0, 74.0), Vec2::new(34.0, 100.0), Material::Wall);
        w.fill_rect(Vec2::new(126.0, 74.0), Vec2::new(130.0, 100.0), Material::Wall);
        w.fill_rect(Vec2::new(30.0, 70.0), Vec2::new(130.0, 74.0), Material::Wood);
        w.fill_rect(Vec2::new(40.0, 96.0), Vec2::new(120.0, 100.0), Material::Oil);
        let plank: Vec<u32> = (0..w.len()).filter(|&i| w.mat[i] == Material::Wood).map(|i| w.ids[i]).collect();
        w.heat_in(&Area::Rect { a: Vec2::new(40.0, 94.0), b: Vec2::new(120.0, 100.0) }, 400.0);
        // (Wood in flames catches within a few seconds.)
        let mut hottest = 0.0f32;
        for _ in 0..300 {
            run(&mut w, 1);
            for i in 0..w.len() {
                // (Its underside, over the flames.)
                if w.mat[i] == Material::Wood && plank.contains(&w.ids[i]) && w.pos[i].y > 72.5 && (50.0..110.0).contains(&w.pos[i].x) {
                    hottest = hottest.max(w.temp[i]);
                }
            }
        }
        assert!(hottest > Material::Wood.props().burn.unwrap().ignite, "the flames set the plank alight (hottest {hottest:.0} C)");
    }

    #[test]
    fn water_puts_a_fire_out() {
        let mut w = World::new(80.0, 80.0);
        w.fill_rect(Vec2::new(30.0, 60.0), Vec2::new(50.0, 80.0), Material::Wood);
        w.heat_in(&Area::Rect { a: Vec2::new(30.0, 58.0), b: Vec2::new(50.0, 62.0) }, 600.0);
        run(&mut w, 30);
        // Douse it: pour water over it for three seconds so it runs over every surface
        // (draining what reaches the floor, so the light wood isn't floated off).
        let wood = w.count(Material::Wood);
        for frame in 0..180 {
            if frame % 3 == 0 {
                for k in 0..26 {
                    w.add(Vec2::new(27.0 + k as f32, 40.0), Material::Water, Vec2::new(0.0, 60.0));
                }
            }
            w.erase_in(&Area::Rect { a: Vec2::new(0.0, 77.0), b: Vec2::new(26.0, 80.0) });
            w.erase_in(&Area::Rect { a: Vec2::new(54.0, 77.0), b: Vec2::new(80.0, 80.0) });
            w.step(1.0 / 60.0);
        }
        let doused = w.count(Material::Wood);
        run(&mut w, 300);
        // Out: the wood stops burning away and the flames are gone, bar the odd ember (the
        // inside of the block stays hot for a while; wood conducts heat poorly).
        assert!(w.count(Material::Wood) as f32 >= doused as f32 * 0.9, "wood kept burning ({doused} -> {})", w.count(Material::Wood));
        assert!(w.count(Material::Fire) <= 5, "flames are out ({} left)", w.count(Material::Fire));
        assert!(doused as f32 > wood as f32 * 0.85, "it went out quickly ({wood} -> {doused})");
        assert!(w.count(Material::Wood) as f32 > wood as f32 * 0.9, "the fire went out ({wood} -> {})", w.count(Material::Wood));
    }

    #[test]
    fn smoke_thins_out_and_is_gone() {
        let mut w = World::new(60.0, 60.0);
        w.fill_rect(Vec2::new(20.0, 30.0), Vec2::new(40.0, 40.0), Material::Smoke);
        assert!(w.count(Material::Smoke) > 0);
        run(&mut w, 900);
        assert_eq!(w.count(Material::Smoke), 0);
    }

    #[test]
    fn an_oil_slick_on_water_burns_away() {
        let mut w = World::new(100.0, 80.0);
        w.fill_rect(Vec2::new(0.0, 50.0), Vec2::new(100.0, 80.0), Material::Water);
        w.fill_rect(Vec2::new(20.0, 44.0), Vec2::new(80.0, 49.0), Material::Oil);
        run(&mut w, 120);
        let oil = w.count(Material::Oil);
        let water_y = (0..w.len()).filter(|&i| w.mat[i] == Material::Water).map(|i| w.pos[i].y).fold(f32::MAX, f32::min);
        let oil_y = (0..w.len()).filter(|&i| w.mat[i] == Material::Oil).map(|i| w.pos[i].y).sum::<f32>() / oil.max(1) as f32;
        assert!(oil_y < water_y + 3.0, "oil floats on the water ({oil_y} vs surface {water_y})");
        // Hold a torch to the oil for half a second (the cold water under
        // it soaks up a one-off dose of heat; and heating the water to 400 C too would flash it
        // into steam, a steam explosion that throws the oil off the pond).
        let oil_ys: Vec<f32> = (0..w.len()).filter(|&i| w.mat[i] == Material::Oil && (40.0..50.0).contains(&w.pos[i].x)).map(|i| w.pos[i].y).collect();
        let (top, bottom) = (oil_ys.iter().cloned().fold(f32::MAX, f32::min), oil_ys.iter().cloned().fold(0.0, f32::max));
        for _ in 0..30 {
            w.heat_in(&Area::Rect { a: Vec2::new(40.0, top - 1.0), b: Vec2::new(50.0, bottom) }, 40.0);
            w.step(1.0 / 60.0);
        }
        run(&mut w, 870);
        // (Not all of it: the water boiling under the fire throws some of the oil about, as a
        // burning slick on water does.)
        assert!(w.count(Material::Oil) < oil / 2, "the slick burnt ({oil} -> {})", w.count(Material::Oil));
    }

    #[test]
    fn lots_of_fire_over_water_never_makes_a_nan() {
        let mut w = World::new(80.0, 80.0);
        w.fill_rect(Vec2::new(0.0, 50.0), Vec2::new(80.0, 80.0), Material::Water);
        w.fill_rect(Vec2::new(10.0, 30.0), Vec2::new(70.0, 49.0), Material::Fire);
        for frame in 0..240 {
            if frame % 10 == 0 {
                w.fill_rect(Vec2::new(10.0, 40.0), Vec2::new(70.0, 49.0), Material::Fire);
            }
            w.step(1.0 / 60.0);
            let bad = (0..w.len()).find(|&i| !w.temp[i].is_finite() || !w.pos[i].is_finite());
            assert!(bad.is_none(), "frame {frame}: particle {bad:?} went non-finite");
        }
    }

    #[test]
    fn wood_has_a_grain_strong_along_it_and_weak_across() {
        let mut w = World::new(100.0, 60.0);
        w.fill_rect(Vec2::new(10.0, 30.0), Vec2::new(70.0, 36.0), Material::Wood);
        let (mut along, mut across) = (Vec::new(), Vec::new());
        for b in &w.bonds {
            let d = (w.pos[b.b as usize] - w.pos[b.a as usize]).normalize();
            if b.along {
                along.push((d.x.abs(), b.strength));
            } else {
                across.push(b.strength);
            }
        }
        assert!(!along.is_empty() && !across.is_empty());
        assert!(along.iter().all(|&(dx, _)| dx > 0.8), "fibres run along the plank");
        let mean = |v: &[f32]| v.iter().sum::<f32>() / v.len() as f32;
        let a = mean(&along.iter().map(|x| x.1).collect::<Vec<_>>());
        assert!(a > 4.0 * mean(&across), "much stronger along the grain ({a} vs {})", mean(&across));
        // Stone has no grain.
        let mut s = World::new(100.0, 60.0);
        s.fill_rect(Vec2::new(10.0, 30.0), Vec2::new(70.0, 36.0), Material::Stone);
        assert!(s.bonds.iter().all(|b| !b.along));
    }

    /// Drop planks of `m` onto the ridge from a few heights, and return how many bonds broke
    /// and what share of them lay along the plank (horizontal). A plank snapping straight across
    /// breaks mostly bonds along it; splitting lengthwise (along the grain) breaks only the
    /// slanted bonds between rows. One drop is chaotic (rounding alone can change the pieces),
    /// so this sums over several.
    fn broken_bonds_along(m: Material) -> (usize, f32) {
        let (mut broken, mut along) = (0, 0);
        for top in [6.0, 8.0, 10.0, 12.0, 14.0] {
            let mut w = World::new(160.0, 100.0);
            w.add_segment(Vec2::new(80.0, 80.0), Vec2::new(80.0, 100.0), 4.0, Material::Wall);
            w.fill_rect(Vec2::new(20.0, top), Vec2::new(140.0, top + 8.0), m);
            let key = |w: &World, a: u32, b: u32| {
                let (x, y) = (w.ids[a as usize], w.ids[b as usize]);
                (x.min(y), x.max(y))
            };
            let start: Vec<((u32, u32), bool)> = w
                .bonds
                .iter()
                .map(|b| (key(&w, b.a, b.b), (w.pos[b.b as usize] - w.pos[b.a as usize]).normalize().x.abs() > 0.8))
                .collect();
            run(&mut w, 240);
            let now: std::collections::HashSet<(u32, u32)> = w.bonds.iter().map(|b| key(&w, b.a, b.b)).collect();
            for (k, horizontal) in start {
                if !now.contains(&k) {
                    broken += 1;
                    along += horizontal as usize;
                }
            }
        }
        (broken, along as f32 / broken.max(1) as f32)
    }

    #[test]
    fn wood_splits_along_its_grain_where_stone_breaks_any_way() {
        let (wn, wood) = broken_bonds_along(Material::Wood);
        let (sn, stone) = broken_bonds_along(Material::Stone);
        eprintln!("wood: {wn} broken, {:.0}% along; stone: {sn} broken, {:.0}% along", wood * 100.0, stone * 100.0);
        assert!(wn > 200, "the wooden planks broke ({wn} bonds)");
        assert!(wood < stone * 0.6, "wood's cracks run along its fibres ({wood:.2} vs stone {stone:.2})");
    }

    fn mean_x(w: &World, m: Material) -> f32 {
        let xs: Vec<f32> = (0..w.len()).filter(|&i| w.mat[i] == m).map(|i| w.pos[i].x).collect();
        xs.iter().sum::<f32>() / xs.len().max(1) as f32
    }

    #[test]
    fn wind_carries_smoke_and_ash_but_not_stone() {
        let mut w = World::new(200.0, 80.0);
        // (Low down: smoke rises, and it should still be in the wind when it starts.)
        w.fill_rect(Vec2::new(20.0, 58.0), Vec2::new(35.0, 68.0), Material::Smoke);
        // Stone upwind of the ash, so the blown ash has open floor ahead of it.
        w.fill_rect(Vec2::new(25.0, 70.0), Vec2::new(37.0, 80.0), Material::Stone);
        w.fill_rect(Vec2::new(55.0, 77.0), Vec2::new(85.0, 80.0), Material::Ash);
        run(&mut w, 60);
        let (smoke0, ash0, stone0) = (mean_x(&w, Material::Smoke), mean_x(&w, Material::Ash), mean_x(&w, Material::Stone));
        for _ in 0..60 {
            w.air.blow(Vec2::new(60.0, 50.0), 45.0, Vec2::new(120.0, 0.0));
            w.step(1.0 / 60.0);
        }
        let (smoke, ash, stone) = (mean_x(&w, Material::Smoke) - smoke0, mean_x(&w, Material::Ash) - ash0, mean_x(&w, Material::Stone) - stone0);
        eprintln!("drift: smoke {smoke:.1}, ash {ash:.1}, stone {stone:.2}");
        assert!(smoke > 25.0, "smoke goes with the wind ({smoke})");
        assert!(ash > 3.0, "ash is blown along ({ash})");
        assert!(stone.abs() < 0.5, "a stone block stays put ({stone})");
    }

    #[test]
    fn a_resting_sand_pile_stays_put_with_the_air_on() {
        let mut w = World::new(100.0, 60.0);
        w.fill_rect(Vec2::new(30.0, 40.0), Vec2::new(70.0, 60.0), Material::Sand);
        run(&mut w, 300);
        let before = w.pos.clone();
        let ids = w.ids.clone();
        run(&mut w, 300);
        let at: std::collections::HashMap<u32, Vec2> = ids.iter().copied().zip(before).collect();
        let moved = (0..w.len()).map(|i| (w.pos[i] - at[&w.ids[i]]).length()).fold(0.0, f32::max);
        assert!(moved < 0.5, "the pile is still ({moved})");
        let wind = w.air.vx.iter().chain(&w.air.vy).map(|v| v.abs()).fold(0.0, f32::max);
        assert!(wind < 1.0, "and so is the air ({wind})");
    }

    #[test]
    fn a_falling_block_pushes_the_air_ahead_of_it() {
        let mut w = World::new(160.0, 100.0);
        w.fill_rect(Vec2::new(70.0, 10.0), Vec2::new(90.0, 30.0), Material::Stone);
        run(&mut w, 20);
        let below = w.air.velocity_at(Vec2::new(80.0, 55.0));
        let aside = w.air.velocity_at(Vec2::new(20.0, 55.0));
        eprintln!("air below the block {below:?}, off to the side {aside:?}");
        assert!(below.y > 10.0, "the air ahead is pushed down ({below})");
        assert!(aside.length() < below.y * 0.3, "far less off to the side ({aside})");
        // And it comes to rest once the block has landed.
        run(&mut w, 600);
        let left = w.air.vx.iter().chain(&w.air.vy).map(|v| v.abs()).fold(0.0, f32::max);
        assert!(left < 2.0, "the air settles ({left})");
    }

    /// Burn a pool of oil for a while, with an optional sideways wind blown over it each
    /// frame; returns the flame-weighted mean x of the flame field and the strongest updraft
    /// in the column above the fire (most negative vertical air speed; y is down).
    fn oil_fire(wind: f32) -> (f32, f32) {
        let mut w = World::new(160.0, 100.0);
        w.add_segment(Vec2::new(60.0, 90.0), Vec2::new(100.0, 90.0), 2.0, Material::Wall);
        w.fill_rect(Vec2::new(62.0, 85.0), Vec2::new(98.0, 88.0), Material::Oil);
        w.heat_in(&Area::Rect { a: Vec2::new(60.0, 80.0), b: Vec2::new(100.0, 90.0) }, 400.0);
        for _ in 0..90 {
            if wind != 0.0 {
                w.air.blow(Vec2::new(80.0, 60.0), 40.0, Vec2::new(wind, 0.0));
            }
            w.step(1.0 / 60.0);
        }
        let f = &w.flame;
        let (mut sx, mut sw) = (0.0, 0.0);
        for y in 0..f.ny {
            for x in 0..f.nx {
                let v = f.flame[y * f.nx + x];
                sx += v * (x as f32 + 0.5) * f.cell;
                sw += v;
            }
        }
        let up = (40..84).step_by(2).map(|y| w.air.velocity_at(Vec2::new(80.0, y as f32)).y).fold(0.0, f32::min);
        (sx / sw.max(1e-6), up)
    }

    #[test]
    fn a_fire_draws_air_up_and_wind_bends_its_flames() {
        let (calm_x, up) = oil_fire(0.0);
        let (windy_x, _) = oil_fire(60.0);
        eprintln!("flames at x {calm_x:.1} calm, {windy_x:.1} in the wind; updraft {up:.1}");
        assert!(up < -8.0, "hot air rises over the fire ({up})");
        assert!(windy_x > calm_x + 3.0, "the wind bends the flames ({calm_x} -> {windy_x})");
    }

    /// A sealed glass box standing on the floor with a block of `m` inside (Pump, Vacuum, or
    /// Wall for none). Returns the glass's bonds, its mean distance from the box's middle and
    /// the roof's mean height (y, down), before and after.
    fn pumped_glass_box(m: Material, frames: usize) -> ([f32; 3], [f32; 3]) {
        let mut w = World::new(160.0, 100.0);
        let (x0, x1, y0, y1) = (68.0, 92.0, 74.0, 100.0);
        // (A thick roof: thin glass can't span even this much under its own weight.)
        w.fill_rect(Vec2::new(x0, y0), Vec2::new(x1, y0 + 6.0), Material::Glass);
        w.fill_rect(Vec2::new(x0, y0 + 6.0), Vec2::new(x0 + 4.0, y1), Material::Glass);
        w.fill_rect(Vec2::new(x1 - 4.0, y0 + 6.0), Vec2::new(x1, y1), Material::Glass);
        w.fill_rect(Vec2::new(78.0, 84.0), Vec2::new(82.0, 88.0), m);
        let mid = Vec2::new(80.0, 85.0);
        let roof: Vec<u32> = (0..w.len()).filter(|&i| w.mat[i] == Material::Glass && w.pos[i].y < y0 + 6.0).map(|i| w.ids[i]).collect();
        let state = |w: &World| {
            let g: Vec<usize> = (0..w.len()).filter(|&i| w.mat[i] == Material::Glass).collect();
            let d = g.iter().map(|&i| w.pos[i].distance(mid)).sum::<f32>() / g.len().max(1) as f32;
            let r: Vec<f32> = g.iter().filter(|&&i| roof.contains(&w.ids[i])).map(|&i| w.pos[i].y).collect();
            [w.bonds.len() as f32, d, r.iter().sum::<f32>() / r.len().max(1) as f32]
        };
        run(&mut w, 30);
        let before = state(&w);
        run(&mut w, frames);
        (before, state(&w))
    }

    #[test]
    fn a_sealed_glass_box_stands_on_its_own() {
        let (a, b) = pumped_glass_box(Material::Wall, 300);
        eprintln!("plain box: bonds {} -> {}, roof at {:.1} -> {:.1}", a[0], b[0], a[2], b[2]);
        assert!(b[0] > a[0] * 0.95, "it holds ({} -> {} bonds)", a[0], b[0]);
        assert!((b[2] - a[2]).abs() < 3.0, "the roof stays up (it only settles)");
    }

    #[test]
    fn a_pump_sealed_in_a_glass_box_bursts_it() {
        let (a, b) = pumped_glass_box(Material::Pump, 300);
        eprintln!("pump: bonds {} -> {}, glass {:.1} -> {:.1} from the middle", a[0], b[0], a[1], b[1]);
        assert!(b[0] < a[0] * 0.75, "the box cracked ({} -> {} bonds)", a[0], b[0]);
        assert!(b[1] > a[1] + 3.0, "and burst outward ({} -> {})", a[1], b[1]);
    }

    #[test]
    fn a_vacuum_sealed_in_a_glass_box_crushes_it() {
        let (a, b) = pumped_glass_box(Material::Vacuum, 300);
        eprintln!("vacuum: bonds {} -> {}, roof at {:.1} -> {:.1}", a[0], b[0], a[2], b[2]);
        assert!(b[0] < a[0] * 0.75, "the box cracked ({} -> {} bonds)", a[0], b[0]);
        assert!(b[2] > a[2] + 5.0, "and the roof caved in ({} -> {})", a[2], b[2]);
    }

    #[test]
    fn gunpowder_burns_through_from_where_it_is_lit_and_throws_sand() {
        let mut w = World::new(160.0, 100.0);
        w.fill_rect(Vec2::new(50.0, 92.0), Vec2::new(110.0, 100.0), Material::Gunpowder);
        w.fill_rect(Vec2::new(70.0, 86.0), Vec2::new(90.0, 92.0), Material::Sand);
        run(&mut w, 30);
        let powder = w.count(Material::Gunpowder);
        w.heat_in(&Area::Rect { a: Vec2::new(48.0, 90.0), b: Vec2::new(53.0, 100.0) }, 400.0);
        run(&mut w, 15);
        let early = w.count(Material::Gunpowder);
        let mut fastest = 0.0f32;
        for _ in 0..120 {
            w.step(1.0 / 60.0);
            fastest = fastest.max((0..w.len()).filter(|&i| w.mat[i] == Material::Sand).map(|i| -w.vel[i].y).fold(0.0, f32::max));
        }
        let left = w.count(Material::Gunpowder);
        eprintln!("gunpowder {powder} -> {early} after 0.25 s -> {left}; sand thrown up at {fastest:.0}");
        assert!(early > powder / 3, "it burns as a front, not all at once ({powder} -> {early})");
        assert!(left < powder / 10, "it all burns ({powder} -> {left})");
        assert!(fastest > 40.0, "and throws the sand on it ({fastest})");
    }

    #[test]
    fn tnt_detonates_at_once_throws_a_stone_wall_and_sets_off_tnt_nearby() {
        let mut w = World::new(200.0, 100.0);
        w.fill_rect(Vec2::new(60.0, 88.0), Vec2::new(70.0, 100.0), Material::Tnt);
        // A thin stone wall beside it.
        w.fill_rect(Vec2::new(76.0, 66.0), Vec2::new(80.0, 100.0), Material::Stone);
        w.fill_rect(Vec2::new(40.0, 92.0), Vec2::new(46.0, 100.0), Material::Tnt);
        run(&mut w, 30);
        let stone_x = |w: &World| {
            let xs: Vec<f32> = (0..w.len()).filter(|&i| w.mat[i] == Material::Stone).map(|i| w.pos[i].x).collect();
            xs.iter().sum::<f32>() / xs.len() as f32
        };
        let (tnt, stone_bonds, x0) = (w.count(Material::Tnt), w.bonds.iter().filter(|b| w.mat[b.a as usize] == Material::Stone).count(), stone_x(&w));
        w.heat_in(&Area::Rect { a: Vec2::new(68.0, 86.0), b: Vec2::new(71.0, 90.0) }, 600.0);
        run(&mut w, 10);
        let soon = w.count(Material::Tnt);
        let x10 = stone_x(&w);
        run(&mut w, 60);
        let stone_after = w.bonds.iter().filter(|b| w.mat[b.a as usize] == Material::Stone).count();
        eprintln!(
            "tnt {tnt} -> {soon} after 10 frames -> {}; stone wall thrown {:.1} in 10 frames, bonds {stone_bonds} -> {stone_after}",
            w.count(Material::Tnt),
            x10 - x0
        );
        assert_eq!(w.count(Material::Tnt), 0, "both charges went off");
        assert!(soon < tnt / 3, "the first went off at once ({tnt} -> {soon})");
        // Stone is stiff: a blast this size throws a wall bodily rather than shattering it.
        assert!(x10 - x0 > 5.0, "the blast threw the wall ({x0} -> {x10})");
    }

    /// A sealed glass jar of water on the floor, with a stove under it or not, for 10 s:
    /// (bonds at the start, bonds at the end, peak pressure inside, pressure inside at the end).
    /// (The stove off is for trying it by hand.)
    fn jar(heated: bool) -> (usize, usize, f32, f32) {
        let mut w = World::new(160.0, 100.0);
        // (Thick enough to stand on its own: thin glass can't span much under its weight.)
        let (x0, x1, y0, y1) = (66.0, 94.0, 72.0, 100.0);
        w.fill_rect(Vec2::new(x0, y0), Vec2::new(x1, y0 + 8.0), Material::Glass);
        w.fill_rect(Vec2::new(x0, y0 + 8.0), Vec2::new(x0 + 6.0, y1), Material::Glass);
        w.fill_rect(Vec2::new(x1 - 6.0, y0 + 8.0), Vec2::new(x1, y1), Material::Glass);
        w.fill_rect(Vec2::new(x0 + 6.5, 92.0), Vec2::new(x1 - 6.5, 100.0), Material::Water);
        run(&mut w, 30);
        let bonds = w.bonds.len();
        let mut peak = 0.0f32;
        for _ in 0..600 {
            // A stove under the jar: keep the water boiling.
            if heated {
                w.heat_in(&Area::Rect { a: Vec2::new(x0 + 7.0, 95.0), b: Vec2::new(x1 - 7.0, 100.0) }, 400.0 / 60.0);
            }
            w.step(1.0 / 60.0);
            peak = peak.max(w.air.pressure_at(Vec2::new(80.0, 86.0)));
        }
        (bonds, w.bonds.len(), peak, w.air.pressure_at(Vec2::new(80.0, 86.0)))
    }

    #[test]
    fn water_boiling_in_a_sealed_glass_jar_bursts_it() {
        // (Unheated, the water's weight on the walls also cracks the jar in time, glass being
        // weak, so bonds lost don't tell a burst; the pressure escaping does.)
        let (bonds, left, peak, end) = jar(true);
        eprintln!("jar: {bonds} -> {left} bonds, peak pressure {peak:.0}, at the end {end:.0}");
        assert!(peak > 500.0, "the steam built up pressure ({peak})");
        assert!(end < 0.3 * peak, "until the jar burst open and it escaped ({peak:.0} -> {end:.0})");
    }

    #[test]
    fn radial_gravity_pulls_everything_into_a_ball_in_the_middle() {
        let mut w = World::new(160.0, 120.0);
        w.params.gravity_mode = GravityMode::Radial;
        for c in [Vec2::new(20.0, 20.0), Vec2::new(140.0, 20.0), Vec2::new(20.0, 100.0), Vec2::new(140.0, 100.0)] {
            w.fill_rect(c - Vec2::splat(6.0), c + Vec2::splat(6.0), Material::Sand);
        }
        let mid = Vec2::new(80.0, 60.0);
        let spread = |w: &World| (0..w.len()).map(|i| w.pos[i].distance(mid)).fold(0.0, f32::max);
        let before = spread(&w);
        run(&mut w, 300);
        let n = w.len() as f32;
        // A packed disc of n grains has a radius of about sqrt(n / pi / 1.15).
        let ball = (n / std::f32::consts::PI / 1.15).sqrt();
        eprintln!("farthest grain {before:.1} -> {:.1} from the middle (a packed ball is {ball:.1})", spread(&w));
        assert!(spread(&w) < ball * 1.5, "it all fell into one ball in the middle");
    }

    #[test]
    fn without_gravity_things_float_where_they_are() {
        let mut w = World::new(160.0, 120.0);
        w.params.gravity_mode = GravityMode::Off;
        w.fill_rect(Vec2::new(70.0, 40.0), Vec2::new(90.0, 50.0), Material::Sand);
        w.fill_rect(Vec2::new(30.0, 40.0), Vec2::new(40.0, 50.0), Material::Stone);
        let mean_y = |w: &World| (0..w.len()).map(|i| w.pos[i].y).sum::<f32>() / w.len() as f32;
        let y0 = mean_y(&w);
        run(&mut w, 180);
        assert!((mean_y(&w) - y0).abs() < 1.0, "nothing fell ({y0} -> {})", mean_y(&w));
    }

    #[test]
    fn without_walls_what_falls_off_the_world_is_gone() {
        let mut w = World::new(160.0, 100.0);
        w.params.edges = Edges::Void;
        w.fill_rect(Vec2::new(60.0, 10.0), Vec2::new(80.0, 30.0), Material::Sand);
        w.fill_rect(Vec2::new(100.0, 10.0), Vec2::new(115.0, 25.0), Material::Water);
        run(&mut w, 120);
        assert_eq!(w.len(), 0, "it all fell out of the world");
    }

    #[test]
    fn in_a_looped_world_what_leaves_one_side_comes_back_on_the_other() {
        let mut w = World::new(120.0, 80.0);
        w.params.edges = Edges::Loop;
        w.params.gravity_mode = GravityMode::Off;
        w.fill_rect(Vec2::new(90.0, 30.0), Vec2::new(110.0, 40.0), Material::Sand);
        let n = w.len();
        for v in &mut w.vel {
            *v = Vec2::new(60.0, 0.0);
        }
        run(&mut w, 30);
        assert_eq!(w.len(), n, "nothing lost");
        let wrapped = (0..n).filter(|&i| w.pos[i].x < 40.0).count();
        assert!(wrapped > n / 2, "it came round the other side ({wrapped} of {n})");
        assert!(w.pos.iter().all(|p| p.x >= 0.0 && p.x < 120.0 && p.y >= 0.0 && p.y < 80.0), "and everything is inside the world");
        // Grains either side of the join still touch each other: none sit on top of another.
        let sp = w.space();
        let mut closest = f32::MAX;
        for i in 0..n {
            for j in i + 1..n {
                closest = closest.min(sp.d(w.pos[i] - w.pos[j]).length());
            }
        }
        assert!(closest > 0.7 * DIAMETER, "grains across the join keep apart ({closest})");
    }

    #[test]
    fn a_stone_block_carries_on_whole_across_the_join() {
        let mut w = World::new(120.0, 80.0);
        w.params.edges = Edges::Loop;
        w.params.gravity_mode = GravityMode::Off;
        w.fill_rect(Vec2::new(95.0, 30.0), Vec2::new(115.0, 42.0), Material::Stone);
        let bonds = w.bonds.len();
        for v in &mut w.vel {
            *v = Vec2::new(40.0, 0.0);
        }
        let mut straddled = false;
        for _ in 0..60 {
            w.step(1.0 / 60.0);
            straddled |= w.pos.iter().any(|p| p.x < 5.0) && w.pos.iter().any(|p| p.x > 115.0);
        }
        assert!(straddled, "it went across the join");
        assert!(w.bonds.len() >= bonds * 98 / 100, "it stayed whole ({bonds} -> {} bonds)", w.bonds.len());
        let speed = w.vel.iter().map(|v| v.x).sum::<f32>() / w.len() as f32;
        assert!((speed - 40.0).abs() < 4.0, "and kept going ({speed})");
    }

    #[test]
    fn a_pool_across_the_join_is_one_pool() {
        let mut w = World::new(120.0, 80.0);
        w.params.edges = Edges::Loop;
        // Floor and a shelf for the water, across the join.
        w.fill_rect(Vec2::new(0.0, 70.0), Vec2::new(120.0, 74.0), Material::Wall);
        w.fill_rect(Vec2::new(0.0, 60.0), Vec2::new(15.0, 70.0), Material::Water);
        w.fill_rect(Vec2::new(105.0, 60.0), Vec2::new(120.0, 70.0), Material::Water);
        run(&mut w, 600);
        // The two halves flowed together into one level pool, spread right round.
        let ys: Vec<f32> = (0..w.len()).filter(|&i| w.mat[i] == Material::Water).map(|i| w.pos[i].y).collect();
        let top = ys.iter().cloned().fold(f32::MAX, f32::min);
        assert!(top > 66.0, "the water spread out into a thin level layer (top at {top})");
        let (mean, p99) = w.water_density_ratio();
        assert!(mean < 1.1 && p99 < 1.4, "and isn't squashed at the join ({mean}, {p99})");
    }

    #[test]
    fn heat_flows_across_the_join_of_a_looped_world() {
        let mut w = World::new(120.0, 80.0);
        w.params.edges = Edges::Loop;
        w.fill_rect(Vec2::new(0.0, 60.0), Vec2::new(120.0, 80.0), Material::Wall);
        let before = w.len();
        w.fill_rect(Vec2::new(0.5, 52.0), Vec2::new(8.0, 60.0), Material::Stone);
        w.fill_rect(Vec2::new(112.0, 52.0), Vec2::new(119.5, 60.0), Material::Stone);
        for i in before..w.len() {
            if w.pos[i].x < 60.0 {
                w.temp[i] = 800.0;
            }
        }
        run(&mut w, 120);
        let far: Vec<f32> = (0..w.len()).filter(|&i| w.mat[i] == Material::Stone && w.pos[i].x > 112.0 && w.pos[i].x < 114.0).map(|i| w.temp[i]).collect();
        let warmest = far.iter().cloned().fold(0.0, f32::max);
        assert!(warmest > 100.0, "the far edge of the cold block, across the join, warmed ({warmest})");
    }

    #[test]
    fn water_dropped_from_high_splashes_no_faster_than_it_landed() {
        let mut w = World::new(320.0, 180.0);
        w.fill_rect(Vec2::new(140.0, 5.0), Vec2::new(170.0, 35.0), Material::Water);
        let speed = |w: &World| w.vel.iter().map(|v| v.length()).fold(0.0, f32::max);
        // Fall until it lands (the first frame any of it reaches the floor).
        let mut landing = 0.0;
        for _ in 0..120 {
            landing = speed(&w);
            w.step(1.0 / 60.0);
            if w.pos.iter().any(|p| p.y > 178.0) {
                break;
            }
        }
        let mut fastest = 0.0f32;
        for _ in 0..30 {
            w.step(1.0 / 60.0);
            fastest = fastest.max(speed(&w));
        }
        eprintln!("landed at {landing:.0}, fastest splash {fastest:.0}");
        assert!(landing > 200.0, "it fell from high ({landing})");
        assert!(fastest < landing * 1.1, "the splash is no faster than the fall ({landing} -> {fastest})");
    }

    #[test]
    fn a_painted_puff_of_gas_spreads_out_gently() {
        for m in [Material::Steam, Material::Smoke] {
            let mut w = World::new(320.0, 180.0);
            let brush = |w: &mut World| w.spawn_in(&Area::Brush { c: Vec2::new(160.0, 120.0), r: 12.0, shape: crate::brush::Shape::Circle }, m);
            brush(&mut w);
            let mut fastest = 0.0f32;
            for f in 0..60 {
                // Keep painting for a while, as a held brush does.
                if f < 20 {
                    brush(&mut w);
                }
                w.step(1.0 / 60.0);
                fastest = fastest.max(w.vel.iter().map(|v| v.length()).fold(0.0, f32::max));
            }
            assert!(w.count(m) > 50, "there is a puff of {m:?}");
            assert!(fastest < 70.0, "{m:?} drifts apart instead of bursting ({fastest} units/s)");
        }
    }

    #[test]
    fn water_boiling_on_lava_does_not_fling_things_about() {
        // Water landing on lava boils in a churning mess full of little shut-in pockets of
        // air; the air in them once ran away and flung everything at the speed limit.
        let mut w = World::new(160.0, 100.0);
        w.fill_rect(Vec2::new(40.0, 80.0), Vec2::new(120.0, 100.0), Material::Lava);
        let mut fastest_air = 0.0f32;
        let mut fastest = 0.0f32;
        for f in 0..360 {
            if f < 120 && f % 4 == 0 {
                w.fill_rect(Vec2::new(70.0, 30.0), Vec2::new(90.0, 34.0), Material::Water);
            }
            w.step(1.0 / 60.0);
            fastest_air = fastest_air.max(w.wind.iter().map(|x| x.air.length()).fold(0.0, f32::max));
            if f > 60 {
                fastest = fastest.max(w.vel.iter().map(|v| v.length()).fold(0.0, f32::max));
            }
        }
        assert!(w.count(Material::Steam) > 0 || w.count(Material::Stone) > 0, "the water boiled on the lava");
        assert!(fastest_air <= 400.0, "the air stays within its speed limit ({fastest_air})");
        assert!(fastest < 400.0, "and nothing is flung about ({fastest})");
    }

    /// A thin strip of water floating with no gravity, and how drawn out it is (longest over
    /// shortest spread) at the start and after three seconds.
    fn strip_in_zero_gravity(tension: f32) -> (f32, f32) {
        let mut w = World::new(160.0, 100.0);
        w.params.gravity_mode = GravityMode::Off;
        w.params.surface_tension = tension;
        // (Short: a long strip breaks into a row of droplets instead, as real ones do.)
        w.fill_rect(Vec2::new(68.0, 48.0), Vec2::new(92.0, 52.0), Material::Water);
        let aspect = |w: &World| {
            let c = w.pos.iter().fold(Vec2::ZERO, |a, b| a + *b) / w.len() as f32;
            let (sx, sy) = w.pos.iter().fold((0.0f32, 0.0f32), |a, p| (a.0 + (p.x - c.x).powi(2), a.1 + (p.y - c.y).powi(2)));
            (sx.max(sy) / sx.min(sy).max(1e-3)).sqrt()
        };
        let before = aspect(&w);
        run(&mut w, 180);
        (before, aspect(&w))
    }

    #[test]
    fn surface_tension_pulls_a_strip_of_water_together() {
        let (before, after) = strip_in_zero_gravity(Params::default().surface_tension);
        let (_, without) = strip_in_zero_gravity(0.0);
        eprintln!("strip aspect {before:.1} -> {after:.1} (without surface tension {without:.1})");
        assert!(after < before * 0.6, "it pulled itself together ({before} -> {after})");
        assert!(without > after * 1.5, "which it doesn't do on its own ({without})");
    }

    #[test]
    fn a_still_pool_with_surface_tension_stays_level_and_unsquashed() {
        let mut w = World::new(120.0, 60.0);
        w.fill_rect(Vec2::new(0.0, 40.0), Vec2::new(120.0, 60.0), Material::Water);
        run(&mut w, 300);
        let (mean, p99) = w.water_density_ratio();
        let tops: Vec<f32> = (0..12).map(|k| {
            let (x0, x1) = (k as f32 * 10.0, k as f32 * 10.0 + 10.0);
            (0..w.len()).filter(|&i| (x0..x1).contains(&w.pos[i].x)).map(|i| w.pos[i].y).fold(f32::MAX, f32::min)
        }).collect();
        let (hi, lo) = (tops.iter().cloned().fold(f32::MAX, f32::min), tops.iter().cloned().fold(0.0, f32::max));
        eprintln!("pool density {mean:.3} / {p99:.3}, surface from {hi:.1} to {lo:.1}");
        assert!(mean < 1.06 && p99 < 1.15, "not squashed ({mean}, {p99})");
        assert!(lo - hi < 2.5, "and level ({hi} .. {lo})");
    }

    /// A wall up top, a weight of `weight` below, and a string between them (painted last, so it
    /// ties to both). Returns the world and how many links it started with.
    fn hanging_weight(weight: Material) -> (World, usize) {
        let mut w = World::new(120.0, 100.0);
        w.fill_rect(Vec2::new(50.0, 6.0), Vec2::new(70.0, 12.0), Material::Wall);
        w.fill_rect(Vec2::new(56.0, 36.5), Vec2::new(64.0, 42.0), weight);
        let first = w.len();
        for k in 0..25 {
            w.add(Vec2::new(60.0, 12.3 + k as f32), Material::String, Vec2::ZERO);
        }
        w.link_new(first);
        let links = w.links.len();
        (w, links)
    }

    fn mean_y_of(w: &World, m: Material) -> f32 {
        let ys: Vec<f32> = (0..w.len()).filter(|&i| w.mat[i] == m).map(|i| w.pos[i].y).collect();
        ys.iter().sum::<f32>() / ys.len().max(1) as f32
    }

    #[test]
    fn a_string_hangs_from_a_wall_and_holds_up_a_weight() {
        let (mut w, links) = hanging_weight(Material::Stone);
        assert!(links >= 24, "the string is tied along its length and at both ends ({links})");
        run(&mut w, 180);
        let y = mean_y_of(&w, Material::Stone);
        assert!(y < 50.0, "the weight hangs on the string instead of falling ({y})");
        assert!(w.links.len() + 1 >= links, "and the string holds ({links} -> {})", w.links.len());
    }

    #[test]
    fn a_hard_jerk_snaps_a_string() {
        let (mut w, links) = hanging_weight(Material::Stone);
        for i in 0..w.len() {
            if w.mat[i] == Material::Stone {
                w.vel[i] = Vec2::new(0.0, 800.0);
            }
        }
        run(&mut w, 120);
        assert!(w.links.len() < links, "it snapped ({links} -> {})", w.links.len());
        assert!(mean_y_of(&w, Material::Stone) > 90.0, "and the weight fell");
    }

    #[test]
    fn fabric_drapes_over_a_post() {
        let mut w = World::new(120.0, 100.0);
        w.fill_rect(Vec2::new(58.0, 60.0), Vec2::new(62.0, 100.0), Material::Wall);
        w.fill_rect(Vec2::new(40.0, 50.0), Vec2::new(80.0, 52.0), Material::Fabric);
        run(&mut w, 240);
        let (mid, ends): (Vec<usize>, Vec<usize>) =
            (0..w.len()).filter(|&i| w.mat[i] == Material::Fabric).partition(|&i| (w.pos[i].x - 60.0).abs() < 4.0);
        let y = |v: &[usize]| v.iter().map(|&i| w.pos[i].y).sum::<f32>() / v.len().max(1) as f32;
        eprintln!("fabric middle at {:.1}, ends at {:.1}", y(&mid), y(&ends));
        assert!(y(&mid) < 61.0, "it rests on the post");
        assert!(y(&ends) > y(&mid) + 5.0, "and hangs down either side");
    }

    /// Drop a block of `m` from high up and return how high it comes back up after landing, as
    /// a share of the drop.
    fn rebound(m: Material) -> f32 {
        let mut w = World::new(80.0, 100.0);
        w.fill_rect(Vec2::new(34.0, 20.0), Vec2::new(46.0, 30.0), m);
        let start = mean_y_of(&w, m);
        let rest = 100.0 - 5.0;
        let mut landed = false;
        let mut highest = f32::MAX;
        for _ in 0..240 {
            w.step(1.0 / 60.0);
            let y = mean_y_of(&w, m);
            if !landed && w.vel.iter().map(|v| v.y).sum::<f32>() < 0.0 {
                landed = true;
            }
            if landed {
                highest = highest.min(y);
            }
        }
        ((rest - highest) / (rest - start)).max(0.0)
    }

    #[test]
    fn rubber_bounces_where_stone_does_not() {
        let (rubber, stone) = (rebound(Material::Rubber), rebound(Material::Stone));
        eprintln!("rebound: rubber {:.0}%, stone {:.0}%", rubber * 100.0, stone * 100.0);
        assert!(rubber > 0.15, "rubber bounces back up ({rubber})");
        assert!(rubber > stone * 3.0, "far more than stone ({stone})");
    }

    /// Metal particles of `m` with no links left: loose grains.
    fn loose_of(w: &World, m: Material) -> usize {
        let mut linked = vec![false; w.len()];
        for l in &w.links {
            linked[l.a as usize] = true;
            linked[l.b as usize] = true;
        }
        (0..w.len()).filter(|&i| w.mat[i] == m && !linked[i]).count()
    }

    /// The pieces of `m` (joined by links) bigger than `min` particles, and which piece each
    /// particle is in (its size).
    fn pieces_of(w: &World, m: Material, min: usize) -> (usize, Vec<usize>) {
        let n = w.len();
        let mut parent: Vec<usize> = (0..n).collect();
        fn find(p: &mut [usize], i: usize) -> usize {
            let mut r = i;
            while p[r] != r {
                p[r] = p[p[r]];
                r = p[r];
            }
            r
        }
        for l in &w.links {
            let (a, b) = (l.a as usize, l.b as usize);
            if w.mat[a] == m && w.mat[b] == m {
                let (ra, rb) = (find(&mut parent, a), find(&mut parent, b));
                parent[ra] = rb;
            }
        }
        let mut size = vec![0usize; n];
        let roots: Vec<usize> = (0..n).map(|i| find(&mut parent, i)).collect();
        for i in 0..n {
            if w.mat[i] == m {
                size[roots[i]] += 1;
            }
        }
        let big = (0..n).filter(|&i| roots[i] == i && size[i] > min).count();
        (big, (0..n).map(|i| size[roots[i]]).collect())
    }

    /// The mean height of `m`'s particles whose x passes `sel`.
    fn mean_y_where(w: &World, m: Material, sel: &dyn Fn(f32) -> bool) -> f32 {
        let v: Vec<f32> = (0..w.len()).filter(|&i| w.mat[i] == m && sel(w.pos[i].x)).map(|i| w.pos[i].y).collect();
        v.iter().sum::<f32>() / v.len().max(1) as f32
    }

    /// A beam of `m` on two posts with a heavy stone block dropped on its middle; returns the
    /// share of its links left and how far its middle ends up below its ends.
    fn struck_beam(m: Material) -> (f32, f32) {
        let mut w = World::new(140.0, 100.0);
        w.fill_rect(Vec2::new(30.0, 70.0), Vec2::new(36.0, 100.0), Material::Wall);
        w.fill_rect(Vec2::new(104.0, 70.0), Vec2::new(110.0, 100.0), Material::Wall);
        w.fill_rect(Vec2::new(26.0, 65.0), Vec2::new(114.0, 70.0), m);
        // (Glass is in rigid bonds, metal in links.)
        let ties = |w: &World| if m.props().link.is_some() { w.links.iter().filter(|l| w.mat[l.a as usize] == m).count() } else { w.bonds.iter().filter(|b| w.mat[b.a as usize] == m).count() };
        let before = ties(&w);
        w.fill_rect(Vec2::new(60.0, 10.0), Vec2::new(80.0, 25.0), Material::Stone);
        run(&mut w, 150);
        let kept = (ties(&w) as f32 / before as f32).min(1.0);
        let (mid, ends) = (mean_y_where(&w, m, &|x| (x - 70.0).abs() < 6.0), mean_y_where(&w, m, &|x| (x - 70.0).abs() > 38.0));
        (kept, mid - ends)
    }

    #[test]
    fn metal_beams_struck_hard_bend_instead_of_shattering() {
        let (copper, copper_bend) = struck_beam(Material::Copper);
        let (steel, steel_bend) = struck_beam(Material::Steel);
        let (glass, _) = struck_beam(Material::Glass);
        eprintln!("copper keeps {:.0}% of its bonds, bent {copper_bend:.2}; steel {:.0}%, bent {steel_bend:.2}; glass keeps {:.0}%", copper * 100.0, steel * 100.0, glass * 100.0);
        assert!(copper > 0.8 && steel > 0.9, "the metals hold together ({copper}, {steel})");
        assert!(copper_bend > 0.2, "soft copper takes on a bend for good ({copper_bend})");
        assert!(steel_bend > 0.05 && steel_bend < copper_bend, "hard steel only a little ({steel_bend})");
        assert!(glass < 0.5, "where glass breaks up ({glass})");
    }

    #[test]
    fn dropped_metal_dents_instead_of_crumbling() {
        use crate::brush::{Area, Shape};
        for m in [Material::Iron, Material::Steel, Material::Copper, Material::Tin, Material::Bronze] {
            let mut w = World::new(320.0, 180.0);
            w.fill_rect(Vec2::new(150.0, 10.0), Vec2::new(170.0, 30.0), m);
            w.spawn_in(&Area::Brush { c: Vec2::new(80.0, 30.0), r: 8.0, shape: Shape::Circle }, m);
            let n = w.count(m);
            run(&mut w, 180);
            let loose = loose_of(&w, m);
            assert!(loose * 100 <= n, "{m:?} dropped from high up shed {loose} of {n} as grains");
        }
    }

    /// A bar of `m` at `temp` dropped across a post: the share of its bonds kept, and how far
    /// its ends end up below its middle (in its rest shape).
    fn bar_over_post(m: Material, temp: f32) -> (f32, f32) {
        let mut w = World::new(320.0, 180.0);
        w.fill_rect(Vec2::new(157.0, 140.0), Vec2::new(163.0, 180.0), Material::Wall);
        w.fill_rect(Vec2::new(130.0, 40.0), Vec2::new(190.0, 44.0), m);
        for i in 0..w.len() {
            if w.mat[i] == m {
                w.temp[i] = temp;
            }
        }
        let links = w.links.len();
        run(&mut w, 180);
        let n = w.count(m) as f32;
        let cx = (0..w.len()).filter(|&i| w.mat[i] == m).map(|i| w.pos[i].x).sum::<f32>() / n;
        // Its outer quarter against its middle tenth, wherever they ended up (folded right over,
        // its ends are no longer far out).
        let mut by: Vec<(f32, f32)> = (0..w.len()).filter(|&i| w.mat[i] == m).map(|i| ((w.pos[i].x - cx).abs(), w.pos[i].y)).collect();
        by.sort_by(|a, b| a.0.total_cmp(&b.0));
        let k = by.len();
        let mean = |s: &[(f32, f32)]| s.iter().map(|p| p.1).sum::<f32>() / s.len().max(1) as f32;
        let (mid, ends) = (mean(&by[..k / 10]), mean(&by[k * 3 / 4..]));
        ((w.links.len() as f32 / links as f32).min(1.0), ends - mid)
    }

    #[test]
    fn metal_bar_dropped_across_a_post_bends() {
        let (copper_kept, copper) = bar_over_post(Material::Copper, 20.0);
        let (steel_kept, steel) = bar_over_post(Material::Steel, 20.0);
        eprintln!("bar over a post: copper bent {copper:.2} (kept {copper_kept:.2}), steel {steel:.2} (kept {steel_kept:.2})");
        assert!(copper_kept > 0.9 && steel_kept > 0.9, "they bend, not break");
        assert!(copper > 1.5, "copper bends over the post ({copper})");
        assert!(steel < copper, "steel bends less ({steel})");
    }

    /// A beam of `m` on two posts held at `temp` for 4 s: how far its middle sags below its ends.
    fn beam_sag(m: Material, temp: f32) -> f32 {
        let mut w = World::new(140.0, 100.0);
        w.fill_rect(Vec2::new(30.0, 70.0), Vec2::new(36.0, 100.0), Material::Wall);
        w.fill_rect(Vec2::new(104.0, 70.0), Vec2::new(110.0, 100.0), Material::Wall);
        w.fill_rect(Vec2::new(26.0, 65.0), Vec2::new(114.0, 70.0), m);
        for _ in 0..240 {
            for i in 0..w.len() {
                if w.mat[i] == m {
                    w.temp[i] = temp;
                }
            }
            w.step(1.0 / 60.0);
        }
        mean_y_where(&w, m, &|x| (x - 70.0).abs() < 6.0) - mean_y_where(&w, m, &|x| (x - 70.0).abs() > 38.0)
    }

    #[test]
    fn hot_metal_sags_where_cold_holds() {
        let (cold, hot) = (beam_sag(Material::Steel, 20.0), beam_sag(Material::Steel, 1150.0));
        eprintln!("steel beam sag: cold {cold:.2}, red hot {hot:.2}");
        assert!(cold.abs() < 1.0, "cold steel holds its shape ({cold})");
        assert!(hot > 1.5, "red-hot steel sags under its own weight ({hot})");
    }

    #[test]
    fn dragging_bends_a_copper_bar_and_it_stays_bent() {
        use crate::brush::{Area, Shape};
        let mut w = World::new(140.0, 100.0);
        w.fill_rect(Vec2::new(30.0, 70.0), Vec2::new(36.0, 100.0), Material::Wall);
        w.fill_rect(Vec2::new(104.0, 70.0), Vec2::new(110.0, 100.0), Material::Wall);
        w.fill_rect(Vec2::new(26.0, 66.0), Vec2::new(114.0, 70.0), Material::Copper);
        run(&mut w, 30);
        // Pull its middle down hard for a second, then let go.
        let grab = w.grab(&Area::Brush { c: Vec2::new(70.0, 68.0), r: 3.0, shape: Shape::Circle });
        for _ in 0..60 {
            w.drag = Some((grab.clone(), Vec2::new(70.0, 85.0)));
            w.step(1.0 / 60.0);
        }
        w.drag = None;
        run(&mut w, 60);
        let m = Material::Copper;
        let bend = mean_y_where(&w, m, &|x| (x - 70.0).abs() < 6.0) - mean_y_where(&w, m, &|x| (x - 70.0).abs() > 38.0);
        eprintln!("dragged copper bar bent {bend:.2}");
        assert!(bend > 2.0, "pulled down in the middle, it keeps a bend ({bend})");
    }

    #[test]
    fn a_flung_steel_bar_keeps_its_shape() {
        let mut w = World::new(320.0, 180.0);
        w.params.gravity_mode = GravityMode::Off;
        w.fill_rect(Vec2::new(100.0, 88.0), Vec2::new(130.0, 92.0), Material::Steel);
        let c = Vec2::new(115.0, 90.0);
        for i in 0..w.len() {
            let r = w.pos[i] - c;
            w.vel[i] = Vec2::new(60.0, 0.0) + Vec2::new(-r.y, r.x) * 3.0;
        }
        let mut worst = 0.0f32;
        for _ in 0..40 {
            w.step(1.0 / 60.0);
            for l in &w.links {
                let d = (w.pos[l.a as usize] - w.pos[l.b as usize]).length();
                worst = worst.max((d / l.rest - 1.0).abs());
            }
        }
        let bent = w.links.iter().map(|l| (l.rest / l.made - 1.0).abs()).fold(0.0f32, f32::max);
        eprintln!("flung steel: worst stretch {worst:.3}, bent {bent:.3}");
        assert!(worst < 0.05, "it flies as a solid piece ({worst})");
        assert!(bent < 0.03, "and isn't bent by it ({bent})");
    }

    #[test]
    fn copper_carries_heat_furthest_then_iron_then_stone() {
        let mut far = Vec::new();
        for m in [Material::Copper, Material::Iron, Material::Stone] {
            let mut w = World::new(120.0, 60.0);
            w.params.gravity_mode = GravityMode::Off;
            w.fill_rect(Vec2::new(20.0, 28.0), Vec2::new(80.0, 32.0), m);
            for _ in 0..120 {
                for i in 0..w.len() {
                    if w.pos[i].x < 24.0 {
                        w.temp[i] = 800.0;
                    }
                }
                w.step(1.0 / 60.0);
            }
            let t: Vec<f32> = (0..w.len()).filter(|&i| (50.0..54.0).contains(&w.pos[i].x)).map(|i| w.temp[i]).collect();
            far.push(t.iter().sum::<f32>() / t.len() as f32);
        }
        eprintln!("30 units along after 2 s: copper {:.0}, iron {:.0}, stone {:.0} C", far[0], far[1], far[2]);
        assert!(far[0] > far[1] && far[1] > far[2], "copper, then iron, then stone ({far:?})");
    }

    #[test]
    fn metals_melt_and_cast_back() {
        let mut w = World::new(80.0, 60.0);
        w.fill_rect(Vec2::new(30.0, 50.0), Vec2::new(50.0, 60.0), Material::Copper);
        for i in 0..w.len() {
            w.temp[i] = 1300.0;
        }
        run(&mut w, 30);
        assert!(w.count(Material::MoltenCopper) > w.len() / 2, "copper melts above 1085 C");
        for i in 0..w.len() {
            w.temp[i] = 20.0;
        }
        run(&mut w, 30);
        assert_eq!(w.count(Material::Copper), w.len(), "and casts back into copper");
    }

    #[test]
    fn molten_metals_mix_into_alloys() {
        let mut w = World::new(100.0, 60.0);
        w.fill_rect(Vec2::new(10.0, 50.0), Vec2::new(30.0, 60.0), Material::MoltenCopper);
        w.fill_rect(Vec2::new(30.0, 50.0), Vec2::new(45.0, 60.0), Material::MoltenTin);
        w.fill_rect(Vec2::new(60.0, 50.0), Vec2::new(85.0, 60.0), Material::MoltenIron);
        w.fill_rect(Vec2::new(70.0, 46.0), Vec2::new(75.0, 49.0), Material::Ash);
        for i in 0..w.len() {
            if w.mat[i] == Material::MoltenTin {
                w.temp[i] = 1200.0; // as hot as the copper, so neither sets where they touch
            }
        }
        run(&mut w, 90);
        let bronze = w.count(Material::MoltenBronze) + w.count(Material::Bronze);
        let steel = w.count(Material::MoltenSteel) + w.count(Material::Steel);
        eprintln!("bronze {bronze}, steel {steel}");
        // (Only where they meet: a pool doesn't stir itself.)
        assert!(bronze > 5, "copper and tin made bronze");
        assert!(steel > 10, "iron and carbon made steel");
    }

    #[test]
    fn iron_rusts_in_water_but_not_in_air() {
        let mut w = World::new(100.0, 60.0);
        w.fill_rect(Vec2::new(10.0, 50.0), Vec2::new(30.0, 60.0), Material::Iron);
        w.fill_rect(Vec2::new(60.0, 50.0), Vec2::new(80.0, 60.0), Material::Iron);
        w.fill_rect(Vec2::new(52.0, 40.0), Vec2::new(88.0, 50.0), Material::Water);
        w.fill_rect(Vec2::new(50.0, 30.0), Vec2::new(52.0, 60.0), Material::Wall);
        w.fill_rect(Vec2::new(88.0, 30.0), Vec2::new(90.0, 60.0), Material::Wall);
        run(&mut w, 60 * 35);
        let rust_dry = (0..w.len()).filter(|&i| w.mat[i] == Material::Rust && w.pos[i].x < 45.0).count();
        let rust_wet = (0..w.len()).filter(|&i| w.mat[i] == Material::Rust && w.pos[i].x > 50.0).count();
        assert_eq!(rust_dry, 0, "dry iron stays iron");
        assert!(rust_wet > 10, "iron in water rusts ({rust_wet})");
    }

    #[test]
    fn wax_melts_at_a_low_heat_and_floats_on_water() {
        let mut w = World::new(80.0, 60.0);
        w.fill_rect(Vec2::new(0.0, 40.0), Vec2::new(80.0, 60.0), Material::Water);
        w.fill_rect(Vec2::new(30.0, 30.0), Vec2::new(50.0, 38.0), Material::Wax);
        // (Like ice, it takes in its latent heat before it melts: well past 62 C.)
        for i in 0..w.len() {
            if w.mat[i] == Material::Wax {
                w.temp[i] = 130.0;
            }
        }
        run(&mut w, 120);
        assert!(w.count(Material::MoltenWax) > 0, "it melted");
        let wax: Vec<f32> = (0..w.len()).filter(|&i| matches!(w.mat[i], Material::Wax | Material::MoltenWax)).map(|i| w.pos[i].y).collect();
        let wax = wax.iter().sum::<f32>() / wax.len() as f32;
        let water = mean_y_of(&w, Material::Water);
        assert!(wax < water, "and floats ({wax} above {water})");
    }

    /// Runs `frames` frames listening at `mic`; returns every strike heard (timbre, loudness)
    /// and the loudest each continuous sound got.
    fn listen(w: &mut World, mic: Vec2, frames: usize) -> (Vec<(crate::sound::Timbre, f32)>, [f32; crate::sound::TEXTURES]) {
        w.sound.mic = Some(mic);
        let (mut strikes, mut tex) = (Vec::new(), [0.0f32; crate::sound::TEXTURES]);
        for _ in 0..frames {
            w.step(1.0 / 60.0);
            for h in w.sound.take_frames() {
                for a in h.strikes {
                    assert!(a.left.is_finite() && a.right.is_finite(), "sound went bad");
                    strikes.push((a.timbre, a.left + a.right));
                }
                for k in 0..crate::sound::TEXTURES {
                    assert!(h.texture[0][k].is_finite() && h.texture[1][k].is_finite(), "sound went bad");
                    tex[k] = tex[k].max(h.texture[0][k]).max(h.texture[1][k]);
                }
            }
        }
        (strikes, tex)
    }

    /// A 6x6 block of `m` dropped 40 units onto the floor, heard from 20 units away.
    fn dropped_block(m: Material) -> Vec<(crate::sound::Timbre, f32)> {
        let mut w = World::new(160.0, 100.0);
        w.fill_rect(Vec2::new(77.0, 54.0), Vec2::new(83.0, 60.0), m);
        listen(&mut w, Vec2::new(100.0, 94.0), 90).0
    }

    #[test]
    fn a_dropped_steel_block_dings_once() {
        use crate::sound::Timbre;
        let s = dropped_block(Material::Steel);
        eprintln!("steel: {s:?}");
        let dings = s.iter().filter(|x| x.0 == Timbre::Metal).count();
        assert!((1..=3).contains(&dings), "one ding (or a bounce or two), not dozens: {dings}");
        assert!(s.iter().all(|x| x.0 == Timbre::Metal), "and nothing else: {s:?}");
    }

    #[test]
    fn a_dropped_glass_block_tinks() {
        use crate::sound::Timbre;
        let s = dropped_block(Material::Glass);
        eprintln!("glass: {s:?}");
        assert!(s.iter().any(|x| x.0 == Timbre::Glass), "glass tinks: {s:?}");
        assert!(s.iter().filter(|x| x.0 == Timbre::Glass).count() <= 3, "a few times at most: {s:?}");
    }

    #[test]
    fn a_blast_booms() {
        use crate::sound::Timbre;
        let mut w = World::new(160.0, 100.0);
        w.fill_rect(Vec2::new(0.0, 90.0), Vec2::new(160.0, 100.0), Material::Sand);
        run(&mut w, 120);
        w.sound.mic = Some(Vec2::new(100.0, 60.0));
        w.blast(Vec2::new(80.0, 60.0), 6.0, 40000.0);
        let (s, _) = listen(&mut w, Vec2::new(100.0, 60.0), 60);
        let ding = dropped_block(Material::Steel).iter().map(|x| x.1).fold(0.0f32, f32::max);
        let boom = s.iter().filter(|x| x.0 == Timbre::Boom).map(|x| x.1).fold(0.0f32, f32::max);
        assert!(boom > ding, "a blast booms, louder than a dropped block ({boom} vs {ding}): {s:?}");
    }

    #[test]
    fn still_scene_is_silent() {
        let mut w = World::new(160.0, 100.0);
        w.fill_rect(Vec2::new(10.0, 70.0), Vec2::new(50.0, 100.0), Material::Sand);
        w.fill_rect(Vec2::new(60.0, 80.0), Vec2::new(110.0, 100.0), Material::Water);
        w.fill_rect(Vec2::new(125.0, 88.0), Vec2::new(140.0, 100.0), Material::Stone);
        // (Long enough for the water poured in to stop sloshing: at 400 frames it sometimes
        // still lapped faintly, just audible.)
        run(&mut w, 600);
        let (s, tex) = listen(&mut w, Vec2::new(80.0, 70.0), 120);
        eprintln!("still: {s:?} {tex:?}");
        assert!(s.is_empty(), "no strikes in a still scene: {s:?}");
        assert!(tex.iter().all(|&x| x < 0.01), "and next to no continuous sound: {tex:?}");
    }

    #[test]
    fn sound_survives_particles_leaving() {
        let mut w = World::new(160.0, 100.0);
        w.params.edges = Edges::Void;
        w.fill_rect(Vec2::new(20.0, 10.0), Vec2::new(50.0, 30.0), Material::Sand);
        w.fill_rect(Vec2::new(90.0, 40.0), Vec2::new(110.0, 46.0), Material::Wood);
        for i in 0..w.len() {
            if w.mat[i] == Material::Wood {
                w.temp[i] = 600.0;
            }
        }
        listen(&mut w, Vec2::new(80.0, 50.0), 200);
    }

    #[test]
    fn no_mic_no_frames() {
        let mut w = World::new(160.0, 100.0);
        w.fill_rect(Vec2::new(77.0, 54.0), Vec2::new(83.0, 60.0), Material::Steel);
        for _ in 0..60 {
            w.step(1.0 / 60.0);
            assert!(w.sound.take_frames().is_empty());
        }
    }

    /// How far a 12x6 block of `m` resting on the floor slides when pushed at 40 units/s: on
    /// the world's own floor, or on a floor of wall.
    fn slide(m: Material, wall_floor: bool) -> f32 {
        let mut w = World::new(160.0, 100.0);
        let floor = if wall_floor { 90.0 } else { 100.0 };
        if wall_floor {
            w.fill_rect(Vec2::new(0.0, 90.0), Vec2::new(160.0, 100.0), Material::Wall);
        }
        w.fill_rect(Vec2::new(60.0, floor - 6.0), Vec2::new(72.0, floor), m);
        run(&mut w, 60);
        let mean_x = |w: &World| (0..w.len()).filter(|&i| w.mat[i] == m).map(|i| w.pos[i].x).sum::<f32>() / w.count(m) as f32;
        let x0 = mean_x(&w);
        for i in 0..w.len() {
            if w.mat[i] == m {
                w.vel[i].x = 40.0;
                w.still[i] = 0;
            }
        }
        run(&mut w, 300);
        mean_x(&w) - x0
    }

    #[test]
    fn the_edge_floor_grips_like_a_wall_floor() {
        for m in [Material::Stone, Material::Wood, Material::Steel, Material::Glass, Material::Sand, Material::Ice] {
            let (edge, wall) = (slide(m, false), slide(m, true));
            eprintln!("{m:?} slid {edge:.2} on the edge floor, {wall:.2} on a wall floor");
            assert!(edge <= 1.5 * wall + 1.0, "{m:?} slides much further on the edge floor ({edge:.2} vs {wall:.2})");
        }
    }

    /// A rubber bar held at `temp` across a gap between two posts, for 3 s: how far its middle
    /// sags below its ends.
    fn rubber_sag(temp: f32) -> f32 {
        let mut w = World::new(140.0, 100.0);
        w.fill_rect(Vec2::new(30.0, 70.0), Vec2::new(36.0, 100.0), Material::Wall);
        w.fill_rect(Vec2::new(104.0, 70.0), Vec2::new(110.0, 100.0), Material::Wall);
        w.fill_rect(Vec2::new(26.0, 65.0), Vec2::new(114.0, 70.0), Material::Rubber);
        for _ in 0..180 {
            for i in 0..w.len() {
                if w.mat[i] == Material::Rubber {
                    w.temp[i] = temp;
                }
            }
            w.step(1.0 / 60.0);
        }
        let y = |sel: &dyn Fn(f32) -> bool| {
            let v: Vec<f32> = (0..w.len()).filter(|&i| w.mat[i] == Material::Rubber && sel(w.pos[i].x)).map(|i| w.pos[i].y).collect();
            v.iter().sum::<f32>() / v.len().max(1) as f32
        };
        y(&|x| (x - 70.0).abs() < 6.0) - y(&|x| (x - 70.0).abs() > 38.0)
    }

    #[test]
    fn warm_rubber_is_softer() {
        let (cold, warm) = (rubber_sag(20.0), rubber_sag(170.0));
        eprintln!("rubber bar sag: cold {cold:.2}, warm {warm:.2}");
        assert!(warm > cold + 1.0, "warm rubber sags further ({cold:.2} vs {warm:.2})");
    }

    #[test]
    fn hot_rubber_melts_into_a_thick_goo() {
        let mut w = World::new(120.0, 100.0);
        w.fill_rect(Vec2::new(50.0, 80.0), Vec2::new(70.0, 100.0), Material::Rubber);
        let n = w.count(Material::Rubber);
        for _ in 0..240 {
            for i in 0..w.len() {
                w.temp[i] = 280.0;
            }
            w.step(1.0 / 60.0);
        }
        let goo = w.count(Material::MoltenRubber);
        let mut xs: Vec<f32> = (0..w.len()).filter(|&i| w.mat[i] == Material::MoltenRubber).map(|i| w.pos[i].x).collect();
        xs.sort_by(|a, b| a.total_cmp(b));
        // (Leaving out a stray drop or two at either edge.)
        let wide = xs[xs.len() * 95 / 100] - xs[xs.len() * 5 / 100];
        eprintln!("hot rubber: {goo} of {n} melted, {wide:.1} wide (was 20)");
        assert!(goo * 10 >= n * 9, "it melts ({goo} of {n})");
        assert!(wide > 24.0, "and slumps ({wide})");
        // Water held as hot spreads right across; the goo far less.
        assert!(wide < 70.0, "but thick: it doesn't run like water ({wide})");
    }

    #[test]
    fn melted_rubber_sets_back_springy() {
        let mut w = World::new(120.0, 100.0);
        w.fill_rect(Vec2::new(50.0, 86.0), Vec2::new(70.0, 100.0), Material::MoltenRubber);
        for _ in 0..600 {
            for i in 0..w.len() {
                w.temp[i] = w.temp[i].min(60.0);
            }
            w.step(1.0 / 60.0);
        }
        let (rubber, links) = (w.count(Material::Rubber), w.links.len());
        eprintln!("set rubber: {rubber} particles, {links} links");
        assert!(rubber > 0 && w.count(Material::MoltenRubber) == 0, "it sets");
        assert!(links >= rubber * 2, "into rubber again, tied together ({links} links)");
    }

    #[test]
    fn slow_motion_draws_between_steps() {
        let mut w = World::new(160.0, 100.0);
        w.fill_rect(Vec2::new(70.0, 20.0), Vec2::new(80.0, 30.0), Material::Sand);
        run(&mut w, 10);
        let start = w.pos.clone();
        w.step(1.0 / 60.0);
        let half = w.between_steps(0.5).expect("same particles");
        // (The step began from where the last ended, in the arrays' new order.)
        let (a, b): (f32, f32) = (start.iter().map(|p| p.y).sum(), w.pos.iter().map(|p| p.y).sum());
        let mid: f32 = half.iter().map(|p| p.y).sum();
        assert!((mid - 0.5 * (a + b)).abs() < 1e-2 * w.len() as f32, "halfway is halfway ({a}, {mid}, {b})");
        w.fill_rect(Vec2::new(20.0, 20.0), Vec2::new(24.0, 24.0), Material::Sand);
        assert!(w.between_steps(0.5).is_none(), "not with particles added since");
    }

    #[test]
    fn a_burning_fuse_booms_a_few_times_not_every_frame() {
        use crate::sound::Timbre;
        let mut w = World::new(200.0, 100.0);
        w.fill_rect(Vec2::new(40.0, 98.0), Vec2::new(120.0, 100.0), Material::Gunpowder);
        w.fill_rect(Vec2::new(120.0, 88.0), Vec2::new(130.0, 100.0), Material::Tnt);
        run(&mut w, 30);
        for i in 0..w.len() {
            if w.pos[i].x < 44.0 {
                w.temp[i] = 1200.0;
            }
        }
        let (s, _) = listen(&mut w, Vec2::new(100.0, 60.0), 240);
        let booms = s.iter().filter(|x| x.0 == Timbre::Boom).count();
        eprintln!("fuse and charge: {booms} booms");
        assert!((1..=12).contains(&booms), "a fuse fizzes and the charge booms, not a boom a frame: {booms}");
    }

    #[test]
    fn the_mic_hears_a_blast_through_the_real_air() {
        let mut w = World::new(200.0, 120.0);
        // (A world with nothing in it doesn't step at all: some sand on the floor.)
        w.fill_rect(Vec2::new(0.0, 114.0), Vec2::new(200.0, 120.0), Material::Sand);
        run(&mut w, 60);
        w.sound.mic = Some(Vec2::new(140.0, 60.0));
        run(&mut w, 2);
        w.sound.take_frames();
        w.blast(Vec2::new(80.0, 60.0), 6.0, 40000.0);
        // The ears' pressure, step by step (four a frame), for a second.
        let mut track = Vec::new();
        for _ in 0..60 {
            w.step(1.0 / 60.0);
            for h in w.sound.take_frames() {
                track.extend(h.pressure.iter().map(|p| p[0].max(p[1])));
            }
        }
        let (k, peak) = track.iter().enumerate().fold((0, 0.0f32), |a, (k, &p)| if p > a.1 { (k, p) } else { a });
        let t = (k + 1) as f32 / 240.0;
        eprintln!("blast heard in the air: peak {peak:.0} at {t:.2} s");
        assert!(peak > 100.0, "the blast wave reaches the mic ({peak})");
        assert!((t - 60.0 / 150.0).abs() < 0.12, "after travelling 60 units at the speed of sound ({t:.2} s)");
    }

    #[test]
    fn a_landing_block_pushes_the_air() {
        let mut w = World::new(160.0, 100.0);
        w.fill_rect(Vec2::new(70.0, 40.0), Vec2::new(90.0, 50.0), Material::Steel);
        let (mut before, mut after) = (0.0f32, 0.0f32);
        // (Once landed, it counts as landed: a metal block bounces a little.)
        let mut landed = false;
        for f in 0..90 {
            w.step(1.0 / 60.0);
            // Just above and beside where it lands (inside it, the air is the block's own).
            let spots = [Vec2::new(64.0, 96.0), Vec2::new(96.0, 96.0), Vec2::new(80.0, 86.0), Vec2::new(66.0, 88.0), Vec2::new(94.0, 88.0)];
            let p = spots.iter().map(|&q| w.air.pressure_at(q).abs()).fold(0.0f32, f32::max);
            landed |= (0..w.len()).any(|i| w.mat[i] == Material::Steel && w.pos[i].y > 98.0);
            if landed { after = after.max(p) } else if f > 5 { before = before.max(p) }
        }
        eprintln!("air by the landing: before {before:.0}, after {after:.0}");
        assert!(after > 100.0 && after > 5.0 * before.max(1.0), "the landing puffs the air ({before:.0} -> {after:.0})");
    }

    #[test]
    fn crushed_metal_squashes_without_bursting() {
        // A heavy block dropped on two thin posts of the same metal: they buckle and squash,
        // but don't burst into grains.
        for m in [Material::Iron, Material::Steel, Material::Copper] {
            let mut w = World::new(160.0, 180.0);
            w.fill_rect(Vec2::new(40.0, 104.0), Vec2::new(48.0, 180.0), m);
            w.fill_rect(Vec2::new(98.0, 104.0), Vec2::new(105.0, 180.0), m);
            w.fill_rect(Vec2::new(30.0, 50.0), Vec2::new(115.0, 98.0), m);
            let n = w.count(m);
            let mut fastest = 0.0f32;
            for _ in 0..360 {
                w.step(1.0 / 60.0);
                // Bits flung off: grains and small pieces (once the posts buckle, the block
                // itself may well lurch and fall fast).
                if w.frame > 12 * 120 && w.frame % 12 == 0 {
                    let (_, size) = pieces_of(&w, m, 0);
                    fastest = fastest.max((0..w.len()).filter(|&i| w.mat[i] == m && size[i] < 50 && w.vel[i].length() > 60.0).count() as f32);
                }
            }
            let loose = loose_of(&w, m);
            eprintln!("{m:?} crushed: {loose} of {n} loose, {} pieces, at most {fastest} bits flying fast at once", pieces_of(&w, m, 30).0);
            assert!(loose * 200 < n, "{m:?} burst into grains ({loose} of {n})");
            // (A few chunks may spall off; a burst throws a good share of it.)
            assert!(fastest <= 0.01 * n as f32, "{m:?} burst, throwing bits about ({fastest} at once faster than 60 units/s)");
        }
    }

    #[test]
    fn molten_metal_poured_into_a_cup_stays_in_it() {
        use crate::brush::{Area, Shape};
        for m in [Material::MoltenCopper, Material::MoltenIron] {
            let mut w = World::new(160.0, 180.0);
            // A cup with a thin floor (3 units).
            w.fill_rect(Vec2::new(30.0, 120.0), Vec2::new(130.0, 123.0), Material::Wall);
            w.fill_rect(Vec2::new(30.0, 40.0), Vec2::new(33.0, 123.0), Material::Wall);
            w.fill_rect(Vec2::new(127.0, 40.0), Vec2::new(130.0, 123.0), Material::Wall);
            for _ in 0..300 {
                w.spawn_in(&Area::Brush { c: Vec2::new(80.0, 30.0), r: 4.0, shape: Shape::Circle }, m);
                w.step(1.0 / 60.0);
            }
            run(&mut w, 180);
            let below = (0..w.len()).filter(|&i| w.mat[i] != Material::Wall && w.pos[i].y > 124.0).count();
            eprintln!("{m:?} poured into a cup: {below} got through its floor");
            assert_eq!(below, 0, "{m:?} went through the cup's floor ({below})");
        }
    }

    /// A slab of `slab` on the floor with a block of `block` above it, its bottom `drop` units
    /// up, at `temp`; after it has landed and settled: whether any link joins block to slab.
    fn block_on_slab(slab: Material, block: Material, drop: f32, temp: f32) -> bool {
        let mut w = World::new(160.0, 200.0);
        w.fill_rect(Vec2::new(40.0, 188.0), Vec2::new(120.0, 200.0), slab);
        let first = w.len();
        w.fill_rect(Vec2::new(70.0, 188.0 - drop - 10.0), Vec2::new(90.0, 188.0 - drop), block);
        for i in 0..w.len() {
            w.temp[i] = temp;
        }
        // (By id: particles are reordered as it runs.)
        let block: std::collections::HashSet<u32> = w.ids[first..].iter().copied().collect();
        run(&mut w, 150);
        let is_block = |i: usize| block.contains(&w.ids[i]);
        w.links.iter().any(|l| is_block(l.a as usize) != is_block(l.b as usize))
    }

    #[test]
    fn metal_dropped_hard_onto_metal_welds_to_it() {
        assert!(block_on_slab(Material::Steel, Material::Steel, 100.0, 20.0), "steel dropped from high welds onto steel");
        assert!(block_on_slab(Material::Steel, Material::Copper, 100.0, 20.0), "and copper onto steel");
    }

    #[test]
    fn brick_is_laid_in_courses_and_breaks_at_its_mortar() {
        let mortar = |w: &World, i: usize| w.mat[i] == Material::Mortar;
        let key = |w: &World, b: &crate::rigid::Bond| (w.ids[b.a as usize].min(w.ids[b.b as usize]), w.ids[b.a as usize].max(w.ids[b.b as usize]));
        let (mut joints, mut joints_broken, mut inside, mut inside_broken) = (0, 0, 0, 0);
        // A brick slab dropped across a post, from a few heights: it snaps.
        for top in [6.0, 10.0, 14.0] {
            let mut w = World::new(160.0, 100.0);
            w.add_segment(Vec2::new(80.0, 80.0), Vec2::new(80.0, 100.0), 4.0, Material::Wall);
            w.fill_rect(Vec2::new(20.0, top), Vec2::new(140.0, top + 10.0), Material::Brick);
            let n = w.count(Material::Brick) + w.count(Material::Mortar);
            let share = w.count(Material::Mortar) as f32 / n as f32;
            assert!((0.2..0.4).contains(&share), "about a quarter to a third of it is mortar ({share:.2})");
            let joint: Vec<((u32, u32), bool)> = w.bonds.iter().map(|b| (key(&w, b), mortar(&w, b.a as usize) || mortar(&w, b.b as usize))).collect();
            run(&mut w, 240);
            let left: std::collections::HashSet<(u32, u32)> = w.bonds.iter().map(|b| key(&w, b)).collect();
            for (k, is_joint) in joint {
                let broken = !left.contains(&k) as usize;
                if is_joint {
                    joints += 1;
                    joints_broken += broken;
                } else {
                    inside += 1;
                    inside_broken += broken;
                }
            }
        }
        let (j, b) = (joints_broken as f32 / joints as f32, inside_broken as f32 / inside as f32);
        eprintln!("brick: {:.1}% of mortar joints broke, {:.1}% of bonds inside bricks", j * 100.0, b * 100.0);
        assert!(joints_broken > 0, "it broke");
        // (A drop also crushes, and squeezed, mortar holds as well as brick: only pulled apart
        // is it weaker.)
        assert!(j > 1.5 * b, "it breaks at the mortar more than through the bricks ({j:.3} vs {b:.3})");
    }

    #[test]
    fn metal_set_down_gently_stays_apart() {
        assert!(!block_on_slab(Material::Steel, Material::Steel, 2.0, 20.0), "a block set down on a slab doesn't weld");
    }

    #[test]
    fn hot_metal_pressed_together_welds() {
        assert!(block_on_slab(Material::Iron, Material::Iron, 2.0, 1150.0), "white-hot iron set down on white-hot iron forge-welds");
    }

    #[test]
    fn separate_metal_blobs_stay_separate() {
        use crate::brush::{Area, Shape};
        for m in [Material::Steel, Material::Copper] {
            let mut w = World::new(160.0, 180.0);
            w.fill_rect(Vec2::new(30.0, 170.0), Vec2::new(130.0, 180.0), Material::Wall);
            w.fill_rect(Vec2::new(30.0, 60.0), Vec2::new(36.0, 170.0), Material::Wall);
            w.fill_rect(Vec2::new(124.0, 60.0), Vec2::new(130.0, 170.0), Material::Wall);
            // Three blobs set down one after another into the box, a little apart. (Dropped
            // from high, metal slams into metal hard enough to weld: see
            // `metal_dropped_hard_onto_metal_welds_to_it`.)
            for (k, x) in [50.0f32, 80.0, 110.0].iter().enumerate() {
                w.spawn_in(&Area::Brush { c: Vec2::new(*x, 157.0), r: 10.0, shape: Shape::Circle }, m);
                run(&mut w, 60 + 20 * k);
            }
            run(&mut w, 180);
            let big = pieces_of(&w, m, 50).0;
            let loose = loose_of(&w, m);
            // How round they still are: each piece's spread across vs down.
            eprintln!("{m:?} blobs: {big} pieces, {loose} loose");
            assert_eq!(big, 3, "{m:?}: three blobs stay three pieces ({big})");
            // (Under 2%: the run isn't exactly repeatable across thread timings, and a landing
            // can knock off a few bits more or less.)
            assert!(loose * 50 < w.count(m), "{m:?} shed grains ({loose})");
        }
    }

    /// A bar of `m` on two posts with a stone block of side `block` dropped on its middle:
    /// how many big pieces the bar ends up in, and the share of its bonds left.
    fn loaded_bar(m: Material, block: f32) -> (usize, f32) {
        // (Tall posts: the bar can't just sag till the block rests on the floor.)
        let mut w = World::new(160.0, 200.0);
        w.fill_rect(Vec2::new(30.0, 80.0), Vec2::new(38.0, 200.0), Material::Wall);
        w.fill_rect(Vec2::new(112.0, 80.0), Vec2::new(120.0, 200.0), Material::Wall);
        w.fill_rect(Vec2::new(26.0, 76.0), Vec2::new(124.0, 80.0), m);
        let links = w.links.len();
        w.fill_rect(Vec2::new(75.0 - block * 0.5, 40.0 - block), Vec2::new(75.0 + block * 0.5, 40.0), Material::Stone);
        run(&mut w, 300);
        let pieces = pieces_of(&w, m, 30).0;
        let kept = w.links.len() as f32 / links as f32;
        (pieces, kept)
    }

    #[test]
    fn a_light_load_only_bends_metal() {
        let (light, _) = loaded_bar(Material::Copper, 14.0);
        assert_eq!(light, 1, "a light block only bends it");
    }

    #[test]
    fn metal_pulled_apart_necks_and_tears() {
        use crate::brush::{Area, Shape};
        for m in [Material::Steel, Material::Copper] {
            let mut w = World::new(200.0, 100.0);
            w.params.gravity_mode = GravityMode::Off;
            w.fill_rect(Vec2::new(60.0, 47.0), Vec2::new(140.0, 53.0), m);
            run(&mut w, 10);
            // Both ends grabbed and pulled apart (the drag carries each end with the cursor).
            let left = w.grab(&Area::Brush { c: Vec2::new(64.0, 50.0), r: 5.0, shape: Shape::Square });
            let right = w.grab(&Area::Brush { c: Vec2::new(136.0, 50.0), r: 5.0, shape: Shape::Square });
            for f in 0..240 {
                let pull = 30.0 * (f as f32 / 240.0);
                w.drag = Some((left.clone(), Vec2::new(64.0 - pull, 50.0)));
                w.step(1.0 / 120.0);
                w.drag = Some((right.clone(), Vec2::new(136.0 + pull, 50.0)));
                w.step(1.0 / 120.0);
            }
            w.drag = None;
            let pieces = pieces_of(&w, m, 30).0;
            eprintln!("{m:?} bar pulled 60 units longer: {pieces} pieces");
            assert!(pieces >= 2, "{m:?} pulled far past its ductility tears in two ({pieces})");
        }
    }
}

/// How many bonds hold each piece together (`body_of` says which piece each bit is in).
fn bonds_in_pieces(bonds: &[crate::rigid::Bond], body_of: &[u32], pieces: usize) -> Vec<u32> {
    let mut count = vec![0u32; pieces];
    for b in bonds {
        let (x, y) = (body_of[b.a as usize], body_of[b.b as usize]);
        if x == y && (x as usize) < pieces {
            count[x as usize] += 1;
        }
    }
    count
}

/// How much of the speed a stone lost against a piece that broke under it, it keeps (see
/// `keep_momentum`; `STONE_KEEP` to try others). 0 = stopped dead as if the piece held.
const IMPACT_KEEP: f32 = 0.8;
/// Slower than this (units a second) a stone isn't smashing into anything, only resting.
const IMPACT_SPEED: f32 = 20.0;
