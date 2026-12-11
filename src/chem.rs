//! Chemistry: one list of reactions (`REACTIONS`), run once a frame over touching particles
//! (see `World::react`). Each says what touches what, how fast it goes, what each side
//! becomes, and what it gives off: heat, gas into the air, fire, a puff. The list is the tweak
//! sheet: rates, heats and gas amounts are all here.

use crate::sim::Material::{self, *};

/// What one side of a reaction becomes.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Out {
    /// Unchanged (it only helps, or is spent a little at a time: see `uses`).
    Same,
    /// Used up: gone from the world.
    Gone,
    Into(Material),
}

/// What the first side has to have beside it.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum With {
    /// A particle of this touching it.
    Touch(Material),
    /// This gas in the air where it is (chlorine is only ever in the air).
    Air(Material),
}

#[derive(Clone, Copy, Debug)]
pub struct Reaction {
    pub a: Material,
    pub b: With,
    /// The coldest (deg C) `a` reacts at.
    pub min_temp: f32,
    /// Chance a second (each particle of `a` with any `b` beside it), or with `steady`, the
    /// share of the way a second: it reacts once that adds up to 1.
    pub rate: f32,
    pub steady: bool,
    pub a_to: Out,
    pub b_to: Out,
    /// Degrees both sides warm by (both then at the hotter one's heat plus this).
    pub heat: f32,
    /// Gas let into the air (and how many particles' worth).
    pub gas: Option<(Material, f32)>,
    /// Fire put into the air where it happens (lights what it gave off).
    pub flash: f32,
    /// A puff of pressure (as a Blast tool's).
    pub puff: f32,
    /// A kick (units/s) to `a`, any way up: sodium skitters.
    pub kick: f32,
    /// How many times `a` reacts before it becomes `a_to` (counted in `progress`; 1 or less:
    /// at once).
    pub uses: u8,
}

const BASE: Reaction = Reaction {
    a: Water,
    b: With::Touch(Water),
    min_temp: f32::NEG_INFINITY,
    rate: 0.0,
    steady: false,
    a_to: Out::Same,
    b_to: Out::Same,
    heat: 0.0,
    gas: None,
    flash: 0.0,
    puff: 0.0,
    kick: 0.0,
    uses: 1,
};

// --- The tweak sheet ---

/// Iron in water rusts through in about this many seconds.
pub const RUST_SECONDS: f32 = 30.0;
/// Chance a second that touching molten metals (or molten iron and carbon) mix.
pub const ALLOY_RATE: f32 = 12.0;
/// How many bits of metal (or stone, or wood) one bit of acid eats before it's spent (into
/// salt water).
pub const ACID_BITES: u8 = 3;
/// How fast acid eats each metal (chance a second, for a bit of acid touching it): the more
/// reactive, the faster.
pub const ACID_ON_SODIUM: f32 = 40.0;
pub const ACID_ON_IRON: f32 = 0.8;
pub const ACID_ON_STEEL: f32 = 0.6;
pub const ACID_ON_TIN: f32 = 0.4;
pub const ACID_ON_BRONZE: f32 = 0.2;
pub const ACID_ON_COPPER: f32 = 0.06;
/// Heat acid eating metal gives off (deg C), and the hydrogen it lets out (particles' worth).
pub const ACID_METAL_HEAT: f32 = 15.0;
pub const ACID_HYDROGEN: f32 = 0.5;
/// Acid on stone and gravel: how fast it wears them (stone to gravel, gravel away), and the
/// carbon dioxide it fizzes off.
pub const ACID_ON_STONE: f32 = 0.3;
pub const ACID_CO2: f32 = 0.3;
/// Acid on wood, fabric, string and coal: how fast it chars them to ash, and its heat.
pub const ACID_CHAR: f32 = 1.0;
pub const ACID_CHAR_HEAT: f32 = 20.0;
/// Sodium in water: how fast, its heat (deg C, into both), the hydrogen it lets out, the fire
/// flashed into the air (which lights that hydrogen: the bang), the puff, and the kick that
/// sends it skittering.
pub const SODIUM_WATER: f32 = 30.0;
pub const SODIUM_HEAT: f32 = 60.0;
pub const SODIUM_HYDROGEN: f32 = 1.0;
pub const SODIUM_FLASH: f32 = 0.5;
pub const SODIUM_PUFF: f32 = 1500.0;
pub const SODIUM_KICK: f32 = 40.0;
/// Lye and acid neutralise into salt water: how fast, and the heat.
pub const NEUTRALISE: f32 = 6.0;
pub const NEUTRALISE_HEAT: f32 = 30.0;
/// Salt dissolving in water (chance a second).
pub const DISSOLVE: f32 = 2.0;
/// Sodium burning in chlorine into salt: how fast, the heat, and the chlorine it takes
/// (particles' worth from the air).
pub const SODIUM_CHLORINE: f32 = 5.0;
pub const SODIUM_CHLORINE_HEAT: f32 = 150.0;
pub const CHLORINE_TAKEN: f32 = 0.5;
/// Strong acid meeting water gets hot: how fast (chance a second), the heat (deg C, into both,
/// on top of the hotter one's), and how many bits of water one bit of acid heats before it is
/// diluted into plain water. Three bites at 120 boil the water it keeps hitting.
pub const ACID_DILUTE: f32 = 4.0;
pub const ACID_DILUTE_HEAT: f32 = 120.0;
pub const ACID_DILUTE_BITES: u8 = 3;

const fn rust() -> Reaction {
    Reaction { a: Iron, b: With::Touch(Water), rate: 1.0 / RUST_SECONDS, steady: true, a_to: Out::Into(Rust), ..BASE }
}
const fn alloy(a: Material, b: Material, to: Material) -> Reaction {
    Reaction { a, b: With::Touch(b), rate: ALLOY_RATE, a_to: Out::Into(to), b_to: Out::Into(to), ..BASE }
}
const fn acid_on(metal: Material, rate: f32) -> Reaction {
    Reaction {
        a: Acid, b: With::Touch(metal), rate, a_to: Out::Into(SaltWater), b_to: Out::Gone,
        heat: ACID_METAL_HEAT, gas: Some((Hydrogen, ACID_HYDROGEN)), uses: ACID_BITES, ..BASE
    }
}
const fn acid_wears(rock: Material, into: Out) -> Reaction {
    Reaction { a: Acid, b: With::Touch(rock), rate: ACID_ON_STONE, a_to: Out::Into(SaltWater), b_to: into, gas: Some((CarbonDioxide, ACID_CO2)), uses: ACID_BITES, ..BASE }
}
const fn acid_chars(what: Material) -> Reaction {
    Reaction { a: Acid, b: With::Touch(what), rate: ACID_CHAR, a_to: Out::Into(SaltWater), b_to: Out::Into(Ash), heat: ACID_CHAR_HEAT, uses: ACID_BITES, ..BASE }
}
const fn sodium_water(sodium: Material) -> Reaction {
    Reaction {
        a: sodium, b: With::Touch(Water), rate: SODIUM_WATER, a_to: Out::Into(Lye), b_to: Out::Gone,
        heat: SODIUM_HEAT, gas: Some((Hydrogen, SODIUM_HYDROGEN)), flash: SODIUM_FLASH, puff: SODIUM_PUFF, kick: SODIUM_KICK, ..BASE
    }
}
/// (Lye is mostly water: sodium wrapped in the lye it made keeps going through it.)
const fn sodium_lye(sodium: Material) -> Reaction {
    Reaction { b: With::Touch(Lye), b_to: Out::Same, ..sodium_water(sodium) }
}
const fn sodium_chlorine(sodium: Material) -> Reaction {
    Reaction { a: sodium, b: With::Air(Chlorine), rate: SODIUM_CHLORINE, a_to: Out::Into(Salt), heat: SODIUM_CHLORINE_HEAT, ..BASE }
}

/// Every reaction. For a particle, the first whose `a` it is and whose `b` is beside it is the
/// one it tries this frame.
pub const REACTIONS: &[Reaction] = &[
    rust(),
    // Steel: carbon (coal, coal dust, or ash) dissolved in molten iron; bronze: copper and tin.
    alloy(MoltenIron, Coal, MoltenSteel),
    alloy(MoltenIron, CoalDust, MoltenSteel),
    alloy(MoltenIron, Ash, MoltenSteel),
    alloy(MoltenCopper, MoltenTin, MoltenBronze),
    // Acid eats metals, the more reactive the faster, fizzing hydrogen.
    acid_on(Sodium, ACID_ON_SODIUM),
    acid_on(MoltenSodium, ACID_ON_SODIUM),
    acid_on(Iron, ACID_ON_IRON),
    acid_on(Steel, ACID_ON_STEEL),
    acid_on(Tin, ACID_ON_TIN),
    acid_on(Bronze, ACID_ON_BRONZE),
    acid_on(Copper, ACID_ON_COPPER),
    // Wears stone slowly (to gravel, then away), fizzing carbon dioxide.
    acid_wears(Stone, Out::Into(Gravel)),
    acid_wears(Gravel, Out::Gone),
    // Chars wood, cloth, string and coal to ash.
    acid_chars(Wood),
    acid_chars(Fabric),
    acid_chars(String),
    acid_chars(Coal),
    // Acid meeting water: heat (it boils), and the acid is diluted away. (After what it eats:
    // acid on metal under water still eats it.) The water is "into water" only so it takes the heat.
    Reaction { a: Acid, b: With::Touch(Water), rate: ACID_DILUTE, a_to: Out::Into(Water), b_to: Out::Into(Water), heat: ACID_DILUTE_HEAT, uses: ACID_DILUTE_BITES, ..BASE },
    // Lye and acid: salt water.
    Reaction { a: Lye, b: With::Touch(Acid), rate: NEUTRALISE, a_to: Out::Into(SaltWater), b_to: Out::Into(SaltWater), heat: NEUTRALISE_HEAT, ..BASE },
    // Sodium in water: lye, hydrogen, and a bang.
    sodium_water(Sodium),
    sodium_water(MoltenSodium),
    sodium_lye(Sodium),
    sodium_lye(MoltenSodium),
    // Salt dissolves.
    Reaction { a: Salt, b: With::Touch(Water), rate: DISSOLVE, a_to: Out::Gone, b_to: Out::Into(SaltWater), ..BASE },
    // Sodium burns in chlorine into salt.
    sodium_chlorine(Sodium),
    sodium_chlorine(MoltenSodium),
];

/// Whether `m` starts any reaction (cached).
pub fn reacts(m: Material) -> bool {
    static STARTS: std::sync::OnceLock<Vec<bool>> = std::sync::OnceLock::new();
    STARTS.get_or_init(|| Material::ALL.iter().map(|&m| REACTIONS.iter().any(|r| r.a == m)).collect())[m as usize]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::World;
    use glam::Vec2;

    /// `frames` of chemistry alone (no motion, no heat flow) at 60 a second.
    fn react(w: &mut World, frames: usize) {
        for _ in 0..frames {
            w.refresh_neighbors();
            w.progress.resize(w.len(), 0.0);
            w.react(1.0 / 60.0);
        }
    }

    /// A row of `m` from x0 to x1 (a unit apart) at height y.
    fn row(w: &mut World, x0: f32, x1: f32, y: f32, m: Material) {
        let mut x = x0;
        while x <= x1 + 1e-3 {
            w.add(Vec2::new(x, y), m, Vec2::ZERO);
            x += 1.0;
        }
    }

    #[test]
    fn acid_eats_a_steel_plate_a_few_bits_a_drop_and_is_spent() {
        let mut w = World::new(60.0, 60.0);
        // One bit of acid in a pit in the plate, four bits of steel touching it.
        for y in [29.0, 31.0] {
            row(&mut w, 20.0, 24.0, y, Steel);
        }
        row(&mut w, 20.0, 21.0, 30.0, Steel);
        row(&mut w, 23.0, 24.0, 30.0, Steel);
        let plate = w.count(Steel);
        w.add(Vec2::new(22.0, 30.0), Acid, Vec2::ZERO);
        react(&mut w, 600);
        let ate = plate - w.count(Steel);
        assert_eq!(ate, ACID_BITES as usize, "ate {ate} of {plate}: a drop's worth");
        assert_eq!(w.count(Acid), 0, "spent");
        assert_eq!(w.count(SaltWater), 1, "into salt water");
    }

    #[test]
    fn acid_meeting_water_boils_it_and_is_diluted() {
        let mut w = World::new(60.0, 60.0);
        row(&mut w, 18.0, 21.0, 30.0, Water);
        row(&mut w, 23.0, 26.0, 30.0, Water);
        w.add(Vec2::new(22.0, 30.0), Acid, Vec2::ZERO);
        react(&mut w, 600);
        assert_eq!(w.count(Acid), 0, "diluted");
        assert_eq!(w.count(Water), 9, "into water");
        let hottest = (0..w.len()).map(|i| w.temp[i]).fold(f32::MIN, f32::max);
        // Past boiling and its latent heat: it goes to steam.
        assert!(hottest > 100.0 + Water.props().latent, "hottest {hottest}");
    }

    #[test]
    fn glass_holds_acid() {
        let mut w = World::new(60.0, 60.0);
        row(&mut w, 20.0, 30.0, 31.0, Glass);
        row(&mut w, 20.0, 30.0, 30.0, Acid);
        let (glass, acid) = (w.count(Glass), w.count(Acid));
        react(&mut w, 600);
        assert_eq!(w.count(Glass), glass);
        assert_eq!(w.count(Acid), acid);
    }

    #[test]
    fn lye_and_acid_make_salt_water() {
        let mut w = World::new(60.0, 60.0);
        row(&mut w, 20.0, 29.0, 30.0, Lye);
        row(&mut w, 20.0, 29.0, 31.0, Acid);
        react(&mut w, 300);
        assert_eq!(w.count(SaltWater), 20, "all neutralised");
    }

    #[test]
    fn salt_dissolves_in_water() {
        let mut w = World::new(60.0, 60.0);
        row(&mut w, 20.0, 29.0, 31.0, Water);
        row(&mut w, 22.0, 25.0, 30.0, Salt);
        react(&mut w, 300);
        assert_eq!(w.count(Salt), 0, "all dissolved");
        assert_eq!(w.count(SaltWater), 4);
        assert_eq!(w.count(Water), 6);
    }

    #[test]
    fn iron_in_water_still_rusts_in_about_thirty_seconds() {
        let mut w = World::new(60.0, 60.0);
        row(&mut w, 20.0, 29.0, 30.0, Water);
        w.add(Vec2::new(24.0, 31.0), Iron, Vec2::ZERO);
        react(&mut w, (60.0 * RUST_SECONDS * 0.8) as usize);
        assert_eq!(w.count(Rust), 0, "not yet at 80%");
        react(&mut w, (60.0 * RUST_SECONDS * 0.4) as usize);
        assert_eq!(w.count(Rust), 1, "by 120%");
    }

    #[test]
    fn molten_copper_and_tin_still_make_bronze() {
        let mut w = World::new(60.0, 60.0);
        row(&mut w, 20.0, 29.0, 30.0, MoltenCopper);
        row(&mut w, 20.0, 29.0, 31.0, MoltenTin);
        react(&mut w, 120);
        assert!(w.count(MoltenBronze) > 0);
    }

    #[test]
    fn sodium_in_water_makes_lye() {
        let mut w = World::new(60.0, 60.0);
        row(&mut w, 20.0, 29.0, 31.0, Water);
        row(&mut w, 23.0, 25.0, 30.0, Sodium);
        react(&mut w, 120);
        assert_eq!(w.count(Sodium), 0);
        assert_eq!(w.count(Lye), 3);
        assert_eq!(w.count(Water), 7, "each took a bit of water");
    }

    #[test]
    fn sodium_reacting_through_its_lye_doesnt_stack_heat() {
        // Layers of sodium on water: each layer reacts through the lye the last one made.
        let mut w = World::new(60.0, 60.0);
        row(&mut w, 20.0, 29.0, 34.0, Water);
        for y in [30.0, 31.0, 32.0, 33.0] {
            row(&mut w, 20.0, 29.0, y, Sodium);
        }
        react(&mut w, 600);
        assert_eq!(w.count(Sodium), 0, "all reacted");
        let hottest = w.temp.iter().copied().fold(f32::MIN, f32::max);
        assert!(hottest < 20.0 + 2.0 * SODIUM_HEAT, "hottest {hottest}: the heat stacked layer on layer");
    }

    #[test]
    fn only_listed_materials_start_reactions() {
        assert!(reacts(Acid) && reacts(Iron) && reacts(Sodium));
        assert!(!reacts(Glass) && !reacts(Water) && !reacts(Wall));
    }
}
