//! What can be painted, as the UI shows it: categories (the icon rail), each a list of
//! materials for the strip; and every material's family, its states from coolest to hottest
//! (water: ice, water, steam), which Alt + scroll steps through. Every material is in exactly
//! one family. And the search over it all.

use crate::sim::Material;

/// A family of states of one substance, coolest first.
pub struct Family {
    pub name: &'static str,
    pub states: &'static [Material],
}

/// The categories on the icon rail (the tools have a rail of their own, see `hud.rs`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Category {
    Powder,
    Liquids,
    Solid,
    Flexible,
    Fire,
    Gas,
    Electricity,
    Radiation,
    Special,
}

impl Category {
    pub const ALL: [Category; 9] =
        [Category::Powder, Category::Liquids, Category::Solid, Category::Flexible, Category::Fire, Category::Gas, Category::Electricity, Category::Radiation, Category::Special];

    pub fn name(self) -> &'static str {
        match self {
            Category::Powder => "Powder",
            Category::Liquids => "Liquids",
            Category::Solid => "Solid",
            Category::Flexible => "Flexible",
            Category::Fire => "Fire",
            Category::Gas => "Gas",
            Category::Electricity => "Electricity",
            Category::Radiation => "Radiation",
            Category::Special => "Special",
        }
    }

    /// What the strip shows for this category, in order. (A material's other states are a
    /// scroll away: see `Family`.)
    pub fn entries(self) -> &'static [Material] {
        use Material::*;
        match self {
            Category::Powder => &[Sand, Gravel, Ash, CoalDust, Rust, Mortar, Salt],
            Category::Liquids => &[Water, Oil, Acid, Lye, SaltWater],
            Category::Solid => &[Iron, Steel, Copper, Tin, Bronze, Sodium, Stone, Wood, Wax, Coal, Ceramic, Glass, PressedIce],
            Category::Flexible => &[String, Fabric, Rubber, Brick],
            Category::Fire => &[Fire, Plasma, Gunpowder, Tnt],
            Category::Gas => &[CarbonDioxide, Steam, Oxygen, Hydrogen, Helium, Chlorine, Smoke],
            Category::Electricity => &[Battery],
            Category::Radiation => &[Photon, Lamp, Laser],
            Category::Special => &[Wall, Clone, Void, Pump, Vacuum],
        }
    }
}

/// Every family, each with its states coolest first. (Sand and glass are both cold: sand,
/// then the glass it melts and sets into.)
pub const FAMILIES: &[Family] = {
    use Material::*;
    &[
        Family { name: "Sand", states: &[Sand, Glass, MoltenGlass, GlassVapour] },
        Family { name: "Rock", states: &[Stone, Lava, RockVapour] },
        Family { name: "Gravel", states: &[Gravel] },
        Family { name: "Ash", states: &[Ash] },
        Family { name: "Coal", states: &[Coal, CoalDust, CarbonVapour] },
        Family { name: "Rust", states: &[Rust] },
        Family { name: "Mortar", states: &[Mortar] },
        Family { name: "Water", states: &[Ice, Water, Steam] },
        Family { name: "Oil", states: &[FrozenOil, Oil, OilVapour] },
        Family { name: "Iron", states: &[Iron, MoltenIron, IronVapour] },
        Family { name: "Steel", states: &[Steel, MoltenSteel, SteelVapour] },
        Family { name: "Copper", states: &[Copper, MoltenCopper, CopperVapour] },
        Family { name: "Tin", states: &[Tin, MoltenTin, TinVapour] },
        Family { name: "Bronze", states: &[Bronze, MoltenBronze, BronzeVapour] },
        Family { name: "Wood", states: &[Wood] },
        Family { name: "Wax", states: &[Wax, MoltenWax, WaxVapour] },
        Family { name: "Rubber", states: &[Rubber, MoltenRubber] },
        Family { name: "Brick", states: &[Brick] },
        Family { name: "Ceramic", states: &[Ceramic, MoltenCeramic, CeramicVapour] },
        Family { name: "String", states: &[String] },
        Family { name: "Fabric", states: &[Fabric] },
        Family { name: "Fire", states: &[Fire] },
        Family { name: "Plasma", states: &[Plasma] },
        Family { name: "Gunpowder", states: &[Gunpowder] },
        Family { name: "TNT", states: &[Tnt] },
        Family { name: "Carbon dioxide", states: &[DryIce, CarbonDioxide] },
        Family { name: "Oxygen", states: &[SolidOxygen, LiquidOxygen, Oxygen] },
        Family { name: "Hydrogen", states: &[SolidHydrogen, LiquidHydrogen, Hydrogen] },
        Family { name: "Helium", states: &[SolidHelium, SuperfluidHelium, LiquidHelium, Helium] },
        Family { name: "Acid", states: &[Acid] },
        Family { name: "Sodium", states: &[Sodium, MoltenSodium] },
        Family { name: "Lye", states: &[Lye] },
        Family { name: "Salt", states: &[Salt] },
        Family { name: "Salt water", states: &[SaltWater] },
        Family { name: "Chlorine", states: &[Chlorine] },
        Family { name: "Pressure ice", states: &[PressedIce] },
        Family { name: "Smoke", states: &[Smoke] },
        Family { name: "Battery", states: &[Battery] },
        Family { name: "Photon", states: &[Photon] },
        Family { name: "Lamp", states: &[Lamp] },
        Family { name: "Laser", states: &[Laser] },
        Family { name: "Wall", states: &[Wall] },
        Family { name: "Clone", states: &[Clone] },
        Family { name: "Void", states: &[Void] },
        Family { name: "Pump", states: &[Pump] },
        Family { name: "Vacuum", states: &[Vacuum] },
    ]
};

/// The family `m` is a state of.
pub fn family(m: Material) -> &'static Family {
    FAMILIES.iter().find(|f| f.states.contains(&m)).expect("every material is in a family")
}

/// The next state of `m`'s family, a step hotter (`steps` > 0) or cooler (< 0), stopping at
/// the ends.
pub fn step_state(m: Material, steps: i32) -> Material {
    let f = family(m);
    let k = f.states.iter().position(|&s| s == m).unwrap_or(0) as i32;
    f.states[(k + steps).clamp(0, f.states.len() as i32 - 1) as usize]
}

/// Whether `entry` on the strip stands for `m`: it is `m`, or `m` is another state of its
/// family that isn't on the strip itself (glass for sand, ice for water and steam).
pub fn stands_for(entry: Material, m: Material) -> bool {
    entry == m || (!is_entry(m) && family(entry).states.contains(&m))
}

fn is_entry(m: Material) -> bool {
    Category::ALL.iter().any(|c| c.entries().contains(&m))
}

/// The category `m` is shown in (where it, or the entry standing for it, is on the strip).
pub fn category_of(m: Material) -> Category {
    Category::ALL
        .into_iter()
        .find(|c| c.entries().iter().any(|&e| stands_for(e, m)))
        .expect("every family has an entry on the strip")
}

/// Materials whose name (or whose family's name) contains `query`, ignoring case: best
/// matches first (a name that starts with the query before one that only contains it). At
/// most `limit`.
pub fn search(query: &str, limit: usize) -> Vec<Material> {
    let q = query.trim().to_lowercase();
    if q.is_empty() {
        return Vec::new();
    }
    let mut hits: Vec<(u8, Material)> = Vec::new();
    for f in FAMILIES {
        let fam = f.name.to_lowercase();
        // (The family's everyday state first: water before ice and steam.)
        let mut states: Vec<Material> = f.states.to_vec();
        if let Some(k) = states.iter().position(|&m| is_entry(m)) {
            let e = states.remove(k);
            states.insert(0, e);
        }
        for m in states {
            let name = m.name().to_lowercase();
            let rank = if name.starts_with(&q) {
                0
            } else if name.contains(&q) {
                1
            } else if fam.starts_with(&q) {
                2
            } else if fam.contains(&q) {
                3
            } else {
                continue;
            };
            hits.push((rank, m));
        }
    }
    hits.sort_by_key(|h| h.0);
    hits.into_iter().map(|h| h.1).take(limit).collect()
}

impl Material {
    /// A short code of at most four letters, for the material strip (as in Powder Toy).
    pub fn code(self) -> &'static str {
        use Material::*;
        match self {
            Sand => "SAND",
            Water => "WATR",
            Wall => "WALL",
            Ice => "ICE",
            Steam => "STEM",
            Lava => "LAVA",
            Stone => "STNE",
            Glass => "GLAS",
            MoltenGlass => "MGLS",
            Wood => "WOOD",
            Oil => "OIL",
            Fire => "FIRE",
            Smoke => "SMKE",
            Ash => "ASH",
            Gunpowder => "GUN",
            Tnt => "TNT",
            Pump => "PUMP",
            Vacuum => "VACU",
            String => "STRG",
            Fabric => "FABR",
            Rubber => "RBBR",
            Wax => "WAX",
            MoltenWax => "MWAX",
            Iron => "IRON",
            MoltenIron => "MIRN",
            Steel => "STEL",
            MoltenSteel => "MSTL",
            Copper => "COPR",
            MoltenCopper => "MCPR",
            Tin => "TIN",
            MoltenTin => "MTIN",
            Bronze => "BRNZ",
            MoltenBronze => "MBRZ",
            Rust => "RUST",
            MoltenRubber => "MRBR",
            Clone => "CLNE",
            Void => "VOID",
            Brick => "BRCK",
            Mortar => "MORT",
            Plasma => "PLSM",
            GlassVapour => "GLSV",
            RockVapour => "RCKV",
            IronVapour => "IRNV",
            SteelVapour => "STLV",
            CopperVapour => "CPRV",
            TinVapour => "TINV",
            BronzeVapour => "BRZV",
            WaxVapour => "WAXV",
            OilVapour => "OILV",
            FrozenOil => "FOIL",
            Ceramic => "CRMC",
            MoltenCeramic => "MCRM",
            CeramicVapour => "CRMV",
            Oxygen => "OXYG",
            LiquidOxygen => "LOXY",
            SolidOxygen => "SOXY",
            Hydrogen => "HYGN",
            LiquidHydrogen => "LHYG",
            SolidHydrogen => "SHYG",
            Coal => "COAL",
            DryIce => "DICE",
            CarbonDioxide => "CO2",
            Battery => "BTRY",
            Lamp => "LAMP",
            Laser => "LASR",
            Photon => "PHOT",
            CoalDust => "CDST",
            CarbonVapour => "CRBV",
            Gravel => "GRVL",
            Helium => "HELM",
            LiquidHelium => "LHEL",
            SuperfluidHelium => "SHEL",
            SolidHelium => "FHEL",
            Acid => "ACID",
            Sodium => "SODM",
            MoltenSodium => "MSOD",
            Lye => "LYE",
            Salt => "SALT",
            SaltWater => "BRNE",
            Chlorine => "CHLR",
            PressedIce => "PICE",
        }
    }

    /// One line on what it is and what it does, shown when it is picked or hovered.
    pub fn about(self) -> &'static str {
        use Material::*;
        match self {
            Sand => "Fine grains that pile up and pour; melts into molten glass at 1,700 °C.",
            Water => "Flows and pools; boils into steam at 100 °C, freezes into ice at 0 °C. Conducts electricity.",
            Wall => "A fixed, unbreakable block. Nothing moves it, heat or blast.",
            Ice => "Frozen water: a solid that floats, cracks under a hard hit and melts at 0 °C.",
            Steam => "Water vapour: rises, and condenses back into rain as it cools below 90 °C.",
            Lava => "Molten rock: thick and glowing, it sets into stone as it cools below 1,100 °C.",
            Stone => "Tough rigid rock. Breaks into rubble, wears to sand in flowing water, melts into lava.",
            Glass => "Rigid and brittle: shatters into shards, bends light into a rainbow. Melts at 1,500 °C.",
            MoltenGlass => "Glowing, thick and stringy; sets into glass below 1,400 °C.",
            Wood => "A light solid that floats and splinters along its grain; burns slowly into ash.",
            Oil => "A light liquid that floats on water, catches easily and burns away fast.",
            Fire => "A flame: rises, heats what it touches and sets fuel alight.",
            Smoke => "A dark gas that rises and thins out until it is gone.",
            Ash => "A light grey powder left by fire; it blows about, and melts into glass if heated hard.",
            Gunpowder => "Carries its own oxygen: lit, a pile burns through in a fizzing rush that throws things.",
            Tnt => "A solid charge that goes off all at once when heated or hit by a blast.",
            Pump => "A fixed block that pumps air in: seal it inside something and it bursts.",
            Vacuum => "A fixed block that sucks the air out: sealed inside something, it caves in.",
            String => "A rope that hangs and swings; tie it to things. It burns.",
            Fabric => "Woven cloth that drapes and tears; it burns.",
            Rubber => "A springy solid that squashes and bounces back; melts into a black goo.",
            Wax => "A soft solid that melts at 62 °C into a runny liquid; it burns like a candle.",
            MoltenWax => "Melted wax: runs, and sets again as it cools; it burns.",
            Iron => "A strong metal that bends before it breaks; rusts in water, melts at 1,538 °C.",
            MoltenIron => "Glowing liquid iron; with coal it makes steel. Sets below 1,500 °C.",
            Steel => "The strongest metal: stiff, slow to bend. Melts at 1,450 °C.",
            MoltenSteel => "Glowing liquid steel; sets below 1,420 °C.",
            Copper => "A soft metal that conducts heat and electricity best. Melts at 1,085 °C.",
            MoltenCopper => "Glowing liquid copper; mixed with molten tin it makes bronze.",
            Tin => "A soft metal that melts easily, at 232 °C.",
            MoltenTin => "Liquid tin; mixed with molten copper it makes bronze.",
            Bronze => "An alloy of copper and tin: harder than either. Melts at 950 °C.",
            MoltenBronze => "Glowing liquid bronze; sets below 930 °C.",
            Rust => "What iron becomes in water: a weak, crumbly red powder.",
            MoltenRubber => "Melted rubber: a sticky black goo that burns.",
            Clone => "A fixed block that makes particles from its open sides: pick what it makes.",
            Void => "A fixed block that takes away what touches it: pick what it eats.",
            Brick => "Laid in courses; bonds with mortar into walls. Tough and heatproof.",
            Mortar => "Binds bricks together into one wall.",
            Plasma => "Matter so hot its atoms come apart: above 8,000 °C anything turns to plasma.",
            GlassVapour => "Boiled glass: a hot haze that condenses back as it cools.",
            RockVapour => "Boiled rock: a hot haze that condenses back into lava.",
            IronVapour => "Boiled iron: a hot haze that condenses back into molten iron.",
            SteelVapour => "Boiled steel: a hot haze that condenses back into molten steel.",
            CopperVapour => "Boiled copper: a green-tinged haze that condenses back as it cools.",
            TinVapour => "Boiled tin: a hot haze that condenses back into molten tin.",
            BronzeVapour => "Boiled bronze: a hot haze that condenses back into molten bronze.",
            WaxVapour => "Boiled wax: a pale haze that condenses back, and burns.",
            OilVapour => "Boiled oil: a haze that condenses back, and catches easily.",
            FrozenOil => "Oil frozen solid below -40 °C.",
            Ceramic => "Fired clay: hard, heatproof and brittle; it insulates heat and electricity.",
            MoltenCeramic => "Molten ceramic, past 1,800 °C; sets again below 1,750 °C.",
            CeramicVapour => "Boiled ceramic: a hot haze that condenses back as it cools.",
            Oxygen => "Makes what burns beside it burn faster and hotter, and is used up.",
            LiquidOxygen => "Pale blue liquid oxygen, below -183 °C.",
            SolidOxygen => "Pale blue frozen oxygen, below -218 °C.",
            Hydrogen => "The lightest gas, rising fast; lit, it burns into steam in a bang.",
            LiquidHydrogen => "Liquid hydrogen, below -253 °C: so light it floats on anything.",
            SolidHydrogen => "Frozen hydrogen, below -259 °C.",
            Coal => "A brittle black solid: burns long and hot to a little ash, and makes steel of iron.",
            DryIce => "Frozen carbon dioxide: turns straight to gas above -78.5 °C.",
            CarbonDioxide => "A heavy gas that pools along the floor and smothers fires.",
            Battery => "A fixed block that keeps sparking the conductors it touches.",
            Lamp => "A fixed block that shines white light all round.",
            Laser => "A fixed block that fires a beam of light the way it was drawn.",
            Photon => "Light: travels in straight lines, reflects off metal, bends through glass and water.",
            CoalDust => "Coal ground fine: blows in the wind, and goes up in a quick flash.",
            CarbonVapour => "Carbon boiled off at 3,642 °C; condenses back into coal dust as it cools.",
            Gravel => "Broken stone: heavy, coarse and grippy. Piles steeply, wears to sand in flowing water, melts into lava.",
            Helium => "The second lightest gas: shoots up, and never burns. Cooled below -269 °C it rains out as liquid helium.",
            LiquidHelium => "Helium below -269 °C. Colder still (-271 °C) it becomes a superfluid; squeezed past 25 atmospheres it freezes.",
            SuperfluidHelium => "Helium below -271 °C: no friction at all. It creeps up the walls of its cup, over the rim and away.",
            SolidHelium => "Helium frozen by pressure: only below -270 °C and squeezed past 25 atmospheres. Let go, it melts.",
            Acid => "Eats metal (sodium and iron fast, copper barely), fizzing hydrogen; wears stone; chars wood and cloth. Glass, ceramic, wax and rubber hold it.",
            Sodium => "A soft, light metal. In water it fizzes, skitters and bangs, leaving lye. Burns orange; melts at 98 °C.",
            MoltenSodium => "Sodium melted above 98 °C: still bangs in water.",
            Lye => "Sodium hydroxide in water: what sodium leaves behind. Mixed with acid, both become salt water.",
            Salt => "Dissolves into water as salt water. Left behind when salt water boils dry.",
            SaltWater => "Water with salt in it: freezes colder (-10 °C), carries current well, leaves salt when boiled dry. Current through it gives chlorine and hydrogen.",
            Chlorine => "A heavy green gas that sinks and pools. Sodium burns in it into salt.",
            PressedIce => "Water squeezed solid under 20 atmospheres or more, even warm (up to 40 °C). Let go, it melts.",
        }
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_material_is_in_one_family_and_on_the_strip() {
        for m in Material::ALL {
            let count = FAMILIES.iter().filter(|f| f.states.contains(&m)).count();
            assert_eq!(count, 1, "{m:?} is in {count} families");
            // Every material can be reached: on the strip, or a scroll from an entry.
            let _ = category_of(m);
        }
        for c in Category::ALL {
            for &e in c.entries() {
                assert_eq!(Category::ALL.iter().filter(|c| c.entries().contains(&e)).count(), 1, "{e:?} is on the strip twice");
            }
        }
    }

    #[test]
    fn states_run_coolest_to_hottest_and_alt_scroll_steps_through_them() {
        use Material::*;
        assert_eq!(step_state(Water, -1), Ice);
        assert_eq!(step_state(Water, 1), Steam);
        assert_eq!(step_state(Steam, 1), Steam, "stops at the hottest");
        assert_eq!(step_state(Ice, -3), Ice, "and at the coolest");
        assert_eq!(step_state(Sand, 1), Glass);
        assert_eq!(step_state(Wall, 1), Wall, "a single state stays");
        // Where it has melting points, each state is hotter than the one before.
        for f in FAMILIES {
            for w in f.states.windows(2) {
                let (a, b) = (w[0].props(), w[1].props());
                if let (Some(up), Some(down)) = (a.melt, b.freeze) {
                    assert!(down.at <= up.at + 1.0 && up.at > -300.0, "{}: {:?} then {:?}", f.name, w[0], w[1]);
                }
            }
        }
        // Molten glass stands for sand on the strip, ice for water; glass and coal dust are
        // entries of their own.
        assert!(stands_for(Sand, MoltenGlass) && stands_for(Water, Ice) && !stands_for(Sand, Glass) && !stands_for(Coal, CoalDust));
        assert_eq!(category_of(Glass), Category::Solid);
        assert_eq!(category_of(MoltenGlass), Category::Powder);
        assert_eq!(category_of(Steam), Category::Gas);
    }

    #[test]
    fn every_material_has_a_short_unique_code_and_a_description() {
        let mut seen = std::collections::HashSet::new();
        for m in Material::ALL {
            let code = m.code();
            assert!(!code.is_empty() && code.chars().count() <= 4, "{m:?}: {code}");
            assert!(seen.insert(code), "{code} is used twice");
            assert!(!m.about().is_empty(), "{m:?} has no description");
        }
    }

    #[test]
    fn search_finds_states_and_substances() {
        assert_eq!(search("steam", 8).first(), Some(&Material::Steam));
        let cop = search("cop", 8);
        assert!(cop.contains(&Material::Copper) && cop.contains(&Material::MoltenCopper), "{cop:?}");
        assert_eq!(cop[0], Material::Copper, "the plain name first");
        assert!(search("zzz", 8).is_empty());
        assert_eq!(search("STEAM", 8).first(), Some(&Material::Steam), "case is ignored");
        // A family's name finds all its states (water: water, ice, steam).
        let water = search("water", 8);
        assert!(water.contains(&Material::Ice) && water.contains(&Material::Steam), "{water:?}");
    }
}
