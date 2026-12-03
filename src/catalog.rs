//! What can be painted, as the UI shows it: categories (the icon rail), each holding
//! substances, each with its states (water: water, ice, steam), everyday state first. Every
//! material is in it exactly once. And the search over it.

use crate::sim::Material;

/// A substance: its name and its states, everyday state first.
pub struct Substance {
    pub name: &'static str,
    pub states: &'static [Material],
}

/// The categories on the icon rail (the tools have one of their own, see `app.rs`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Category {
    Earth,
    Water,
    Metal,
    Fire,
    Gas,
    Soft,
    Build,
    Power,
}

impl Category {
    pub const ALL: [Category; 8] = [Category::Earth, Category::Water, Category::Metal, Category::Fire, Category::Gas, Category::Soft, Category::Build, Category::Power];

    pub fn name(self) -> &'static str {
        match self {
            Category::Earth => "Earth",
            Category::Water => "Water",
            Category::Metal => "Metal",
            Category::Fire => "Fire",
            Category::Gas => "Gas",
            Category::Soft => "Soft",
            Category::Build => "Build",
            Category::Power => "Power",
        }
    }

    pub fn substances(self) -> &'static [Substance] {
        use Material::*;
        match self {
            Category::Earth => &[
                Substance { name: "Sand", states: &[Sand, MoltenGlass, Glass, GlassVapour] },
                Substance { name: "Rock", states: &[Stone, Lava, RockVapour] },
                Substance { name: "Ash", states: &[Ash] },
                Substance { name: "Coal", states: &[Coal] },
            ],
            Category::Water => &[Substance { name: "Water", states: &[Water, Ice, Steam] }, Substance { name: "Oil", states: &[Oil, FrozenOil, OilVapour] }],
            Category::Metal => &[
                Substance { name: "Iron", states: &[Iron, MoltenIron, IronVapour, Rust] },
                Substance { name: "Steel", states: &[Steel, MoltenSteel, SteelVapour] },
                Substance { name: "Copper", states: &[Copper, MoltenCopper, CopperVapour] },
                Substance { name: "Tin", states: &[Tin, MoltenTin, TinVapour] },
                Substance { name: "Bronze", states: &[Bronze, MoltenBronze, BronzeVapour] },
            ],
            Category::Fire => &[
                Substance { name: "Fire", states: &[Fire] },
                Substance { name: "Smoke", states: &[Smoke] },
                Substance { name: "Gunpowder", states: &[Gunpowder] },
                Substance { name: "TNT", states: &[Tnt] },
                Substance { name: "Plasma", states: &[Plasma] },
            ],
            Category::Gas => &[
                Substance { name: "Oxygen", states: &[Oxygen, LiquidOxygen, SolidOxygen] },
                Substance { name: "Hydrogen", states: &[Hydrogen, LiquidHydrogen, SolidHydrogen] },
                Substance { name: "Carbon dioxide", states: &[CarbonDioxide, DryIce] },
            ],
            Category::Soft => &[
                Substance { name: "Wood", states: &[Wood] },
                Substance { name: "Wax", states: &[Wax, MoltenWax, WaxVapour] },
                Substance { name: "Rubber", states: &[Rubber, MoltenRubber] },
                Substance { name: "String", states: &[String] },
                Substance { name: "Fabric", states: &[Fabric] },
            ],
            Category::Build => &[
                Substance { name: "Wall", states: &[Wall] },
                Substance { name: "Brick", states: &[Brick] },
                Substance { name: "Mortar", states: &[Mortar] },
                Substance { name: "Ceramic", states: &[Ceramic, MoltenCeramic, CeramicVapour] },
                Substance { name: "Pump", states: &[Pump] },
                Substance { name: "Vacuum", states: &[Vacuum] },
                Substance { name: "Clone", states: &[Clone] },
                Substance { name: "Void", states: &[Void] },
            ],
            Category::Power => &[
                Substance { name: "Battery", states: &[Battery] },
                Substance { name: "Photon", states: &[Photon] },
                Substance { name: "Lamp", states: &[Lamp] },
                Substance { name: "Laser", states: &[Laser] },
            ],
        }
    }

    /// The category and substance a material is in.
    pub fn of(m: Material) -> (Category, &'static Substance) {
        for c in Category::ALL {
            for s in c.substances() {
                if s.states.contains(&m) {
                    return (c, s);
                }
            }
        }
        unreachable!("every material is in the catalogue")
    }
}

/// Materials whose name (or whose substance's name) contains `query`, ignoring case: the
/// substance's states in order, best matches first (a name that starts with the query before
/// one that only contains it). At most `limit`.
pub fn search(query: &str, limit: usize) -> Vec<Material> {
    let q = query.trim().to_lowercase();
    if q.is_empty() {
        return Vec::new();
    }
    let mut hits: Vec<(u8, Material)> = Vec::new();
    for c in Category::ALL {
        for s in c.substances() {
            let sub = s.name.to_lowercase();
            for &m in s.states {
                let name = m.name().to_lowercase();
                let rank = if name.starts_with(&q) {
                    0
                } else if name.contains(&q) {
                    1
                } else if sub.starts_with(&q) {
                    2
                } else if sub.contains(&q) {
                    3
                } else {
                    continue;
                };
                hits.push((rank, m));
            }
        }
    }
    hits.sort_by_key(|h| h.0);
    hits.into_iter().map(|h| h.1).take(limit).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_material_is_in_the_catalogue_once() {
        for m in Material::ALL {
            let count: usize = Category::ALL.iter().flat_map(|c| c.substances()).map(|s| s.states.iter().filter(|&&x| x == m).count()).sum();
            assert_eq!(count, 1, "{m:?} is in the catalogue {count} times");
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
        // A substance's name finds all its states (water: water, ice, steam).
        let water = search("water", 8);
        assert!(water.contains(&Material::Ice) && water.contains(&Material::Steam), "{water:?}");
    }
}
