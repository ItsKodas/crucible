//! Creations: things ready to paste in. A few come built in (a boat, a house, a skyscraper); the rest are
//! copies saved from the clipboard, kept as text files in the user's own folder
//! (`%APPDATA%\Crucible\creations`, or `creations` next to where the game runs), so they last
//! through rebuilds.

use crate::clip::Clip;
use crate::sim::{Material, World};
use glam::Vec2;
use std::path::PathBuf;

pub struct Creation {
    pub name: String,
    pub clip: Clip,
    /// Built in (can't be deleted).
    pub builtin: bool,
}

pub struct Library {
    pub items: Vec<Creation>,
    dir: Option<PathBuf>,
}

/// Where saved creations live. (Saved before the game was called Crucible, they were under
/// `Particles`: moved over the first time.)
fn folder() -> Option<PathBuf> {
    let Some(appdata) = std::env::var_os("APPDATA").map(PathBuf::from) else {
        return std::env::current_dir().ok().map(|d| d.join("creations"));
    };
    let dir = appdata.join("Crucible").join("creations");
    let old = appdata.join("Particles").join("creations");
    if !dir.exists() && old.exists() {
        let _ = std::fs::create_dir_all(appdata.join("Crucible"));
        let _ = std::fs::rename(&old, &dir);
    }
    Some(dir)
}

/// A creation's name as a file name (letters, digits, spaces, dashes and underscores kept).
fn file_name(name: &str) -> String {
    let clean: String = name.chars().map(|c| if c.is_alphanumeric() || c == ' ' || c == '-' || c == '_' { c } else { '_' }).collect();
    format!("{}.creation", clean.trim())
}

impl Library {
    /// The built-in creations, then every saved one (by name).
    pub fn load() -> Self {
        Self::load_from(folder())
    }

    fn load_from(dir: Option<PathBuf>) -> Self {
        let mut items = vec![
            Creation { name: "Boat".into(), clip: boat(), builtin: true },
            Creation { name: "House".into(), clip: house(), builtin: true },
            Creation { name: "Skyscraper".into(), clip: skyscraper(), builtin: true },
        ];
        let mut saved = Vec::new();
        if let Some(entries) = dir.as_ref().and_then(|d| std::fs::read_dir(d).ok()) {
            for e in entries.flatten() {
                let path = e.path();
                if path.extension().is_some_and(|x| x == "creation") {
                    if let Some(clip) = std::fs::read_to_string(&path).ok().and_then(|t| Clip::from_text(&t)) {
                        let name = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
                        saved.push(Creation { name, clip, builtin: false });
                    }
                }
            }
        }
        saved.sort_by(|a, b| a.name.to_lowercase().cmp(&b.name.to_lowercase()));
        items.extend(saved);
        Library { items, dir }
    }

    /// Save `clip` as `name` (replacing a saved one of that name).
    pub fn save(&mut self, name: &str, clip: &Clip) -> Result<(), String> {
        let name = name.trim();
        if name.is_empty() {
            return Err("give it a name".into());
        }
        let dir = self.dir.clone().ok_or("no folder to save in")?;
        std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        std::fs::write(dir.join(file_name(name)), clip.to_text()).map_err(|e| e.to_string())?;
        let stem = file_name(name).trim_end_matches(".creation").to_owned();
        self.items.retain(|c| c.builtin || c.name != stem);
        self.items.push(Creation { name: stem, clip: clip.clone(), builtin: false });
        let first_saved = self.items.iter().position(|c| !c.builtin).unwrap_or(self.items.len());
        self.items[first_saved..].sort_by(|a, b| a.name.to_lowercase().cmp(&b.name.to_lowercase()));
        Ok(())
    }

    /// Delete saved creation `k` (built-in ones stay).
    pub fn delete(&mut self, k: usize) {
        let Some(c) = self.items.get(k) else { return };
        if c.builtin {
            return;
        }
        if let Some(dir) = &self.dir {
            let _ = std::fs::remove_file(dir.join(file_name(&c.name)));
        }
        self.items.remove(k);
    }
}

/// Build something in an empty world (ground at its bottom) and copy it out.
/// (Rectangles that meet share their edge row: each spot keeps one particle, not two on top
/// of each other, which would push the piece apart from inside.)
fn built(w: f32, h: f32, build: impl FnOnce(&mut World)) -> Clip {
    let mut world = World::new(w, h);
    build(&mut world);
    let mut seen: std::collections::HashSet<(i32, i32)> = std::collections::HashSet::new();
    let keep: Vec<bool> = world.pos.iter().map(|p| seen.insert(((p.x * 8.0).round() as i32, (p.y * 8.0).round() as i32))).collect();
    world.retain_particles(&keep);
    // Sat right on the ground (particles go on a lattice whose rows needn't meet the ground
    // exactly: a creation left a row up would drop onto it, jolting everything in it).
    let lowest = world.pos.iter().map(|p| p.y).fold(f32::MIN, f32::max);
    let down = Vec2::new(0.0, h - crate::sim::RADIUS - lowest);
    for i in 0..world.len() {
        world.pos[i] += down;
        world.prev[i] += down;
        world.rest[i] += down;
    }
    world.copy_rect(Vec2::ZERO, Vec2::new(w, h))
}

/// A wooden boat: a wide, flat-bottomed hull (one rigid piece of wood, so it floats high and
/// stays upright: wide for its height, its weight low) with a low cabin aft.
pub fn boat() -> Clip {
    built(56.0, 22.0, |w| {
        let m = Material::Wood;
        // Bottom, with the bow and stern raked up and out, and the sides.
        w.fill_rect(Vec2::new(6.0, 18.0), Vec2::new(50.0, 21.0), m);
        w.fill_rect(Vec2::new(3.0, 15.0), Vec2::new(8.0, 18.0), m);
        w.fill_rect(Vec2::new(48.0, 15.0), Vec2::new(53.0, 18.0), m);
        w.fill_rect(Vec2::new(1.0, 11.0), Vec2::new(4.0, 15.0), m);
        w.fill_rect(Vec2::new(52.0, 11.0), Vec2::new(55.0, 15.0), m);
        // A low cabin aft, on the bottom.
        w.fill_rect(Vec2::new(10.0, 11.0), Vec2::new(12.0, 18.0), m);
        w.fill_rect(Vec2::new(22.0, 11.0), Vec2::new(24.0, 18.0), m);
        w.fill_rect(Vec2::new(9.0, 9.0), Vec2::new(25.0, 11.0), m);
    })
}

/// A two-storey house built as real ones are: brick walls and a middle pillar, which only
/// ever carry weight down (brick and mortar are strong squeezed but weak pulled, so a brick
/// beam over a gap cracks), and steel floors, ceiling and roof across them, which span the
/// gaps. Every floor lies right on the walls under it.
pub fn house() -> Clip {
    built(50.0, 44.0, |w| {
        let (brick, steel) = (Material::Brick, Material::Steel);
        let ground = 44.0;
        let r = |w: &mut World, m: Material, x0: f32, y0: f32, x1: f32, y1: f32| w.fill_rect(Vec2::new(x0, ground - y1), Vec2::new(x1, ground - y0), m);
        for (y0, y1) in [(0.0, 19.6), (22.4, 34.6)] {
            r(w, brick, 2.0, y0, 8.0, y1);
            r(w, brick, 21.0, y0, 29.0, y1);
            r(w, brick, 42.0, y0, 48.0, y1);
        }
        // The floor between the storeys, the ceiling and a low gable roof: steel.
        r(w, steel, 1.0, 20.0, 49.0, 22.0);
        r(w, steel, 0.5, 35.0, 49.5, 37.0);
        for k in 0..3 {
            let inset = 6.0 + 6.0 * k as f32;
            r(w, steel, inset, 37.4 + 1.2 * k as f32, 50.0 - inset, 38.4 + 1.2 * k as f32);
        }
    })
}

/// How tall a skyscraper storey is, and how many it has (world units).
const STOREY: f32 = 10.0;
const STOREYS: usize = 12;

/// A steel-framed skyscraper: steel columns the whole height and a steel floor every storey,
/// all one welded frame (steel links to the steel it touches), which carries everything; a
/// glass window in every bay above the open lobby, each standing on its own floor.
pub fn skyscraper() -> Clip {
    let (wide, tall) = (34.0, STOREY * STOREYS as f32 + 8.0);
    built(wide, tall, |w| {
        let steel = Material::Steel;
        let ground = tall;
        let r = |w: &mut World, m: Material, x0: f32, y0: f32, x1: f32, y1: f32| w.fill_rect(Vec2::new(x0, ground - y1), Vec2::new(x1, ground - y0), m);
        // Columns, the whole height.
        let top = STOREY * STOREYS as f32;
        for x in [2.0, 15.5, 29.0] {
            r(w, steel, x, 0.0, x + 3.0, top);
        }
        // A floor every storey, and the roof.
        for k in 1..=STOREYS {
            let y = STOREY * k as f32;
            r(w, steel, 1.0, y - 2.0, 33.0, y);
        }
        // A spire.
        r(w, steel, 16.0, top, 18.0, top + 8.0);
        // Windows: a pane in each bay of every storey but the lobby, a little clear of the
        // steel round it (glass rests on its floor; it isn't held by the frame).
        for k in 1..STOREYS {
            let y0 = STOREY * k as f32 + 0.05;
            for (x0, x1) in [(6.2, 14.3), (19.7, 27.8)] {
                r(w, Material::Glass, x0, y0, x1, y0 + STOREY - 3.2);
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(w: &mut World, frames: usize) {
        for _ in 0..frames {
            w.step(1.0 / 60.0);
        }
    }

    /// The angle (radians) a piece of `m` has turned through, from two of its particles far
    /// apart (by id), between `before` and now.
    fn turned(w: &World, ends: (u32, u32), before: Vec2) -> f32 {
        let at = |id: u32| w.pos[w.ids.iter().position(|&x| x == id).unwrap()];
        let now = at(ends.1) - at(ends.0);
        before.angle_between(now).abs()
    }

    /// The ids of the leftmost and rightmost particles of `m`, and the line between them.
    fn ends_of(w: &World, m: Material) -> ((u32, u32), Vec2) {
        let of: Vec<usize> = (0..w.len()).filter(|&i| w.mat[i] == m).collect();
        let l = *of.iter().min_by(|&&a, &&b| w.pos[a].x.total_cmp(&w.pos[b].x)).unwrap();
        let r = *of.iter().max_by(|&&a, &&b| w.pos[a].x.total_cmp(&w.pos[b].x)).unwrap();
        ((w.ids[l], w.ids[r]), w.pos[r] - w.pos[l])
    }

    #[test]
    fn the_boat_floats_upright_and_stays_dry() {
        let mut w = World::new(200.0, 120.0);
        w.fill_rect(Vec2::new(0.0, 70.0), Vec2::new(200.0, 120.0), Material::Water);
        run(&mut w, 60);
        let water_top = (0..w.len()).filter(|&i| w.mat[i] == Material::Water).map(|i| w.pos[i].y).fold(f32::MAX, f32::min);
        let boat = boat();
        w.paste(&boat, Vec2::new(70.0, water_top - 30.0));
        let (ends, line) = ends_of(&w, Material::Wood);
        let bonds = w.bonds.len();
        run(&mut w, 600);
        let wood: Vec<f32> = (0..w.len()).filter(|&i| w.mat[i] == Material::Wood).map(|i| w.pos[i].y).collect();
        let (top, bottom) = (wood.iter().cloned().fold(f32::MAX, f32::min), wood.iter().cloned().fold(0.0f32, f32::max));
        let tilt = turned(&w, ends, line);
        // Water inside the hull: between its sides, above its bottom.
        let (l, r) = ends_of(&w, Material::Wood).0;
        let x = |id: u32| w.pos[w.ids.iter().position(|&i| i == id).unwrap()].x;
        let inside = (0..w.len()).filter(|&i| w.mat[i] == Material::Water && w.pos[i].x > x(l) + 4.0 && w.pos[i].x < x(r) - 4.0 && w.pos[i].y < bottom - 3.0).count();
        eprintln!("boat: top {top:.1} bottom {bottom:.1} (water at {water_top:.1}), tilt {:.1} deg, {inside} water inside, bonds {} -> {}", tilt.to_degrees(), bonds, w.bonds.len());
        assert!(bottom > water_top && top < water_top, "it floats, in the water ({top:.1}..{bottom:.1}, water at {water_top:.1})");
        assert!(tilt < 0.15, "upright ({:.1} deg)", tilt.to_degrees());
        assert!(inside < 5, "dry inside ({inside})");
        assert!(w.bonds.len() * 100 >= bonds * 99, "whole ({bonds} -> {} bonds)", w.bonds.len());
    }

    #[test]
    fn the_house_stands() {
        let mut w = World::new(120.0, 80.0);
        let house = house();
        w.paste(&house, Vec2::new(30.0, 80.0 - house.size.y));
        let n = w.len();
        let bonds = w.bonds.len();
        let top0 = (0..n).map(|i| w.pos[i].y).fold(f32::MAX, f32::min);
        let (ends, line) = ends_of(&w, Material::Steel);
        let links = w.links.len();
        run(&mut w, 600);
        let top = (0..w.len()).map(|i| w.pos[i].y).fold(f32::MAX, f32::min);
        let tilt = turned(&w, ends, line);
        eprintln!("house: top {top0:.1} -> {top:.1}, tilt {:.1} deg, bonds {bonds} -> {}, links {links} -> {}", tilt.to_degrees(), w.bonds.len(), w.links.len());
        assert!(top - top0 < 2.0, "stands as tall ({top0:.1} -> {top:.1})");
        assert!(tilt < 0.05, "level ({:.1} deg)", tilt.to_degrees());
        // (A few hairline cracks as it first settles.)
        assert!(w.bonds.len() * 100 >= bonds * 97, "and whole ({bonds} -> {} bonds)", w.bonds.len());
        assert!(w.links.len() * 100 >= links * 99, "its steel whole ({links} -> {} links)", w.links.len());
    }

    #[test]
    fn the_skyscraper_stands() {
        let mut w = World::new(120.0, 180.0);
        let tower = skyscraper();
        w.paste(&tower, Vec2::new(40.0, 180.0 - tower.size.y));
        let (bonds, links) = (w.bonds.len(), w.links.len());
        let top0 = (0..w.len()).map(|i| w.pos[i].y).fold(f32::MAX, f32::min);
        let (ends, line) = ends_of(&w, Material::Steel);
        run(&mut w, 600);
        let top = (0..w.len()).map(|i| w.pos[i].y).fold(f32::MAX, f32::min);
        let tilt = turned(&w, ends, line);
        eprintln!("skyscraper: top {top0:.1} -> {top:.1}, tilt {:.1} deg, bonds {bonds} -> {}, links {links} -> {}", tilt.to_degrees(), w.bonds.len(), w.links.len());
        assert!(top - top0 < 2.0, "stands as tall ({top0:.1} -> {top:.1})");
        assert!(tilt < 0.05, "level ({:.1} deg)", tilt.to_degrees());
        assert!(w.links.len() * 100 >= links * 99, "its frame whole ({links} -> {} links)", w.links.len());
        assert!(w.bonds.len() * 100 >= bonds * 97, "its glass whole ({bonds} -> {} bonds)", w.bonds.len());
    }

    #[test]
    fn creations_save_load_and_delete() {
        let dir = std::env::temp_dir().join(format!("particles-creations-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut lib = Library::load_from(Some(dir.clone()));
        let builtins = lib.items.len();
        lib.save("My tower!", &boat()).unwrap();
        assert!(lib.save("  ", &boat()).is_err(), "needs a name");
        let again = Library::load_from(Some(dir.clone()));
        assert_eq!(again.items.len(), builtins + 1);
        let k = again.items.iter().position(|c| c.name == "My tower_").expect("saved by its name");
        let mut again = again;
        again.delete(k);
        again.delete(0);
        assert_eq!(Library::load_from(Some(dir.clone())).items.len(), builtins, "deleted (and the built-ins stay)");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
