//! Copy and paste: everything inside a rectangle (its particles with their material, heat,
//! tone and state, the bonds and links between them, a clone's or void's list, the breaks),
//! put down again somewhere else, whole: a stone block pastes as one block, a bent bar as the
//! same bent bar. A paste replaces whatever was where it lands.

use crate::machines::Setting;
use crate::rigid::Bond;
use crate::sim::{DIAMETER, Material, World};
use crate::soft::Link;
use glam::Vec2;

/// One copied particle (`at` from the copied rectangle's top-left corner).
#[derive(Clone)]
struct Part {
    at: Vec2,
    mat: Material,
    temp: f32,
    tint: f32,
    progress: f32,
    rest: Vec2,
    kit: Option<Setting>,
    torn: bool,
}

/// What was copied.
#[derive(Clone)]
pub struct Clip {
    /// The copied rectangle's size.
    pub size: Vec2,
    parts: Vec<Part>,
    /// Bonds and links between copied particles (ends are indices into `parts`).
    bonds: Vec<Bond>,
    links: Vec<Link>,
}

impl Clip {
    /// Where each particle sits (from the top-left corner) and what it is, for drawing a
    /// preview.
    pub fn preview(&self) -> impl Iterator<Item = (Vec2, Material)> + '_ {
        self.parts.iter().map(|p| (p.at, p.mat))
    }

    pub fn is_empty(&self) -> bool {
        self.parts.is_empty()
    }

    /// As text, for saving: a line per particle, bond and link (materials by name, so a file
    /// still reads after materials are added).
    pub fn to_text(&self) -> String {
        use std::fmt::Write;
        let mut out = format!("particles-creation 1
size {} {}
", self.size.x, self.size.y);
        for p in &self.parts {
            let (kit, flow) = p.kit.map_or((String::from("-"), 0.0), |k| (k.kit.to_string(), k.flow));
            let _ = writeln!(out, "p {} {} {:?} {} {} {} {} {} {} {} {}", p.at.x, p.at.y, p.mat, p.temp, p.tint, p.progress, p.rest.x, p.rest.y, kit, flow, p.torn as u8);
        }
        for b in &self.bonds {
            let _ = writeln!(out, "b {} {} {} {} {}", b.a, b.b, b.rest, b.strength, b.along as u8);
        }
        for l in &self.links {
            let _ = writeln!(out, "l {} {} {} {}", l.a, l.b, l.rest, l.made);
        }
        out
    }

    /// Read back what `to_text` wrote (None if it isn't one; unknown materials are skipped,
    /// with whatever joined them).
    pub fn from_text(text: &str) -> Option<Clip> {
        let mut lines = text.lines();
        if !lines.next()?.starts_with("particles-creation") {
            return None;
        }
        let mut clip = Clip { size: Vec2::ZERO, parts: Vec::new(), bonds: Vec::new(), links: Vec::new() };
        // Index in the file to index kept (skipped particles drop out).
        let mut index: Vec<u32> = Vec::new();
        let by_name = |n: &str| Material::ALL.into_iter().find(|m| format!("{m:?}") == n);
        for line in lines {
            let f: Vec<&str> = line.split_whitespace().collect();
            let num = |k: usize| f.get(k).and_then(|x| x.parse::<f32>().ok());
            let int = |k: usize| f.get(k).and_then(|x| x.parse::<u32>().ok());
            match f.first().copied() {
                Some("size") => clip.size = Vec2::new(num(1)?, num(2)?),
                Some("p") => {
                    let Some(mat) = f.get(3).and_then(|n| by_name(n)) else {
                        index.push(u32::MAX);
                        continue;
                    };
                    index.push(clip.parts.len() as u32);
                    let kit = f.get(9).and_then(|k| k.parse::<u64>().ok()).map(|kit| Setting { kit, flow: num(10).unwrap_or(crate::machines::FLOW) });
                    clip.parts.push(Part {
                        at: Vec2::new(num(1)?, num(2)?),
                        mat,
                        temp: num(4)?,
                        tint: num(5)?,
                        progress: num(6)?,
                        rest: Vec2::new(num(7)?, num(8)?),
                        kit,
                        torn: f.get(11) == Some(&"1"),
                    });
                }
                Some("b") => {
                    let (a, b) = (*index.get(int(1)? as usize)?, *index.get(int(2)? as usize)?);
                    if a != u32::MAX && b != u32::MAX {
                        clip.bonds.push(Bond { a, b, rest: num(3)?, strength: num(4)?, stress: 0.0, along: f.get(5) == Some(&"1") });
                    }
                }
                Some("l") => {
                    let (a, b) = (*index.get(int(1)? as usize)?, *index.get(int(2)? as usize)?);
                    if a != u32::MAX && b != u32::MAX {
                        clip.links.push(Link { a, b, rest: num(3)?, made: num(4)? });
                    }
                }
                _ => {}
            }
        }
        Some(clip)
    }
}

/// Particles of a paste this close to something already there replace it.
const CROWD: f32 = 0.85;

impl World {
    /// Copy everything inside the rectangle with corners `a` and `b`.
    pub fn copy_rect(&self, a: Vec2, b: Vec2) -> Clip {
        let (lo, hi) = (a.min(b), a.max(b));
        let inside = |p: Vec2| p.x >= lo.x && p.y >= lo.y && p.x <= hi.x && p.y <= hi.y;
        let mut index = vec![u32::MAX; self.len()];
        let mut parts = Vec::new();
        for i in 0..self.len() {
            if !inside(self.pos[i]) {
                continue;
            }
            index[i] = parts.len() as u32;
            parts.push(Part {
                at: self.pos[i] - lo,
                mat: self.mat[i],
                temp: self.temp[i],
                tint: self.tint[i],
                progress: self.progress.get(i).copied().unwrap_or(0.0),
                rest: self.rest.get(i).copied().unwrap_or(self.pos[i]),
                kit: self.kits.get(&self.ids[i]).copied(),
                torn: self.torn.contains(&self.ids[i]),
            });
        }
        let both = |x: u32, y: u32| index[x as usize] != u32::MAX && index[y as usize] != u32::MAX;
        let bonds = self.bonds.iter().filter(|b| both(b.a, b.b)).map(|b| Bond { a: index[b.a as usize], b: index[b.b as usize], ..*b }).collect();
        let links = self.links.iter().filter(|l| both(l.a, l.b)).map(|l| Link { a: index[l.a as usize], b: index[l.b as usize], ..*l }).collect();
        Clip { size: hi - lo, parts, bonds, links }
    }

    /// Put `clip` down with its top-left corner at `at`, replacing what is there. (Whatever
    /// would land outside the world is left out.) Returns how many particles it put down.
    pub fn paste(&mut self, clip: &Clip, at: Vec2) -> usize {
        let place: Vec<Option<Vec2>> = clip.parts.iter().map(|p| Some(at + p.at).filter(|&q| self.in_bounds(q))).collect();
        // Clear the way.
        self.grid.build(&self.pos);
        let crowd2 = (CROWD * DIAMETER).powi(2);
        let sp = self.space();
        let mut keep = vec![true; self.len()];
        for q in place.iter().flatten() {
            self.grid.for_each_near(*q, |j| {
                if sp.d(self.pos[j] - *q).length_squared() < crowd2 {
                    keep[j] = false;
                }
            });
        }
        self.retain_particles(&keep);

        // The particles, and what joined them (between those put down).
        let first = self.len();
        let mut index = vec![u32::MAX; clip.parts.len()];
        for (k, (p, q)) in clip.parts.iter().zip(&place).enumerate() {
            let Some(q) = *q else { continue };
            let i = self.len();
            index[k] = i as u32;
            self.add(q, p.mat, Vec2::ZERO);
            self.temp[i] = p.temp;
            self.tint[i] = p.tint;
            if let Some(g) = self.progress.get_mut(i) {
                *g = p.progress;
            }
            // (A solid piece's shape: the same shape, moved along with it.)
            self.rest[i] = p.rest;
            if let Some(kit) = p.kit {
                self.kits.insert(self.ids[i], kit);
            }
            if p.torn {
                self.torn.insert(self.ids[i]);
            }
        }
        let both = |x: u32, y: u32| index[x as usize] != u32::MAX && index[y as usize] != u32::MAX;
        for b in clip.bonds.iter().filter(|b| both(b.a, b.b)) {
            self.bonds.push(Bond { a: index[b.a as usize], b: index[b.b as usize], ..*b });
        }
        for l in clip.links.iter().filter(|l| both(l.a, l.b)) {
            self.links.push(Link { a: index[l.a as usize], b: index[l.b as usize], ..*l });
        }
        self.bodies_dirty = true;
        self.grid_valid = false;
        self.len() - first
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::GravityMode;

    fn run(w: &mut World, frames: usize) {
        for _ in 0..frames {
            w.step(1.0 / 60.0);
        }
    }

    /// Particles closer together than they can be (overlapping).
    fn overlaps(w: &World) -> usize {
        let mut n = 0;
        for i in 0..w.len() {
            for j in i + 1..w.len() {
                if (w.pos[i] - w.pos[j]).length() < 0.5 * DIAMETER {
                    n += 1;
                }
            }
        }
        n
    }

    #[test]
    fn a_pasted_stone_block_is_whole() {
        let mut w = World::new(160.0, 100.0);
        w.params.gravity_mode = GravityMode::Off;
        w.fill_rect(Vec2::new(20.0, 20.0), Vec2::new(40.0, 36.0), Material::Stone);
        let (n, bonds) = (w.len(), w.bonds.len());
        let clip = w.copy_rect(Vec2::new(18.0, 18.0), Vec2::new(42.0, 38.0));
        assert_eq!(w.paste(&clip, Vec2::new(100.0, 50.0)), n);
        assert_eq!(w.len(), 2 * n);
        assert_eq!(w.bonds.len(), 2 * bonds, "with all its bonds");
        run(&mut w, 30);
        assert_eq!(w.bodies.ranges.iter().filter(|r| r.1 - r.0 > 10).count(), 2, "two solid blocks");
    }

    #[test]
    fn pasted_metal_keeps_its_links() {
        let mut w = World::new(160.0, 100.0);
        w.fill_rect(Vec2::new(20.0, 60.0), Vec2::new(60.0, 64.0), Material::Steel);
        let links = w.links.len();
        let clip = w.copy_rect(Vec2::new(18.0, 58.0), Vec2::new(62.0, 66.0));
        w.paste(&clip, Vec2::new(90.0, 30.0));
        assert_eq!(w.links.len(), 2 * links);
    }

    #[test]
    fn a_paste_replaces_what_is_under_it() {
        let mut w = World::new(160.0, 100.0);
        w.params.gravity_mode = GravityMode::Off;
        w.fill_rect(Vec2::new(20.0, 20.0), Vec2::new(36.0, 36.0), Material::Wall);
        w.fill_rect(Vec2::new(80.0, 20.0), Vec2::new(120.0, 60.0), Material::Sand);
        let clip = w.copy_rect(Vec2::new(18.0, 18.0), Vec2::new(38.0, 38.0));
        w.paste(&clip, Vec2::new(90.0, 30.0));
        assert_eq!(overlaps(&w), 0, "nothing left inside the paste");
        assert_eq!(w.count(Material::Wall), 2 * clip.parts.len());
    }

    #[test]
    fn a_pasted_clone_makes_what_the_copied_one_did() {
        let mut w = World::new(160.0, 100.0);
        w.params.gravity_mode = GravityMode::Off;
        w.makes = crate::machines::bit(Material::Sand);
        w.spawn_circle(Vec2::new(30.0, 50.0), 3.0, Material::Clone);
        let clip = w.copy_rect(Vec2::new(24.0, 44.0), Vec2::new(36.0, 56.0));
        w.erase_circle(Vec2::new(30.0, 50.0), 6.0);
        w.makes = crate::machines::bit(Material::Water);
        w.paste(&clip, Vec2::new(100.0, 44.0));
        run(&mut w, 60);
        assert!(w.count(Material::Sand) > 5 && w.count(Material::Water) == 0, "sand {} water {}", w.count(Material::Sand), w.count(Material::Water));
    }

    #[test]
    fn a_copy_saved_as_text_reads_back_the_same() {
        let mut w = World::new(160.0, 100.0);
        w.fill_rect(Vec2::new(20.0, 20.0), Vec2::new(36.0, 30.0), Material::Stone);
        w.fill_rect(Vec2::new(40.0, 20.0), Vec2::new(60.0, 24.0), Material::Copper);
        w.makes = crate::machines::bit(Material::Oil);
        w.spawn_circle(Vec2::new(70.0, 25.0), 2.0, Material::Clone);
        let clip = w.copy_rect(Vec2::new(18.0, 18.0), Vec2::new(74.0, 32.0));
        let back = Clip::from_text(&clip.to_text()).expect("reads back");
        assert_eq!(back.parts.len(), clip.parts.len());
        assert_eq!((back.bonds.len(), back.links.len()), (clip.bonds.len(), clip.links.len()));
        assert_eq!(back.to_text(), clip.to_text(), "every value the same");
        assert!(Clip::from_text("not a creation").is_none());
    }

    #[test]
    fn copying_nothing_pastes_nothing() {
        let mut w = World::new(160.0, 100.0);
        let clip = w.copy_rect(Vec2::new(10.0, 10.0), Vec2::new(20.0, 20.0));
        assert!(clip.is_empty());
        assert_eq!(w.paste(&clip, Vec2::new(50.0, 50.0)), 0);
    }
}
