//! Clone and void blocks: fixed blocks that make particles and take them away. Each block
//! particle has its own list of materials (a `Kit`), set from the current Makes or Eats list
//! when it is painted, so a water clone and a sand clone can sit side by side. The lists are
//! kept by particle id (ids survive reordering and undo).

use crate::sim::{DIAMETER, Material, World};
use glam::Vec2;

/// A set of materials, one bit each.
pub type Kit = u64;

/// Every material (a void that eats everything).
pub const ALL: Kit = Kit::MAX;

/// The bit for `m`.
pub fn bit(m: Material) -> Kit {
    1 << (m as u32)
}

/// The materials in `kit`, in catalogue order.
pub fn materials(kit: Kit) -> Vec<Material> {
    Material::ALL.into_iter().filter(|&m| kit & bit(m) != 0).collect()
}

/// What a block of `m` (Clone or Void) with `kit` does, in words: "Clone: makes Water, Sand".
pub fn describe(m: Material, kit: Kit) -> String {
    let names = || materials(kit).iter().filter(|&&x| movable(x)).map(|x| x.name()).collect::<Vec<_>>().join(", ");
    match m {
        Material::Void if kit == ALL => "Void: eats everything".to_owned(),
        Material::Void if kit == 0 => "Void: eats nothing".to_owned(),
        Material::Void => format!("Void: eats {}", names()),
        _ if kit == 0 => "Clone: makes nothing".to_owned(),
        _ => format!("Clone: makes {}", names()),
    }
}

/// Whether a clone can make `m` and a void can take it away: anything that moves (not walls,
/// pumps or the blocks themselves).
pub fn movable(m: Material) -> bool {
    m.props().inv_mass > 0.0
}

/// How often (per second) a clone particle with open space beside it makes a particle there.
const CLONE_RATE: f32 = 20.0;
/// A void takes away what comes this close to it (diameters, centre to centre).
const VOID_REACH: f32 = 1.1;

impl World {
    /// The list a clone or void particle was painted with (a clone makes nothing, a void eats
    /// everything, if it has none).
    pub fn kit_of(&self, i: usize) -> Kit {
        match self.kits.get(&self.ids[i]) {
            Some(&k) => k,
            None if self.mat[i] == Material::Void => ALL,
            None => 0,
        }
    }

    /// Give the clone and void particles from `first` on the current Makes or Eats list.
    pub(crate) fn give_kits(&mut self, first: usize) {
        for i in first..self.len() {
            match self.mat[i] {
                Material::Clone => {
                    self.kits.insert(self.ids[i], self.makes);
                }
                Material::Void => {
                    self.kits.insert(self.ids[i], self.eats);
                }
                _ => {}
            }
        }
    }

    /// Once a frame: voids take away what touches them, then clones make more beside them.
    pub(crate) fn clone_and_void(&mut self, dt: f32) {
        let n = self.len();
        let (mut clones, mut voids) = (Vec::new(), Vec::new());
        for i in 0..n {
            match self.mat[i] {
                Material::Clone => clones.push(i),
                Material::Void => voids.push(i),
                _ => {}
            }
        }
        if clones.is_empty() && voids.is_empty() {
            return;
        }
        let sp = self.space();
        self.grid.build(&self.pos);

        // Voids: everything on the list that touches one goes.
        let mut keep = vec![true; n];
        let reach2 = (VOID_REACH * DIAMETER).powi(2);
        for &v in &voids {
            let eats = self.kit_of(v);
            let p = self.pos[v];
            self.grid.for_each_near(p, |j| {
                let m = self.mat[j];
                if movable(m) && eats & bit(m) != 0 && sp.d(self.pos[j] - p).length_squared() < reach2 {
                    keep[j] = false;
                }
            });
        }

        // Clones: now and then, a new particle in a random direction, if there is room there
        // (and nothing gone to a void is counted as in the way).
        let mut made: Vec<(Vec2, Material)> = Vec::new();
        for &c in &clones {
            let kit = self.kit_of(c) & !(bit(Material::Clone) | bit(Material::Void));
            if kit == 0 || self.rand() >= CLONE_RATE * dt {
                continue;
            }
            let list = materials(kit);
            let m = list[((self.rand() * list.len() as f32) as usize).min(list.len() - 1)];
            if !movable(m) {
                continue;
            }
            let gap = World::spacing(m);
            let dir = Vec2::from_angle(self.rand() * std::f32::consts::TAU);
            let p = sp.wrap(self.pos[c] + dir * gap);
            if !self.in_bounds(p) {
                continue;
            }
            let min2 = (gap * 0.85).powi(2);
            let mut free = true;
            self.grid.for_each_near(p, |j| {
                if keep[j] && sp.d(self.pos[j] - p).length_squared() < min2 {
                    free = false;
                }
            });
            free &= made.iter().all(|&(q, _)| sp.d(q - p).length_squared() >= min2);
            if free {
                made.push((p, m));
            }
        }

        if keep.iter().any(|&k| !k) {
            self.retain_particles(&keep);
        }
        if !made.is_empty() {
            let first = self.len();
            for &(p, m) in &made {
                self.add(p, m, Vec2::ZERO);
            }
            if made.iter().any(|&(_, m)| m.is_bondable()) {
                self.bond_new(first);
            }
            self.link_new(first);
        }
        // Forget the lists of blocks that are gone (now and then; they are few).
        if self.kits.len() > 2 * (clones.len() + voids.len()) + 256 {
            let alive: std::collections::HashSet<u32> = self.ids.iter().copied().collect();
            self.kits.retain(|id, _| alive.contains(id));
        }
        self.grid.build(&self.pos);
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

    /// A small clone block in the middle of an empty world, making `makes`.
    fn clone_making(makes: Kit) -> World {
        let mut w = World::new(120.0, 100.0);
        w.makes = makes;
        w.spawn_circle(Vec2::new(60.0, 40.0), 3.0, Material::Clone);
        w
    }

    #[test]
    fn a_clone_makes_water() {
        let mut w = clone_making(bit(Material::Water));
        let blocks = w.count(Material::Clone);
        run(&mut w, 60);
        assert!(w.count(Material::Water) > 20, "it made water ({})", w.count(Material::Water));
        assert_eq!(w.count(Material::Clone), blocks, "and is still there");
    }

    #[test]
    fn a_clone_makes_everything_on_its_list() {
        let mut w = clone_making(bit(Material::Water) | bit(Material::Sand));
        run(&mut w, 90);
        assert!(w.count(Material::Water) > 5 && w.count(Material::Sand) > 5, "water {} sand {}", w.count(Material::Water), w.count(Material::Sand));
    }

    #[test]
    fn a_clone_with_nothing_on_its_list_makes_nothing() {
        let mut w = clone_making(0);
        let n = w.len();
        run(&mut w, 60);
        assert_eq!(w.len(), n);
    }

    /// A void floor with a wall beside it, and `m` poured on it.
    fn void_under(eats: Kit, pour: &[Material]) -> World {
        let mut w = World::new(120.0, 100.0);
        w.eats = eats;
        w.fill_rect(Vec2::new(30.0, 90.0), Vec2::new(90.0, 94.0), Material::Void);
        w.fill_rect(Vec2::new(26.0, 70.0), Vec2::new(30.0, 94.0), Material::Wall);
        for (k, &m) in pour.iter().enumerate() {
            w.fill_rect(Vec2::new(40.0 + 22.0 * k as f32, 60.0), Vec2::new(55.0 + 22.0 * k as f32, 75.0), m);
        }
        w
    }

    #[test]
    fn a_void_eats_everything() {
        let mut w = void_under(ALL, &[Material::Sand, Material::Water]);
        let walls = w.count(Material::Wall);
        let voids = w.count(Material::Void);
        run(&mut w, 180);
        assert_eq!(w.count(Material::Sand) + w.count(Material::Water), 0, "all gone");
        assert_eq!(w.count(Material::Wall), walls, "but not the wall");
        assert_eq!(w.count(Material::Void), voids, "nor itself");
    }

    #[test]
    fn a_void_eats_only_whats_on_its_list() {
        let mut w = void_under(bit(Material::Water), &[Material::Sand, Material::Water]);
        let sand = w.count(Material::Sand);
        run(&mut w, 180);
        assert_eq!(w.count(Material::Water), 0, "water gone");
        assert_eq!(w.count(Material::Sand), sand, "sand stays");
    }

    #[test]
    fn blocks_keep_their_own_lists_and_through_undo() {
        let mut w = World::new(120.0, 100.0);
        w.params.gravity_mode = GravityMode::Off;
        w.makes = bit(Material::Water);
        w.spawn_circle(Vec2::new(30.0, 50.0), 3.0, Material::Clone);
        w.makes = bit(Material::Sand);
        w.spawn_circle(Vec2::new(90.0, 50.0), 3.0, Material::Clone);
        let snap = w.snapshot();
        w.erase_circle(Vec2::new(30.0, 50.0), 5.0);
        w.restore(&snap);
        run(&mut w, 60);
        let near = |w: &World, x: f32, m: Material| (0..w.len()).filter(|&i| w.mat[i] == m && (w.pos[i].x - x).abs() < 20.0).count();
        assert!(near(&w, 30.0, Material::Water) > 5 && near(&w, 30.0, Material::Sand) == 0, "left makes water");
        assert!(near(&w, 90.0, Material::Sand) > 5 && near(&w, 90.0, Material::Water) == 0, "right makes sand");
    }
}
