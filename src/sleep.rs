//! Sleeping metal: a piece of metal that has been at rest for a while (a steel frame standing,
//! a bar lying on the floor) is put to sleep, and while it sleeps nothing about it is worked
//! out: its links aren't solved, gravity doesn't pull on it, and to everything else it is as
//! fixed as a wall (so what rests on it is held up exactly as before). That saves most of the
//! cost of metal, whose links are solved many times a substep.
//!
//! A sleeping piece wakes, all of it at once, when anything could make it move: something
//! moving fast touches it, something it touched is gone (its support erased, burnt or slid
//! away), a tool moves it or heats it, a pin is put in or taken out, gravity changes, or a
//! piece touching it wakes. Hot metal, soft enough to sag, never sleeps.
//!
//! Sleep is kept by particle id, so it lasts through particles being renumbered and others
//! being added or taken away.

use crate::sim::{Material, World, DIAMETER};
use glam::Vec2;
use std::collections::HashMap;

/// A metal particle slower than this (units/s) counts as at rest...
const CALM_SPEED: f32 = 0.6;
/// ...and a piece whose every particle has been at rest this long (seconds) falls asleep.
const SLEEP_AFTER: f32 = 1.0;
/// What counts as touching a particle, for what it rests on and what runs into it.
const TOUCH: f32 = 1.3 * DIAMETER;
/// Something touching a sleeping piece that moves faster than this (units/s) wakes it: a
/// solid, or (much faster, since water and air are always stirring a little) a liquid.
const WAKE_SOLID: f32 = 2.0;
const WAKE_LIQUID: f32 = 8.0;
/// A sleeping particle heated or cooled by more than this (deg C) wakes its piece.
const WAKE_HEAT: f32 = 25.0;
/// Metal this much softer than when cold (see `soft.rs`) is too soft to sleep.
const TOO_SOFT: f32 = 0.95;

/// What a sleeping particle was like when it fell asleep.
#[derive(Clone, Copy)]
pub(crate) struct Sleeper {
    pos: Vec2,
    temp: f32,
    /// How many solid particles touched it.
    touching: u16,
}

/// Sleep bookkeeping, kept by particle id.
#[derive(Default, Clone)]
pub(crate) struct Sleep {
    pub(crate) sleepers: HashMap<u32, Sleeper>,
    /// How long each awake metal particle has been at rest (seconds).
    calm: HashMap<u32, f32>,
    /// Something happened that should wake every piece (a pin put in or out).
    pub(crate) wake_all: bool,
    /// Gravity as it was last step (a change wakes everything).
    gravity: Option<(crate::sim::GravityMode, Vec2)>,
}

fn sleeps(m: Material) -> bool {
    m.props().link.is_some_and(|l| l.plastic.is_some()) && m.props().inv_mass > 0.0
}

impl World {
    /// How many particles are asleep.
    #[cfg(test)]
    pub(crate) fn sleeping(&self) -> usize {
        self.fixed.iter().filter(|&&f| f).count()
    }

    /// Once a step, before the substeps (with the grid built and the particles in grid
    /// order): wake what has been disturbed, put to sleep what has come to rest, and mark
    /// which particles are held fixed this step (`fixed`).
    pub(crate) fn update_sleep(&mut self, dt: f32) {
        let n = self.len();
        self.fixed.clear();
        let gravity = (self.params.gravity_mode, self.params.gravity);
        let gravity_changed = self.sleep.gravity.is_some_and(|g| g != gravity);
        self.sleep.gravity = Some(gravity);
        if !self.mat.iter().any(|&m| sleeps(m)) {
            self.sleep = Sleep { gravity: self.sleep.gravity, ..Sleep::default() };
            return;
        }
        if std::mem::take(&mut self.sleep.wake_all) || gravity_changed {
            self.sleep.sleepers.clear();
            self.sleep.calm.clear();
        }
        let piece = self.metal_pieces();
        // Pieces that can sleep: all metal (string tied on, or a wall it hangs from, keeps it
        // awake: those links aren't metal's own).
        let mut all_metal = vec![true; n];
        for i in 0..n {
            if !sleeps(self.mat[i]) {
                all_metal[piece[i] as usize] = false;
            }
        }
        // Everything touching each particle, and the solids among them.
        let touching = |w: &World, i: usize, mut f: Box<dyn FnMut(usize) + '_>| {
            let p = w.pos[i];
            w.grid.for_each_near(p, |j| {
                if j != i && w.space().d(w.pos[j] - p).length_squared() < TOUCH * TOUCH {
                    f(j)
                }
            });
        };
        let solid = |m: Material| !m.is_fluid() && !m.is_gas() && !m.props().ghost;
        let asleep = |w: &World, i: usize| sleeps(w.mat[i]) && w.sleep.sleepers.contains_key(&w.ids[i]);

        // 1. Sleeping pieces that have been disturbed wake (and a piece only partly asleep, as
        // when an awake piece welds on, wakes whole).
        let mut wake = vec![false; n];
        let mut any_asleep = vec![false; n];
        for i in 0..n {
            if !asleep(self, i) {
                continue;
            }
            any_asleep[piece[i] as usize] = true;
            let s = self.sleep.sleepers[&self.ids[i]];
            let mut disturbed = self.vel[i].length_squared() > 1e-6
                || self.pos[i].distance_squared(s.pos) > 1e-6
                || (self.temp[i] - s.temp).abs() > WAKE_HEAT
                || !all_metal[piece[i] as usize];
            if !disturbed {
                let mut count = 0u16;
                let mut hit = false;
                touching(
                    self,
                    i,
                    Box::new(|j| {
                        let m = self.mat[j];
                        if solid(m) {
                            count += 1;
                        }
                        if !asleep(self, j) {
                            let fast = if m.is_fluid() { WAKE_LIQUID } else { WAKE_SOLID };
                            if !m.is_gas() && !m.props().ghost && self.vel[j].length_squared() > fast * fast {
                                hit = true;
                            }
                        }
                    }),
                );
                disturbed = hit || count < s.touching;
            }
            if disturbed {
                wake[piece[i] as usize] = true;
            }
        }
        // A piece only partly asleep wakes whole.
        for i in 0..n {
            if sleeps(self.mat[i]) && !asleep(self, i) && any_asleep[piece[i] as usize] {
                wake[piece[i] as usize] = true;
            }
        }
        // Pieces touching a piece that wakes wake too (until none more do).
        loop {
            let mut more = false;
            for i in 0..n {
                let pi = piece[i] as usize;
                if !asleep(self, i) || wake[pi] {
                    continue;
                }
                let mut near_waking = false;
                touching(
                    self,
                    i,
                    Box::new(|j| {
                        if sleeps(self.mat[j]) && piece[j] as usize != pi && wake[piece[j] as usize] && any_asleep[piece[j] as usize] {
                            near_waking = true;
                        }
                    }),
                );
                if near_waking {
                    wake[pi] = true;
                    more = true;
                }
            }
            if !more {
                break;
            }
        }
        for i in 0..n {
            if wake[piece[i] as usize] && asleep(self, i) {
                self.sleep.sleepers.remove(&self.ids[i]);
            }
        }

        // 2. Awake metal at rest counts up; a piece at rest long enough (and cool enough to
        // hold its shape) falls asleep.
        let mut ready = vec![true; n];
        let before = std::mem::take(&mut self.sleep.calm);
        let mut calm = HashMap::with_capacity(before.len());
        for i in 0..n {
            if !sleeps(self.mat[i]) || asleep(self, i) {
                continue;
            }
            let id = self.ids[i];
            let firm = crate::soft::metal_strength(self.mat[i], self.temp[i]) >= TOO_SOFT;
            // (Just woken: it starts counting again.)
            let t = if firm && !wake[piece[i] as usize] && self.vel[i].length() < CALM_SPEED { before.get(&id).copied().unwrap_or(0.0) + dt } else { 0.0 };
            calm.insert(id, t);
            if t < SLEEP_AFTER || !all_metal[piece[i] as usize] || wake[piece[i] as usize] {
                ready[piece[i] as usize] = false;
            }
        }
        self.sleep.calm = calm;
        for i in 0..n {
            if !sleeps(self.mat[i]) || asleep(self, i) || !ready[piece[i] as usize] {
                continue;
            }
            let mut count = 0u16;
            touching(
                self,
                i,
                Box::new(|j| {
                    if solid(self.mat[j]) {
                        count += 1;
                    }
                }),
            );
            let id = self.ids[i];
            self.sleep.sleepers.insert(id, Sleeper { pos: self.pos[i], temp: self.temp[i], touching: count });
            self.sleep.calm.remove(&id);
        }

        // 3. What is held fixed this step.
        if self.sleep.sleepers.is_empty() {
            return;
        }
        self.fixed = (0..n).map(|i| asleep(self, i)).collect();
        for i in 0..n {
            if self.fixed[i] {
                self.vel[i] = Vec2::ZERO;
            }
        }
    }

    /// Put every sleeping particle back where it sleeps, still (after a solve).
    pub(crate) fn hold_fixed(&mut self) {
        if self.fixed.is_empty() {
            return;
        }
        for i in 0..self.fixed.len().min(self.len()) {
            if self.fixed[i] {
                self.pos[i] = self.prev[i];
                self.vel[i] = Vec2::ZERO;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brush::Area;

    fn run(w: &mut World, frames: usize) {
        for _ in 0..frames {
            w.step(1.0 / 60.0);
        }
    }

    fn mean_y(w: &World, m: Material) -> f32 {
        let ys: Vec<f32> = (0..w.len()).filter(|&i| w.mat[i] == m).map(|i| w.pos[i].y).collect();
        ys.iter().sum::<f32>() / ys.len().max(1) as f32
    }

    /// A steel beam across two stone pillars, left to come to rest (and fall asleep).
    fn bridge() -> World {
        let mut w = World::new(120.0, 100.0);
        w.fill_rect(Vec2::new(20.0, 70.0), Vec2::new(30.0, 100.0), Material::Stone);
        w.fill_rect(Vec2::new(90.0, 70.0), Vec2::new(100.0, 100.0), Material::Stone);
        w.fill_rect(Vec2::new(16.0, 66.0), Vec2::new(104.0, 69.5), Material::Steel);
        // (Landing on the pillars, the springy steel rings for about three seconds.)
        run(&mut w, 420);
        assert_eq!(w.sleeping(), w.count(Material::Steel), "the beam is asleep to start with");
        w
    }

    #[test]
    fn metal_at_rest_falls_asleep() {
        let w = bridge();
        let steel = w.count(Material::Steel);
        assert_eq!(w.sleeping(), steel, "the beam sleeps once it has settled");
    }

    #[test]
    fn hot_metal_never_sleeps() {
        let mut w = World::new(120.0, 100.0);
        w.fill_rect(Vec2::new(20.0, 94.0), Vec2::new(100.0, 100.0), Material::Steel);
        for _ in 0..240 {
            for t in w.temp.iter_mut() {
                *t = 1100.0;
            }
            run(&mut w, 1);
        }
        assert_eq!(w.sleeping(), 0, "soft hot steel stays awake (it can sag)");
    }

    #[test]
    fn a_sleeping_beam_holds_up_what_rests_on_it() {
        let mut w = bridge();
        w.fill_rect(Vec2::new(50.0, 58.0), Vec2::new(60.0, 66.0), Material::Stone);
        // Long enough for the beam to take the block's weight, settle and fall asleep again.
        run(&mut w, 480);
        fn under(w: &World, m: Material) -> Vec<usize> {
            (0..w.len()).filter(|&i| w.mat[i] == m && w.pos[i].x > 51.0 && w.pos[i].x < 59.0).collect()
        }
        let beam_top = under(&w, Material::Steel).into_iter().map(|i| w.pos[i].y).fold(f32::MAX, f32::min);
        let block_bottom = under(&w, Material::Stone).into_iter().map(|i| w.pos[i].y).fold(f32::MIN, f32::max);
        assert!(w.sleeping() > 0, "asleep again under its load");
        assert!(block_bottom < beam_top - 0.8 * DIAMETER, "the block sits on the beam ({block_bottom}), not sunk into it (top {beam_top})");
        // And it stays there while the beam sleeps.
        run(&mut w, 300);
        let still = under(&w, Material::Stone).into_iter().map(|i| w.pos[i].y).fold(f32::MIN, f32::max);
        assert!((still - block_bottom).abs() < 0.1, "it doesn't sink into the sleeping beam ({block_bottom} to {still})");
    }

    #[test]
    fn a_sleeping_beam_wakes_when_hit() {
        let mut w = bridge();
        let before = mean_y(&w, Material::Steel);
        w.fill_rect(Vec2::new(52.0, 10.0), Vec2::new(68.0, 22.0), Material::Iron);
        run(&mut w, 120);
        assert!(w.sleeping() < w.count(Material::Steel) + w.count(Material::Iron), "the hit woke it");
        assert!(mean_y(&w, Material::Steel) > before + 0.2, "and the beam gave under it");
    }

    #[test]
    fn a_sleeping_beam_falls_when_its_support_is_erased() {
        let mut w = bridge();
        let before = mean_y(&w, Material::Steel);
        w.erase_in(&Area::Rect { a: Vec2::new(15.0, 69.6), b: Vec2::new(105.0, 100.0) });
        run(&mut w, 60);
        assert!(mean_y(&w, Material::Steel) > before + 5.0, "it fell ({} from {before})", mean_y(&w, Material::Steel));
    }

    #[test]
    fn a_sleeping_beam_wakes_when_heated() {
        let mut w = bridge();
        w.set_temperature_in(&Area::circle(Vec2::new(60.0, 68.0), 6.0), 900.0);
        run(&mut w, 1);
        assert_eq!(w.sleeping(), 0, "heat woke it");
    }

    #[test]
    fn a_sleeping_beam_wakes_when_flung() {
        let mut w = bridge();
        let before = mean_y(&w, Material::Steel);
        w.push_in(&Area::circle(Vec2::new(60.0, 68.0), 50.0), Vec2::new(0.0, -60.0));
        run(&mut w, 10);
        assert!(mean_y(&w, Material::Steel) < before - 1.0, "flung up, it moved");
    }

    #[test]
    fn a_sleeping_bar_falls_when_unpinned() {
        let mut w = World::new(120.0, 100.0);
        w.fill_rect(Vec2::new(40.0, 30.0), Vec2::new(80.0, 33.0), Material::Steel);
        w.toggle_pin(Vec2::new(41.0, 31.0));
        w.toggle_pin(Vec2::new(79.0, 31.0));
        run(&mut w, 240);
        assert!(w.sleeping() > 0, "held by its pins, it sleeps");
        let before = mean_y(&w, Material::Steel);
        w.toggle_pin(Vec2::new(41.0, 31.0));
        w.toggle_pin(Vec2::new(79.0, 31.0));
        run(&mut w, 60);
        assert!(mean_y(&w, Material::Steel) > before + 5.0, "unpinned, it falls");
    }
}
