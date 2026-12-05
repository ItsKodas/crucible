//! Pins: Alt + click on a solid nails the bit under the cursor to the world, where it is.
//! A rigid body pinned at one spot swings from it, at two it is held fast; metal and other
//! linked solids hang from their pin the same way. Pins are kept by particle id (they last
//! through the reordering of particles, and are part of undo), and drop out when what they
//! hold melts or is gone.
//!
//! In the solver a pin is a hard limit like the walls: fitting a body to its shape, its pinned
//! bits are held at their pins and the body is fitted again around them (see `match_shapes`),
//! so it turns about them; and after each solve every pinned bit is put back, still.

use crate::sim::{Material, World};
use glam::Vec2;

/// A click this close (world units) to a pin takes it out; otherwise it pins the nearest solid
/// bit within `PIN_FIND`. (One bit, a point: a pin is a pivot. Holding two bits a little
/// apart would clamp the body, so it couldn't turn.)
const UNPIN_REACH: f32 = 2.0;
const PIN_FIND: f32 = 2.0;

impl Material {
    /// Solids, that can be pinned (not liquids, gases or flames, or what is fixed already).
    fn pinnable(self) -> bool {
        let p = self.props();
        p.inv_mass > 0.0 && !self.is_fluid() && !self.is_gas() && !p.ghost
    }
}

impl World {
    /// Alt + click at `at`: take out the pins near it, or pin what is there. True if it pinned.
    pub fn toggle_pin(&mut self, at: Vec2) -> bool {
        // (Sleeping metal has to feel a pin come or go: see sleep.rs.)
        self.sleep.wake_all = true;
        let near: Vec<u32> = self.pins.iter().filter(|(_, p)| p.distance(at) < UNPIN_REACH).map(|(&id, _)| id).collect();
        if !near.is_empty() {
            for id in near {
                self.pins.remove(&id);
            }
            return false;
        }
        let nearest = (0..self.len())
            .filter(|&i| self.mat[i].pinnable() && self.pos[i].distance(at) < PIN_FIND)
            .min_by(|&a, &b| self.pos[a].distance(at).total_cmp(&self.pos[b].distance(at)));
        match nearest.and_then(|i| self.ids.get(i).map(|&id| (id, self.pos[i]))) {
            Some((id, p)) => {
                self.pins.insert(id, p);
                true
            }
            None => false,
        }
    }

    /// Where each particle is pinned (by index), for this step's substeps; empty if nothing
    /// is. Pins on what has melted or gone are dropped.
    pub(crate) fn place_pins(&mut self) {
        self.pin_at.clear();
        if self.pins.is_empty() {
            return;
        }
        let mut alive = std::collections::HashSet::new();
        self.pin_at.resize(self.len(), None);
        for i in 0..self.len() {
            let id = self.ids[i];
            if let Some(&p) = self.pins.get(&id) {
                if self.mat[i].pinnable() {
                    self.pin_at[i] = Some(p);
                    alive.insert(id);
                }
            }
        }
        self.pins.retain(|id, _| alive.contains(id));
    }

    /// Put every pinned bit back on its pin (after a solve), and (`still`) stop it.
    pub(crate) fn hold_pins(&mut self, still: bool) {
        if self.pin_at.is_empty() {
            return;
        }
        for i in 0..self.pin_at.len().min(self.len()) {
            if let Some(p) = self.pin_at[i] {
                self.pos[i] = p;
                if still {
                    self.vel[i] = Vec2::ZERO;
                }
            }
        }
    }
}
