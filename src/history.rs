//! Undo and redo: snapshots of the world taken just before each edit (a brush stroke, an
//! erase, loading a scene or clearing). Undo puts the world back to the last snapshot, which
//! also rewinds whatever the simulation did since; redo goes forward again. The history is
//! capped by memory, oldest snapshots first.

use crate::sim::{Snapshot, World};
use std::collections::VecDeque;

/// Most memory the undo history may hold, in bytes.
const BUDGET: usize = 256 * 1024 * 1024;
/// Most snapshots kept, however small.
const MAX_STEPS: usize = 100;

pub struct History {
    undo: VecDeque<Snapshot>,
    redo: Vec<Snapshot>,
    budget: usize,
}

impl History {
    pub fn new() -> Self {
        Self::with_budget(BUDGET)
    }

    pub fn with_budget(budget: usize) -> Self {
        Self { undo: VecDeque::new(), redo: Vec::new(), budget }
    }

    /// Remember the world as it is now, before an edit. Anything that could be redone is
    /// forgotten (the edit starts a new branch of history).
    pub fn record(&mut self, world: &World) {
        self.undo.push_back(world.snapshot());
        self.redo.clear();
        self.trim();
    }

    /// Go back to the last snapshot. Returns false if there is nothing to undo.
    pub fn undo(&mut self, world: &mut World) -> bool {
        let Some(s) = self.undo.pop_back() else { return false };
        self.redo.push(world.snapshot());
        world.restore(&s);
        true
    }

    /// Go forward again after an undo. Returns false if there is nothing to redo.
    pub fn redo(&mut self, world: &mut World) -> bool {
        let Some(s) = self.redo.pop() else { return false };
        self.undo.push_back(world.snapshot());
        world.restore(&s);
        self.trim();
        true
    }

    pub fn can_undo(&self) -> bool {
        !self.undo.is_empty()
    }

    pub fn can_redo(&self) -> bool {
        !self.redo.is_empty()
    }

    /// Drop the oldest undo steps until the history fits its budget (always keeping the
    /// newest one).
    fn trim(&mut self) {
        let size = |h: &Self| h.undo.iter().chain(h.redo.iter()).map(Snapshot::bytes).sum::<usize>();
        while self.undo.len() > 1 && (self.undo.len() > MAX_STEPS || size(self) > self.budget) {
            self.undo.pop_front();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::Material;
    use glam::Vec2;

    fn world() -> World {
        let mut w = World::new(80.0, 60.0);
        w.fill_rect(Vec2::new(10.0, 40.0), Vec2::new(30.0, 60.0), Material::Sand);
        w.fill_rect(Vec2::new(40.0, 40.0), Vec2::new(55.0, 50.0), Material::Ice);
        w
    }

    #[test]
    fn undo_restores_the_world_from_before_the_edit() {
        let mut w = world();
        for _ in 0..5 {
            w.step(1.0 / 60.0);
        }
        let mut h = History::new();
        let before = w.snapshot();
        h.record(&w);
        // An edit, then the simulation carries on.
        w.spawn_circle(Vec2::new(60.0, 20.0), 5.0, Material::Water);
        w.erase_circle(Vec2::new(20.0, 55.0), 4.0);
        for _ in 0..10 {
            w.step(1.0 / 60.0);
        }
        assert!(h.undo(&mut w));
        let after = w.snapshot();
        assert_eq!(after.len(), before.len());
        assert_eq!(after.bonds_len(), before.bonds_len());
        assert!(after.same_as(&before), "undo must put every particle back exactly");
        // The restored world keeps running.
        w.step(1.0 / 60.0);
    }

    #[test]
    fn redo_goes_forward_and_a_new_edit_clears_it() {
        let mut w = world();
        let mut h = History::new();
        h.record(&w);
        w.spawn_circle(Vec2::new(60.0, 20.0), 5.0, Material::Water);
        let edited = w.snapshot();
        assert!(h.undo(&mut w));
        assert!(h.can_redo());
        assert!(h.redo(&mut w));
        assert!(w.snapshot().same_as(&edited));
        // Undo again, then make a different edit: the old future is gone.
        assert!(h.undo(&mut w));
        h.record(&w);
        assert!(!h.can_redo());
        assert!(!h.redo(&mut w));
    }

    #[test]
    fn nothing_to_undo_is_harmless() {
        let mut w = world();
        let mut h = History::new();
        let before = w.snapshot();
        assert!(!h.undo(&mut w));
        assert!(w.snapshot().same_as(&before));
    }

    #[test]
    fn history_stays_within_its_memory_budget() {
        let mut w = world();
        let one = w.snapshot().bytes();
        let mut h = History::with_budget(one * 3);
        for _ in 0..10 {
            h.record(&w);
        }
        assert!(h.undo.len() <= 3, "kept {} snapshots", h.undo.len());
        assert!(h.can_undo());
    }
}
