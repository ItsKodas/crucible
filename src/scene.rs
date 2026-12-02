//! World size, starting scenes and particle colours shared by the app and the snapshot tool.

use crate::sim::{Material, World};
use glam::Vec2;

/// World size in particle diameters.
pub const WORLD_W: f32 = 320.0;
pub const WORLD_H: f32 = 180.0;

/// A water pool with an iceberg dropping into it, sand falling onto a ramp, and a stone
/// basin of lava on the right.
pub fn demo(w: &mut World) {
    w.clear();
    w.fill_rect(Vec2::new(0.0, 128.0), Vec2::new(115.0, WORLD_H), Material::Water);
    w.fill_rect(Vec2::new(35.0, 92.0), Vec2::new(70.0, 110.0), Material::Ice);
    w.add_segment(Vec2::new(140.0, 95.0), Vec2::new(230.0, 122.0), 2.5, Material::Wall);
    w.fill_rect(Vec2::new(180.0, 25.0), Vec2::new(215.0, 62.0), Material::Sand);
    // Lava basin.
    w.add_segment(Vec2::new(252.0, 148.0), Vec2::new(258.0, 178.0), 3.0, Material::Wall);
    w.add_segment(Vec2::new(312.0, 148.0), Vec2::new(306.0, 178.0), 3.0, Material::Wall);
    w.add_segment(Vec2::new(256.0, 178.0), Vec2::new(308.0, 178.0), 3.0, Material::Wall);
    w.fill_rect(Vec2::new(262.0, 156.0), Vec2::new(302.0, 175.0), Material::Lava);
}

/// A big iceberg dropped from high up onto the floor, to watch it smash.
pub fn ice_smash(w: &mut World) {
    w.clear();
    w.fill_rect(Vec2::new(120.0, 10.0), Vec2::new(200.0, 45.0), Material::Ice);
}

/// A big block of ice dropped onto a deep layer of snow.
pub fn ice_on_snow(w: &mut World) {
    w.clear();
    w.fill_snow(Vec2::new(0.0, WORLD_H - 40.0), Vec2::new(WORLD_W, WORLD_H));
    w.fill_rect(Vec2::new(110.0, 40.0), Vec2::new(200.0, 80.0), Material::Ice);
}

/// Stone: a pool of lava cooling into rock on the left, and a stone block dropped from high up
/// on the right, to watch it break into chunks and rubble.
pub fn stone(w: &mut World) {
    w.clear();
    let first = w.len();
    w.fill_rect(Vec2::new(40.0, WORLD_H - 30.0), Vec2::new(130.0, WORLD_H), Material::Lava);
    for t in &mut w.temp[first..] {
        *t = 1300.0;
    }
    w.fill_rect(Vec2::new(200.0, 10.0), Vec2::new(240.0, 35.0), Material::Stone);
}

/// Glass: sand hot enough to melt into molten glass on the left (it sets into glass as it
/// cools), and a glass pane dropped on the right.
pub fn glass(w: &mut World) {
    w.clear();
    let first = w.len();
    w.fill_rect(Vec2::new(40.0, WORLD_H - 25.0), Vec2::new(120.0, WORLD_H), Material::Sand);
    for t in &mut w.temp[first..] {
        *t = 1750.0;
    }
    tilted_pane(w, Vec2::new(225.0, 50.0), 70.0, 6.0, 0.35, Material::Glass);
}

/// A rectangle of `m`, `len` by `thick`, centred on `c` and tilted by `angle` radians, so a
/// drop lands on a corner first. Bondable materials are bonded into one body.
pub fn tilted_pane(w: &mut World, c: Vec2, len: f32, thick: f32, angle: f32, m: Material) {
    let first = w.len();
    let half = Vec2::new(len, thick) * 0.5;
    let (s, k) = angle.sin_cos();
    for p in World::lattice_points_pub(c - half, c + half) {
        let d = p - c;
        w.add(c + Vec2::new(k * d.x - s * d.y, s * d.x + k * d.y), m, Vec2::ZERO);
    }
    if m.is_bondable() {
        w.bond_new(first);
    }
}

/// A long ice bar resting on two stone pillars, with a block of sand about to drop onto it.
pub fn ice_beam(w: &mut World) {
    w.clear();
    w.fill_rect(Vec2::new(60.0, 120.0), Vec2::new(68.0, WORLD_H), Material::Wall);
    w.fill_rect(Vec2::new(252.0, 120.0), Vec2::new(260.0, WORLD_H), Material::Wall);
    w.fill_rect(Vec2::new(56.0, 114.0), Vec2::new(264.0, 119.5), Material::Ice);
    w.fill_rect(Vec2::new(170.0, 40.0), Vec2::new(195.0, 70.0), Material::Sand);
}

/// Steam released under a tilted ramp (it should slide up the underside and escape), next to
/// a pool of lava in a basin.
pub fn steam_ramp(w: &mut World) {
    w.clear();
    w.add_segment(Vec2::new(140.0, 95.0), Vec2::new(230.0, 122.0), 2.5, Material::Wall);
    w.fill_rect(Vec2::new(150.0, 122.0), Vec2::new(215.0, 150.0), Material::Steam);
    w.add_segment(Vec2::new(252.0, 148.0), Vec2::new(258.0, 178.0), 3.0, Material::Wall);
    w.add_segment(Vec2::new(312.0, 148.0), Vec2::new(306.0, 178.0), 3.0, Material::Wall);
    w.add_segment(Vec2::new(256.0, 178.0), Vec2::new(308.0, 178.0), 3.0, Material::Wall);
    w.fill_rect(Vec2::new(262.0, 156.0), Vec2::new(302.0, 175.0), Material::Lava);
}

/// Roughly `target` particles, half water and half sand, side by side on the floor.
pub fn benchmark(w: &mut World, target: usize) {
    w.clear();
    let per_area = 2.0 / 3f32.sqrt(); // particles per unit area in a hex lattice of spacing 1
    let width = WORLD_W * 0.5 - 2.0;
    let height = (target as f32 * 0.5 / per_area / width).min(WORLD_H - 2.0);
    let top = WORLD_H - height;
    w.fill_rect(Vec2::new(0.0, top), Vec2::new(width, WORLD_H), Material::Water);
    w.fill_rect(Vec2::new(WORLD_W - width, top), Vec2::new(WORLD_W, WORLD_H), Material::Sand);
    // Lift the sand a little so it collapses and keeps the solver busy.
    for i in 0..w.len() {
        if w.mat[i] == Material::Sand {
            w.pos[i].y -= 20.0;
            w.prev[i] = w.pos[i];
        }
    }
}

/// Colour for the heat view: deep blue (-50 deg C) through white (room temperature) to red,
/// orange and yellow-white (2000 deg C and up).
pub fn heat_color(t: f32) -> [f32; 3] {
    let stops: [(f32, [f32; 3]); 7] = [
        (-50.0, [0.10, 0.20, 0.85]),
        (0.0, [0.45, 0.75, 1.00]),
        (20.0, [0.85, 0.88, 0.92]),
        (100.0, [1.00, 0.85, 0.35]),
        (500.0, [0.95, 0.35, 0.10]),
        (1200.0, [1.00, 0.60, 0.15]),
        (2000.0, [1.00, 0.97, 0.80]),
    ];
    if t <= stops[0].0 {
        return stops[0].1;
    }
    for w in stops.windows(2) {
        let ((t0, c0), (t1, c1)) = (w[0], w[1]);
        if t <= t1 {
            let k = (t - t0) / (t1 - t0);
            return [c0[0] + (c1[0] - c0[0]) * k, c0[1] + (c1[1] - c0[1]) * k, c0[2] + (c1[2] - c0[2]) * k];
        }
    }
    stops[6].1
}

/// Linear RGB in 0..1.
pub fn color(m: Material, tint: f32, speed: f32, temp: f32) -> [f32; 3] {
    match m {
        Material::Ice => {
            let k = 0.92 + 0.08 * tint;
            [0.72 * k, 0.88 * k, 0.97 * k]
        }
        Material::Steam => {
            let k = 0.85 + 0.15 * tint;
            [0.80 * k, 0.83 * k, 0.86 * k]
        }
        Material::Lava => {
            // Hotter lava glows brighter; cooling lava darkens to a red-brown crust.
            let glow = ((temp - 1400.0) / 600.0).clamp(0.0, 1.0);
            [0.55 + 0.45 * glow, 0.12 + 0.55 * glow * glow, 0.04 + 0.15 * glow * glow * glow]
        }
        Material::Sand => {
            let k = 0.80 + 0.20 * tint;
            [0.86 * k, 0.70 * k, 0.42 * k]
        }
        Material::Water => {
            let foam = (speed / 220.0).clamp(0.0, 1.0) * 0.75;
            let base = [0.12 + 0.04 * tint, 0.38 + 0.05 * tint, 0.85];
            let white = [0.80, 0.90, 1.0];
            [
                base[0] + (white[0] - base[0]) * foam,
                base[1] + (white[1] - base[1]) * foam,
                base[2] + (white[2] - base[2]) * foam,
            ]
        }
        Material::Wall => {
            let k = 0.88 + 0.12 * tint;
            [0.46 * k, 0.48 * k, 0.52 * k]
        }
        Material::Stone => {
            let k = 0.75 + 0.25 * tint;
            [0.42 * k, 0.38 * k, 0.35 * k]
        }
        Material::Glass => {
            let k = 0.92 + 0.08 * tint;
            [0.70 * k, 0.90 * k, 0.85 * k]
        }
        Material::MoltenGlass => {
            // Brighter and more yellow than lava at the same heat.
            let glow = ((temp - 1400.0) / 600.0).clamp(0.0, 1.0);
            [0.85 + 0.15 * glow, 0.40 + 0.50 * glow, 0.10 + 0.40 * glow * glow]
        }
    }
}
