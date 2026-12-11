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

/// Erosion: a tall column of water collapses over a stone block and rushes across and around
/// it, breaking off rubble that wears into sand. (Keep painting water onto the stone to keep
/// it carving.)
pub fn erosion(w: &mut World) {
    w.clear();
    w.fill_rect(Vec2::new(130.0, WORLD_H - 40.0), Vec2::new(190.0, WORLD_H), Material::Stone);
    w.fill_rect(Vec2::new(70.0, 5.0), Vec2::new(125.0, WORLD_H), Material::Water);
}
/// Fire: a wooden hut whose corner post has caught light, a stack of logs next to a pool of
/// lava, and a pond with an oil slick that a burning log will reach.
pub fn fire(w: &mut World) {
    w.clear();
    // The hut: a floor beam, two posts and a roof beam, all wood.
    w.fill_rect(Vec2::new(30.0, WORLD_H - 6.0), Vec2::new(110.0, WORLD_H), Material::Wood);
    w.fill_rect(Vec2::new(36.0, WORLD_H - 50.0), Vec2::new(42.0, WORLD_H - 6.0), Material::Wood);
    w.fill_rect(Vec2::new(98.0, WORLD_H - 50.0), Vec2::new(104.0, WORLD_H - 6.0), Material::Wood);
    w.fill_rect(Vec2::new(28.0, WORLD_H - 57.0), Vec2::new(112.0, WORLD_H - 50.0), Material::Wood);
    // Light the foot of the left post.
    w.heat_in(&crate::brush::Area::Rect { a: Vec2::new(34.0, WORLD_H - 14.0), b: Vec2::new(44.0, WORLD_H - 6.0) }, 450.0);
    // Logs stacked by a lava pool in a stone basin.
    w.fill_rect(Vec2::new(150.0, WORLD_H - 8.0), Vec2::new(176.0, WORLD_H), Material::Wood);
    w.fill_rect(Vec2::new(152.0, WORLD_H - 16.0), Vec2::new(174.0, WORLD_H - 8.0), Material::Wood);
    w.add_segment(Vec2::new(182.0, WORLD_H - 18.0), Vec2::new(182.0, WORLD_H), 3.0, Material::Wall);
    w.add_segment(Vec2::new(212.0, WORLD_H - 18.0), Vec2::new(212.0, WORLD_H), 3.0, Material::Wall);
    w.fill_rect(Vec2::new(178.0, WORLD_H - 16.0), Vec2::new(180.5, WORLD_H), Material::Lava);
    w.fill_rect(Vec2::new(184.0, WORLD_H - 14.0), Vec2::new(210.0, WORLD_H), Material::Lava);
    // A pond with oil floating on it, behind a stone bank so it stays put.
    w.fill_rect(Vec2::new(222.0, WORLD_H - 34.0), Vec2::new(229.0, WORLD_H), Material::Wall);
    w.fill_rect(Vec2::new(230.0, WORLD_H - 25.0), Vec2::new(WORLD_W, WORLD_H), Material::Water);
    w.fill_rect(Vec2::new(240.0, WORLD_H - 31.0), Vec2::new(310.0, WORLD_H - 26.0), Material::Oil);
}

/// Wood: a long plank dropped onto a stone ridge (it splits and splinters along its grain),
/// and a thick post standing on the floor to knock over or load.
pub fn wood(w: &mut World) {
    w.clear();
    w.add_segment(Vec2::new(110.0, WORLD_H - 30.0), Vec2::new(110.0, WORLD_H), 5.0, Material::Wall);
    w.fill_rect(Vec2::new(40.0, 20.0), Vec2::new(180.0, 30.0), Material::Wood);
    w.fill_rect(Vec2::new(240.0, WORLD_H - 70.0), Vec2::new(252.0, WORLD_H), Material::Wood);
}

/// Wind: things for the wind tool to blow about. A snow drift, a sand heap and a pile of ash,
/// a stone windbreak, and a log fire whose hot air rises in a column (see it with the Air view).
pub fn wind(w: &mut World) {
    w.clear();
    w.fill_snow(Vec2::new(0.0, WORLD_H - 12.0), Vec2::new(90.0, WORLD_H));
    w.fill_rect(Vec2::new(105.0, WORLD_H - 14.0), Vec2::new(140.0, WORLD_H), Material::Sand);
    w.fill_rect(Vec2::new(150.0, WORLD_H - 6.0), Vec2::new(175.0, WORLD_H), Material::Ash);
    w.fill_rect(Vec2::new(185.0, WORLD_H - 30.0), Vec2::new(191.0, WORLD_H), Material::Wall);
    w.fill_rect(Vec2::new(230.0, WORLD_H - 6.0), Vec2::new(262.0, WORLD_H), Material::Wood);
    w.fill_rect(Vec2::new(236.0, WORLD_H - 12.0), Vec2::new(256.0, WORLD_H - 6.0), Material::Wood);
    w.heat_in(&crate::brush::Area::Rect { a: Vec2::new(228.0, WORLD_H - 14.0), b: Vec2::new(264.0, WORLD_H) }, 450.0);
}

/// A glass box standing on the floor, its walls 4 thick and its roof 6 (thin glass can't
/// span much under its own weight), with a block of `inside` in the middle.
fn glass_box(w: &mut World, x0: f32, x1: f32, y0: f32, inside: Material) {
    let y1 = WORLD_H;
    w.fill_rect(Vec2::new(x0, y0), Vec2::new(x1, y0 + 6.0), Material::Glass);
    w.fill_rect(Vec2::new(x0, y0 + 6.0), Vec2::new(x0 + 4.0, y1), Material::Glass);
    w.fill_rect(Vec2::new(x1 - 4.0, y0 + 6.0), Vec2::new(x1, y1), Material::Glass);
    let c = Vec2::new((x0 + x1) * 0.5, (y0 + y1) * 0.5 + 3.0);
    w.fill_rect(c - Vec2::splat(2.0), c + Vec2::splat(2.0), inside);
}

/// Pressure: a pump sealed in a glass box (it bursts), a vacuum sealed in another (it caves
/// in), a stone chamber with a pump inside venting through a small hole (smoke shows the jet),
/// and a gunpowder fuse running to TNT stacked against a stone wall (light the fuse's end
/// with Heat, or set the TNT off with Blast).
pub fn pressure(w: &mut World) {
    w.clear();
    glass_box(w, 14.0, 40.0, WORLD_H - 26.0, Material::Pump);
    glass_box(w, 56.0, 82.0, WORLD_H - 26.0, Material::Vacuum);
    // The stone chamber, with a vent on its right side near the top.
    let (x0, x1, y0) = (100.0, 150.0, WORLD_H - 40.0);
    w.fill_rect(Vec2::new(x0, y0), Vec2::new(x1, y0 + 6.0), Material::Wall);
    w.fill_rect(Vec2::new(x0, y0 + 6.0), Vec2::new(x0 + 6.0, WORLD_H), Material::Wall);
    w.fill_rect(Vec2::new(x1 - 6.0, y0 + 6.0), Vec2::new(x1, y0 + 10.0), Material::Wall);
    w.fill_rect(Vec2::new(x1 - 6.0, y0 + 16.0), Vec2::new(x1, WORLD_H), Material::Wall);
    w.fill_rect(Vec2::new(118.0, WORLD_H - 12.0), Vec2::new(124.0, WORLD_H - 6.0), Material::Pump);
    w.fill_rect(Vec2::new(108.0, y0 + 8.0), Vec2::new(140.0, y0 + 20.0), Material::Smoke);
    w.fill_rect(Vec2::new(156.0, WORLD_H - 4.0), Vec2::new(186.0, WORLD_H), Material::Ash);
    // The fuse, the charge and the wall.
    w.fill_rect(Vec2::new(200.0, WORLD_H - 2.0), Vec2::new(250.0, WORLD_H), Material::Gunpowder);
    w.fill_rect(Vec2::new(250.0, WORLD_H - 12.0), Vec2::new(262.0, WORLD_H), Material::Tnt);
    w.fill_rect(Vec2::new(266.0, WORLD_H - 50.0), Vec2::new(272.0, WORLD_H), Material::Stone);
    w.fill_rect(Vec2::new(276.0, WORLD_H - 20.0), Vec2::new(300.0, WORLD_H), Material::Stone);
    w.fill_rect(Vec2::new(280.0, WORLD_H - 34.0), Vec2::new(296.0, WORLD_H - 20.0), Material::Sand);
}

/// String, fabric and rubber, and metals: a stone weight hanging on a rope from a beam, a
/// fabric banner hung from a rail, a rubber ball to drop, a steel beam and a copper one on
/// posts with heavy blocks about to fall on them (steel dents a little, copper bends), and a
/// copper bar with lava under one end (feel the heat travel along it with the Heat view).
pub fn workshop(w: &mut World) {
    w.clear();
    let floor = WORLD_H;
    // The beam the rope hangs from, the weight, then the rope (painted last, so it ties to both).
    w.fill_rect(Vec2::new(20.0, 20.0), Vec2::new(60.0, 24.0), Material::Wall);
    w.fill_rect(Vec2::new(32.0, 62.0), Vec2::new(44.0, 72.0), Material::Stone);
    let first = w.len();
    for k in 0..38 {
        w.add(Vec2::new(38.0, 24.3 + k as f32), Material::String, Vec2::ZERO);
    }
    w.link_new(first);
    // A banner of fabric hung from a rail.
    w.fill_rect(Vec2::new(70.0, 20.0), Vec2::new(110.0, 23.0), Material::Wall);
    w.fill_rect(Vec2::new(74.0, 23.2), Vec2::new(106.0, 26.0), Material::Fabric);
    // A rubber ball high up.
    let c = Vec2::new(130.0, 30.0);
    for p in World::lattice_points_pub(c - Vec2::splat(6.0), c + Vec2::splat(6.0)) {
        if p.distance(c) < 6.0 {
            w.add(p, Material::Rubber, Vec2::ZERO);
        }
    }
    let first = w.len() - World::lattice_points_pub(c - Vec2::splat(6.0), c + Vec2::splat(6.0)).iter().filter(|p| p.distance(c) < 6.0).count();
    w.link_new(first);
    // Steel and copper beams on posts, with blocks about to land on them.
    for (x0, m) in [(155.0, Material::Steel), (215.0, Material::Copper)] {
        w.fill_rect(Vec2::new(x0, floor - 30.0), Vec2::new(x0 + 5.0, floor), Material::Wall);
        w.fill_rect(Vec2::new(x0 + 45.0, floor - 30.0), Vec2::new(x0 + 50.0, floor), Material::Wall);
        w.fill_rect(Vec2::new(x0 - 2.0, floor - 34.0), Vec2::new(x0 + 52.0, floor - 30.0), m);
        w.fill_rect(Vec2::new(x0 + 17.0, 20.0), Vec2::new(x0 + 33.0, 34.0), Material::Stone);
    }
    // A copper bar along the floor with lava under its far end.
    w.add_segment(Vec2::new(276.0, floor - 8.0), Vec2::new(276.0, floor), 2.0, Material::Wall);
    w.fill_rect(Vec2::new(278.0, floor - 6.0), Vec2::new(318.0, floor), Material::Lava);
    w.fill_rect(Vec2::new(250.0, floor - 12.0), Vec2::new(316.0, floor - 8.0), Material::Copper);
}

/// Molten metals: pools of molten copper and molten tin side by side (where they meet they
/// mix into bronze), molten iron with ash (carbon) sprinkled on it (it turns to steel), a pool
/// of molten wax, and a block of iron standing in water (it rusts, slowly).
pub fn foundry(w: &mut World) {
    w.clear();
    let floor = WORLD_H;
    // Crucibles of wall.
    for (x0, x1) in [(20.0, 110.0), (130.0, 200.0), (220.0, 260.0)] {
        w.fill_rect(Vec2::new(x0, floor - 30.0), Vec2::new(x0 + 4.0, floor), Material::Wall);
        w.fill_rect(Vec2::new(x1 - 4.0, floor - 30.0), Vec2::new(x1, floor), Material::Wall);
    }
    w.fill_rect(Vec2::new(24.0, floor - 16.0), Vec2::new(66.0, floor), Material::MoltenCopper);
    w.fill_rect(Vec2::new(66.0, floor - 16.0), Vec2::new(106.0, floor), Material::MoltenTin);
    w.fill_rect(Vec2::new(134.0, floor - 16.0), Vec2::new(196.0, floor), Material::MoltenIron);
    w.fill_rect(Vec2::new(150.0, floor - 40.0), Vec2::new(180.0, floor - 37.0), Material::Ash);
    w.fill_rect(Vec2::new(224.0, floor - 12.0), Vec2::new(256.0, floor), Material::MoltenWax);
    // Iron standing in water.
    w.fill_rect(Vec2::new(272.0, floor - 30.0), Vec2::new(276.0, floor), Material::Wall);
    w.fill_rect(Vec2::new(314.0, floor - 30.0), Vec2::new(318.0, floor), Material::Wall);
    w.fill_rect(Vec2::new(288.0, floor - 18.0), Vec2::new(302.0, floor), Material::Iron);
    w.fill_rect(Vec2::new(276.0, floor - 24.0), Vec2::new(314.0, floor), Material::Water);
    // Keep the tin as hot as the copper, so neither sets where they meet.
    for i in 0..w.len() {
        if w.mat[i] == Material::MoltenTin {
            w.temp[i] = 1150.0;
        }
    }
}

/// Things to break: a thin copper strip a stone block drops on, a glass pane, a wooden beam, a stone wall and a brick wall, each with a
/// charge of TNT against it (heat one, or blast it, to see how each breaks).
pub fn demolition(w: &mut World) {
    w.clear();
    let floor = WORLD_H;
    // A thin copper strip between two walls, a big stone block about to drop on it.
    w.fill_rect(Vec2::new(16.0, floor - 60.0), Vec2::new(22.0, floor), Material::Wall);
    w.fill_rect(Vec2::new(68.0, floor - 60.0), Vec2::new(74.0, floor), Material::Wall);
    w.fill_rect(Vec2::new(16.0, floor - 64.0), Vec2::new(74.0, floor - 61.0), Material::Copper);
    w.fill_rect(Vec2::new(30.0, 10.0), Vec2::new(60.0, 40.0), Material::Stone);
    // A glass pane standing on the floor, TNT by its foot.
    w.fill_rect(Vec2::new(110.0, floor - 50.0), Vec2::new(116.0, floor), Material::Glass);
    w.fill_rect(Vec2::new(118.0, floor - 6.0), Vec2::new(124.0, floor), Material::Tnt);
    // A wooden beam across two walls, TNT on it.
    w.fill_rect(Vec2::new(160.0, floor - 20.0), Vec2::new(164.0, floor), Material::Wall);
    w.fill_rect(Vec2::new(206.0, floor - 20.0), Vec2::new(210.0, floor), Material::Wall);
    w.fill_rect(Vec2::new(156.0, floor - 26.0), Vec2::new(214.0, floor - 20.0), Material::Wood);
    w.fill_rect(Vec2::new(180.0, floor - 31.0), Vec2::new(190.0, floor - 26.0), Material::Tnt);
    // A stone wall, TNT against its foot.
    w.fill_rect(Vec2::new(236.0, floor - 50.0), Vec2::new(250.0, floor), Material::Stone);
    w.fill_rect(Vec2::new(226.0, floor - 6.0), Vec2::new(234.0, floor), Material::Tnt);
    // A brick wall, TNT against its foot.
    w.fill_rect(Vec2::new(272.0, floor - 50.0), Vec2::new(310.0, floor), Material::Brick);
    w.fill_rect(Vec2::new(262.0, floor - 6.0), Vec2::new(270.0, floor), Material::Tnt);
}

/// The built-in creations: the boat afloat in a harbour, the house and the skyscraper on the
/// shore.
pub fn harbour(w: &mut World) {
    w.clear();
    let floor = WORLD_H;
    w.fill_rect(Vec2::new(196.0, floor - 50.0), Vec2::new(202.0, floor), Material::Wall);
    w.fill_rect(Vec2::new(0.0, floor - 40.0), Vec2::new(196.0, floor), Material::Water);
    let boat = crate::creations::boat();
    w.paste(&boat, Vec2::new(70.0, floor - 40.0 - boat.size.y + 4.0));
    let house = crate::creations::house();
    w.paste(&house, Vec2::new(208.0, floor - house.size.y));
    let tower = crate::creations::skyscraper();
    w.paste(&tower, Vec2::new(276.0, floor - tower.size.y));
}

/// Clone and void blocks: on the left a water clone and a sand clone pour onto a void that
/// eats only water (the sand piles up); on the right a clone making water and oil jets them
/// out at full flow into a void that eats everything.
pub fn machines(w: &mut World) {
    use crate::machines::{ALL, bit};
    w.clear();
    let floor = WORLD_H;
    let (makes, eats, flow) = (w.makes, w.eats, w.flow);
    w.eats = bit(Material::Water);
    w.fill_rect(Vec2::new(30.0, floor - 6.0), Vec2::new(170.0, floor), Material::Void);
    w.eats = ALL;
    w.fill_rect(Vec2::new(200.0, floor - 6.0), Vec2::new(300.0, floor), Material::Void);
    w.fill_rect(Vec2::new(196.0, floor - 40.0), Vec2::new(200.0, floor), Material::Wall);
    w.makes = bit(Material::Water);
    w.fill_rect(Vec2::new(60.0, 30.0), Vec2::new(68.0, 36.0), Material::Clone);
    w.makes = bit(Material::Sand);
    w.fill_rect(Vec2::new(120.0, 30.0), Vec2::new(128.0, 36.0), Material::Clone);
    w.makes = bit(Material::Water) | bit(Material::Oil);
    w.flow = crate::machines::FLOW_MAX;
    w.fill_rect(Vec2::new(246.0, 30.0), Vec2::new(254.0, 36.0), Material::Clone);
    (w.makes, w.eats, w.flow) = (makes, eats, flow);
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
    // Down to absolute zero (near-black violet) and up past white heat to a star's heat (blue
    // white, then violet); above white heat the steps go by powers of ten.
    let stops: [(f32, [f32; 3]); 12] = [
        (-273.15, [0.03, 0.0, 0.10]),
        (-200.0, [0.18, 0.04, 0.50]),
        (-50.0, [0.10, 0.20, 0.85]),
        (0.0, [0.45, 0.75, 1.00]),
        (20.0, [0.85, 0.88, 0.92]),
        (100.0, [1.00, 0.85, 0.35]),
        (500.0, [0.95, 0.35, 0.10]),
        (1200.0, [1.00, 0.60, 0.15]),
        (2000.0, [1.00, 0.97, 0.80]),
        (10_000.0, [0.80, 0.90, 1.00]),
        (500_000.0, [0.50, 0.55, 1.00]),
        (15_000_000.0, [0.85, 0.40, 1.00]),
    ];
    if t <= stops[0].0 {
        return stops[0].1;
    }
    for w in stops.windows(2) {
        let ((t0, c0), (t1, c1)) = (w[0], w[1]);
        if t <= t1 {
            let k = if t0 >= 2000.0 { (t / t0).log10() / (t1 / t0).log10() } else { (t - t0) / (t1 - t0) };
            return [c0[0] + (c1[0] - c0[0]) * k, c0[1] + (c1[1] - c0[1]) * k, c0[2] + (c1[2] - c0[2]) * k];
        }
    }
    stops[stops.len() - 1].1
}

/// A temperature, short (for the gauge): "20 C", "376k C", "15M C".
pub fn temperature_short(t: f32) -> String {
    if t >= 1.0e6 {
        let m = t / 1.0e6;
        if m >= 9.95 { format!("{m:.0}M C") } else { format!("{m:.1}M C") }
    } else if t >= 1.0e4 {
        format!("{:.0}k C", t / 1.0e3)
    } else {
        format!("{t:.0} C")
    }
}

/// A temperature for people: "20 C", "3.2 million C", and near absolute zero in kelvin too.
pub fn temperature_text(t: f32) -> String {
    if t >= 1.0e6 {
        format!("{:.1} million C", t / 1.0e6)
    } else if t >= 1.0e4 {
        format!("{:.0} thousand C", t / 1.0e3)
    } else if t < -250.0 {
        format!("{:.1} C ({:.1} K)", t, t - crate::sim::ABSOLUTE_ZERO)
    } else {
        format!("{t:.0} C")
    }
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
        Material::Wood => {
            let k = 0.85 + 0.15 * tint;
            [0.55 * k, 0.36 * k, 0.20 * k]
        }
        Material::Oil => [0.32 + 0.05 * tint, 0.24, 0.08],
        Material::Fire => {
            let hot = ((temp - 550.0) / 550.0).clamp(0.0, 1.0);
            [1.0, 0.35 + 0.55 * hot, 0.08 + 0.5 * hot * hot]
        }
        Material::Smoke => {
            let k = 0.25 + 0.1 * tint;
            [k, k, k * 1.05]
        }
        Material::Ash => {
            let k = 0.62 + 0.15 * tint;
            [k, k * 0.98, k * 0.95]
        }
        Material::Stone => {
            let k = 0.75 + 0.25 * tint;
            [0.42 * k, 0.38 * k, 0.35 * k]
        }
        // Brick: each brick its own shade of fired red (its tone); mortar grey.
        Material::Mortar => {
            let k = 0.92 + 0.12 * tint;
            [0.56 * k, 0.53 * k, 0.49 * k]
        }
        Material::Brick => {
            let k = 0.8 + 0.3 * tint;
            [0.62 * k, 0.27 * k, 0.19 * k]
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
        Material::Gunpowder => {
            let k = 0.75 + 0.25 * tint;
            [0.20 * k, 0.19 * k, 0.18 * k]
        }
        Material::Tnt => {
            let k = 0.9 + 0.1 * tint;
            [0.78 * k, 0.16 * k, 0.12 * k]
        }
        // Machines: wall-grey with a coloured face (red pumps air in, blue sucks it out).
        Material::Pump => [0.72, 0.30, 0.26],
        Material::Vacuum => [0.26, 0.42, 0.75],
        // Plasma: violet-white, brighter the hotter.
        Material::Plasma => {
            let k = (0.85 + 0.15 * tint).min(1.0);
            [0.82 * k, 0.70 * k, 1.0 * k]
        }
        // Clone makes (yellow), void takes away (dark violet).
        Material::Clone => [0.86, 0.74, 0.22],
        Material::Void => [0.22, 0.12, 0.30],
        Material::String => {
            let k = 0.85 + 0.15 * tint;
            [0.86 * k, 0.80 * k, 0.64 * k]
        }
        Material::Fabric => {
            let k = 0.85 + 0.15 * tint;
            [0.62 * k, 0.22 * k, 0.28 * k]
        }
        Material::Rubber => [0.16, 0.15, 0.17],
        Material::MoltenRubber => [0.11, 0.1, 0.11],
        Material::Wax | Material::MoltenWax => [0.94, 0.88, 0.72],
        Material::Iron | Material::MoltenIron => [0.46, 0.46, 0.49],
        Material::Steel | Material::MoltenSteel => [0.64, 0.67, 0.72],
        Material::Copper | Material::MoltenCopper => [0.80, 0.47, 0.27],
        Material::Tin | Material::MoltenTin => [0.76, 0.77, 0.80],
        Material::Bronze | Material::MoltenBronze => [0.72, 0.52, 0.26],
        Material::Rust => {
            let k = 0.8 + 0.2 * tint;
            [0.58 * k, 0.27 * k, 0.12 * k]
        }
        // Vapours: a haze of their substance's colour (copper's burns green).
        Material::GlassVapour => [0.92, 0.78, 0.50],
        Material::RockVapour => [0.78, 0.50, 0.34],
        Material::IronVapour => [0.72, 0.72, 0.78],
        Material::SteelVapour => [0.80, 0.82, 0.88],
        Material::CopperVapour => [0.42, 0.86, 0.56],
        Material::TinVapour => [0.82, 0.84, 0.90],
        Material::BronzeVapour => [0.86, 0.68, 0.42],
        Material::WaxVapour => [0.92, 0.90, 0.85],
        Material::OilVapour => [0.58, 0.48, 0.28],
        Material::FrozenOil => [0.40, 0.31, 0.15],
        Material::Ceramic => {
            let k = 0.92 + 0.08 * tint;
            [0.93 * k, 0.90 * k, 0.83 * k]
        }
        Material::MoltenCeramic => [0.95, 0.86, 0.72],
        Material::CeramicVapour => [0.96, 0.92, 0.84],
        // Oxygen pale blue, hydrogen a faint pink-white, carbon dioxide a white fog (all faint).
        Material::Oxygen => [0.62, 0.78, 0.98],
        Material::LiquidOxygen => [0.55, 0.75, 0.98],
        Material::SolidOxygen => [0.70, 0.84, 1.0],
        Material::Hydrogen => [0.95, 0.85, 0.92],
        Material::LiquidHydrogen => [0.86, 0.90, 0.98],
        Material::SolidHydrogen => [0.94, 0.95, 0.98],
        Material::Coal => {
            let k = 0.8 + 0.4 * tint;
            [0.19 * k, 0.19 * k, 0.21 * k]
        }
        Material::DryIce => [0.93, 0.95, 0.97],
        Material::CarbonDioxide => [0.90, 0.92, 0.94],
        Material::Battery => [0.92, 0.76, 0.18],
        Material::Lamp => [1.0, 0.93, 0.68],
        Material::Laser => [0.85, 0.18, 0.22],
        Material::Photon => [1.0, 1.0, 1.0],
        Material::CoalDust => {
            let k = 0.85 + 0.3 * tint;
            [0.13 * k, 0.13 * k, 0.14 * k]
        }
        // Carbon vapour: a dark, sooty haze.
        Material::CarbonVapour => [0.30, 0.28, 0.27],
        // Gravel: pale, dusty broken stone.
        Material::Gravel => {
            let k = 0.9 + 0.2 * tint;
            [0.63 * k, 0.6 * k, 0.55 * k]
        }
        // Helium: a faint pinkish haze; its liquids a pale clear blue, the superfluid a touch
        // brighter; the solid frost-white.
        Material::Helium => [0.96, 0.86, 0.90],
        Material::LiquidHelium => [0.80, 0.88, 0.98],
        Material::SuperfluidHelium => [0.74, 0.90, 1.0],
        Material::SolidHelium => [0.93, 0.96, 1.0],
        // Acid: a sickly clear yellow-green. Lye: clear pale blue. Salt water: like water.
        Material::Acid => [0.70, 0.86, 0.30],
        Material::Lye => [0.72, 0.84, 0.95],
        Material::SaltWater => [0.22, 0.48, 0.80],
        // Salt: white crystals. Sodium: dull silver; molten, brighter.
        Material::Salt => {
            let k = 0.92 + 0.1 * tint;
            [0.95 * k, 0.95 * k, 0.94 * k]
        }
        Material::Sodium => [0.74, 0.74, 0.70],
        Material::MoltenSodium => [0.84, 0.84, 0.80],
        // Chlorine: yellow-green gas.
        Material::Chlorine => [0.68, 0.82, 0.30],
        // Pressure ice: like ice, a shade bluer.
        Material::PressedIce => [0.72, 0.84, 0.95],
    }
}

/// The wave tank's size (particles across and down): it is built at this size, not fitted.
pub const WAVES_SIZE: (u32, u32) = (640, 160);
/// The wave paddle: how far it pushes out (units), and how many seconds one swing out and back
/// takes. Further: taller waves. Longer: longer, faster waves.
pub const WAVE_REACH: f32 = 24.0;
pub const WAVE_PERIOD: f32 = 3.0;
/// How deep the water is, and the beach: where it starts and how high it reaches at the far wall.
const WAVE_DEPTH: f32 = 40.0;
const BEACH_FROM: f32 = 240.0;
const BEACH_TOP: f32 = 60.0;

/// How high the wave tank's beach is at `x` (above the floor), in a tank `width` long.
pub fn beach_height(width: f32, x: f32) -> f32 {
    ((x - BEACH_FROM) / (width - BEACH_FROM)).clamp(0.0, 1.0) * BEACH_TOP
}

/// A long, low wave tank: a paddle on the left (see `WavePaddle`) makes waves that run down the
/// tank and break on a sand beach at the far end.
pub fn waves(w: &mut World) {
    w.clear();
    let base = 3.0;
    w.wave = Some(crate::sim::WavePaddle::new(base, WAVE_REACH, WAVE_PERIOD));
    tank(w, base);
}

/// The wind's speed (units a second) in the wind wave tank, and how far above the still water
/// it is held to that speed (the air nearer the water is left to itself).
pub const BREEZE_SPEED: f32 = 150.0;
pub const BREEZE_GAP: f32 = 12.0;

/// The same tank with no paddle, and a steady wind blowing down it from left to right (see
/// `Breeze`): for watching wind raise waves.
pub fn wind_waves(w: &mut World) {
    w.clear();
    tank(w, 1.0);
    w.breeze = Some(crate::sim::Breeze::new(w.height - WAVE_DEPTH, crate::pressure::knob("BREEZE_SPEED", BREEZE_SPEED), crate::pressure::knob("BREEZE_GAP", BREEZE_GAP)));
}

/// The wave tank's water and beach, from `base` along.
fn tank(w: &mut World, base: f32) {
    let (width, floor) = (w.width, w.height);
    let sea = floor - WAVE_DEPTH;
    let beach = |x: f32| floor - beach_height(width, x);
    for p in World::lattice_points_pub(Vec2::new(base, sea.min(floor - BEACH_TOP)), Vec2::new(width, floor)) {
        if p.y >= beach(p.x) {
            w.add(p, Material::Sand, Vec2::ZERO);
        } else if p.y >= sea {
            w.add(p, Material::Water, Vec2::ZERO);
        }
    }
}
