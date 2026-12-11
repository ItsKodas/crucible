//! Headless tools: `--bench` measures solver cost, `--snapshot` renders frames to PNG.

use crate::scene::{self, WORLD_H, WORLD_W};
use crate::sim::{DIAMETER, Material, RADIUS, World};
use std::fs::File;
use std::io::BufWriter;
use std::path::Path;

const DT: f32 = 1.0 / 60.0;

/// `--bench-scenes`: the heaviest test scenes, headless, with where each step's time goes.
pub fn bench_scenes() {
    let scenes: [(&str, fn(&mut World)); 4] = [("demolition", scene::demolition), ("harbour", scene::harbour), ("foundry", scene::foundry), ("ocean", ocean)];
    let only = std::env::var("P_ONLY").ok();
    for (name, build) in scenes {
        if only.as_deref().is_some_and(|o| o != name) {
            continue;
        }
        let mut w = World::new(WORLD_W, WORLD_H);
        build(&mut w);
        for _ in 0..60 {
            w.step(DT);
        }
        let frames = 240;
        let (mut _total, mut wall, mut grid, mut nbrs, mut integ) = (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let mut prof = [0.0f32; crate::sim::PROFILE.len()];
        for _ in 0..frames {
            let t = std::time::Instant::now();
            w.step(DT);
            wall += t.elapsed().as_secs_f32() * 1000.0;
            _total += w.stats.total_ms;
            grid += w.stats.grid_ms;
            nbrs += w.stats.neighbors_ms;
            integ += w.stats.integrate_ms;
            for (a, v) in prof.iter_mut().zip(w.stats.prof) {
                *a += v;
            }
        }
        let f = frames as f32;
        println!("{name}: {} particles, {:.2} ms a step ({:.0} steps a second)", w.len(), wall / f, 1000.0 * f / wall);
        let mut parts: Vec<(&str, f32)> = crate::sim::PROFILE.iter().copied().zip(prof.iter().map(|p| p / f)).collect();
        parts.sort_by(|a, b| b.1.total_cmp(&a.1));
        let shown: Vec<String> = parts.iter().filter(|p| p.1 >= 0.05).map(|(n, v)| format!("{n} {v:.2}")).collect();
        println!("    {}", shown.join(", "));
        println!("    grid {:.2}, neighbours {:.2}, integrate+velocities {:.2}", grid / f, nbrs / f, integ / f);
    }
}

/// A deep pool across the whole world (most of a big scene is often water).
fn ocean(w: &mut World) {
    let (ww, wh) = (w.width, w.height);
    w.fill_rect(glam::Vec2::new(0.0, wh * 0.4), glam::Vec2::new(ww, wh), crate::sim::Material::Water);
}

/// `--gpu-check <what> [frames] [out.png]`: run the GPU engine without a window on a small test
/// (sand: a block of sand left to slump; steel: a steel block; mix: water, sand and a falling
/// steel block), then print how it went and save a picture of the world.
pub fn gpu_check(args: &[String]) {
    let at = args.iter().position(|a| a == "--gpu-check").unwrap();
    let what = args.get(at + 1).map(|s| s.as_str()).unwrap_or("mix");
    let frames: usize = args.get(at + 2).and_then(|s| s.parse().ok()).unwrap_or(180);
    let out = args.get(at + 3).cloned().unwrap_or_else(|| format!("target/gpu_{what}.png"));
    let mut w = if what == "waves" || what == "windwaves" { World::new(crate::scene::WAVES_SIZE.0 as f32, crate::scene::WAVES_SIZE.1 as f32) } else { World::new(WORLD_W, WORLD_H) };
    crate::gpu::set_active(true);
    let Some(mut gpu) = crate::gpu::Gpu::new(w.width, w.height) else {
        println!("no GPU");
        return;
    };
    use crate::sim::Material::*;
    use glam::Vec2;
    let (ww, wh) = (w.width, w.height);
    // (LEAKY=1: walls leak air.)
    w.params.leaky = std::env::var("LEAKY").is_ok();
    // (The bridge check: where the dropped ball starts in the particles.)
    let mut ball_from = usize::MAX;
    match what {
        "sand" => w.fill_rect(Vec2::new(ww * 0.5 - 25.0, wh - 50.0), Vec2::new(ww * 0.5 + 25.0, wh), Sand),
        "steeldrop" => w.fill_rect(Vec2::new(ww * 0.5 - 40.0, 20.0), Vec2::new(ww * 0.5 + 40.0, 45.0), Steel),
        "steelhigh" => w.fill_rect(Vec2::new(ww * 0.5 - 20.0, 10.0), Vec2::new(ww * 0.5 + 20.0, 40.0), Steel),
        "steelbeam" | "steelhit" => {
            // A steel beam across two stone blocks (it should sag a little and hold); with a
            // stone block dropped on its middle (`steelhit`: it should bend, and stay bent).
            w.fill_rect(Vec2::new(ww * 0.5 - 90.0, wh - 30.0), Vec2::new(ww * 0.5 - 70.0, wh), Stone);
            w.fill_rect(Vec2::new(ww * 0.5 + 70.0, wh - 30.0), Vec2::new(ww * 0.5 + 90.0, wh), Stone);
            w.fill_rect(Vec2::new(ww * 0.5 - 88.0, wh - 37.5), Vec2::new(ww * 0.5 + 88.0, wh - 30.5), Steel);
            if what == "steelhit" {
                w.fill_rect(Vec2::new(ww * 0.5 - 12.0, 10.0), Vec2::new(ww * 0.5 + 12.0, 34.0), Stone);
            }
        }
        "steelcrush" => {
            // Two steel beams stacked on the floor and a big stone block dropped on them: they
            // should squash flat and spread, not burst into powder.
            w.fill_rect(Vec2::new(ww * 0.5 - 40.0, wh - 6.0), Vec2::new(ww * 0.5 + 40.0, wh), Steel);
            w.fill_rect(Vec2::new(ww * 0.5 - 40.0, wh - 13.0), Vec2::new(ww * 0.5 + 40.0, wh - 7.0), Steel);
            w.fill_rect(Vec2::new(ww * 0.5 - 35.0, 10.0), Vec2::new(ww * 0.5 + 35.0, 70.0), Stone);
        }
        "steelpull" => {
            // A steel bar whose two halves are flung apart (`PULL` u/s each): it should stretch,
            // neck and tear, with jagged ends.
            w.fill_rect(Vec2::new(ww * 0.5 - 40.0, wh - 60.0), Vec2::new(ww * 0.5 + 40.0, wh - 54.0), Steel);
            let pull: f32 = std::env::var("PULL").ok().and_then(|v| v.parse().ok()).unwrap_or(60.0);
            for i in 0..w.len() {
                let x = (w.pos[i].x - ww * 0.5) / 40.0;
                w.vel[i] = Vec2::new(pull * x, -40.0);
            }
        }
        "steelblast" => {
            // A steel plate on two stone blocks with a TNT charge under its middle (lit at frame
            // 20): it should bulge up, and tear open if the blast is big enough (`TNT` wide).
            let tnt: f32 = std::env::var("TNT").ok().and_then(|v| v.parse().ok()).unwrap_or(10.0);
            w.fill_rect(Vec2::new(ww * 0.5 - 60.0, wh - 20.0), Vec2::new(ww * 0.5 - 45.0, wh), Stone);
            w.fill_rect(Vec2::new(ww * 0.5 + 45.0, wh - 20.0), Vec2::new(ww * 0.5 + 60.0, wh), Stone);
            w.fill_rect(Vec2::new(ww * 0.5 - 58.0, wh - 24.5), Vec2::new(ww * 0.5 + 58.0, wh - 20.5), Steel);
            w.fill_rect(Vec2::new(ww * 0.5 - tnt * 0.5, wh - 20.0), Vec2::new(ww * 0.5 + tnt * 0.5, wh - 20.0 + tnt), Tnt);
        }
        "metals" => {
            // Iron, copper, tin and bronze blocks dropped side by side: each should dent its own
            // amount (tin and copper most).
            for (k, m) in [Iron, Copper, Tin, Bronze].into_iter().enumerate() {
                let x = ww * (0.2 + 0.2 * k as f32);
                w.fill_rect(Vec2::new(x - 12.0, 20.0), Vec2::new(x + 12.0, 44.0), m);
            }
        }
        "alloy" => {
            // Molten copper poured on molten tin (they should make bronze), and molten iron on
            // coal (steel), in stone troughs; then left to set.
            w.fill_rect(Vec2::new(ww * 0.1, wh - 10.0), Vec2::new(ww * 0.9, wh), Stone);
            w.fill_rect(Vec2::new(ww * 0.48, wh - 40.0), Vec2::new(ww * 0.52, wh - 10.0), Stone);
            w.fill_rect(Vec2::new(ww * 0.2, wh - 16.0), Vec2::new(ww * 0.4, wh - 10.0), MoltenTin);
            w.fill_rect(Vec2::new(ww * 0.25, wh - 40.0), Vec2::new(ww * 0.35, wh - 25.0), MoltenCopper);
            w.fill_rect(Vec2::new(ww * 0.6, wh - 14.0), Vec2::new(ww * 0.8, wh - 10.0), Coal);
            w.fill_rect(Vec2::new(ww * 0.62, wh - 40.0), Vec2::new(ww * 0.78, wh - 25.0), MoltenIron);
        }
        "rust" => {
            // An iron bar half in water: the wet half should rust (`RUST_SECONDS` 30: run it
            // long), the dry half stay iron.
            w.fill_rect(Vec2::new(ww * 0.5, wh - 30.0), Vec2::new(ww * 0.9, wh), Water);
            w.fill_rect(Vec2::new(ww * 0.2, wh - 4.0), Vec2::new(ww * 0.8, wh), Iron);
        }
        "cast" => {
            // Molten steel poured into a stone mould: it should set into one solid steel bar.
            w.fill_rect(Vec2::new(ww * 0.3, wh - 20.0), Vec2::new(ww * 0.7, wh), Stone);
            w.fill_rect(Vec2::new(ww * 0.3, wh - 40.0), Vec2::new(ww * 0.33, wh - 20.0), Stone);
            w.fill_rect(Vec2::new(ww * 0.67, wh - 40.0), Vec2::new(ww * 0.7, wh - 20.0), Stone);
            w.fill_rect(Vec2::new(ww * 0.36, wh - 60.0), Vec2::new(ww * 0.64, wh - 52.0), MoltenSteel);
        }
        "metalboil" => {
            // A pool of molten copper on a stone slab, heated past boiling: its vapour should
            // rise off, cool and rain back as copper.
            w.fill_rect(Vec2::new(ww * 0.3, wh - 10.0), Vec2::new(ww * 0.7, wh), Stone);
            w.fill_rect(Vec2::new(ww * 0.4, wh - 16.0), Vec2::new(ww * 0.6, wh - 10.0), MoltenCopper);
            for i in 0..w.len() {
                if w.mat[i] == MoltenCopper {
                    w.temp[i] = 3200.0;
                }
            }
        }
        "steelweld" => {
            // Two steel blocks thrown hard at each other through the air: they should weld.
            w.fill_rect(Vec2::new(ww * 0.5 - 50.0, wh - 100.0), Vec2::new(ww * 0.5 - 20.0, wh - 80.0), Steel);
            w.fill_rect(Vec2::new(ww * 0.5 + 20.0, wh - 100.0), Vec2::new(ww * 0.5 + 50.0, wh - 80.0), Steel);
            for i in 0..w.len() {
                w.vel[i].x = if w.pos[i].x < ww * 0.5 { 120.0 } else { -120.0 };
            }
        }
        "steel" => w.fill_rect(Vec2::new(ww * 0.5 - 15.0, wh - 60.0), Vec2::new(ww * 0.5 + 15.0, wh - 30.0), Steel),
        "discs" => {
            // A stone disc resting on the floor, another dropped onto it.
            use crate::brush::{Area, Shape};
            w.spawn_in(&Area::Brush { c: Vec2::new(ww * 0.5, wh - 21.0), r: 20.0, shape: Shape::Circle }, Stone);
            w.spawn_in(&Area::Brush { c: Vec2::new(ww * 0.5 + 8.0, wh - 90.0), r: 20.0, shape: Shape::Circle }, Stone);
        }
        "bigdisc" => {
            // One big stone disc on the floor, another dropped on it: it cracks, and the
            // rubble piles up against the stone.
            use crate::brush::{Area, Shape};
            w.spawn_in(&Area::Brush { c: Vec2::new(ww * 0.5, wh - 46.0), r: 45.0, shape: Shape::Circle }, Stone);
            w.spawn_in(&Area::Brush { c: Vec2::new(ww * 0.5 - 10.0, 30.0), r: 22.0, shape: Shape::Circle }, Stone);
        }
        "roundrest" => {
            // One big stone disc just resting on the floor: it should stay whole.
            use crate::brush::{Area, Shape};
            w.spawn_in(&Area::Brush { c: Vec2::new(ww * 0.5, wh - 46.0), r: 45.0, shape: Shape::Circle }, Stone);
        }
        "bridge" => {
            // A stone slab across two stone blocks, and a big stone ball dropped on its
            // middle: the ball should smash straight through, not bounce.
            use crate::brush::{Area, Shape};
            w.fill_rect(Vec2::new(12.0, wh - 48.0), Vec2::new(62.0, wh), Stone);
            w.fill_rect(Vec2::new(262.0, wh - 48.0), Vec2::new(312.0, wh), Stone);
            // (`BRIDGE_GAP`: room between the slab and the blocks, so they aren't bonded.)
            let gap: f32 = std::env::var("BRIDGE_GAP").ok().and_then(|v| v.parse().ok()).unwrap_or(0.5);
            w.fill_rect(Vec2::new(14.0, wh - 57.0 - gap), Vec2::new(310.0, wh - 48.0 - gap), Stone);
            ball_from = w.len();
            w.spawn_in(&Area::Brush { c: Vec2::new(165.0, 50.0), r: 37.0, shape: Shape::Circle }, Stone);
        }
        "crater" => {
            // A big stone ball dropped on a stone floor: it should smash its way in, not bounce.
            use crate::brush::{Area, Shape};
            w.fill_rect(Vec2::new(0.0, wh - 40.0), Vec2::new(ww, wh), Stone);
            ball_from = w.len();
            w.spawn_in(&Area::Brush { c: Vec2::new(165.0, 50.0), r: 37.0, shape: Shape::Circle }, Stone);
        }
        "icedrop" => {
            // A big ice ball dropped on a stone floor: it should shatter.
            use crate::brush::{Area, Shape};
            w.fill_rect(Vec2::new(0.0, wh - 40.0), Vec2::new(ww, wh), Stone);
            ball_from = w.len();
            w.spawn_in(&Area::Brush { c: Vec2::new(165.0, 50.0), r: 37.0, shape: Shape::Circle }, Ice);
        }
        "icefall" => {
            // An ice block painted high up, falling onto the bare floor.
            use crate::brush::{Area, Shape};
            ball_from = w.len();
            w.spawn_in(&Area::Brush { c: Vec2::new(165.0, 50.0), r: 25.0, shape: Shape::Square }, Ice);
        }
        "iceair" => {
            // An ice block sitting on the floor in room air: it should warm and melt.
            w.fill_rect(Vec2::new(ww * 0.45, wh - 30.0), Vec2::new(ww * 0.55, wh), Ice);
        }
        "icebridge" => {
            // An ice slab across two stone blocks, and a stone ball dropped on it.
            use crate::brush::{Area, Shape};
            w.fill_rect(Vec2::new(12.0, wh - 48.0), Vec2::new(62.0, wh), Stone);
            w.fill_rect(Vec2::new(262.0, wh - 48.0), Vec2::new(312.0, wh), Stone);
            w.fill_rect(Vec2::new(14.0, wh - 57.5), Vec2::new(310.0, wh - 48.5), Ice);
            ball_from = w.len();
            w.spawn_in(&Area::Brush { c: Vec2::new(165.0, 50.0), r: 37.0, shape: Shape::Circle }, Stone);
        }
        // Heat: water on lava (it should boil, the steam rise, cool and rain back); a steam
        // cloud (it should rise and rain out); fire (it should rise, burn down to smoke); lava
        // cooling into stone; an ice block melting in warm water.
        "boil" => {
            w.fill_rect(Vec2::new(ww * 0.3, wh - 14.0), Vec2::new(ww * 0.7, wh), Lava);
            w.fill_rect(Vec2::new(ww * 0.3, wh - 34.0), Vec2::new(ww * 0.7, wh - 15.0), Water);
        }
        // World edges: `loop` (a steel block and sand across the left/right join, falling
        // through the floor and back in at the top: nothing lost, the block whole); `void`
        // (sand with no floor: it falls out of the world and is gone).
        // A dam break: a column of water let go against the left wall (how far its front runs,
        // and how fast, says how thick it is).
        "dam" | "puddle" => {
            if what == "dam" {
                w.fill_rect(Vec2::new(0.0, wh - 90.0), Vec2::new(50.0, wh), Water);
            } else {
                // A small splash dropped in the middle: it should run out thin across the floor.
                w.fill_rect(Vec2::new(ww * 0.5 - 10.0, 40.0), Vec2::new(ww * 0.5 + 10.0, 60.0), Water);
            }
            if let Some(v) = std::env::var("VISC_SCALE").ok().and_then(|v| v.parse().ok()) {
                w.params.viscosity_scale = v;
            }
        }
        "loop" | "void" => {
            w.params.edges = if what == "loop" { crate::sim::Edges::Loop } else { crate::sim::Edges::Void };
            w.fill_rect(Vec2::new(0.0, wh - 60.0), Vec2::new(12.0, wh - 20.0), Sand);
            w.fill_rect(Vec2::new(ww - 12.0, wh - 60.0), Vec2::new(ww, wh - 20.0), Sand);
            if what == "loop" {
                w.fill_rect(Vec2::new(ww - 15.0, 20.0), Vec2::new(ww, 40.0), Steel);
                w.fill_rect(Vec2::new(0.0, 20.0), Vec2::new(15.0, 40.0), Steel);
                for i in 0..w.len() {
                    if w.mat[i] == Steel {
                        w.vel[i] = Vec2::new(60.0, 0.0);
                    }
                }
            }
        }
        "airtools" => {
            // A wide steam cloud; at frame 30 the eraser takes its left third, the temperature
            // tool chills its right third to -40 (it should rain out), and fling pushes the
            // middle up (see the loop).
            w.fill_rect(Vec2::new(ww * 0.2, wh - 60.0), Vec2::new(ww * 0.8, wh - 20.0), Steam);
            for i in 0..w.len() {
                w.temp[i] = 130.0;
            }
        }
        "steamcloud" => {
            w.fill_rect(Vec2::new(ww * 0.4, wh - 40.0), Vec2::new(ww * 0.6, wh - 10.0), Steam);
        }
        "fire" => {
            w.fill_rect(Vec2::new(ww * 0.45, wh - 20.0), Vec2::new(ww * 0.55, wh - 5.0), Fire);
        }
        "lavacool" => {
            w.fill_rect(Vec2::new(ww * 0.4, wh - 20.0), Vec2::new(ww * 0.6, wh), Lava);
        }
        "brickwall" => {
            // A brick wall (laid with mortar) and a stone ball thrown at it: it should break
            // along the joints into whole bricks.
            use crate::brush::{Area, Shape};
            w.fill_rect(Vec2::new(200.0, wh - 90.0), Vec2::new(220.0, wh), Brick);
            ball_from = w.len();
            w.spawn_in(&Area::Brush { c: Vec2::new(120.0, wh - 60.0), r: 15.0, shape: Shape::Circle }, Stone);
            for i in ball_from..w.len() {
                w.vel[i] = Vec2::new(250.0, -40.0);
            }
        }
        "co2pool" => {
            // A cloud of carbon dioxide up in the air: it should sink and pool on the floor.
            w.fill_rect(Vec2::new(ww * 0.4, 30.0), Vec2::new(ww * 0.6, 60.0), CarbonDioxide);
        }
        "hydrogen" => {
            // A cloud of hydrogen near the floor: it should rise fast; lit (frame 60), burn into
            // steam all at once.
            w.fill_rect(Vec2::new(ww * 0.4, wh - 40.0), Vec2::new(ww * 0.6, wh - 10.0), Hydrogen);
        }
        "oxyfire" | "co2fire" => {
            // A block of wood lit at a corner (frame 20); with oxygen round it, it should burn
            // much faster than "woodfire"; with carbon dioxide poured over it (frame 150), go out.
            w.fill_rect(Vec2::new(ww * 0.4, wh - 20.0), Vec2::new(ww * 0.6, wh), Wood);
            if what == "oxyfire" {
                w.fill_rect(Vec2::new(ww * 0.35, wh - 40.0), Vec2::new(ww * 0.65, wh - 21.0), Oxygen);
            }
        }
        "dryice" => {
            // A block of dry ice on the floor: it should turn to carbon dioxide that spreads
            // along the floor.
            w.fill_rect(Vec2::new(ww * 0.45, wh - 16.0), Vec2::new(ww * 0.55, wh), DryIce);
        }
        "cryo" => {
            // Pools of liquid oxygen and liquid hydrogen, and blocks of solid oxygen and
            // hydrogen: they should melt and boil away into the air.
            w.fill_rect(Vec2::new(ww * 0.1, wh - 6.0), Vec2::new(ww * 0.3, wh), LiquidOxygen);
            w.fill_rect(Vec2::new(ww * 0.35, wh - 6.0), Vec2::new(ww * 0.55, wh), LiquidHydrogen);
            w.fill_rect(Vec2::new(ww * 0.6, wh - 10.0), Vec2::new(ww * 0.7, wh), SolidOxygen);
            w.fill_rect(Vec2::new(ww * 0.8, wh - 10.0), Vec2::new(ww * 0.9, wh), SolidHydrogen);
        }
        "woodfire" | "coalfire" => {
            // A block of wood (or coal) lit at one corner (frame 20): it should catch, burn
            // from its surface inwards, and leave a little ash.
            let m = if what == "woodfire" { Wood } else { Coal };
            w.fill_rect(Vec2::new(ww * 0.4, wh - 20.0), Vec2::new(ww * 0.6, wh), m);
        }
        "oilfire" => {
            // An oil slick on water, lit at one end (frame 20): the flames should run across it.
            w.fill_rect(Vec2::new(0.0, wh - 30.0), Vec2::new(ww, wh), Water);
            w.fill_rect(Vec2::new(ww * 0.3, wh - 36.0), Vec2::new(ww * 0.7, wh - 31.0), Oil);
        }
        "powder" => {
            // A gunpowder trail with a sand heap on its far end, lit at the near end (frame
            // 20): it should fizz along and throw the sand.
            use crate::brush::{Area, Shape};
            w.fill_rect(Vec2::new(ww * 0.2, wh - 3.0), Vec2::new(ww * 0.8, wh), Gunpowder);
            w.spawn_in(&Area::Brush { c: Vec2::new(ww * 0.75, wh), r: 14.0, shape: Shape::Circle }, Sand);
        }
        "powderpile" => {
            // A ball of gunpowder buried in a sand heap, lit in its middle (frame 20): it
            // should throw the sand.
            use crate::brush::{Area, Shape};
            w.spawn_in(&Area::Brush { c: Vec2::new(ww * 0.5, wh), r: 24.0, shape: Shape::Circle }, Sand);
            let sand: Vec<usize> = (0..w.len()).filter(|&i| w.pos[i].distance(Vec2::new(ww * 0.5, wh - 8.0)) < 6.0).collect();
            for i in sand {
                w.mat[i] = Gunpowder;
            }
        }
        "tnt" => {
            // Two TNT charges on a stone floor, a sand heap between: one lit (frame 20), the
            // other should be set off by its blast, the floor crack and the sand fly.
            use crate::brush::{Area, Shape};
            w.fill_rect(Vec2::new(ww * 0.1, wh - 16.0), Vec2::new(ww * 0.9, wh), Stone);
            w.fill_rect(Vec2::new(ww * 0.3, wh - 26.0), Vec2::new(ww * 0.3 + 10.0, wh - 16.0), Tnt);
            w.fill_rect(Vec2::new(ww * 0.6, wh - 26.0), Vec2::new(ww * 0.6 + 10.0, wh - 16.0), Tnt);
            w.spawn_in(&Area::Brush { c: Vec2::new(ww * 0.45, wh - 16.0), r: 12.0, shape: Shape::Circle }, Sand);
        }
        "coalsmash" => {
            // A coal ball dropped hard on stone: it should break into lumps and coal dust.
            use crate::brush::{Area, Shape};
            w.fill_rect(Vec2::new(ww * 0.2, wh - 16.0), Vec2::new(ww * 0.8, wh), Stone);
            ball_from = w.len();
            w.spawn_in(&Area::Brush { c: Vec2::new(ww * 0.5, 40.0), r: 15.0, shape: Shape::Circle }, Coal);
            for i in ball_from..w.len() {
                w.vel[i] = Vec2::new(0.0, 250.0);
            }
        }
        "rope" => {
            // A rope tied to a wall post, laid out sideways: it should swing down and hang.
            w.fill_rect(Vec2::new(ww * 0.3 - 4.0, 20.0), Vec2::new(ww * 0.3, 28.0), Wall);
            w.fill_rect(Vec2::new(ww * 0.3 + 0.5, 23.5), Vec2::new(ww * 0.3 + 60.0, 24.5), String);
        }
        "ropeweight" => {
            // A rope hanging from a wall post with a stone block tied on its end: it should
            // hold the block up (and swing it, pushed sideways at frame 60).
            w.fill_rect(Vec2::new(ww * 0.5 - 4.0, 16.0), Vec2::new(ww * 0.5 + 4.0, 20.0), Wall);
            // (One bit wide: a rope two wide ties into a zigzag, its top bit tied twice over
            // before the wall. The block first: a rope ties to what is there when it is made.)
            w.fill_rect(Vec2::new(ww * 0.5 - 6.0, 60.5), Vec2::new(ww * 0.5 + 6.0, 72.0), Stone);
            let first = w.len();
            for k in 0..40 {
                w.add(Vec2::new(ww * 0.5, 20.6 + k as f32), String, Vec2::ZERO);
            }
            w.link_new(first);
        }
        "cloth" => {
            // A sheet of fabric dropped onto a stone block: it should drape over it.
            w.fill_rect(Vec2::new(ww * 0.5 - 10.0, wh - 30.0), Vec2::new(ww * 0.5 + 10.0, wh), Stone);
            let thick = std::env::var("CLOTH_THICK").ok().and_then(|v| v.parse::<f32>().ok()).unwrap_or(2.0);
            w.fill_rect(Vec2::new(ww * 0.5 - 40.0, wh - 70.0), Vec2::new(ww * 0.5 + 40.0, wh - 70.0 + thick), Fabric);
        }
        "rubberball" => {
            // A rubber ball dropped onto a stone floor: it should squash and bounce.
            use crate::brush::{Area, Shape};
            w.fill_rect(Vec2::new(ww * 0.2, wh - 16.0), Vec2::new(ww * 0.8, wh), Stone);
            ball_from = w.len();
            w.spawn_in(&Area::Brush { c: Vec2::new(ww * 0.5, 60.0), r: 10.0, shape: Shape::Circle }, Rubber);
        }
        "circuit" | "lonewire" | "fuse" => {
            // A battery on a stone slab with a steel wire arched over it from one end to the
            // other: current should run round and heat the wire ("circuit"); with the wire only
            // touching one end, it should be live but stay cool ("lonewire"); with gunpowder on
            // the wire, the hot wire should light it ("fuse").
            w.fill_rect(Vec2::new(ww * 0.2, wh - 10.0), Vec2::new(ww * 0.8, wh), Stone);
            let (x0, x1, y) = (ww * 0.5 - 6.0, ww * 0.5 + 6.0, wh - 10.5);
            w.fill_rect(Vec2::new(x0, y - 4.0), Vec2::new(x1, y), Battery);
            // (Up from just past the right end, over, and down to just past the left end.)
            let top = y - 10.0;
            let mut pts = Vec::new();
            let mut p = Vec2::new(x1 + 0.6, y - 0.5);
            while p.y > top {
                pts.push(p);
                p.y -= 1.0;
            }
            while p.x > x0 - 0.6 {
                pts.push(p);
                p.x -= 1.0;
            }
            while p.y <= y - 0.5 {
                pts.push(p);
                p.y += 1.0;
            }
            if what == "lonewire" {
                // (Instead, a wire lying on the slab from the right end only.)
                pts = (0..30).map(|k| Vec2::new(x1 + 0.6 + k as f32, y - 0.5)).collect();
            }
            let first = w.len();
            for q in pts {
                w.add(q, Steel, Vec2::ZERO);
            }
            w.link_new(first);
            if what == "fuse" {
                w.fill_rect(Vec2::new(ww * 0.5 - 3.0, top - 3.0), Vec2::new(ww * 0.5 + 3.0, top - 1.0), Gunpowder);
            }
        }
        "electrolysis" => {
            // A battery standing in a pool of water: the water should carry current and fizz
            // into hydrogen and oxygen.
            w.fill_rect(Vec2::new(ww * 0.3, wh - 20.0), Vec2::new(ww * 0.7, wh), Water);
            w.fill_rect(Vec2::new(ww * 0.5 - 2.0, wh - 30.0), Vec2::new(ww * 0.5 + 2.0, wh - 8.0), Battery);
        }
        "lightning" => {
            // A thin steel pole on a stone block, struck by lightning (frame 30): the current
            // should rush down it to the ground and heat it.
            w.fill_rect(Vec2::new(ww * 0.4, wh - 10.0), Vec2::new(ww * 0.6, wh), Stone);
            w.fill_rect(Vec2::new(ww * 0.5 - 1.0, wh - 50.0), Vec2::new(ww * 0.5 + 1.0, wh - 10.5), Steel);
            w.fill_rect(Vec2::new(ww * 0.3, wh - 6.0), Vec2::new(ww * 0.4, wh), Water);
        }
        "laserwood" => {
            // A laser on a wall shining straight at a wood block: it should burn into it.
            w.fill_rect(Vec2::new(10.0, wh - 60.0), Vec2::new(14.0, wh), Wall);
            w.paint_dir = Vec2::X;
            let first = w.len();
            w.fill_rect(Vec2::new(14.5, wh - 52.0), Vec2::new(18.0, wh - 50.0), Laser);
            w.aim_lasers(first);
            w.fill_rect(Vec2::new(ww * 0.5, wh - 80.0), Vec2::new(ww * 0.6, wh), Wood);
        }
        "laser" => {
            // A laser on a wall shining right through a glass prism onto a wood block: the beam
            // should fan into colours in the glass, and the wood heat up where it lands.
            w.fill_rect(Vec2::new(10.0, wh - 60.0), Vec2::new(14.0, wh), Wall);
            w.paint_dir = Vec2::X;
            let first = w.len();
            w.fill_rect(Vec2::new(14.5, wh - 52.0), Vec2::new(18.0, wh - 50.0), Laser);
            w.aim_lasers(first);
            // (A prism: a triangle of glass, point up, on a stone base.)
            w.fill_rect(Vec2::new(ww * 0.35, wh - 10.0), Vec2::new(ww * 0.65, wh), Stone);
            for k in 0..60 {
                let row = wh - 11.0 - k as f32 * 0.866;
                let half = 30.0 - k as f32 * 0.5;
                if half <= 0.5 {
                    break;
                }
                w.fill_rect(Vec2::new(ww * 0.5 - half, row - 0.4), Vec2::new(ww * 0.5 + half, row + 0.4), Glass);
            }
            // (Where the colours come down, past the prism.)
            w.fill_rect(Vec2::new(ww * 0.68, wh - 24.0), Vec2::new(ww * 0.76, wh), Wood);
        }
        "goo" => {
            // A lump of melted rubber on a stone floor: it should slump and spread slowly in one
            // sticky mass, and set into rubber as it cools.
            w.fill_rect(Vec2::new(ww * 0.2, wh - 10.0), Vec2::new(ww * 0.8, wh), Stone);
            w.fill_rect(Vec2::new(ww * 0.45, wh - 40.0), Vec2::new(ww * 0.55, wh - 11.0), MoltenRubber);
        }
        "rubberhot" => {
            // A rubber block on a lava pool: it should soften, slump into melted rubber, and
            // (taken off the heat) set again.
            w.fill_rect(Vec2::new(ww * 0.3, wh - 10.0), Vec2::new(ww * 0.7, wh), Lava);
            w.fill_rect(Vec2::new(ww * 0.45, wh - 30.0), Vec2::new(ww * 0.55, wh - 11.0), Rubber);
        }
        "oilwater" => {
            // Oil poured onto water: it should float in a layer on top.
            w.fill_rect(Vec2::new(0.0, wh - 40.0), Vec2::new(ww, wh), Water);
            w.fill_rect(Vec2::new(ww * 0.4, wh - 90.0), Vec2::new(ww * 0.6, wh - 60.0), Oil);
        }
        "waxlava" => {
            // Wax and ceramic blocks by lava: the wax should melt (and boil off, the vapour
            // condensing back), the ceramic stay.
            w.fill_rect(Vec2::new(ww * 0.3, wh - 14.0), Vec2::new(ww * 0.7, wh), Lava);
            w.fill_rect(Vec2::new(ww * 0.35, wh - 30.0), Vec2::new(ww * 0.45, wh - 15.0), Wax);
            w.fill_rect(Vec2::new(ww * 0.55, wh - 30.0), Vec2::new(ww * 0.65, wh - 15.0), Ceramic);
        }
        "frozenoil" => {
            // A block of frozen oil in room air: it should warm, melt and spread out as oil.
            w.fill_rect(Vec2::new(ww * 0.45, wh - 20.0), Vec2::new(ww * 0.55, wh), FrozenOil);
        }
        "clonevoid" => {
            // A water clone above a void: water should pour out and be eaten.
            w.makes = crate::machines::bit(Water);
            w.eats = crate::machines::ALL;
            w.fill_rect(Vec2::new(ww * 0.5 - 3.0, 30.0), Vec2::new(ww * 0.5 + 3.0, 36.0), Clone);
            w.fill_rect(Vec2::new(ww * 0.4, wh - 4.0), Vec2::new(ww * 0.6, wh), Void);
        }
        "calmpool" => {
            // A still pool and a sand pile in still air: nothing should stir.
            use crate::brush::{Area, Shape};
            w.fill_rect(Vec2::new(0.0, wh - 50.0), Vec2::new(ww * 0.6, wh), Water);
            w.spawn_in(&Area::Brush { c: Vec2::new(ww * 0.8, wh), r: 35.0, shape: Shape::Circle }, Sand);
        }
        "plasmawater" => {
            // Plasma painted at the bottom of a pool: it should go out and boil the water, not
            // come out through it.
            w.fill_rect(Vec2::new(0.0, wh - 80.0), Vec2::new(ww, wh), Water);
            w.fill_rect(Vec2::new(ww * 0.45, wh - 12.0), Vec2::new(ww * 0.55, wh - 2.0), Plasma);
        }
        "sealedboil" => {
            // A sealed stone box, half full of very hot water: it boils, the steam has nowhere
            // to go, the pressure builds, and the box should burst.
            let (x0, x1, y1) = (ww * 0.5 - 40.0, ww * 0.5 + 40.0, wh);
            let y0 = y1 - 56.0;
            // (One bonded piece: a solid block with its inside taken out.)
            w.fill_rect(Vec2::new(x0, y0), Vec2::new(x1, y1), Stone);
            let t: f32 = std::env::var("BOX_WALL").ok().and_then(|v| v.parse().ok()).unwrap_or(6.0);
            let keep: Vec<bool> = w.pos.iter().map(|p| !(p.x > x0 + t && p.x < x1 - t && p.y > y0 + t && p.y < y1 - t)).collect();
            w.retain_particles(&keep);
            let first = w.len();
            w.fill_rect(Vec2::new(x0 + 7.0, y1 - 26.0), Vec2::new(x1 - 7.0, y1 - 7.0), Water);
            for i in first..w.len() {
                w.temp[i] = 400.0;
            }
        }
        "presstool" => {
            // The Pressure tool held in a sealed wall room with water in it (frames 30 to 210,
            // at PRESS atm, 25 by default): the room should fill to that, and past 20 atm the
            // water turn to pressure ice. (OPEN=1: no room, the tool in open air.)
            if std::env::var("OPEN").is_err() {
                let (x0, x1, y0, y1) = (ww * 0.5 - 30.0, ww * 0.5 + 30.0, wh - 50.0, wh);
                w.fill_rect(Vec2::new(x0, y0), Vec2::new(x1, y0 + 4.0), Wall);
                w.fill_rect(Vec2::new(x0, y0), Vec2::new(x0 + 4.0, y1), Wall);
                w.fill_rect(Vec2::new(x1 - 4.0, y0), Vec2::new(x1, y1), Wall);
                w.fill_rect(Vec2::new(x0, y1 - 4.0), Vec2::new(x1, y1), Wall);
                w.fill_rect(Vec2::new(x0 + 5.0, y1 - 14.0), Vec2::new(x1 - 5.0, y1 - 5.0), Water);
            }
        }
        "windwater" => {
            // A pool, with a steady wind blown along just over its surface from frame 30
            // (WIND_V, default 100): it should raise ripples that grow into waves, not spray.
            w.fill_rect(Vec2::new(0.0, wh - 30.0), Vec2::new(ww, wh), Water);
        }
        "wavebox" => {
            // A blast in a wall room (frame 30): with airtight walls its wave rings round the room;
            // with leaky ones (LEAKY=1) it should pass out as at an open edge. (OPEN=1: no room,
            // the blast in open air, for how the world's edge takes it.)
            // (ROOM=stone: the room a stone box, which leaks with leaky walls; the Wall
            // material never does.)
            if std::env::var("OPEN").is_err() {
                let (x0, x1, y0, y1) = (ww * 0.5 - 60.0, ww * 0.5 + 60.0, wh - 100.0, wh);
                if std::env::var("ROOM").as_deref() == Ok("stone") {
                    w.fill_rect(Vec2::new(x0, y0), Vec2::new(x1, y1), Stone);
                    let keep: Vec<bool> = w.pos.iter().map(|p| !(p.x > x0 + 4.0 && p.x < x1 - 4.0 && p.y > y0 + 4.0 && p.y < y1 - 4.0)).collect();
                    w.retain_particles(&keep);
                } else {
                    w.fill_rect(Vec2::new(x0, y0), Vec2::new(x1, y0 + 4.0), Wall);
                    w.fill_rect(Vec2::new(x0, y0), Vec2::new(x0 + 4.0, y1), Wall);
                    w.fill_rect(Vec2::new(x1 - 4.0, y0), Vec2::new(x1, y1), Wall);
                }
            }
            if let Ok(e) = std::env::var("EDGES") {
                w.params.edges = if e == "walls" { crate::sim::Edges::Walls } else { crate::sim::Edges::Void };
            }
        }
        "blast" => {
            // A sand pile, blasted beside it (frame 30): the sand should be thrown.
            use crate::brush::{Area, Shape};
            if std::env::var("BLAST_EMPTY").is_err() {
                w.spawn_in(&Area::Brush { c: Vec2::new(ww * 0.5, wh), r: 30.0, shape: Shape::Circle }, Sand);
            } else {
                w.fill_rect(Vec2::new(0.0, wh - 2.0), Vec2::new(4.0, wh), Wall);
            }
        }
        // Boiling in thin air: a sealed wall room of 20 C water with a vacuum block pumping
        // its air out. The water should boil as the room empties, and chill as it does.
        "vacuumboil" => {
            let (x0, x1) = (140.0, 180.0);
            w.fill_rect(Vec2::new(x0, wh - 50.0), Vec2::new(x1, wh - 46.0), Wall);
            w.fill_rect(Vec2::new(x0, wh - 4.0), Vec2::new(x1, wh), Wall);
            w.fill_rect(Vec2::new(x0, wh - 46.0), Vec2::new(x0 + 4.0, wh - 4.0), Wall);
            w.fill_rect(Vec2::new(x1 - 4.0, wh - 46.0), Vec2::new(x1, wh - 4.0), Wall);
            w.fill_rect(Vec2::new(x0 + 4.0, wh - 12.0), Vec2::new(x1 - 4.0, wh - 4.0), Water);
            w.fill_rect(Vec2::new(158.0, wh - 40.0), Vec2::new(162.0, wh - 36.0), Vacuum);
            if let Some(t) = std::env::var("WATER_T").ok().and_then(|v| v.parse::<f32>().ok()) {
                for i in 0..w.len() {
                    if w.mat[i] == Water {
                        w.temp[i] = t;
                    }
                }
            }
        }
        // Heat from contacts. `restpile`: a sand pile, a stone block and a steel block at
        // rest (nothing should warm). `scrape`: a steel block dragged across a steel plate
        // under a heavy one (its face should warm). `piston`: water in a steel cup under a
        // heavy steel block (squeezed hard enough, some should freeze).
        "restpile" => {
            w.fill_rect(Vec2::new(40.0, wh - 30.0), Vec2::new(100.0, wh), Sand);
            w.fill_rect(Vec2::new(130.0, wh - 20.0), Vec2::new(160.0, wh), Stone);
            w.fill_rect(Vec2::new(190.0, wh - 20.0), Vec2::new(230.0, wh), Steel);
            w.fill_rect(Vec2::new(250.0, wh - 40.0), Vec2::new(300.0, wh), Water);
            // (And a steel block sunk to the bottom of the pool: it mustn't squeeze it to ice.)
            w.fill_rect(Vec2::new(265.0, wh - 60.0), Vec2::new(285.0, wh - 45.0), Steel);
        }
        "scrape" => {
            w.fill_rect(Vec2::new(40.0, wh - 8.0), Vec2::new(280.0, wh), Steel);
            w.fill_rect(Vec2::new(60.0, wh - 16.0), Vec2::new(90.0, wh - 8.5), Steel);
            w.fill_rect(Vec2::new(62.0, wh - 46.0), Vec2::new(88.0, wh - 17.0), Steel);
        }
        "piston" => {
            w.fill_rect(Vec2::new(130.0, wh - 4.0), Vec2::new(190.0, wh), Steel);
            w.fill_rect(Vec2::new(130.0, wh - 40.0), Vec2::new(134.0, wh - 4.0), Steel);
            w.fill_rect(Vec2::new(186.0, wh - 40.0), Vec2::new(190.0, wh - 4.0), Steel);
            w.fill_rect(Vec2::new(134.0, wh - 14.0), Vec2::new(186.0, wh - 4.0), Water);
            w.fill_rect(Vec2::new(134.5, wh - 80.0), Vec2::new(185.5, wh - 15.0), Steel);
        }
        "sodiumpool" => {
            // A lump of sodium dropped into a pool: it should skitter, fizz and bang once.
            w.fill_rect(Vec2::new(ww * 0.25, wh - 25.0), Vec2::new(ww * 0.75, wh), Water);
            w.fill_rect(Vec2::new(ww * 0.5 - 3.0, wh - 60.0), Vec2::new(ww * 0.5 + 3.0, wh - 55.0), Sodium);
        }
        "acidplate" => {
            // Acid poured on a steel plate in a glass dish: a hole through the plate, the glass
            // untouched, hydrogen off.
            w.fill_rect(Vec2::new(120.0, wh - 4.0), Vec2::new(200.0, wh), Glass);
            w.fill_rect(Vec2::new(120.0, wh - 30.0), Vec2::new(124.0, wh - 4.0), Glass);
            w.fill_rect(Vec2::new(196.0, wh - 30.0), Vec2::new(200.0, wh - 4.0), Glass);
            w.fill_rect(Vec2::new(124.5, wh - 7.0), Vec2::new(195.5, wh - 4.5), Steel);
            w.fill_rect(Vec2::new(150.0, wh - 20.0), Vec2::new(170.0, wh - 8.0), Acid);
        }
        "acidstone" => {
            // Acid on a stone slab: it should fizz and wear it, slowly.
            w.fill_rect(Vec2::new(120.0, wh - 8.0), Vec2::new(200.0, wh), Stone);
            w.fill_rect(Vec2::new(150.0, wh - 18.0), Vec2::new(170.0, wh - 9.0), Acid);
        }
        "lyeacid" => {
            // Acid poured into lye: salt water.
            w.fill_rect(Vec2::new(ww * 0.3, wh - 12.0), Vec2::new(ww * 0.7, wh), Lye);
            w.fill_rect(Vec2::new(ww * 0.45, wh - 40.0), Vec2::new(ww * 0.55, wh - 30.0), Acid);
        }
        "acidwater" => {
            // Acid poured into water: it should hiss and boil some of the water away, and be
            // diluted.
            w.fill_rect(Vec2::new(ww * 0.3, wh - 20.0), Vec2::new(ww * 0.7, wh), Water);
            w.fill_rect(Vec2::new(ww * 0.45, wh - 40.0), Vec2::new(ww * 0.55, wh - 30.0), Acid);
        }
        "saltwater" => {
            // Salt into water: it dissolves.
            w.fill_rect(Vec2::new(ww * 0.3, wh - 20.0), Vec2::new(ww * 0.7, wh), Water);
            w.fill_rect(Vec2::new(ww * 0.47, wh - 40.0), Vec2::new(ww * 0.53, wh - 32.0), Salt);
        }
        "brine" => {
            // A battery in salt water: chlorine and hydrogen off, lye left.
            w.fill_rect(Vec2::new(ww * 0.3, wh - 20.0), Vec2::new(ww * 0.7, wh), if std::env::var("PLAIN").is_ok() { Water } else { SaltWater });
            w.fill_rect(Vec2::new(ww * 0.5 - 2.0, wh - 30.0), Vec2::new(ww * 0.5 + 2.0, wh - 8.0), Battery);
        }
        "sodiumchlorine" => {
            // A lump of sodium in a pool of chlorine: it burns into salt.
            w.fill_rect(Vec2::new(ww * 0.5 - 4.0, wh - 6.0), Vec2::new(ww * 0.5 + 4.0, wh), Sodium);
            w.fill_rect(Vec2::new(ww * 0.4, wh - 20.0), Vec2::new(ww * 0.6, wh - 7.0), Chlorine);
        }
        "heliumcup" => {
            // A glass cup of superfluid helium in a 20 C room: its film should creep up the
            // walls, over the rim and down the outside.
            let cup = if std::env::var("CUP").as_deref() == Ok("wall") { Wall } else { Glass };
            w.fill_rect(Vec2::new(130.0, wh - 4.0), Vec2::new(190.0, wh), cup);
            w.fill_rect(Vec2::new(130.0, wh - 44.0), Vec2::new(134.0, wh - 4.0), cup);
            w.fill_rect(Vec2::new(186.0, wh - 44.0), Vec2::new(190.0, wh - 4.0), cup);
            w.fill_rect(Vec2::new(134.0, wh - 24.0), Vec2::new(186.0, wh - 4.0), SuperfluidHelium);
        }
        "pump" => {
            // A pump in a sealed wall room, and a vacuum in another: the air in one should
            // build up, in the other thin out.
            for (x0, x1) in [(20.0, 120.0), (200.0, 300.0)] {
                w.fill_rect(Vec2::new(x0, wh - 80.0), Vec2::new(x1, wh - 76.0), Wall);
                w.fill_rect(Vec2::new(x0, wh - 4.0), Vec2::new(x1, wh), Wall);
                w.fill_rect(Vec2::new(x0, wh - 76.0), Vec2::new(x0 + 4.0, wh - 4.0), Wall);
                w.fill_rect(Vec2::new(x1 - 4.0, wh - 76.0), Vec2::new(x1, wh - 4.0), Wall);
            }
            w.fill_rect(Vec2::new(68.0, wh - 44.0), Vec2::new(72.0, wh - 40.0), Pump);
            w.fill_rect(Vec2::new(248.0, wh - 44.0), Vec2::new(252.0, wh - 40.0), Vacuum);
        }
        "icemelt" => {
            w.fill_rect(Vec2::new(0.0, wh - 40.0), Vec2::new(ww, wh), Water);
            for i in 0..w.len() {
                w.temp[i] = 60.0;
            }
            w.fill_rect(Vec2::new(ww * 0.45, wh - 70.0), Vec2::new(ww * 0.55, wh - 45.0), Ice);
        }
        "splash" => {
            // A load of water dropped onto a sand pile.
            use crate::brush::{Area, Shape};
            w.spawn_in(&Area::Brush { c: Vec2::new(ww * 0.5, wh), r: 40.0, shape: Shape::Circle }, Sand);
            w.fill_rect(Vec2::new(ww * 0.5 - 30.0, 20.0), Vec2::new(ww * 0.5 + 30.0, 60.0), Water);
        }
        "drop" => {
            // A ball of sand dropped from high up: it should land in a heap, not bounce.
            use crate::brush::{Area, Shape};
            w.spawn_in(&Area::Brush { c: Vec2::new(ww * 0.5, 40.0), r: 18.0, shape: Shape::Circle }, Sand);
        }
        "sink" => {
            // Sand and stone poured into deep water: they should sink to the bottom.
            w.fill_rect(Vec2::new(0.0, wh - 70.0), Vec2::new(ww, wh), Water);
            w.fill_rect(Vec2::new(ww * 0.3, wh - 110.0), Vec2::new(ww * 0.45, wh - 80.0), Sand);
            w.fill_rect(Vec2::new(ww * 0.55, wh - 110.0), Vec2::new(ww * 0.7, wh - 80.0), Stone);
        }
        "waves" => crate::scene::waves(&mut w),
        "windwaves" => crate::scene::wind_waves(&mut w),
        "pool" => {
            // A still pool: how evenly the water's particles lie.
            w.fill_rect(Vec2::new(0.0, wh - 80.0), Vec2::new(ww, wh), Water);
        }
        "rest" => {
            // A stone block just resting on the floor: it must not crack.
            w.fill_rect(Vec2::new(ww * 0.5 - 20.0, wh - 30.0), Vec2::new(ww * 0.5 + 20.0, wh), Stone);
        }
        "slab" => {
            // A long slab dropped across one block in its middle: it should snap in two.
            w.fill_rect(Vec2::new(ww * 0.5 - 6.0, wh - 30.0), Vec2::new(ww * 0.5 + 6.0, wh), Stone);
            w.fill_rect(Vec2::new(ww * 0.5 - 50.0, wh - 90.0), Vec2::new(ww * 0.5 + 50.0, wh - 82.0), Stone);
        }
        "stone" => {
            // One block resting on the floor (it should stay whole), one dropped from high up.
            w.fill_rect(Vec2::new(ww * 0.25 - 15.0, wh - 20.0), Vec2::new(ww * 0.25 + 15.0, wh), Stone);
            w.fill_rect(Vec2::new(ww * 0.7 - 15.0, 10.0), Vec2::new(ww * 0.7 + 15.0, 30.0), Stone);
        }
        _ => {
            w.fill_rect(Vec2::new(0.0, wh - 40.0), Vec2::new(ww * 0.4, wh), Water);
            w.fill_rect(Vec2::new(ww * 0.55, wh - 45.0), Vec2::new(ww * 0.8, wh), Sand);
            w.fill_rect(Vec2::new(ww * 0.6, 20.0), Vec2::new(ww * 0.7, 35.0), Steel);
        }
    }
    let bonds0 = w.bonds.len();
    let links0 = w.links.len();
    // `GPU_CHECK_CPU=1`: the same on the CPU engine, to compare.
    let cpu = std::env::var("GPU_CHECK_CPU").is_ok();
    let mut run = |w: &mut World| if cpu { w.step(DT) } else { gpu.step(w, DT) };
    // (The first frames include the GPU compiling its programs.)
    for _ in 0..10 {
        run(&mut w);
    }
    let t = std::time::Instant::now();
    let (mut sand_fast, mut sand_high) = (0.0f32, 0usize);
    let (mut landed, mut rebound) = (false, f32::MAX);
    let (mut wave_lo, mut wave_hi): (Vec<f32>, Vec<f32>) = (Vec::new(), Vec::new());
    if let Some(v) = std::env::var("WAVE_VISC").ok().and_then(|v| v.parse().ok()) {
        w.params.viscosity_scale = v;
    }
    if let Some(v) = std::env::var("STONE_ROUNDS").ok().and_then(|v| v.parse().ok()) {
        w.params.crack_rounds = v;
    }
    if let Some(v) = std::env::var("STONE_RATE").ok().and_then(|v| v.parse().ok()) {
        w.params.crack_rate = v;
    }
    if let Some(v) = std::env::var("STONE_STRENGTH").ok().and_then(|v| v.parse().ok()) {
        w.params.strength_scale = v;
    }
    if let Some(v) = std::env::var("WAVE_TENSION").ok().and_then(|v| v.parse().ok()) {
        w.params.surface_tension = v;
    }
    if let (Some(p), Some(t)) = (w.wave.as_mut(), std::env::var("WAVE_T").ok().and_then(|v| v.parse().ok())) {
        p.period = t;
    }
    if let (Some(p), Some(r)) = (w.wave.as_mut(), std::env::var("WAVE_R").ok().and_then(|v| v.parse().ok())) {
        p.reach = r;
    }
    if let Some(v) = std::env::var("WAVE_SEP").ok().and_then(|v| v.parse().ok()) {
        w.params.liquid_separation_speed = v;
    }
    for f in 10..frames {
        if (what == "dam" || what == "puddle") && f % 10 == 0 {
            let front = w.pos.iter().map(|p| p.x).fold(0.0, f32::max);
            let speed = w.vel.iter().map(|v| v.length()).sum::<f32>() / w.len().max(1) as f32;
            let top = w.pos.iter().map(|p| p.y).fold(f32::MAX, f32::min);
            let back = w.pos.iter().map(|p| p.x).fold(f32::MAX, f32::min);
            println!("    frame {f}: x {back:.0}..{front:.0}, top y {top:.0} (floor {wh}), mean speed {speed:.1}");
        }
        if (what == "loop" || what == "void") && f % 20 == 0 {
            let sp = w.space();
            let out = w.pos.iter().filter(|p| p.x < 0.0 || p.y < 0.0 || p.x >= ww || p.y >= wh).count();
            let steel: Vec<usize> = (0..w.len()).filter(|&i| w.mat[i] == Steel).collect();
            let spread = steel.first().map_or(0.0, |&a| steel.iter().map(|&j| sp.d(w.pos[j] - w.pos[a]).length()).fold(0.0, f32::max));
            let low = w.pos.iter().map(|p| p.y).fold(f32::MAX, f32::min);
            println!("    frame {f}: {} particles ({out} outside), {} steel, steel spread {spread:.1}, highest y {low:.0}", w.len(), steel.len());
        }
        if what == "vacuumboil" && f % 30 == 0 {
            let k = w.gas.cell(Vec2::new(150.0, wh - 25.0)).unwrap();
            let water: Vec<usize> = (0..w.len()).filter(|&i| w.mat[i] == Water).collect();
            let t = water.iter().map(|&i| crate::thermal::felt(Water, w.temp[i])).sum::<f32>() / water.len().max(1) as f32;
            let steam: f32 = w.gas.a.iter().map(|a| a[0]).sum();
            let room: Vec<f32> = (0..w.gas.len()).filter(|&k| { let c = w.gas.centre(k); c.x > 144.0 && c.x < 176.0 && c.y > wh - 46.0 && c.y < wh - 12.0 && w.gas.solid[k][0] < 0.5 }).map(|k| w.gas.b[k][3]).collect();
            let (lo, hi) = room.iter().fold((f32::MAX, f32::MIN), |(a, b), &p| (a.min(p), b.max(p)));
            println!("    raw room pressure {lo:.0} .. {hi:.0} over {} open cells", room.len());
            if f == 300 {
                for y in ((wh as usize - 48)..(wh as usize - 2)).step_by(3) {
                    let row: std::string::String = (138..182).step_by(2).map(|x| { let k = y * w.gas.nx + x; if w.gas.solid[k][0] > 0.5 { "#".to_string() } else { format!("{}", ((w.gas.b[k][3] + 90000.0) / 3000.0).round().min(9.0) as i32) } }).collect();
                    println!("      {row}");
                }
            }
            if let Some(&i) = water.first() { let k = w.gas.cell(w.pos[i]).unwrap(); println!("    water bit at {:?}: atm {:.3}, felt {:.0}, solid {}, temp {:.1}, boils at {:?}", w.pos[i], w.atm_at(i), w.gas.felt[k], w.gas.solid[k][0], w.temp[i], crate::pressure::boil_point(Water, w.atm_at(i))); }
            println!("    banked {:?}", w.flash_bank.values().map(|v| v.round()).collect::<Vec<_>>());
            println!("    frame {f}: room {:.3} atm, water {} at {t:.1} C, steam in the air {steam:.0}, ice {}", crate::gas::felt_atmospheres(w.gas.felt[k]), water.len(), w.count(Ice));
        }
        if matches!(what, "restpile" | "scrape" | "piston") {
            // (Scrape: the slider, the middle block, held moving right at 80 a second.)
            if what == "scrape" && f >= 30 {
                for i in 0..w.len() {
                    if w.mat[i] == Steel && w.pos[i].y > wh - 17.0 && w.pos[i].y < wh - 8.0 {
                        w.vel[i].x = 80.0;
                    }
                }
            }
            if f % 30 == 0 {
                let ambient = w.params.ambient;
                let mut by: Vec<(crate::sim::Material, f32, f32, f32, f32, f32)> = Vec::new();
                for m in [Sand, Stone, Steel, Water, Ice] {
                    let set: Vec<usize> = (0..w.len().min(w.contact.len())).filter(|&i| w.mat[i] == m).collect();
                    if set.is_empty() {
                        continue;
                    }
                    let mx = |f: &dyn Fn(usize) -> f32| set.iter().map(|&i| f(i)).fold(0.0f32, f32::max);
                    by.push((m, mx(&|i| w.contact[i][0]), mx(&|i| w.contact[i][1]), mx(&|i| w.contact[i][2]), mx(&|i| w.crush[i]), mx(&|i| w.temp[i] - ambient)));
                }
                for (m, slid, pressed, squashed, crush, warm) in by {
                    println!("    frame {f} {:6}: slid {slid:9.3}  pressed {pressed:8.2}  squashed {squashed:9.3}  crush {crush:7.2}  warmest +{warm:.2} C", m.name());
                }
                if what == "piston" {
                    let mut c: Vec<f32> = (0..w.len().min(w.crush.len())).filter(|&i| w.mat[i] == Water).map(|i| w.crush[i]).collect();
                    c.sort_by(f32::total_cmp);
                    let q = |p: f32| c.get(((c.len() as f32 - 1.0) * p) as usize).copied().unwrap_or(0.0);
                    println!("    water load: median {:.2}, 75% {:.2}, 90% {:.2}", q(0.5), q(0.75), q(0.9));
                    let ice: Vec<f32> = (0..w.len()).filter(|&i| w.mat[i] == PressedIce).map(|i| w.temp[i]).collect();
                    let steel = (0..w.len()).filter(|&i| w.mat[i] == Steel).map(|i| w.temp[i]).sum::<f32>() / w.count(Steel).max(1) as f32;
                    println!("    frame {f}: water {} ice {} pressure ice {} (mean {:.1} C), steel mean {steel:.1} C", w.count(Water), w.count(Ice), ice.len(), ice.iter().sum::<f32>() / ice.len().max(1) as f32);
                }
            }
        }
        if what == "airtools" && (f == 30 || f == 60) {
            use crate::brush::Area;
            let steam = |w: &World, x0: f32, x1: f32| -> f32 { (0..w.gas.len()).filter(|&k| { let x = (k % w.gas.nx) as f32 + 0.5; x >= x0 && x < x1 }).map(|k| w.gas.a[k][0]).sum() };
            let thirds = |w: &World| [steam(w, 0.0, ww / 3.0), steam(w, ww / 3.0, 2.0 * ww / 3.0), steam(w, 2.0 * ww / 3.0, ww)];
            println!("    frame {f}: steam by thirds {:?}; middle air up-speed {:.1}", thirds(&w).map(|x| x.round()), -(0..w.gas.len()).filter(|&k| ((k % w.gas.nx) as f32 - ww * 0.5).abs() < 5.0 && ((k / w.gas.nx) as f32 - (wh - 40.0)).abs() < 5.0).map(|k| w.gas.v[k].y).sum::<f32>() / 100.0);
            if f == 30 {
                let rect = |x0: f32, x1: f32| Area::Rect { a: Vec2::new(x0, wh - 80.0), b: Vec2::new(x1, wh) };
                w.gas.erase_in(&rect(0.0, ww / 3.0));
                w.gas.temper_in(&rect(2.0 * ww / 3.0, ww), -40.0, 0.0, true);
                w.gas.push_in(&Area::circle(Vec2::new(ww * 0.5, wh - 40.0), 8.0), Vec2::new(0.0, -150.0));
            }
        }
        // (LIFT=1: the piston's weight is taken off at frame 150: the pressure ice should melt.)
        if what == "piston" && f == 150 && std::env::var("LIFT").is_ok() {
            w.erase_in(&crate::brush::Area::Rect { a: Vec2::new(134.0, wh - 80.0), b: Vec2::new(186.0, wh - 15.5) });
        }
        // (PUMP_OFF=1: the pumps stop at frame 150, made plain wall: do the rooms hold?)
        if what == "pump" && f == 150 && std::env::var("PUMP_OFF").is_ok() {
            for i in 0..w.len() {
                if matches!(w.mat[i], Pump | Vacuum) {
                    w.mat[i] = Wall;
                }
            }
        }
        if what == "sodiumpool" {
            // (Every frame's peak pressure: one bang should stand out.)
            let peak = (0..w.gas.len()).map(|k| w.gas.b[k][3]).fold(0.0f32, f32::max);
            if peak > 3000.0 {
                println!("    frame {f}: peak pressure {peak:.0}");
            }
        }
        if matches!(what, "sodiumpool" | "acidplate" | "acidstone" | "lyeacid" | "acidwater" | "saltwater" | "brine" | "sodiumchlorine") && (f % 30 == 0 || f == 10) {
            let names: Vec<std::string::String> = [Acid, Sodium, MoltenSodium, Lye, Salt, SaltWater, Water, Steel, Stone, Gravel, Glass, Steam]
                .iter()
                .filter(|&&m| w.count(m) > 0)
                .map(|&m| format!("{} {}", m.name(), w.count(m)))
                .collect();
            let sum = |f: &dyn Fn(usize) -> f32| (0..w.gas.len()).map(f).sum::<f32>();
            let (h2, co2, cl, fire) = (sum(&|k| w.gas.d[k][1]), sum(&|k| w.gas.d[k][2]), sum(&|k| w.gas.f[k][0]), sum(&|k| w.gas.a[k][2]));
            let peak = (0..w.gas.len()).map(|k| w.gas.b[k][3]).fold(0.0f32, f32::max);
            let hot = w.temp.iter().copied().fold(f32::MIN, f32::max);
            let hot_what = (0..w.len()).max_by(|&a, &b| w.temp[a].total_cmp(&w.temp[b])).map_or("", |i| w.mat[i].name());
            // (The plate: columns of the dish with no steel left in them: a hole.)
            let holes = if what == "acidplate" {
                (125..196).filter(|&x| !(0..w.len()).any(|i| w.mat[i] == Steel && (w.pos[i].x - x as f32 - 0.5).abs() < 0.75)).count()
            } else {
                0
            };
            if what == "sodiumpool" && std::env::var("WHERE").is_ok() {
                let at: Vec<std::string::String> = (0..w.len()).filter(|&i| w.mat[i] == Sodium).map(|i| format!("({:.0},{:.0})", w.pos[i].x, w.pos[i].y)).collect();
                println!("    sodium at {} (pool x {:.0}..{:.0}, surface ~{:.0})", at.join(" "), ww * 0.25, ww * 0.75, wh - 25.0);
            }
            println!("    frame {f}: {} | air H2 {h2:.1} CO2 {co2:.1} Cl {cl:.1} fire {fire:.2} peak {peak:.0} | hottest {hot:.0} C ({hot_what}){}", names.join(", "), if what == "acidplate" { format!(" | plate holes {holes}") } else { std::string::String::new() });
        }
        if what == "heliumcup" && f % 60 == 0 {
            let rim = wh - 44.0;
            let (mut inside, mut outside, mut high, mut nan) = (0, 0, 0, 0);
            for i in 0..w.len() {
                if !matches!(w.mat[i], LiquidHelium | SuperfluidHelium | SolidHelium) {
                    continue;
                }
                let p = w.pos[i];
                if !p.is_finite() || !w.temp[i].is_finite() {
                    nan += 1;
                } else if p.y < rim - 20.0 {
                    high += 1;
                } else if p.x > 132.0 && p.x < 188.0 && p.y > rim {
                    inside += 1;
                } else {
                    outside += 1;
                }
            }
            let he: Vec<f32> = (0..w.len()).filter(|&i| w.mat[i] == SuperfluidHelium).map(|i| w.temp[i]).collect();
            let cold = he.iter().sum::<f32>() / he.len().max(1) as f32;
            let glass: Vec<f32> = (0..w.len()).filter(|&i| w.mat[i] == Glass).map(|i| w.temp[i]).collect();
            let fly = (0..w.len()).filter(|&i| w.mat[i] == SuperfluidHelium).map(|i| w.vel[i].length()).fold(0.0f32, f32::max);
            let top = (0..w.len()).filter(|&i| w.mat[i] == SuperfluidHelium).map(|i| w.pos[i].y).fold(f32::MAX, f32::min);
            let wallside: Vec<usize> = (0..w.len()).filter(|&i| w.mat[i] == SuperfluidHelium && (w.pos[i].x < 136.0 || w.pos[i].x > 184.0)).collect();
            let vy = wallside.iter().map(|&i| w.vel[i].y).sum::<f32>() / wallside.len().max(1) as f32;
            println!("    highest helium y {top:.1} (rim {:.1}, pool top {:.1}); {} by the walls, mean vy {vy:.1}", wh - 44.0, wh - 24.0, wallside.len());
            println!("    glass mean {:.1} C coldest {:.1}; fastest superfluid {fly:.0}", glass.iter().sum::<f32>() / glass.len().max(1) as f32, glass.iter().copied().fold(f32::MAX, f32::min));
            let gas: f32 = (0..w.gas.len()).map(|k| w.gas.d[k][3]).sum();
            println!("    frame {f}: helium in cup {inside}, out below rim {outside}, above rim+20 {high}, nan {nan} | superfluid {} liquid {} | mean superfluid {cold:.2} | helium gas {gas:.1}", w.count(SuperfluidHelium), w.count(LiquidHelium));
        }
        if f == 90 && what == "rope" && std::env::var("ROPE_FIRE").is_ok() {
            // Set the rope's middle alight.
            let mid = (0..w.len()).filter(|&i| w.mat[i] == String).nth(30);
            if let Some(i) = mid {
                w.temp[i] = 600.0;
            }
        }
        if (f == 20 && matches!(what, "woodfire" | "coalfire" | "oilfire" | "powder" | "powderpile" | "tnt" | "steelblast" | "oxyfire" | "co2fire")) || (f == 30 && what == "hydrogen") {
            // Light it: the fuel near the spot, past its lighting point.
            let at = match what {
                "oilfire" => Vec2::new(ww * 0.3, wh - 34.0),
                "powder" => Vec2::new(ww * 0.2, wh - 2.0),
                "tnt" => Vec2::new(ww * 0.3, wh - 21.0),
                "steelblast" => Vec2::new(ww * 0.5, wh - 4.0),
                "powderpile" => Vec2::new(ww * 0.5, wh - 8.0),
                "hydrogen" => Vec2::new(ww * 0.5, wh - 30.0),
                _ => Vec2::new(ww * 0.4, wh - 20.0),
            };
            for i in 0..w.len() {
                if let Some(b) = w.mat[i].props().burn {
                    if w.pos[i].distance(at) < 4.0 {
                        w.temp[i] = w.temp[i].max(b.ignite + 300.0);
                    }
                }
            }
            // (Hydrogen is in the air, not particles: a spark of fire there.)
            if what == "hydrogen" {
                w.add(at, Fire, Vec2::ZERO);
                let i = w.len() - 1;
                w.temp[i] = 1500.0;
            }
        }
        if let Some((px, py)) = std::env::var("PEAK_NEAR").ok().and_then(|v| v.split_once(',').map(|(a, b)| (a.parse::<f32>().unwrap_or(0.0), b.parse::<f32>().unwrap_or(0.0)))) {
            // The highest pressure within 8 cells of (x, y), each frame.
            let g = &w.gas;
            let mut peak = 0.0f32;
            for k in 0..g.len() {
                if g.centre(k).distance(Vec2::new(px, py)) < 8.0 {
                    peak = peak.max(g.b[k][3]);
                }
            }
            let shove = (0..w.len()).map(|i| w.air_push(i, 1.0 / 60.0).length()).fold(0.0f32, f32::max);
            let fastest = (0..w.len()).filter(|&i| w.mat[i] == Sand).map(|i| w.vel[i].length()).fold(0.0f32, f32::max);
            let felt = (0..w.gas.len()).map(|k| w.gas.felt[k]).fold(0.0f32, f32::max);
            let near: Vec<usize> = (0..w.len()).filter(|&i| w.mat[i] == Sand && w.pos[i].distance(Vec2::new(px, py)) < 12.0).collect();
            let mean = near.iter().map(|&i| w.vel[i].length()).sum::<f32>() / near.len().max(1) as f32;
            let up = near.iter().map(|&i| -w.vel[i].y).sum::<f32>() / near.len().max(1) as f32;
            let settled = (0..w.len()).filter(|&i| w.mat[i] == Sand && w.still[i] > 0).count();
            println!("peak f{f}: {peak:.0}  felt {felt:.0}  strongest push {shove:.0}  fastest sand {fastest:.0}  near: {} mean speed {mean:.0} up {up:.0}  settling sand {settled}", near.len());
        }
        if std::env::var("FUEL_ROW").is_ok() && f % 60 == 0 {
            // The fuel's temperature along its top (every 4 units), and whether the air above
            // each is open and on fire.
            let top = (0..w.len()).filter(|&i| w.mat[i].props().burn.is_some()).map(|i| w.pos[i].y).fold(f32::MAX, f32::min);
            let mut row = Vec::new();
            for x in (0..(ww as usize)).step_by(4) {
                let near: Vec<usize> = (0..w.len()).filter(|&i| w.mat[i].props().burn.is_some() && w.pos[i].y < top + 2.5 && (w.pos[i].x - x as f32).abs() < 2.0).collect();
                if near.is_empty() {
                    continue;
                }
                let t = near.iter().map(|&i| w.temp[i]).sum::<f32>() / near.len() as f32;
                let k = w.gas.cell(Vec2::new(x as f32 + 0.5, top - 1.5)).unwrap_or(0);
                row.push(format!("{x}:{t:.0}{}{:.1}", if w.gas.solid[k][0] > 0.5 { "#" } else { "/" }, w.gas.a[k][2]));
            }
            println!("row f{f}: {}", row.join(" "));
        }
        if f == 30 && std::env::var("KICK_ALL").is_ok() {
            for i in 0..w.len() {
                if w.mat[i] == Sand {
                    w.vel[i] = Vec2::new(0.0, -std::env::var("KICK_ALL").ok().and_then(|v| v.parse::<f32>().ok()).unwrap_or(200.0));
                }
            }
        }
        if what == "ropeweight" && f == 60 {
            for i in 0..w.len() {
                if w.mat[i] == Stone {
                    w.vel[i].x += 60.0;
                }
            }
        }
        if matches!(what, "rope" | "ropeweight" | "cloth" | "rubberball" | "rubberhot" | "goo") && f % if what == "rubberball" { 3 } else { 15 } == 0 {
            // The links: how many are left, how stretched they are, and where each material is.
            let (mut most, mut mean, mut nl) = (0.0f32, 0.0f32, 0usize);
            for l in &w.links {
                let r = w.pos[l.a as usize].distance(w.pos[l.b as usize]) / l.rest.max(1e-6);
                most = most.max(r);
                mean += r;
                nl += 1;
            }
            let mut parts = Vec::new();
            for m in [String, Fabric, Rubber, MoltenRubber, Stone] {
                let these: Vec<usize> = (0..w.len()).filter(|&i| w.mat[i] == m).collect();
                if these.is_empty() || (m == Stone && what == "rubberball") {
                    continue;
                }
                let (mut lo, mut hi, mut x0, mut x1) = (f32::MAX, f32::MIN, f32::MAX, f32::MIN);
                for &i in &these {
                    lo = lo.min(w.pos[i].y);
                    hi = hi.max(w.pos[i].y);
                    x0 = x0.min(w.pos[i].x);
                    x1 = x1.max(w.pos[i].x);
                }
                let t = these.iter().map(|&i| w.temp[i]).sum::<f32>() / these.len() as f32;
                let v = these.iter().map(|&i| w.vel[i].length()).fold(0.0f32, f32::max);
                parts.push(format!("{} {}: y {lo:.0}..{hi:.0} x {x0:.0}..{x1:.0} {t:.0}C fastest {v:.0}", m.name(), these.len()));
            }
            println!("f{f:4} links {nl} (of {links0}) stretch mean {:.3} most {most:.2} | {}", mean / nl.max(1) as f32, parts.join(" | "));
        }
        if what == "lightning" && f == 30 {
            w.lightning(Vec2::new(ww * 0.5, wh - 50.0));
        }
        if matches!(what, "circuit" | "lonewire" | "fuse" | "electrolysis" | "lightning" | "laser" | "laserwood") && f % 15 == 0 {
            // The electricity and light: conductors' heat, what carries current, arcs, beams.
            let steel: Vec<usize> = (0..w.len()).filter(|&i| w.mat[i].conducts() && w.mat[i] != Water).collect();
            let hot = steel.iter().map(|&i| w.temp[i]).fold(0.0f32, f32::max);
            let mean = steel.iter().map(|&i| w.temp[i]).sum::<f32>() / steel.len().max(1) as f32;
            let volts: Vec<f32> = w.potential.values().copied().collect();
            let (vlo, vhi) = (volts.iter().copied().fold(0.0f32, f32::min), volts.iter().copied().fold(0.0f32, f32::max));
            let mut counts: Vec<(Material, usize)> = Vec::new();
            for &m in &w.mat {
                match counts.iter_mut().find(|c| c.0 == m) {
                    Some(c) => c.1 += 1,
                    None => counts.push((m, 1)),
                }
            }
            let names: Vec<std::string::String> = counts.iter().map(|(m, c)| format!("{} {c}", m.name())).collect();
            let (h2, o2): (f32, f32) = (w.gas.d.iter().map(|d| d[1]).sum(), w.gas.d.iter().map(|d| d[0]).sum());
            let colours = {
                let mut c: Vec<i32> = w.rays.iter().map(|r| (r.wave * 100.0) as i32).collect();
                c.sort();
                c.dedup();
                c.len()
            };
            if std::env::var("RAYS").is_ok() {
                for r in &w.rays {
                    println!("    ray {:.1},{:.1} -> {:.1},{:.1} wave {:.2} power {:.2}", r.a.x, r.a.y, r.b.x, r.b.y, r.wave, r.power);
                }
            }
            let wood_hot = (0..w.len()).filter(|&i| w.mat[i] == Wood).map(|i| w.temp[i]).fold(0.0f32, f32::max);
            let burning = (0..w.len()).filter(|&i| w.mat[i].props().burn.is_some_and(|b| w.temp[i] >= b.ignite)).count();
            println!(
                "f{f:4} conductors hottest {hot:.0}C mean {mean:.0}C | glowing {} volts {vlo:.1}..{vhi:.1} arcs {} | rays {} colours {colours} wood hottest {wood_hot:.0}C burning {burning} | H2 {h2:.1} O2 {o2:.1} | {}",
                w.current.len(), w.arcs.len(), w.rays.len(), names.join(", ")
            );
        }
        if what == "co2fire" && f == 150 {
            w.fill_rect(Vec2::new(ww * 0.3, wh - 70.0), Vec2::new(ww * 0.7, wh - 25.0), CarbonDioxide);
        }
        if what == "presstool" && (30..210).contains(&f) {
            let atm: f32 = std::env::var("PRESS").ok().and_then(|v| v.parse().ok()).unwrap_or(25.0);
            let area = crate::brush::Area::Brush { c: Vec2::new(ww * 0.5, wh - 30.0), r: 8.0, shape: crate::brush::Shape::Circle };
            w.gas.press_in(&area, atm, 1.0 / 60.0);
        }
        if what == "presstool" && f % 30 == 0 {
            let g = &w.gas;
            let (cx, cy) = ((ww * 0.5) as usize, (wh - 30.0) as usize);
            let (mut sum, mut n) = (0.0f32, 0.0f32);
            for y in cy - 10..cy + 10 {
                for x in cx - 20..cx + 20 {
                    let k = y * g.nx + x;
                    if g.solid[k][0] < 0.5 {
                        sum += g.b[k][3];
                        n += 1.0;
                    }
                }
            }
            println!("    frame {f}: room {:.2} atm, pressure ice {}, water {}", crate::gas::atmospheres(sum / n.max(1.0)), w.count(PressedIce), w.count(Water));
        }
        if what == "boil" && f % 60 == 0 {
            // Clouds: cool steam (below 90 C) in open cells, how many cells hold any, how many
            // are thick (over CLOUD_DENSE), the thickest; and water drops up in the sky.
            let g = &w.gas;
            let dense = crate::pressure::knob("CLOUD_DENSE", crate::gas::CLOUD_DENSE);
            let (mut any, mut thick, mut most, mut total) = (0, 0, 0.0f32, 0.0f32);
            for k in 0..g.len() {
                let s = g.a[k][0];
                total += s;
                if g.b[k][0] < 90.0 && s > 0.01 {
                    any += 1;
                    if s > dense {
                        thick += 1;
                    }
                    most = most.max(s);
                }
            }
            let sky = (0..w.len()).filter(|&i| w.mat[i] == Water && w.pos[i].y < wh - 60.0).count();
            println!("    frame {f}: steam {total:.0}, cloud cells {any}, thick {thick}, thickest {most:.2}, drops in the sky {sky}, water {}", w.count(Water));
        }
        if what == "windwaves" && f % 30 == 0 {
            // The air along the tank, 3 and 20 above the still water: pressure (off the room's)
            // and wind speed.
            let g = &w.gas;
            let sea = wh - 40.0;
            for up in [3.0f32, 20.0] {
                let y = (sea - up) as usize;
                let row: Vec<std::string::String> = [2usize, 10, 30, 60, 100, 160, 240, 320, 400].iter().map(|&x| {
                    let k = y * g.nx + x;
                    format!("{}:{:+.1}/{:.0}", x, g.felt[k], g.v[k].x)
                }).collect();
                println!("    frame {f} up {up}: {}", row.join(" "));
            }
        }
        if what == "windwater" && f >= 30 {
            let v: f32 = std::env::var("WIND_V").ok().and_then(|v| v.parse().ok()).unwrap_or(100.0);
            // (BRUSH=r: instead one brush of radius r held still at the surface, as by hand,
            // a third of the way along; UP: how far above the surface its middle is.)
            if let Some(r) = std::env::var("BRUSH").ok().and_then(|v| v.parse::<f32>().ok()) {
                let up: f32 = std::env::var("UP").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0);
                w.gas.blow(Vec2::new(ww / 3.0, wh - 30.0 - up), r, Vec2::new(v, 0.0));
            } else {
                let mut x = 4.0;
                while x < ww - 4.0 {
                    w.gas.blow(Vec2::new(x, wh - 36.0), 5.0, Vec2::new(v, 0.0));
                    x += 8.0;
                }
            }
        }
        if what == "windwater" && f % 60 == 0 || what == "windwater" && f == 29 {
            // Spray: water drops with open air all round them. Waves: how much the surface
            // height varies along the pool (its spread, and its highest less its lowest).
            // (Particles counted per unit square: a drop has no other water in the 3 x 3
            // squares round it.)
            let mut at: std::collections::HashMap<(i32, i32), u32> = std::collections::HashMap::new();
            for i in 0..w.len() {
                if w.mat[i] == Water {
                    *at.entry((w.pos[i].x.floor() as i32, w.pos[i].y.floor() as i32)).or_default() += 1;
                }
            }
            let near = |x: i32, y: i32| -> u32 { (-1..=1).flat_map(|dy| (-1..=1).map(move |dx| (dx, dy))).map(|(dx, dy)| at.get(&(x + dx, y + dy)).copied().unwrap_or(0)).sum() };
            let mut top = vec![f32::MAX; ww as usize + 1];
            let mut spray = 0;
            for i in 0..w.len() {
                if w.mat[i] != Water {
                    continue;
                }
                let p = w.pos[i];
                let (cx, cy) = (p.x as i32, p.y as i32);
                let alone = near(cx, cy) <= 1;
                if alone {
                    spray += 1;
                } else if let Some(t) = top.get_mut(p.x as usize) {
                    *t = t.min(p.y);
                }
            }
            let hs: Vec<f32> = top[10..top.len().saturating_sub(10)].iter().copied().filter(|t| *t < f32::MAX).collect();
            let mean = hs.iter().sum::<f32>() / hs.len().max(1) as f32;
            let spread = (hs.iter().map(|h| (h - mean).powi(2)).sum::<f32>() / hs.len().max(1) as f32).sqrt();
            let (lo, hi) = hs.iter().fold((f32::MAX, f32::MIN), |(a, b), &h| (a.min(h), b.max(h)));
            println!("    frame {f}: spray {spray}, surface spread {spread:.2}, highest to lowest {:.1}", hi - lo);
            // (The wind just over the water: mean speed along, a row at a time going up.)
            let g = &w.gas;
            let rows: Vec<std::string::String> = (1..=8)
                .map(|up| {
                    let y = (mean - up as f32).max(0.0) as usize;
                    let vx: f32 = (10..g.nx - 10).map(|x| g.v[y * g.nx + x].x).sum::<f32>() / (g.nx - 20) as f32;
                    format!("{vx:.0}")
                })
                .collect();
            println!("      wind over it, 1 to 8 up: {}", rows.join(" "));
        }
        if what == "wavebox" && f == 30 {
            w.blast(Vec2::new(ww * 0.5, wh - 50.0), 6.0, 40000.0);
        }
        if what == "wavebox" && f % 6 == 0 && f >= 30 {
            // How much the air still rings: the summed squared pressure (off from the room's
            // mean) over the room, or over the world with OPEN.
            let g = &w.gas;
            let open = std::env::var("OPEN").is_ok();
            let (x0, x1, y0, y1) = if open { (0, g.nx, 0, g.ny) } else { ((ww * 0.5 - 55.0) as usize, (ww * 0.5 + 55.0) as usize, (wh - 95.0) as usize, (wh - 5.0) as usize) };
            let (mut sum, mut sq, mut cnt) = (0.0f64, 0.0f64, 0.0f64);
            for y in y0..y1.min(g.ny) {
                for x in x0..x1.min(g.nx) {
                    let k = y * g.nx + x;
                    if g.solid[k][0] < 0.5 {
                        let p = g.b[k][3] as f64;
                        sum += p;
                        sq += p * p;
                        cnt += 1.0;
                    }
                }
            }
            let mean = sum / cnt.max(1.0);
            let ring = (sq / cnt.max(1.0) - mean * mean).max(0.0).sqrt();
            println!("    frame {f}: ring {ring:.0} mean {mean:.0}");
        }
        if what == "blast" && f == 30 {
            w.blast(Vec2::new(ww * 0.5 - 40.0, wh - 10.0), 10.0, 40000.0);
        }
        run(&mut w);
        if what == "sealedboil" && std::env::var("BOX_SUM").is_ok() {
            let g = &w.gas;
            let (mut sum, mut open) = (0.0f64, 0);
            for y in (wh - 49.0) as usize..(wh - 7.0) as usize {
                for x in (ww * 0.5 - 33.0) as usize..(ww * 0.5 + 33.0) as usize {
                    let k = y * g.nx + x;
                    if g.solid[k][0] < 0.5 {
                        sum += g.b[k][3] as f64;
                        open += 1;
                    }
                }
            }
            println!("box frame {f}: pressure total {sum:.0} over {open} open cells (mean {:.0})", sum / open.max(1) as f64);
        }
        if what == "sealedboil" && f == 12 && std::env::var("SOLID_MAP").is_ok() {
            // The air's walls around the box's lower left corner (# filled, . open).
            let g = &w.gas;
            let (x0, y0) = ((ww * 0.5 - 44.0) as usize, (wh - 60.0) as usize);
            for y in y0..g.ny {
                let row: std::string::String = (x0..x0 + 30).map(|x| if g.solid[y * g.nx + x][0] > 0.5 { '#' } else { '.' }).collect();
                println!("{row}");
            }
        }
        if (matches!(what, "sealedboil" | "blast" | "pump") || std::env::var("PRESSURE_CENSUS").is_ok()) && (f % 6 == 0 || std::env::var("EVERY").is_ok()) {
            // The air's pressure (highest, lowest, and in the two pump rooms), and how the
            // particles are doing.
            let g = &w.gas;
            let (mut hi, mut lo) = (f32::MIN, f32::MAX);
            for k in 0..g.len() {
                if g.solid[k][0] < 0.5 {
                    hi = hi.max(g.b[k][3]);
                    lo = lo.min(g.b[k][3]);
                }
            }
            let at = |x: f32, y: f32| g.b[(y as usize) * g.nx + x as usize][3];
            let fastest = w.vel.iter().map(|v| v.length()).fold(0.0f32, f32::max);
            let pieces = w.bodies.ranges.iter().filter(|&&(s, e)| e - s >= crate::rigid::MIN_SOLID).count();
            let steam: f32 = g.a.iter().map(|a| a[0]).sum();
            println!(
                "frame {f:4}  pressure {lo:8.0} .. {hi:8.0}  pump room {:8.0}  vacuum room {:8.0} | steam {steam:6.0}  water {}  bonds {}  pieces {pieces}  fastest bit {fastest:5.0}/s",
                at(50.0, wh - 20.0), at(if what == "sealedboil" { ww * 0.5 } else { 230.0 }, wh - 30.0), w.count(Water), w.bonds.len()
            );
        }
        if matches!(what, "boil" | "steamcloud" | "fire" | "lavacool" | "icemelt" | "iceair" | "plasmawater" | "oilwater" | "waxlava" | "frozenoil" | "clonevoid" | "brickwall" | "woodfire" | "coalfire" | "oilfire" | "powder" | "powderpile" | "tnt" | "coalsmash" | "co2pool" | "hydrogen" | "oxyfire" | "co2fire" | "dryice" | "cryo" | "rubberhot") && f % 15 == 0 {
            // What there is of each material, and in the air.
            let mut counts: Vec<(Material, usize)> = Vec::new();
            for &m in &w.mat {
                match counts.iter_mut().find(|c| c.0 == m) {
                    Some(c) => c.1 += 1,
                    None => counts.push((m, 1)),
                }
            }
            let g = &w.gas;
            let mut air = [0.0f32; 6];
            let (mut fast, mut hottest, mut buried, mut steam_h, mut plasma_top) = (0.0f32, f32::MIN, 0.0f32, 0.0f32, 0.0f32);
            for k in 0..g.len() {
                for c in 0..4 {
                    air[c] += g.a[k][c];
                }
                air[4] += g.b[k][1];
                air[5] += g.b[k][2];
                if g.solid[k][0] > 0.5 {
                    buried += g.a[k].iter().sum::<f32>() + g.b[k][1] + g.b[k][2];
                }
                let up = w.height - (k / g.nx) as f32 - 0.5;
                steam_h += g.a[k][0] * up;
                if g.a[k][3] > 0.01 {
                    plasma_top = plasma_top.max(up);
                }
                fast = fast.max(g.v[k].length());
                hottest = hottest.max(g.b[k][0]);
            }
            let hot = w.temp.iter().copied().fold(f32::MIN, f32::max);
            let burning = (0..w.len()).filter(|&i| w.mat[i].props().burn.is_some_and(|b| w.temp[i] >= b.ignite)).count();
            let peak = g.b.iter().map(|b| b[3]).fold(0.0f32, f32::max);
            let names: Vec<std::string::String> = counts.iter().map(|(m, c)| format!("{} {c}", m.name())).collect();
            // Oxygen, hydrogen, carbon dioxide in the air: how much, and how high on average.
            let (mut dsum, mut dh) = ([0.0f32; 3], [0.0f32; 3]);
            for k in 0..g.len() {
                let up = w.height - (k / g.nx) as f32 - 0.5;
                for c in 0..3 {
                    dsum[c] += g.d[k][c];
                    dh[c] += g.d[k][c] * up;
                }
            }
            // What the burning particles have in the open air beside them (oxygen, CO2).
            let (mut fo, mut fc, mut fnum) = (0.0f32, 0.0f32, 0usize);
            for i in 0..w.len() {
                if !w.mat[i].props().burn.is_some_and(|b| w.temp[i] >= b.ignite) {
                    continue;
                }
                let Some(k) = g.cell(w.pos[i]) else { continue };
                for j in g.open_beside(k) {
                    fo += g.d[j][0];
                    fc += g.d[j][2];
                    fnum += 1;
                }
            }
            let gases = format!(
                " | at the fire O2 {:.2} CO2 {:.2}",
                fo / fnum.max(1) as f32,
                fc / fnum.max(1) as f32
            ) + &format!(
                " | O2 {:.1} at {:.0}, H2 {:.1} at {:.0}, CO2 {:.1} at {:.0}",
                dsum[0], dh[0] / dsum[0].max(1e-3), dsum[1], dh[1] / dsum[1].max(1e-3), dsum[2], dh[2] / dsum[2].max(1e-3)
            );
            println!(
                "frame {f:4}  {}  | air: steam {:.1} smoke {:.1} fire {:.1} plasma {:.1} rockvap {:.1} glassvap {:.1}, in filled cells {buried:.1}, steam's height {:.0}, plasma's top {plasma_top:.0}, fastest {fast:.0}/s, hottest {hottest:.0}C | hottest bit {hot:.0}C, burning {burning}, peak pressure {peak:.0}{gases}",
                names.join(", "), air[0], air[1], air[2], air[3], air[4], air[5], steam_h / air[0].max(1e-3)
            );
        }
        if matches!(what, "bridge" | "crater" | "icedrop" | "icebridge" | "icefall") && f % 3 == 0 && ball_from < w.len() {
            let ball = ball_from..w.len();
            let k = ball.len() as f32;
            let y = ball.clone().map(|i| w.pos[i].y).sum::<f32>() / k;
            let vy = ball.clone().map(|i| w.vel[i].y).sum::<f32>() / k;
            let pieces = w.bodies.ranges.iter().filter(|&&(s, e)| e - s >= crate::rigid::MIN_SOLID).count();
            println!("frame {f:4}  ball centre {:5.1} above floor, falling {vy:6.1}/s  pieces {pieces}  bonds {}", w.height - y, w.bonds.len());
        }
        if what == "waves" {
            // The water's surface along the tank (from how much water is over each stretch of
            // floor or beach), and how far it rises and falls there once the waves are going.
            let bins = (w.width / 16.0) as usize;
            let mut count = vec![0usize; bins];
            for i in 0..w.len() {
                if w.mat[i] == Water {
                    count[((w.pos[i].x / 16.0) as usize).min(bins - 1)] += 1;
                }
            }
            if wave_lo.is_empty() {
                wave_lo = vec![f32::MAX; bins];
                wave_hi = vec![f32::MIN; bins];
            }
            if f >= frames / 2 {
                for k in 0..bins {
                    let x = (k as f32 + 0.5) * 16.0;
                    let floor = crate::scene::beach_height(w.width, x);
                    let edge = if k == 0 { w.wave.map_or(0.0, |p| p.x()) } else { 0.0 };
                    let h = floor + count[k] as f32 / (2.0 / 3f32.sqrt()) / (16.0 - edge);
                    wave_lo[k] = wave_lo[k].min(h);
                    wave_hi[k] = wave_hi[k].max(h);
                }
            }
        }
        if what == "splash" {
            for i in 0..w.len() {
                if w.mat[i] == Sand {
                    sand_fast = sand_fast.max(w.vel[i].length());
                }
            }
            sand_high = sand_high.max((0..w.len()).filter(|&i| w.mat[i] == Sand && w.pos[i].y < wh - 50.0).count());
        }
        if what == "drop" {
            let top = w.pos.iter().map(|p| p.y).fold(f32::MAX, f32::min);
            let low = w.pos.iter().map(|p| p.y).fold(f32::MIN, f32::max);
            if low > wh - 2.5 {
                landed = true;
            }
            if landed {
                rebound = rebound.min(top);
            }
        }
    }
    if what == "splash" {
        println!("    sand: fastest {sand_fast:.0} units/s, at most {sand_high} grains thrown above the pile");
    }
    if what == "drop" {
        println!("    after landing, the sand's top reached {:.1} above the floor", wh - rebound);
    }
    let ms = t.elapsed().as_secs_f32() * 1000.0 / (frames - 10).max(1) as f32;
    let fast = w.vel.iter().filter(|v| v.length() > 20.0).count();
    let high = w.pos.iter().filter(|p| p.y < wh - 60.0).count();
    let (lo, hi) = w.pos.iter().filter(|_| true).fold((f32::MAX, f32::MIN), |a, p| (a.0.min(p.x), a.1.max(p.x)));
    println!("{what}: {} particles, {ms:.2} ms a frame; {fast} moving fast, {high} up high, spread x {lo:.0}..{hi:.0}", w.len());
    // Water trapped under or in sand: water particles with sand above them, close across.
    if what == "sink" || what == "splash" {
        let sand: Vec<Vec2> = (0..w.len()).filter(|&i| w.mat[i] == Sand).map(|i| w.pos[i]).collect();
        let trapped = (0..w.len()).filter(|&i| w.mat[i] == Water).filter(|&i| sand.iter().any(|s| (s.x - w.pos[i].x).abs() < 1.5 && s.y < w.pos[i].y - 2.0)).count();
        let mut grid = crate::grid::Grid::new(w.width, w.height, 2.0);
        grid.build(&w.pos);
        let mut inside = 0;
        for i in 0..w.len() {
            if w.mat[i] == Water {
                let mut hit = false;
                grid.for_each_near(w.pos[i], |j| {
                    if w.mat[j] == Sand && w.pos[j].distance(w.pos[i]) < 0.6 {
                        hit = true;
                    }
                });
                inside += hit as usize;
            }
        }
        println!("    water with sand above it: {trapped}; water inside the sand: {inside}");
    }
    // Holes in the water: of the 1 x 1 spots well inside it (below its surface, away from the
    // walls), the share with no particle in them.
    if what == "pool" || what == "sink" {
        let top = (0..w.len()).filter(|&i| w.mat[i] == Water).map(|i| w.pos[i].y).fold(f32::MAX, f32::min);
        let (x0, x1, y0, y1) = (6usize, (ww - 6.0) as usize, (top + 8.0) as usize, (wh - 6.0) as usize);
        let mut filled = vec![false; (x1 - x0) * (y1 - y0)];
        for i in 0..w.len() {
            if w.mat[i] == Water {
                let (x, y) = (w.pos[i].x as usize, w.pos[i].y as usize);
                if x >= x0 && x < x1 && y >= y0 && y < y1 {
                    filled[(y - y0) * (x1 - x0) + (x - x0)] = true;
                }
            }
        }
        let empty = filled.iter().filter(|&&f| !f).count();
        println!("    water holes: {:.1}% of spots inside it empty", 100.0 * empty as f32 / filled.len().max(1) as f32);
    }
    // Rubble (loose stone and gravel) against solid stone: how close each sits to its
    // neighbours (a width apart is as the stone is made), and how many it touches.
    {
        let loose = |i: usize| w.mat[i] == Gravel || (w.mat[i] == Stone && w.bodies.body_of.get(i).is_none_or(|&b| b == u32::MAX || { let (s, e) = w.bodies.ranges[b as usize]; e - s < crate::rigid::MIN_SOLID }));
        let mut stats = [(0usize, 0.0f32, 0usize, 0usize); 2];
        let m = crate::sim::MAX_NEIGHBORS;
        for i in 0..w.len() {
            if w.mat[i] != Stone && w.mat[i] != Gravel {
                continue;
            }
            let k = loose(i) as usize;
            let (mut near, mut close) = (f32::MAX, 0usize);
            for q in 0..w.neighbor_count.get(i).copied().unwrap_or(0) as usize {
                let j = w.neighbors[i * m + q] as usize;
                if w.mat[j] == Stone || w.mat[j] == Gravel {
                    let d = w.pos[i].distance(w.pos[j]);
                    near = near.min(d);
                    if d < 1.05 {
                        close += 1;
                    }
                }
            }
            if near < f32::MAX {
                stats[k].0 += 1;
                stats[k].1 += near;
                stats[k].2 += close;
                stats[k].3 += (near < 0.85) as usize;
            }
        }
        let mut sizes: Vec<u32> = w.bodies.ranges.iter().map(|&(s, e)| e - s).filter(|&n| n >= crate::rigid::MIN_SOLID).collect();
        sizes.sort_unstable();
        if !sizes.is_empty() {
            let small = sizes.iter().filter(|&&n| n < 30).count();
            println!("    solid pieces: {} (smallest {}, middle {}, largest {}; {small} under 30 bits)", sizes.len(), sizes[0], sizes[sizes.len() / 2], sizes[sizes.len() - 1]);
        }
        for (k, name) in [(0, "solid stone"), (1, "rubble")] {
            let (n, sum, close, tight) = stats[k];
            if n > 0 {
                println!("    {name}: {n} bits, nearest neighbour {:.3} apart on average, {:.2} touching each, {:.1}% closer than 0.85", sum / n as f32, close as f32 / n as f32, 100.0 * tight as f32 / n as f32);
            }
        }
    }
    // How squashed the solids are: pairs of touching solid particles closer than 0.8 of a
    // width (in a heap at rest they sit about one width apart).
    {
        w.rebuild_bodies();
        let mut grid = crate::grid::Grid::new(w.width, w.height, 2.0);
        grid.build(&w.pos);
        let (mut close, mut pairs) = (0usize, 0usize);
        for i in 0..w.len() {
            if w.mat[i].is_fluid() {
                continue;
            }
            grid.for_each_near(w.pos[i], |j| {
                if j > i && !w.mat[j].is_fluid() {
                    let d = w.pos[i].distance(w.pos[j]);
                    if d < 1.0 {
                        pairs += 1;
                        if d < 0.8 {
                            close += 1;
                        }
                    }
                }
            });
        }
        if pairs > 0 {
            println!("    squashed: {close} of {pairs} touching solid pairs closer than 0.8");
        }
    }
    // `--gpu-check drop`: the highest the sand got after landing (a bounce shows up here).
    // How deep the sand and stone lie (mean height above the floor).
    for m in [Sand, Stone] {
        let ys: Vec<f32> = (0..w.len()).filter(|&i| w.mat[i] == m).map(|i| wh - w.pos[i].y).collect();
        if !ys.is_empty() {
            println!("    {m:?}: mean height {:.1} above the floor", ys.iter().sum::<f32>() / ys.len() as f32);
        }
    }
    // Bits of different pieces sunk into each other (closer than 0.7 of a width).
    if w.bonds.len() > 0 {
        w.rebuild_bodies();
        let b = &w.bodies.body_of;
        let mut sunk = 0;
        for i in 0..w.len() {
            for j in i + 1..w.len() {
                if b[i] != u32::MAX && b[j] != u32::MAX && b[i] != b[j] && w.pos[i].distance(w.pos[j]) < 0.7 {
                    sunk += 1;
                }
            }
        }
        println!("    pieces sunk into each other: {sunk} pairs");
    }
    if bonds0 > 0 {
        println!("    bonds {bonds0} -> {}", w.bonds.len());
    }
    // Metals: how many of each.
    if matches!(what, "metals" | "alloy" | "rust" | "cast" | "metalboil") {
        let vap: f32 = w.gas.e.iter().map(|e| e[2]).sum();
        println!("    copper vapour in the air: {vap:.1}");
        let mut counts = std::collections::BTreeMap::new();
        for i in 0..w.len() {
            if w.mat[i].props().link.is_some_and(|l| l.plastic.is_some()) || matches!(w.mat[i], MoltenIron | MoltenSteel | MoltenCopper | MoltenTin | MoltenBronze | Rust | Coal | CopperVapour) {
                *counts.entry(format!("{:?}", w.mat[i])).or_insert(0) += 1;
            }
        }
        let hot = (0..w.len()).filter(|&i| w.mat[i].props().link.is_some()).map(|i| w.temp[i]).fold(0.0f32, f32::max);
        println!("    metals: {counts:?}; links {}; hottest solid metal {hot:.0}", w.links.len());
        let pieces = w.metal_pieces();
        let mut sizes: std::collections::HashMap<u32, usize> = Default::default();
        for i in 0..w.len() {
            if w.mat[i].props().link.is_some_and(|l| l.plastic.is_some()) {
                *sizes.entry(pieces[i]).or_insert(0) += 1;
            }
        }
        let mut sizes: Vec<usize> = sizes.into_values().collect();
        sizes.sort_unstable_by(|a, b| b.cmp(a));
        println!("    metal pieces: {} (biggest {:?})", sizes.len(), &sizes[..sizes.len().min(6)]);
    }
    // Metal: where it ended up, its shape, how fast it's still moving, links torn.
    let steel: Vec<usize> = (0..w.len()).filter(|&i| w.mat[i] == Steel).collect();
    if !steel.is_empty() {
        let k = steel.len() as f32;
        let mx = steel.iter().map(|&i| w.pos[i].x).sum::<f32>() / k;
        let mv = steel.iter().map(|&i| w.vel[i]).fold(Vec2::ZERO, |a, b| a + b) / k;
        let (x0, x1) = steel.iter().fold((f32::MAX, f32::MIN), |(a, b), &i| (a.min(w.pos[i].x), b.max(w.pos[i].x)));
        let (y0, y1) = steel.iter().fold((f32::MAX, f32::MIN), |(a, b), &i| (a.min(w.pos[i].y), b.max(w.pos[i].y)));
        // How far apart linked neighbours sit (nearest links only), as a share of a width.
        let near: Vec<f32> = w.links.iter().filter(|l| l.made < 1.1 && l.rest >= 0.0).map(|l| w.pos[l.a as usize].distance(w.pos[l.b as usize])).collect();
        let spread = near.iter().sum::<f32>() / near.len().max(1) as f32;
        let loose = near.iter().filter(|&&d| d > 1.15).count();
        println!("    steel neighbours: mean {spread:.3} apart, {loose} of {} over 1.15", near.len());
        // How far the middle of its underside sits below its ends' (a beam's sag).
        let low = |x: f32| steel.iter().filter(|&&i| (w.pos[i].x - x).abs() < 4.0).map(|&i| w.pos[i].y).fold(0.0f32, f32::max);
        println!("    steel sag: middle {:.1} below the ends", low(mx) - 0.5 * (low(x0 + 4.0) + low(x1 - 4.0)));
        println!("    steel: centre x {mx:.1} (world middle {:.1}), mean velocity ({:.2}, {:.2}), {:.0} wide x {:.0} tall, links {links0} -> {}", ww * 0.5, mv.x, mv.y, x1 - x0, y1 - y0, w.links.len());
    }
    if !wave_lo.is_empty() {
        // How high the waves are (trough to crest) every 32 units along the tank.
        let hs: Vec<std::string::String> = wave_lo.iter().zip(&wave_hi).step_by(2).map(|(l, h)| format!("{:4.1}", h - l)).collect();
        println!("    wave height along the tank: {}", hs.join(" "));
    }
    write_png(&w, Path::new(&out), 3);
    println!("picture: {out}");
}

pub fn bench() {
    println!("threads: {}", rayon::current_num_threads());
    let mut probe = World::new(WORLD_W, WORLD_H);
    apply_env_overrides(&mut probe);
    println!("substeps: {}\n", probe.params.substeps);
    println!("{:>9} {:>9} {:>8} {:>9} {:>8} {:>8} {:>9} {:>10}", "particles", "sim ms", "grid", "neighbors", "density", "solve", "integrate", "sim-only fps");
    for target in bench_counts() {
        let mut w = World::new(WORLD_W, WORLD_H);
        apply_env_overrides(&mut w);
        scene::benchmark(&mut w, target);
        for _ in 0..60 {
            w.step(DT);
        }
        let frames = 180;
        let mut acc = [0.0f32; 6];
        for _ in 0..frames {
            w.step(DT);
            let s = w.stats;
            for (a, v) in acc.iter_mut().zip([s.total_ms, s.grid_ms, s.neighbors_ms, s.density_ms, s.solve_ms, s.integrate_ms]) {
                *a += v;
            }
        }
        let avg: Vec<f32> = acc.iter().map(|a| a / frames as f32).collect();
        println!(
            "{:>9} {:>9.2} {:>8.2} {:>9.2} {:>8.2} {:>8.2} {:>9.2} {:>10.0}",
            w.len(), avg[0], avg[1], avg[2], avg[3], avg[4], avg[5], 1000.0 / avg[0]
        );
        let (mean, max, full) = w.neighbor_stats();
        let ymin = w.pos.iter().map(|p| p.y).fold(f32::MAX, f32::min);
        let nan = w.pos.iter().filter(|p| !p.is_finite()).count();
        println!("          neighbours: mean {mean:.1}  max {max}  at cap {full}   top y {ymin:.1}  non-finite {nan}");
        println!("          {}", diagnostics(&w));
        std::fs::create_dir_all("target/snapshots").unwrap();
        write_png(&w, Path::new(&format!("target/snapshots/bench_{target}.png")), 4);
    }
}

/// Tuning hooks: P_WET, P_FRIC, P_SOFT, P_VISC, P_ITERS, P_SUB, plus P_COUNTS (comma
/// separated, for --bench) and P_ONLY (case-name filter, for --rest).
fn apply_env_overrides(w: &mut World) {
    let get = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<f32>().ok());
    if let Some(v) = get("P_WET") {
        w.params.wet_contact = v;
    }
    if let Some(v) = get("P_SHIFT") {
        w.params.box_fit_rounds = v as u32;
    }
    if let Some(v) = get("P_MAXSEP") {
        w.params.max_separation_speed = v;
    }
    if let Some(v) = get("P_STRIT") {
        w.params.stress_iterations = v as u32;
    }
    if let Some(v) = get("P_TENSILE") {
        // Relative to ice's tensile strength of 4000.
        w.params.strength_scale = v / 4000.0;
    }
    if let Some(v) = get("P_ICESTIFF") {
        w.params.ice_stiffness = v;
    }
    if let Some(v) = get("P_REST") {
        w.params.restitution = v;
    }
    if let Some(v) = get("P_SUPPORT") {
        w.params.support_fraction = v;
    }
    if let Some(v) = get("P_DELAY") {
        w.params.sleep_delay = v;
    }
    if let Some(v) = get("P_SLEEP") {
        w.params.sleep_scale = v;
    }
    if let Some(v) = get("P_WAKE") {
        w.params.wake_ratio = v;
    }
    if let Some(v) = get("P_VISC") {
        w.params.viscosity_scale = v;
    }
    if let Some(v) = get("P_SUB") {
        w.params.substeps = v as u32;
    }
    if let Some(v) = get("P_SOFT") {
        w.params.water_softness = v;
    }
    if let Some(v) = get("P_FRIC") {
        w.params.friction_scale = v;
    }
    if let Some(v) = get("P_ITERS") {
        w.params.iterations = v as u32;
    }
}

fn bench_counts() -> Vec<usize> {
    std::env::var("P_COUNTS")
        .ok()
        .map(|s| s.split(',').filter_map(|x| x.trim().parse().ok()).collect())
        .unwrap_or_else(|| vec![5_000, 10_000, 20_000, 30_000, 40_000, 50_000])
}

/// Resting scenes that should stay (nearly) still. Prints energy and spacing over time.
pub fn rest_tests() {
    use glam::Vec2;
    type Setup = fn(&mut World);
    let cases: [(&str, Setup); 9] = [
        ("sand-wall: 6x60 column against the right wall, should slump", |w| {
            w.fill_rect(Vec2::new(WORLD_W - 6.0, WORLD_H - 60.0), Vec2::new(WORLD_W, WORLD_H), Material::Sand)
        }),
        ("sand-heap: 45 degree triangle, should mostly hold", |w| {
            for p in World::lattice_points_pub(Vec2::new(60.0, WORLD_H - 80.0), Vec2::new(260.0, WORLD_H)) {
                if (WORLD_H - p.y) <= 80.0 - (p.x - 160.0).abs() {
                    w.add(p, Material::Sand, Vec2::ZERO);
                }
            }
        }),
        ("sand-block: 300x60 resting on floor", |w| {
            w.fill_rect(Vec2::new(10.0, WORLD_H - 60.0), Vec2::new(310.0, WORLD_H), Material::Sand)
        }),
        ("sand-drop: 60x50 block dropped, forms a pile", |w| {
            w.fill_rect(Vec2::new(130.0, 20.0), Vec2::new(190.0, 70.0), Material::Sand)
        }),
        ("sand-column: 40x170 collapses", |w| {
            w.fill_rect(Vec2::new(140.0, 10.0), Vec2::new(180.0, WORLD_H), Material::Sand)
        }),
        ("water-pool: 320x60 at rest", |w| {
            w.fill_rect(Vec2::new(0.0, WORLD_H - 60.0), Vec2::new(WORLD_W, WORLD_H), Material::Water)
        }),
        ("water-deep: 320x150 at rest", |w| {
            w.fill_rect(Vec2::new(0.0, WORLD_H - 150.0), Vec2::new(WORLD_W, WORLD_H), Material::Water)
        }),
        ("water-dam: 80x100 dam break", |w| {
            w.fill_rect(Vec2::new(0.0, WORLD_H - 100.0), Vec2::new(80.0, WORLD_H), Material::Water)
        }),
        ("mixed: sand dropped into a pool", |w| {
            w.fill_rect(Vec2::new(0.0, WORLD_H - 50.0), Vec2::new(WORLD_W, WORLD_H), Material::Water);
            w.fill_rect(Vec2::new(140.0, 20.0), Vec2::new(180.0, 60.0), Material::Sand);
        }),
    ];
    const FRAMES: usize = 900;
    /// Speed above which a particle counts as visibly moving (world units per second).
    const MOVING: f32 = 3.0;
    let only = std::env::var("P_ONLY").unwrap_or_default();
    println!("settled = first frame after which under 0.5% of particles move faster than {MOVING} units/s");
    for (name, setup) in cases {
        if !name.contains(&only) {
            continue;
        }
        let mut w = World::new(WORLD_W, WORLD_H);
        apply_env_overrides(&mut w);
        setup(&mut w);
        let movable = (0..w.len()).filter(|&i| w.mat[i].props().inv_mass > 0.0).count().max(1);
        let mut last_unsettled = 0;
        let mut total_ms = 0.0;
        let mut moving_at = Vec::new();
        for frame in 1..=FRAMES {
            w.step(DT);
            total_ms += w.stats.total_ms;
            let moving = w.vel.iter().filter(|v| v.length() > MOVING).count();
            let frac = moving as f32 / movable as f32;
            if frac > 0.005 {
                last_unsettled = frame;
            }
            if [60, 300, 600, 900].contains(&frame) {
                moving_at.push(format!("{}s {:4.1}%", frame / 60, frac * 100.0));
            }
        }
        let settled = if last_unsettled < FRAMES {
            format!("{:5.1}s", (last_unsettled + 1) as f32 / 60.0)
        } else {
            "never".to_owned()
        };
        println!(
            "{:<45} n={:<6} settled {settled:>6}  moving [{}]  {:5.1} ms/frame",
            name,
            w.len(),
            moving_at.join(", "),
            total_ms / FRAMES as f32
        );
        println!("{:>53}{}", "", diagnostics(&w));
        // Pile shape: height of the tallest sand, and the width that holds 90% of the grains.
        let mut xs: Vec<f32> = (0..w.len()).filter(|&i| w.mat[i] == Material::Sand).map(|i| w.pos[i].x).collect();
        if !xs.is_empty() {
            xs.sort_by(f32::total_cmp);
            let top = (0..w.len())
                .filter(|&i| w.mat[i] == Material::Sand)
                .map(|i| w.pos[i].y)
                .fold(f32::MAX, f32::min);
            let width = xs[xs.len() * 95 / 100] - xs[xs.len() * 5 / 100];
            let mean_h = (0..w.len())
                .filter(|&i| w.mat[i] == Material::Sand)
                .map(|i| WORLD_H - w.pos[i].y)
                .sum::<f32>()
                / xs.len() as f32;
            println!(
                "{:>53}sand pile: height {:.1}  90% width {:.1}  mean grain height {:.1}",
                "",
                WORLD_H - top,
                width,
                mean_h
            );
        }
        if std::env::var("P_DEBUG").is_ok() {
            let mut moving: Vec<usize> = (0..w.len()).filter(|&i| w.vel[i].length() > MOVING).collect();
            moving.sort_by(|&a, &b| w.vel[b].length().total_cmp(&w.vel[a].length()));
            for &i in moving.iter().take(12) {
                let near = (0..w.len()).filter(|&j| j != i && w.pos[j].distance(w.pos[i]) < 1.05).count();
                println!(
                    "{:>53}  #{i:<6} {:?} pos ({:6.1},{:6.1}) vel ({:6.1},{:6.1}) contacts {near}",
                    "", w.mat[i], w.pos[i].x, w.pos[i].y, w.vel[i].x, w.vel[i].y
                );
            }
        }
        let slug = name.split(':').next().unwrap();
        write_png(&w, Path::new(&format!("target/snapshots/rest_{slug}.png")), 4);
    }
}

/// Temperature and ice scenarios. Prints material counts, ice bodies and bonds over time.
pub fn thermal_tests() {
    use glam::Vec2;
    type Setup = fn(&mut World);
    /// Runs every frame before the step (e.g. a heater that stays on).
    type Hook = fn(&mut World);
    let none: Hook = |_| {};
    let cases: [(&str, Setup, Hook); 20] = [
        (
            "ice-on-snow: big ice block dropped onto deep snow",
            |w| {
                w.fill_snow(Vec2::new(0.0, WORLD_H - 40.0), Vec2::new(WORLD_W, WORLD_H));
                w.fill_rect(Vec2::new(110.0, 40.0), Vec2::new(200.0, 80.0), Material::Ice);
            },
            |_| {},
        ),
        (
            "ice-pile: three ice blocks dropped onto each other",
            |w| {
                w.fill_rect(Vec2::new(120.0, 140.0), Vec2::new(170.0, 160.0), Material::Ice);
                w.fill_rect(Vec2::new(140.0, 90.0), Vec2::new(180.0, 110.0), Material::Ice);
                w.fill_rect(Vec2::new(125.0, 30.0), Vec2::new(160.0, 55.0), Material::Ice);
            },
            |_| {},
        ),
        (
            "beam-short: ice bar on two pillars 34 apart, should hold",
            |w| {
                w.fill_rect(Vec2::new(138.0, 140.0), Vec2::new(144.0, WORLD_H), Material::Wall);
                w.fill_rect(Vec2::new(176.0, 140.0), Vec2::new(182.0, WORLD_H), Material::Wall);
                w.fill_rect(Vec2::new(136.0, 135.4), Vec2::new(184.0, 140.0), Material::Ice);
            },
            |_| {},
        ),
        (
            "beam-long: ice bar on two pillars 190 apart, should crack",
            |w| {
                w.fill_rect(Vec2::new(58.0, 140.0), Vec2::new(64.0, WORLD_H), Material::Wall);
                w.fill_rect(Vec2::new(256.0, 140.0), Vec2::new(262.0, WORLD_H), Material::Wall);
                w.fill_rect(Vec2::new(56.0, 135.4), Vec2::new(264.0, 140.0), Material::Ice);
            },
            |_| {},
        ),
        (
            "beam-loaded: bar on pillars 110 apart with sand dropped on the middle",
            |w| {
                w.fill_rect(Vec2::new(100.0, 140.0), Vec2::new(106.0, WORLD_H), Material::Wall);
                w.fill_rect(Vec2::new(214.0, 140.0), Vec2::new(220.0, WORLD_H), Material::Wall);
                w.fill_rect(Vec2::new(98.0, 134.5), Vec2::new(222.0, 139.0), Material::Ice);
                w.fill_rect(Vec2::new(145.0, 70.0), Vec2::new(175.0, 120.0), Material::Sand);
            },
            |_| {},
        ),
        (
            "freeze: pool beside a -60 C cold plate on the left",
            |w| {
                w.fill_rect(Vec2::new(0.0, WORLD_H - 60.0), Vec2::new(4.0, WORLD_H), Material::Wall);
                w.fill_rect(Vec2::new(5.0, WORLD_H - 40.0), Vec2::new(140.0, WORLD_H), Material::Water);
            },
            |w| {
                for i in 0..w.len() {
                    if w.mat[i] == Material::Wall {
                        w.temp[i] = -60.0;
                    }
                }
            },
        ),
        (
            "iceberg-high: 30x20 ice block dropped from high up",
            |w| w.fill_rect(Vec2::new(140.0, 10.0), Vec2::new(170.0, 30.0), Material::Ice),
            none,
        ),
        (
            "iceberg-low: same block dropped from just above the floor",
            |w| w.fill_rect(Vec2::new(140.0, WORLD_H - 24.0), Vec2::new(170.0, WORLD_H - 4.0), Material::Ice),
            none,
        ),
        (
            "float: ice block dropped into a pool",
            |w| {
                w.fill_rect(Vec2::new(0.0, WORLD_H - 50.0), Vec2::new(WORLD_W, WORLD_H), Material::Water);
                w.fill_rect(Vec2::new(150.0, WORLD_H - 75.0), Vec2::new(175.0, WORLD_H - 60.0), Material::Ice);
            },
            none,
        ),
        (
            "boil: pool heated from below",
            |w| w.fill_rect(Vec2::new(100.0, WORLD_H - 30.0), Vec2::new(220.0, WORLD_H), Material::Water),
            |w| w.heat_circle(Vec2::new(160.0, WORLD_H), 25.0, 60.0),
        ),
        (
            "boil-deep: deep pool of near-boiling water heated from below",
            |w| {
                w.fill_rect(Vec2::new(110.0, WORLD_H - 110.0), Vec2::new(210.0, WORLD_H), Material::Water);
                for t in w.temp.iter_mut() {
                    *t = 98.0;
                }
            },
            |w| w.heat_circle(Vec2::new(160.0, WORLD_H), 12.0, 60.0),
        ),
        (
            "melt: sand pile heated from below",
            |w| w.fill_rect(Vec2::new(130.0, WORLD_H - 25.0), Vec2::new(190.0, WORLD_H), Material::Sand),
            |w| w.heat_circle(Vec2::new(160.0, WORLD_H), 20.0, 120.0),
        ),
        (
            "lava-cool: lava just above setting, poured on the floor, sets into stone",
            |w| {
                let first = w.len();
                w.fill_rect(Vec2::new(130.0, WORLD_H - 30.0), Vec2::new(190.0, WORLD_H), Material::Lava);
                for t in &mut w.temp[first..] {
                    *t = 1160.0;
                }
            },
            |_| {},
        ),
        (
            "sand-glass: hot sand melts into molten glass, which sets into glass",
            |w| {
                let first = w.len();
                w.fill_rect(Vec2::new(120.0, WORLD_H - 10.0), Vec2::new(200.0, WORLD_H), Material::Sand);
                for t in &mut w.temp[first..] {
                    *t = 1750.0;
                }
            },
            |_| {},
        ),
        (
            "stone-rest: stone block set on the floor, should stay whole",
            |w| w.fill_rect(Vec2::new(140.0, WORLD_H - 20.0), Vec2::new(170.0, WORLD_H), Material::Stone),
            |_| {},
        ),
        (
            "stone-drop: stone block dropped from high up, breaks into chunks",
            |w| w.fill_rect(Vec2::new(140.0, 10.0), Vec2::new(170.0, 30.0), Material::Stone),
            |_| {},
        ),
        (
            "lava-basin: wide lava pool setting into one slab (frame time)",
            |w| {
                let first = w.len();
                w.fill_rect(Vec2::new(10.0, WORLD_H - 40.0), Vec2::new(310.0, WORLD_H), Material::Lava);
                for t in &mut w.temp[first..] {
                    *t = 1110.0;
                }
            },
            |_| {},
        ),
        (
            "grit-rest: a heap of loose glass grit at rest should not wear",
            |w| {
                for p in World::lattice_points_pub(Vec2::new(140.0, WORLD_H - 12.0), Vec2::new(180.0, WORLD_H)) {
                    w.add(p, Material::Glass, Vec2::ZERO);
                }
            },
            |_| {},
        ),
        (
            "grit-slide: loose glass grit poured down a stone ramp wears into sand",
            |w| {
                w.add_segment(Vec2::new(40.0, 40.0), Vec2::new(180.0, 170.0), 3.0, Material::Wall);
                for p in World::lattice_points_pub(Vec2::new(40.0, 5.0), Vec2::new(65.0, 30.0)) {
                    w.add(p, Material::Glass, Vec2::ZERO);
                }
            },
            |_| {},
        ),
        (
            "glass-drop: tilted glass pane dropped, breaks into pieces (grit wears into sand only when it rubs)",
            |w| crate::scene::tilted_pane(w, Vec2::new(160.0, 80.0), 60.0, 6.0, 0.35, Material::Glass),
            |_| {},
        ),
    ];
    let only = std::env::var("P_ONLY").unwrap_or_default();
    for (name, setup, hook) in cases {
        if !name.contains(&only) {
            continue;
        }
        let mut w = World::new(WORLD_W, WORLD_H);
        apply_env_overrides(&mut w);
        setup(&mut w);
        println!("--- {name}");
        let mut total_ms = 0.0;
        let mut air_ms = 0.0;
        let trace = std::env::var("P_TRACE").is_ok();
        for frame in 1..=600 {
            hook(&mut w);
            w.step(DT);
            total_ms += w.stats.total_ms;
            air_ms += w.stats.air_ms;
            let from: usize = std::env::var("P_TRACE").ok().and_then(|s| s.parse().ok()).unwrap_or(1);
            if trace && frame >= from && frame < from + 60 {
                let (bodies, bonds) = w.ice_stats();
                let ice: Vec<usize> = (0..w.len()).filter(|&i| w.mat[i] == Material::Ice).collect();
                let vmax = ice.iter().map(|&i| w.vel[i].length()).fold(0.0f32, f32::max);
                let vmean = ice.iter().map(|&i| w.vel[i]).fold(Vec2::ZERO, |a, b| a + b) / ice.len().max(1) as f32;
                let low = ice.iter().map(|&i| w.pos[i].y).fold(0.0f32, f32::max);
                println!(
                    "    frame {frame:3}: bodies {bodies:3} bonds {bonds:5}  max load {:5.2}  mean v ({:7.1},{:7.1})  max |v| {vmax:6.1}  lowest y {low:6.2}",
                    w.max_bond_load(), vmean.x, vmean.y
                );
                // The fastest ice particle: is it in a body, and how big is that body?
                if let Some(&i) = ice.iter().max_by(|&&a, &&b| w.vel[a].length().total_cmp(&w.vel[b].length())) {
                    let b = w.bodies.body_of.get(i).copied().unwrap_or(u32::MAX);
                    let size = if b == u32::MAX { 0 } else { let (s, e) = w.bodies.ranges[b as usize]; e - s };
                    println!(
                        "               fastest {i}: vel ({:.1},{:.1}) body size {size} still {} pos ({:.1},{:.1})",
                        w.vel[i].x, w.vel[i].y, w.still[i], w.pos[i].x, w.pos[i].y
                    );
                }
                if let Some(&i) = ice.first() {
                    println!(
                        "               particle {i}: pos ({:.3},{:.3}) free ({:.3},{:.3}) vel ({:.2},{:.2}) still {}",
                        w.pos[i].x, w.pos[i].y, w.free[i].x, w.free[i].y, w.vel[i].x, w.vel[i].y, w.still[i]
                    );
                }
                let (weight, push) = w.body_force_totals(DT);
                println!("               weight ({:9.0},{:9.0})  outside push ({:9.0},{:9.0})", weight.x, weight.y, push.x, push.y);
            }
            if [30, 60, 120, 300, 600].contains(&frame) {
                let (bodies, bonds) = w.ice_stats();
                let count = |m| w.count(m);
                let ice: Vec<usize> = (0..w.len()).filter(|&i| w.mat[i] == Material::Ice).collect();
                let ice_y = ice.iter().map(|&i| WORLD_H - w.pos[i].y).sum::<f32>() / ice.len().max(1) as f32;
                let ice_v = ice.iter().map(|&i| w.vel[i].length()).fold(0.0f32, f32::max);
                // Fastest particle of any solid body (ice, stone or glass).
                let body_v = (0..w.len())
                    .filter(|&i| w.is_solid(i))
                    .map(|i| w.vel[i].length())
                    .fold(0.0f32, f32::max);
                let t_max = w.temp.iter().copied().fold(f32::MIN, f32::max);
                let t_min = w.temp.iter().copied().fold(f32::MAX, f32::min);
                println!(
                    "  {:4.1}s  water {:5} ice {:5} ({} bodies, {} bonds, max load {:4.2}, mean height {:5.1}, max speed {:5.1}, solid {:5.1})  steam {:4} sand {:4} lava {:4} stone {:4} glass {:4} molten glass {:4}  temp {:.0}..{:.0} C",
                    frame as f32 / 60.0,
                    count(Material::Water),
                    count(Material::Ice),
                    bodies,
                    bonds,
                    w.max_bond_load(),
                    ice_y,
                    ice_v,
                    body_v,
                    count(Material::Steam),
                    count(Material::Sand),
                    count(Material::Lava),
                    count(Material::Stone),
                    count(Material::Glass),
                    count(Material::MoltenGlass),
                    t_min,
                    t_max
                );
                // Loose glass grit: how many bits, and how worn on average.
                let grit: Vec<usize> = (0..w.len()).filter(|&i| w.mat[i] == Material::Glass && !w.is_solid(i)).collect();
                if !grit.is_empty() {
                    let mean = grit.iter().map(|&i| w.wear(i)).sum::<f32>() / grit.len() as f32;
                    println!("         glass grit {} bits, mean wear {:.2}", grit.len(), mean);
                }
                // Steam under water: how fast is it rising, by depth?
                let steam: Vec<usize> = (0..w.len()).filter(|&i| w.mat[i] == Material::Steam).collect();
                if !steam.is_empty() {
                    let band = |lo: f32, hi: f32| {
                        let s: Vec<f32> = steam.iter().filter(|&&i| { let d = WORLD_H - w.pos[i].y; d >= lo && d < hi }).map(|&i| -w.vel[i].y).collect();
                        if s.is_empty() { "    -".to_string() } else { format!("{:5.1}", s.iter().sum::<f32>() / s.len() as f32) }
                    };
                    println!(
                        "         steam rise speed by height: 0-30 {}  30-60 {}  60-90 {}  90-120 {}  120+ {}",
                        band(0.0, 30.0), band(30.0, 60.0), band(60.0, 90.0), band(90.0, 120.0), band(120.0, 1e9)
                    );
                }
            }
        }
        println!("  {:.1} ms/frame (air {:.2}), {} crack faces", total_ms / 600.0, air_ms / 600.0, w.crack_pairs().len());
        let slug = name.split(':').next().unwrap();
        write_png(&w, Path::new(&format!("target/snapshots/thermal_{slug}.png")), 4);
    }
}

pub fn snapshots() {
    let dir = Path::new("target/snapshots");
    std::fs::create_dir_all(dir).unwrap();
    let mut w = World::new(WORLD_W, WORLD_H);
    apply_env_overrides(&mut w);
    scene::demo(&mut w);
    println!("particles: {} (sand {}, water {}, wall {})", w.len(), w.count(Material::Sand), w.count(Material::Water), w.count(Material::Wall));
    let shots = [0, 30, 60, 120, 240, 480, 900];
    let mut frame = 0;
    for &target in &shots {
        while frame < target {
            w.step(DT);
            frame += 1;
        }
        let path = dir.join(format!("frame_{frame:04}.png"));
        write_png(&w, &path, 4);
        println!("frame {frame:4}: {}  sim {:.2} ms  {}", path.display(), w.stats.total_ms, diagnostics(&w));
    }
}

/// Spacing and overlap figures used to tune the solver.
fn diagnostics(w: &World) -> String {
    let n = w.len();
    let mut max_speed: f32 = 0.0;
    let mut ke = 0.0;
    for i in 0..n {
        let im = w.mat[i].props().inv_mass;
        if im > 0.0 {
            let s = w.vel[i].length();
            max_speed = max_speed.max(s);
            ke += 0.5 * s * s / im;
        }
    }
    // Nearest-neighbour distance per material, brute force over a sample.
    let mut stats = String::new();
    for m in [Material::Water, Material::Sand] {
        let idx: Vec<usize> = (0..n).filter(|&i| w.mat[i] == m).step_by(7).collect();
        if idx.is_empty() {
            continue;
        }
        let mut sum = 0.0;
        let mut overlapping = 0;
        for &i in &idx {
            let mut best = f32::MAX;
            for j in 0..n {
                if j != i {
                    best = best.min(w.pos[i].distance(w.pos[j]));
                }
            }
            sum += best;
            if best < 0.8 * DIAMETER {
                overlapping += 1;
            }
        }
        stats += &format!(
            " {}: nn {:.3} overlap {:.1}%",
            m.name(),
            sum / idx.len() as f32,
            100.0 * overlapping as f32 / idx.len() as f32
        );
    }
    let (rho_mean, rho_p99) = w.water_density_ratio();
    format!("vmax {max_speed:6.1}  KE {ke:10.0}  water rho/rho0 mean {rho_mean:.2} p99 {rho_p99:.2} {stats}")
}

pub fn write_png(w: &World, path: &Path, scale: usize) {
    let (iw, ih) = (w.width as usize * scale, w.height as usize * scale);
    let mut img = vec![0u8; iw * ih * 3];
    for px in img.chunks_exact_mut(3) {
        px.copy_from_slice(&[14, 16, 22]);
    }
    let s = scale as f32;
    for i in 0..w.len() {
        let c = scene::color(w.mat[i], w.tint[i], w.vel[i].length(), w.temp[i]);
        let rgb = c.map(|v| (v.clamp(0.0, 1.0) * 255.0) as u8);
        let x0 = ((w.pos[i].x - RADIUS) * s).round() as isize;
        let y0 = ((w.pos[i].y - RADIUS) * s).round() as isize;
        let size = (DIAMETER * s).round() as isize;
        for y in y0.max(0)..(y0 + size).min(ih as isize) {
            for x in x0.max(0)..(x0 + size).min(iw as isize) {
                let o = (y as usize * iw + x as usize) * 3;
                img[o..o + 3].copy_from_slice(&rgb);
            }
        }
    }
    // The air (GPU engine): steam white, vapours orange, smoke grey, fire and plasma glowing.
    let g = &w.gas;
    if g.active && g.len() > 0 {
        for y in 0..ih {
            for x in 0..iw {
                let (cx, cy) = ((x as f32 / s / crate::gas::CELL) as usize, (y as f32 / s / crate::gas::CELL) as usize);
                if cx >= g.nx || cy >= g.ny {
                    continue;
                }
                let k = cy * g.nx + cx;
                let (a, b, d) = (g.a[k], g.b[k], g.d[k]);
                let o = (y * iw + x) * 3;
                let mut c = [img[o] as f32, img[o + 1] as f32, img[o + 2] as f32];
                let mut over = |col: [f32; 3], amount: f32| {
                    let t = amount.clamp(0.0, 1.0) * 0.8;
                    for q in 0..3 {
                        c[q] += (col[q] - c[q]) * t;
                    }
                };
                over([140.0, 190.0, 255.0], d[0] * 0.3);
                over([240.0, 235.0, 255.0], d[1] * 0.2);
                over([215.0, 220.0, 225.0], d[2] * 0.5);
                over([60.0, 60.0, 64.0], a[1]);
                over([230.0, 235.0, 240.0], a[0]);
                over([255.0, 120.0, 30.0], b[1] + b[2]);
                over([255.0, 170.0, 40.0], a[2]);
                over([190.0, 120.0, 255.0], a[3]);
                img[o..o + 3].copy_from_slice(&c.map(|v| v as u8));
            }
        }
    }
    // The cracks (as cracks.rs draws them, flat): each path's core, its width per point.
    for p in crate::cracks::paths(w) {
        for k in 0..p.pts.len().saturating_sub(1) {
            let (a, b) = (p.pts[k] * s, p.pts[k + 1] * s);
            let r = ((p.width[k] * s) * 0.5).max(0.5);
            let steps = (a.distance(b) * 2.0).ceil().max(1.0) as usize;
            for q in 0..=steps {
                let c = a + (b - a) * (q as f32 / steps as f32);
                for y in (c.y - r).floor() as isize..=(c.y + r).ceil() as isize {
                    for x in (c.x - r).floor() as isize..=(c.x + r).ceil() as isize {
                        if x < 0 || y < 0 || x as usize >= iw || y as usize >= ih || ((x as f32 + 0.5 - c.x).powi(2) + (y as f32 + 0.5 - c.y).powi(2)) > r * r {
                            continue;
                        }
                        let o = (y as usize * iw + x as usize) * 3;
                        let t = 0.9 * p.strength;
                        for ch in 0..3 {
                            img[o + ch] = (img[o + ch] as f32 * (1.0 - t) + 15.0 * t) as u8;
                        }
                    }
                }
            }
        }
    }
    let file = BufWriter::new(File::create(path).unwrap());
    let mut enc = png::Encoder::new(file, iw as u32, ih as u32);
    enc.set_color(png::ColorType::Rgb);
    enc.set_depth(png::BitDepth::Eight);
    enc.write_header().unwrap().write_image_data(&img).unwrap();
}

/// `--wav <file> [seconds] [--scene workshop|foundry|demo] [--mic x,y]`: runs a scene headless
/// with the mic listening and writes what it hears to a 16-bit stereo WAV, and prints the
/// loudness in 50 ms steps (to see each sound's onset without listening).
pub fn record_wav(args: &[String]) {
    let k = args.iter().position(|a| a == "--wav").unwrap();
    let path = args.get(k + 1).cloned().unwrap_or_else(|| "sound.wav".to_owned());
    let seconds: f32 = args.get(k + 2).and_then(|s| s.parse().ok()).unwrap_or(6.0);
    let mut w = World::new(WORLD_W, WORLD_H);
    match args.iter().position(|a| a == "--scene").and_then(|k| args.get(k + 1)).map(String::as_str) {
        Some("foundry") => scene::foundry(&mut w),
        Some("demo") => scene::demo(&mut w),
        Some("pressure") => scene::pressure(&mut w),
        _ => scene::workshop(&mut w),
    }
    let mic = args
        .iter()
        .position(|a| a == "--mic")
        .and_then(|k| args.get(k + 1))
        .and_then(|s| {
            let v: Vec<f32> = s.split(',').filter_map(|x| x.trim().parse().ok()).collect();
            (v.len() == 2).then(|| glam::Vec2::new(v[0], v[1]))
        })
        .unwrap_or(glam::Vec2::new(160.0, 120.0));
    w.sound.mic = Some(mic);
    let mut synth = crate::audio::Synth::new();
    let rate = crate::audio::RATE;
    let mut samples: Vec<f32> = Vec::new();
    let (dt, frames) = (1.0 / 60.0, (seconds * 60.0) as usize);
    let mut strikes = 0;
    let mut kinds = std::collections::BTreeMap::new();
    let mut press_peak = 0.0f32;
    // `--ignite x,y`: light that spot after a second.
    let ignite = args
        .iter()
        .position(|a| a == "--ignite")
        .and_then(|k| args.get(k + 1))
        .and_then(|s| {
            let v: Vec<f32> = s.split(',').filter_map(|x| x.trim().parse().ok()).collect();
            (v.len() == 2).then(|| glam::Vec2::new(v[0], v[1]))
        });
    for f in 0..frames {
        if let (Some(p), 60) = (ignite, f) {
            for i in 0..w.len() {
                if w.pos[i].distance(p) < 4.0 {
                    w.temp[i] = 1200.0;
                }
            }
        }
        w.step(dt);
        let mut all = crate::sound::Heard::default();
        for h in w.sound.take_frames() {
            strikes += h.strikes.len();
            for a in &h.strikes {
                *kinds.entry(format!("{:?}", a.timbre)).or_insert(0usize) += 1;
            }
            all.strikes.extend(h.strikes);
            for p in &h.pressure {
                press_peak = press_peak.max(p[0].abs()).max(p[1].abs());
            }
            all.pressure.extend(h.pressure);
            for ear in 0..2 {
                for t in 0..crate::sound::TEXTURES {
                    all.texture[ear][t] = all.texture[ear][t].max(h.texture[ear][t]);
                }
            }
            all.enclosure = h.enclosure;
        }
        // `--air-only`: just the real air's pressure (no synthesized strikes or textures).
        if args.iter().any(|a| a == "--air-only") {
            all.strikes.clear();
            all.texture = Default::default();
        }
        synth.push(crate::audio::Control { heard: all, speed: 1.0, volume: 1.0, seconds: dt });
        let mut buf = vec![0.0f32; (rate / 60) * 2];
        synth.render(&mut buf);
        samples.extend(buf);
    }
    // Loudness per 50 ms (left + right peak).
    let step = rate / 20 * 2;
    let line: Vec<String> = samples.chunks(step).map(|c| format!("{:.2}", c.iter().fold(0.0f32, |a, b| a.max(b.abs())))).collect();
    println!("by kind: {kinds:?}; air pressure at the mic peaked at {press_peak:.0}");
    let clipped = samples.iter().filter(|s| s.abs() > 0.95).count();
    println!("{:.1}% of samples above 0.95", 100.0 * clipped as f32 / samples.len() as f32);
    println!("{strikes} strikes heard; peak per 50 ms:\n{}", line.join(" "));
    // WAV.
    let mut out = Vec::new();
    let data_len = (samples.len() * 2) as u32;
    out.extend(b"RIFF");
    out.extend((36 + data_len).to_le_bytes());
    out.extend(b"WAVEfmt ");
    out.extend(16u32.to_le_bytes());
    out.extend(1u16.to_le_bytes());
    out.extend(2u16.to_le_bytes());
    out.extend((rate as u32).to_le_bytes());
    out.extend((rate as u32 * 4).to_le_bytes());
    out.extend(4u16.to_le_bytes());
    out.extend(16u16.to_le_bytes());
    out.extend(b"data");
    out.extend(data_len.to_le_bytes());
    for s in samples {
        out.extend(((s.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes());
    }
    std::fs::write(&path, out).expect("write wav");
    println!("wrote {path}");
}
