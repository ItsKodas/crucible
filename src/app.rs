//! Window, input, rendering and the stats overlay.

use crate::render::{Renderer, Style};
use crate::scene::{self, WORLD_H, WORLD_W};
use crate::sim::{Material, World};
use macroquad::prelude::*;
use std::time::Instant;

type SimVec = ::glam::Vec2;

const DT: f32 = 1.0 / 60.0;

pub fn window_conf() -> Conf {
    Conf {
        window_title: "Particles".to_owned(),
        window_width: 1600,
        window_height: 900,
        window_resizable: true,
        high_dpi: false,
        ..Default::default()
    }
}

struct View {
    scale: f32,
    ox: f32,
    oy: f32,
}

impl View {
    fn fit(w: &World) -> Self {
        let scale = (screen_width() / w.width).min(screen_height() / w.height);
        Self {
            scale,
            ox: (screen_width() - w.width * scale) * 0.5,
            oy: (screen_height() - w.height * scale) * 0.5,
        }
    }
    fn to_world(&self, x: f32, y: f32) -> SimVec {
        SimVec::new((x - self.ox) / self.scale, (y - self.oy) / self.scale)
    }
}

/// Exponential moving average for readable numbers.
struct Smooth(f32);
impl Smooth {
    fn add(&mut self, v: f32) -> f32 {
        self.0 += (v - self.0) * 0.1;
        self.0
    }
}

/// What the left mouse button does.
#[derive(Clone, Copy)]
enum Tool {
    Paint(Material),
    Heat,
    Cool,
}

impl Tool {
    fn name(self) -> &'static str {
        match self {
            Tool::Paint(m) => m.name(),
            Tool::Heat => "Heat",
            Tool::Cool => "Freeze",
        }
    }
}

pub async fn run() {
    let mut world = World::new(WORLD_W, WORLD_H);
    scene::demo(&mut world);

    let mut tool = Tool::Paint(Material::Sand);
    let mut brush: f32 = 6.0;
    let mut paused = false;
    let mut accumulator = 0.0;
    let mut last_mouse: Option<SimVec> = None;

    let (mut sim_ms, mut render_ms, mut frame_ms) = (Smooth(0.0), Smooth(0.0), Smooth(16.0));
    let mut last_stats = world.stats;
    let mut renderer = Renderer::new();

    // `--shot <file.png> [frames]`: run the demo headlessly-ish for a fixed number of frames
    // (one simulation step per frame), save a screenshot and exit. Used to check rendering.
    let args: Vec<String> = std::env::args().collect();
    let shot: Option<(String, u32)> = args.iter().position(|a| a == "--shot").map(|k| {
        let path = args.get(k + 1).cloned().unwrap_or_else(|| "shot.png".to_owned());
        let frames = args.get(k + 2).and_then(|s| s.parse().ok()).unwrap_or(240);
        (path, frames)
    });
    if args.iter().any(|a| a == "--stress") {
        renderer.style = Style::Stress;
    }
    if args.iter().any(|a| a == "--squares") {
        renderer.style = Style::Squares;
    }
    if let Some(k) = args.iter().position(|a| a == "--scene") {
        match args.get(k + 1).map(String::as_str) {
            Some("smash") => scene::ice_smash(&mut world),
            Some("steam") => scene::steam_ramp(&mut world),
            Some("beam") => scene::ice_beam(&mut world),
            Some("snow") => scene::ice_on_snow(&mut world),
            Some("stone") => scene::stone(&mut world),
            Some("glass") => scene::glass(&mut world),
            _ => {}
        }
    }
    let mut shot_frame = 0u32;

    loop {
        let frame_dt = get_frame_time();
        let view = View::fit(&world);

        // --- Input -------------------------------------------------------------------
        // 1-9 paint each material in turn; H heats, F freezes (cools).
        let number_keys = [
            KeyCode::Key1, KeyCode::Key2, KeyCode::Key3, KeyCode::Key4, KeyCode::Key5,
            KeyCode::Key6, KeyCode::Key7, KeyCode::Key8, KeyCode::Key9,
        ];
        for (k, key) in number_keys.iter().enumerate() {
            if is_key_pressed(*key) {
                tool = Tool::Paint(Material::ALL[k]);
            }
        }
        if is_key_pressed(KeyCode::H) {
            tool = Tool::Heat;
        }
        if is_key_pressed(KeyCode::F) {
            tool = Tool::Cool;
        }
        if is_key_pressed(KeyCode::Space) {
            paused = !paused;
        }
        if is_key_pressed(KeyCode::R) {
            scene::demo(&mut world);
        }
        if is_key_pressed(KeyCode::C) {
            world.clear();
        }
        if is_key_pressed(KeyCode::Up) {
            world.params.substeps = (world.params.substeps + 1).min(32);
        }
        if is_key_pressed(KeyCode::Down) {
            world.params.substeps = world.params.substeps.saturating_sub(1).max(1);
        }
        let wheel = mouse_wheel().1;
        if wheel != 0.0 {
            brush = (brush * if wheel > 0.0 { 1.15 } else { 1.0 / 1.15 }).clamp(1.0, 60.0);
        }

        let (mx, my) = mouse_position();
        let mouse = view.to_world(mx, my);
        let shift = is_key_down(KeyCode::LeftShift) || is_key_down(KeyCode::RightShift);
        let pushing = is_mouse_button_down(MouseButton::Middle)
            || (shift && is_mouse_button_down(MouseButton::Left));
        if pushing {
            if let Some(prev) = last_mouse {
                // Fling particles with the mouse's velocity.
                let dv = ((mouse - prev) / frame_dt.max(1e-3)).clamp_length_max(400.0);
                world.push_circle(mouse, brush, dv * 0.8);
            }
        } else if is_mouse_button_down(MouseButton::Left) {
            match tool {
                Tool::Paint(m) => {
                    world.spawn_circle(mouse, brush, m);
                }
                Tool::Heat => world.heat_circle(mouse, brush, 900.0 * frame_dt),
                Tool::Cool => world.heat_circle(mouse, brush, -300.0 * frame_dt),
            }
        }
        if is_mouse_button_down(MouseButton::Right) {
            world.erase_circle(mouse, brush);
        }
        last_mouse = Some(mouse);

        // --- Simulation: fixed 60 Hz steps ----------------------------------------------
        // If a step costs more than a frame, run one step per frame (slow motion) rather than
        // falling further and further behind.
        let step_once = paused && is_key_pressed(KeyCode::Period);
        if step_once {
            world.step(DT);
            last_stats = world.stats;
        } else if shot.is_some() {
            world.step(DT);
            last_stats = world.stats;
        } else if !paused {
            accumulator = (accumulator + frame_dt).min(DT * 2.0);
            let budget = Instant::now();
            while accumulator >= DT {
                let t = Instant::now();
                world.step(DT);
                sim_ms.add(t.elapsed().as_secs_f32() * 1000.0);
                last_stats = world.stats;
                accumulator -= DT;
                if budget.elapsed().as_secs_f32() > DT * 0.75 {
                    accumulator = 0.0;
                    break;
                }
            }
        }

        // --- Render ------------------------------------------------------------------
        if is_key_pressed(KeyCode::V) {
            renderer.style = match renderer.style {
                Style::Smooth => Style::Squares,
                _ => Style::Smooth,
            };
        }
        if is_key_pressed(KeyCode::S) {
            renderer.style = if renderer.style == Style::Stress { Style::Smooth } else { Style::Stress };
        }
        if is_key_pressed(KeyCode::T) {
            renderer.style = if renderer.style == Style::Heat { Style::Smooth } else { Style::Heat };
        }
        let t_render = Instant::now();
        clear_background(Color::from_rgba(8, 9, 13, 255));
        draw_rectangle(view.ox, view.oy, world.width * view.scale, world.height * view.scale, Color::from_rgba(14, 16, 22, 255));
        renderer.draw(&world, view.ox, view.oy, view.scale);
        if shot.is_none() {
            draw_circle_lines(mx, my, brush * view.scale, 1.0, Color::new(1.0, 1.0, 1.0, 0.35));
        }
        render_ms.add(t_render.elapsed().as_secs_f32() * 1000.0);

        // --- Screenshot mode: run N frames, save the screen, quit -----------------------
        if let Some((path, frames)) = &shot {
            shot_frame += 1;
            if shot_frame >= *frames {
                get_screen_data().export_png(path);
                return;
            }
        }

        // --- Overlay -----------------------------------------------------------------
        let s = last_stats;
        let (bodies, bonds) = world.ice_stats();
        let probe = (0..world.len())
            .min_by(|&a, &b| world.pos[a].distance_squared(mouse).total_cmp(&world.pos[b].distance_squared(mouse)))
            .filter(|&i| world.pos[i].distance(mouse) < 2.0)
            .map(|i| format!("   under cursor: {} {:.0} C", world.mat[i].name(), world.temp[i]))
            .unwrap_or_default();
        let lines = [
            format!(
                "FPS {:>3}   frame {:5.1} ms   sim {:5.2} ms   draw {:5.2} ms",
                get_fps(),
                frame_ms.add(frame_dt * 1000.0),
                sim_ms.0,
                render_ms.0
            ),
            format!(
                "  sim breakdown: grid {:.2}  neighbours {:.2}  density {:.2}  solve {:.2}  velocity {:.2}  heat {:.2}",
                s.grid_ms, s.neighbors_ms, s.density_ms, s.solve_ms, s.integrate_ms, s.heat_ms
            ),
            format!(
                "Particles {}  (sand {}, water {}, ice {}, steam {}, lava {}, stone {}, glass {}, molten glass {})  solid pieces {} / {} bonds{}",
                world.len(),
                world.count(Material::Sand),
                world.count(Material::Water),
                world.count(Material::Ice),
                world.count(Material::Steam),
                world.count(Material::Lava),
                world.count(Material::Stone),
                world.count(Material::Glass),
                world.count(Material::MoltenGlass),
                bodies,
                bonds,
                probe
            ),
            format!(
                "Tool: {}   brush [wheel]: {:.0}   substeps [Up/Down]: {}{}",
                tool.name(),
                brush,
                world.params.substeps,
                if paused { "   PAUSED ('.' to step)" } else { "" }
            ),
            "1 sand  2 water  3 wall  4 ice  5 steam  6 lava  7 stone  8 glass  9 molten glass  H heat  F freeze".to_owned(),
            "LMB use tool   RMB erase   Shift+LMB / MMB fling   Space pause   R reset   C clear   V look   T heat   S stress".to_owned(),
        ];
        draw_rectangle(8.0, 8.0, 1060.0, 22.0 * lines.len() as f32 + 10.0, Color::new(0.0, 0.0, 0.0, 0.55));
        for (k, line) in lines.iter().enumerate() {
            draw_text(line, 16.0, 30.0 + 22.0 * k as f32, 20.0, Color::new(0.9, 0.92, 0.95, 1.0));
        }

        next_frame().await;
    }
}
