//! Window, input, the sidebar UI, rendering and the stats overlay.

use crate::render::{Renderer, Style};
use crate::scene::{self, WORLD_H, WORLD_W};
use crate::sim::{Material, World};
use crate::ui::{self, Ui};
use macroquad::prelude::*;
use std::time::Instant;

type SimVec = ::glam::Vec2;

const DT: f32 = 1.0 / 60.0;

/// Width of the sidebar on the left, in pixels. The world view fills the rest.
const SIDEBAR: f32 = 230.0;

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
    /// Fit the world into the window right of `left` pixels.
    fn fit(w: &World, left: f32) -> Self {
        let avail = (screen_width() - left).max(1.0);
        let scale = (avail / w.width).min(screen_height() / w.height);
        Self {
            scale,
            ox: left + (avail - w.width * scale) * 0.5,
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
#[derive(Clone, Copy, PartialEq)]
enum Tool {
    Paint(Material),
    Heat,
    Cool,
    Erase,
    Fling,
}

/// A starting scene: its button label and how to build it.
type Scene = (&'static str, fn(&mut World));
const SCENES: [Scene; 8] = [
    ("Demo", scene::demo),
    ("Empty", World::clear),
    ("Ice smash", scene::ice_smash),
    ("Ice on snow", scene::ice_on_snow),
    ("Ice beam", scene::ice_beam),
    ("Steam", scene::steam_ramp),
    ("Stone", scene::stone),
    ("Glass", scene::glass),
];

/// Everything the sidebar can change.
struct Controls {
    tool: Tool,
    brush: f32,
    paused: bool,
    /// Index into `SCENES`; R and Reset rebuild it.
    scene: usize,
    debug: bool,
}

/// What the sidebar asked for this frame, beyond changing `Controls`.
#[derive(Default)]
struct Actions {
    step: bool,
    load_scene: Option<usize>,
}

fn material_color(m: Material) -> Color {
    let [r, g, b] = crate::scene::color(m, 0.5, 0.0, m.spawn_temp());
    Color::new(r, g, b, 1.0)
}

/// Draw and handle the sidebar. `info` lines go at the bottom.
fn sidebar(ui: &mut Ui, c: &mut Controls, style: &mut Style, substeps: &mut u32, info: &[String]) -> Actions {
    let mut act = Actions::default();
    draw_rectangle(0.0, 0.0, SIDEBAR, screen_height(), ui::PANEL);
    draw_line(SIDEBAR, 0.0, SIDEBAR, screen_height(), 1.0, Color::new(0.0, 0.0, 0.0, 0.6));
    let (x, w) = (12.0, SIDEBAR - 24.0);
    let (row, gap) = (26.0, 3.0);
    let half = (w - gap) * 0.5;
    let mut y = 30.0;
    draw_text("Particles", x, y, 26.0, ui::TEXT);
    y += 20.0;

    // Materials.
    ui.heading(x, y + 12.0, "MATERIALS");
    y += 20.0;
    for (k, &m) in Material::ALL.iter().enumerate() {
        let key = format!("{}", k + 1);
        if ui.swatch_row(Rect::new(x, y, w, row), material_color(m), m.name(), &key, c.tool == Tool::Paint(m)) {
            c.tool = Tool::Paint(m);
        }
        y += row + gap;
    }

    // Tools.
    y += 8.0;
    ui.heading(x, y + 12.0, "TOOLS");
    y += 20.0;
    let tools = [(Tool::Heat, "Heat  H"), (Tool::Cool, "Freeze  F"), (Tool::Erase, "Erase  E"), (Tool::Fling, "Fling  G")];
    for (k, (t, label)) in tools.iter().enumerate() {
        let r = Rect::new(x + (k % 2) as f32 * (half + gap), y + (k / 2) as f32 * (row + gap), half, row);
        if ui.button(r, label, c.tool == *t) {
            c.tool = *t;
        }
    }
    y += 2.0 * (row + gap);

    // Brush size.
    y += 8.0;
    ui.heading(x, y + 12.0, &format!("BRUSH  {:.0}", c.brush));
    y += 20.0;
    ui.slider_log(1, Rect::new(x + 6.0, y, w - 12.0, 20.0), &mut c.brush, 1.0, 60.0);
    y += 26.0;

    // Simulation.
    y += 4.0;
    ui.heading(x, y + 12.0, "SIMULATION");
    y += 20.0;
    if ui.button(Rect::new(x, y, half, row), if c.paused { "Play  Space" } else { "Pause  Space" }, c.paused) {
        c.paused = !c.paused;
    }
    if ui.button(Rect::new(x + half + gap, y, half, row), "Step  .", false) {
        c.paused = true;
        act.step = true;
    }
    y += row + gap;
    if ui.button(Rect::new(x, y, half, row), "Reset  R", false) {
        act.load_scene = Some(c.scene);
    }
    if ui.button(Rect::new(x + half + gap, y, half, row), "Clear  C", false) {
        act.load_scene = Some(1);
    }
    y += row + gap;
    let small = row;
    if ui.button(Rect::new(x, y, small, row), "-", false) {
        *substeps = substeps.saturating_sub(1).max(1);
    }
    let q = format!("quality {}", substeps);
    let m = measure_text(&q, None, 16, 1.0);
    draw_text(&q, x + (w - m.width) * 0.5, y + (row + m.offset_y) * 0.5 - 1.0, 16.0, ui::TEXT);
    if ui.button(Rect::new(x + w - small, y, small, row), "+", false) {
        *substeps = (*substeps + 1).min(32);
    }
    y += row + gap;

    // View.
    y += 8.0;
    ui.heading(x, y + 12.0, "VIEW");
    y += 20.0;
    let quarter = (w - 3.0 * gap) / 4.0;
    for (k, (s, label)) in [(Style::Smooth, "Look"), (Style::Squares, "Grid"), (Style::Heat, "Heat"), (Style::Stress, "Stress")]
        .iter()
        .enumerate()
    {
        if ui.button(Rect::new(x + k as f32 * (quarter + gap), y, quarter, row), label, *style == *s) {
            *style = *s;
        }
    }
    y += row + gap;

    // Scenes.
    y += 8.0;
    ui.heading(x, y + 12.0, "SCENES");
    y += 20.0;
    for (k, (name, _)) in SCENES.iter().enumerate() {
        let r = Rect::new(x + (k % 2) as f32 * (half + gap), y + (k / 2) as f32 * (row + gap), half, row);
        if ui.button(r, name, c.scene == k && k != 1) {
            act.load_scene = Some(k);
        }
    }
    y += (SCENES.len() as f32 / 2.0).ceil() * (row + gap);

    // Readout, pinned to the bottom (or just below the scenes on a short window).
    let lines = info.len() as f32;
    let first = (screen_height() - 12.0 - 18.0 * (lines - 1.0)).max(y + 48.0);
    if ui.button(Rect::new(x, first - 40.0, w, 22.0), if c.debug { "Hide stats  F3" } else { "Show stats  F3" }, c.debug) {
        c.debug = !c.debug;
    }
    for (k, line) in info.iter().enumerate() {
        draw_text(line, x, first + 18.0 * k as f32, 16.0, ui::MUTED);
    }
    act
}

pub async fn run() {
    let mut world = World::new(WORLD_W, WORLD_H);
    scene::demo(&mut world);

    let mut c = Controls { tool: Tool::Paint(Material::Sand), brush: 6.0, paused: false, scene: 0, debug: false };
    let mut ui = Ui::new();
    let mut accumulator = 0.0;
    let mut last_mouse: Option<SimVec> = None;
    // A left-button stroke belongs to whatever it started on: the sidebar or the world.
    let mut stroke_in_world = false;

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
        let name = match args.get(k + 1).map(String::as_str) {
            Some("smash") => "Ice smash",
            Some("snow") => "Ice on snow",
            Some("beam") => "Ice beam",
            Some("steam") => "Steam",
            Some("stone") => "Stone",
            Some("glass") => "Glass",
            _ => "Demo",
        };
        c.scene = SCENES.iter().position(|s| s.0 == name).unwrap_or(0);
        (SCENES[c.scene].1)(&mut world);
    }
    // `--no-ui` hides the sidebar (for screenshots of the world alone).
    let show_ui = !args.iter().any(|a| a == "--no-ui");
    let left = if show_ui { SIDEBAR } else { 0.0 };
    let mut shot_frame = 0u32;

    loop {
        let frame_dt = get_frame_time();
        let view = View::fit(&world, left);
        ui.begin();

        // --- Keys ----------------------------------------------------------------------
        let number_keys = [
            KeyCode::Key1, KeyCode::Key2, KeyCode::Key3, KeyCode::Key4, KeyCode::Key5,
            KeyCode::Key6, KeyCode::Key7, KeyCode::Key8, KeyCode::Key9,
        ];
        for (k, key) in number_keys.iter().enumerate() {
            if is_key_pressed(*key) {
                c.tool = Tool::Paint(Material::ALL[k]);
            }
        }
        for (key, tool) in [(KeyCode::H, Tool::Heat), (KeyCode::F, Tool::Cool), (KeyCode::E, Tool::Erase), (KeyCode::G, Tool::Fling)] {
            if is_key_pressed(key) {
                c.tool = tool;
            }
        }
        if is_key_pressed(KeyCode::Space) {
            c.paused = !c.paused;
        }
        let mut load_scene = None;
        if is_key_pressed(KeyCode::R) {
            load_scene = Some(c.scene);
        }
        if is_key_pressed(KeyCode::C) {
            load_scene = Some(1);
        }
        if is_key_pressed(KeyCode::Up) {
            world.params.substeps = (world.params.substeps + 1).min(32);
        }
        if is_key_pressed(KeyCode::Down) {
            world.params.substeps = world.params.substeps.saturating_sub(1).max(1);
        }
        if is_key_pressed(KeyCode::V) {
            renderer.style = if renderer.style == Style::Squares { Style::Smooth } else { Style::Squares };
        }
        if is_key_pressed(KeyCode::S) {
            renderer.style = if renderer.style == Style::Stress { Style::Smooth } else { Style::Stress };
        }
        if is_key_pressed(KeyCode::T) {
            renderer.style = if renderer.style == Style::Heat { Style::Smooth } else { Style::Heat };
        }
        if is_key_pressed(KeyCode::F3) {
            c.debug = !c.debug;
        }
        let mut step_once = c.paused && is_key_pressed(KeyCode::Period);

        // --- Mouse in the world -------------------------------------------------------------
        let (mx, my) = (ui.mx, ui.my);
        let over_ui = show_ui && mx < SIDEBAR;
        if is_mouse_button_pressed(MouseButton::Left) {
            stroke_in_world = !over_ui;
        }
        let wheel = mouse_wheel().1;
        if wheel != 0.0 && !over_ui {
            c.brush = (c.brush * if wheel > 0.0 { 1.15 } else { 1.0 / 1.15 }).clamp(1.0, 60.0);
        }
        let mouse = view.to_world(mx, my);
        let left_down = is_mouse_button_down(MouseButton::Left) && stroke_in_world;
        let shift = is_key_down(KeyCode::LeftShift) || is_key_down(KeyCode::RightShift);
        let flinging = (is_mouse_button_down(MouseButton::Middle) && !over_ui)
            || (left_down && (shift || c.tool == Tool::Fling));
        if flinging {
            if let Some(prev) = last_mouse {
                // Fling particles with the mouse's velocity.
                let dv = ((mouse - prev) / frame_dt.max(1e-3)).clamp_length_max(400.0);
                world.push_circle(mouse, c.brush, dv * 0.8);
            }
        } else if left_down {
            match c.tool {
                Tool::Paint(m) => {
                    world.spawn_circle(mouse, c.brush, m);
                }
                Tool::Heat => world.heat_circle(mouse, c.brush, 900.0 * frame_dt),
                Tool::Cool => world.heat_circle(mouse, c.brush, -300.0 * frame_dt),
                Tool::Erase => world.erase_circle(mouse, c.brush),
                Tool::Fling => {}
            }
        }
        if is_mouse_button_down(MouseButton::Right) && !over_ui {
            world.erase_circle(mouse, c.brush);
        }
        last_mouse = Some(mouse);

        // --- Draw the world -------------------------------------------------------------
        let t_render = Instant::now();
        clear_background(ui::BG);
        draw_rectangle(view.ox, view.oy, world.width * view.scale, world.height * view.scale, Color::from_rgba(14, 16, 22, 255));
        renderer.draw(&world, view.ox, view.oy, view.scale);
        if shot.is_none() && !over_ui {
            draw_circle_lines(mx, my, c.brush * view.scale, 1.0, Color::new(1.0, 1.0, 1.0, 0.35));
        }
        render_ms.add(t_render.elapsed().as_secs_f32() * 1000.0);

        // --- Sidebar ----------------------------------------------------------------------
        let probe = (0..world.len())
            .filter(|_| !over_ui)
            .min_by(|&a, &b| world.pos[a].distance_squared(mouse).total_cmp(&world.pos[b].distance_squared(mouse)))
            .filter(|&i| world.pos[i].distance(mouse) < 2.0)
            .map(|i| format!("{} {:.0} C", world.mat[i].name(), world.temp[i]))
            .unwrap_or_default();
        let info = [
            format!("{} fps   {} particles", get_fps(), world.len()),
            if probe.is_empty() { "point at something".to_owned() } else { probe },
        ];
        if show_ui {
            let act = sidebar(&mut ui, &mut c, &mut renderer.style, &mut world.params.substeps, &info);
            step_once |= act.step;
            if act.load_scene.is_some() {
                load_scene = act.load_scene;
            }
        }
        if let Some(k) = load_scene {
            if k != 1 {
                c.scene = k;
            }
            (SCENES[k].1)(&mut world);
        }

        // --- Debug stats over the world (F3) ------------------------------------------------
        let s = last_stats;
        if c.debug {
            let (bodies, bonds) = world.ice_stats();
            let lines = [
                format!(
                    "frame {:5.1} ms   sim {:5.2} ms   draw {:5.2} ms",
                    frame_ms.add(frame_dt * 1000.0),
                    sim_ms.0,
                    render_ms.0
                ),
                format!(
                    "sim: grid {:.2}  neighbours {:.2}  density {:.2}  solve {:.2}  velocity {:.2}  heat {:.2}",
                    s.grid_ms, s.neighbors_ms, s.density_ms, s.solve_ms, s.integrate_ms, s.heat_ms
                ),
                format!(
                    "sand {}  water {}  ice {}  steam {}  lava {}  stone {}  glass {}  molten glass {}   solid pieces {} / {} bonds",
                    world.count(Material::Sand),
                    world.count(Material::Water),
                    world.count(Material::Ice),
                    world.count(Material::Steam),
                    world.count(Material::Lava),
                    world.count(Material::Stone),
                    world.count(Material::Glass),
                    world.count(Material::MoltenGlass),
                    bodies,
                    bonds
                ),
            ];
            let x0 = view.ox + 8.0;
            draw_rectangle(x0, view.oy + 8.0, 900.0, 22.0 * lines.len() as f32 + 10.0, Color::new(0.0, 0.0, 0.0, 0.55));
            for (k, line) in lines.iter().enumerate() {
                draw_text(line, x0 + 8.0, view.oy + 30.0 + 22.0 * k as f32, 20.0, ui::TEXT);
            }
        } else {
            frame_ms.add(frame_dt * 1000.0);
        }
        if c.paused && shot.is_none() {
            let t = "PAUSED";
            let m = measure_text(t, None, 22, 1.0);
            draw_text(t, view.ox + world.width * view.scale - m.width - 14.0, view.oy + 28.0, 22.0, ui::ACCENT);
        }

        // --- Simulation: fixed 60 Hz steps ----------------------------------------------
        // If a step costs more than a frame, run one step per frame (slow motion) rather than
        // falling further and further behind.
        if step_once || shot.is_some() {
            world.step(DT);
            last_stats = world.stats;
        } else if !c.paused {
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

        // --- Screenshot mode: run N frames, save the screen, quit -----------------------
        if let Some((path, frames)) = &shot {
            shot_frame += 1;
            if shot_frame >= *frames {
                get_screen_data().export_png(path);
                return;
            }
        }

        next_frame().await;
    }
}
