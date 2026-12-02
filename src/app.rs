//! Window, input, the sidebar UI, rendering and the stats overlay.

use crate::brush::{Area, Shape};
use crate::history::History;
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

/// What a mouse button does. Each button (left, right, middle) has its own tool.
#[derive(Clone, Copy, PartialEq)]
enum Tool {
    Paint(Material),
    Heat,
    Cool,
    Erase,
    Fling,
    Drag,
    /// Blow air along the stroke (see air.rs).
    Wind,
    /// A burst of air outward from the cursor, on each click.
    Blast,
}

/// A Shift (straight line) or Ctrl (rectangle) stroke.
#[derive(Clone, Copy)]
enum StrokeKind {
    Line,
    Rect,
}

/// Apply a tool once over a whole line or rectangle (when a Shift or Ctrl stroke ends).
fn apply_once(world: &mut World, tool: Tool, area: &Area) {
    match tool {
        Tool::Paint(m) => {
            world.spawn_in(area, m);
        }
        // A one-off dose, about a third of a second of brushing.
        Tool::Heat => world.heat_in(area, 300.0),
        Tool::Cool => world.heat_in(area, -100.0),
        Tool::Erase => world.erase_in(area),
        Tool::Fling | Tool::Drag | Tool::Wind | Tool::Blast => {}
    }
}

/// Draw an area's outline on screen.
fn draw_outline(area: &Area, view: &View, color: Color) {
    let pts: Vec<Vec2> = area.outline().iter().map(|p| vec2(view.ox + p.x * view.scale, view.oy + p.y * view.scale)).collect();
    for k in 0..pts.len() {
        let (a, b) = (pts[k], pts[(k + 1) % pts.len()]);
        draw_line(a.x, a.y, b.x, b.y, 1.0, color);
    }
}

/// A starting scene: its button label and how to build it.
type Scene = (&'static str, fn(&mut World));
const SCENES: [Scene; 13] = [
    ("Demo", scene::demo),
    ("Empty", World::clear),
    ("Smash", scene::ice_smash),
    ("On snow", scene::ice_on_snow),
    ("Ice beam", scene::ice_beam),
    ("Steam", scene::steam_ramp),
    ("Stone", scene::stone),
    ("Glass", scene::glass),
    ("Erosion", scene::erosion),
    ("Fire", scene::fire),
    ("Wood", scene::wood),
    ("Wind", scene::wind),
    ("Pressure", scene::pressure),
];

/// Everything the sidebar can change.
struct Controls {
    /// The tool on each mouse button: left, right, middle (see `ui::SLOT_BUTTONS`).
    tools: [Tool; 3],
    brush: f32,
    shape: Shape,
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
    undo: bool,
    redo: bool,
}

fn tool_name(t: Tool) -> &'static str {
    match t {
        Tool::Paint(m) => m.name(),
        Tool::Heat => "Heat",
        Tool::Cool => "Freeze",
        Tool::Erase => "Erase",
        Tool::Fling => "Fling",
        Tool::Drag => "Drag",
        Tool::Wind => "Wind",
        Tool::Blast => "Blast",
    }
}

fn material_color(m: Material) -> Color {
    let [r, g, b] = crate::scene::color(m, 0.5, 0.0, m.spawn_temp());
    Color::new(r, g, b, 1.0)
}

/// Draw and handle the sidebar. `info` lines go at the bottom.
fn sidebar(ui: &mut Ui, c: &mut Controls, style: &mut Style, substeps: &mut u32, history: &History, info: &[String]) -> Actions {
    let mut act = Actions::default();
    draw_rectangle(0.0, 0.0, SIDEBAR, screen_height(), ui::PANEL);
    draw_line(SIDEBAR, 0.0, SIDEBAR, screen_height(), 1.0, Color::new(0.0, 0.0, 0.0, 0.6));
    let (x, w) = (12.0, SIDEBAR - 24.0);
    let (row, gap) = (24.0, 3.0);
    let half = (w - gap) * 0.5;
    // (The window title already says Particles; the top line shows what each button does.)
    let mut y = 10.0;

    // Which tool is on which button, in the buttons' colours.
    let mut lx = x;
    for (k, label) in ["L", "R", "M"].iter().enumerate() {
        let text = format!("{} {}", label, tool_name(c.tools[k]));
        draw_text(&text, lx, y + 12.0, 18.0, ui::SLOT_COLORS[k]);
        lx += measure_text(&text, None, 18, 1.0).width + 12.0;
    }
    y += 22.0;

    // Materials.
    ui.heading(x, y + 12.0, "MATERIALS");
    y += 20.0;
    // Two columns; keys 1-9 pick the first nine.
    for (k, &m) in Material::ALL.iter().enumerate() {
        let r = Rect::new(x + (k % 2) as f32 * (half + gap), y + (k / 2) as f32 * (row + gap), half, row);
        let marks = c.tools.map(|t| t == Tool::Paint(m));
        let label = if m == Material::MoltenGlass { "Hot glass" } else { m.name() };
        if let Some(slot) = ui.swatch_cell(r, material_color(m), label, marks) {
            c.tools[slot] = Tool::Paint(m);
        }
    }
    y += (Material::ALL.len() as f32 / 2.0).ceil() * (row + gap);

    // Tools.
    y += 8.0;
    ui.heading(x, y + 12.0, "TOOLS   H F E G D W B");
    y += 20.0;
    let third = (w - 2.0 * gap) / 3.0;
    let tools = [
        (Tool::Heat, "Heat"),
        (Tool::Cool, "Freeze"),
        (Tool::Erase, "Erase"),
        (Tool::Fling, "Fling"),
        (Tool::Drag, "Drag"),
        (Tool::Wind, "Wind"),
        (Tool::Blast, "Blast"),
    ];
    for (k, (t, label)) in tools.iter().enumerate() {
        let r = Rect::new(x + (k % 3) as f32 * (third + gap), y + (k / 3) as f32 * (row + gap), third, row);
        if let Some(slot) = ui.tool_button(r, label, c.tools.map(|x| x == *t)) {
            c.tools[slot] = *t;
        }
    }
    y += (tools.len() as f32 / 3.0).ceil() * (row + gap);

    // Brush size.
    y += 8.0;
    ui.heading(x, y + 12.0, &format!("BRUSH  {:.0}      Tab: shape", c.brush));
    y += 20.0;
    for (k, s) in Shape::ALL.iter().enumerate() {
        if ui.button(Rect::new(x + k as f32 * (third + gap), y, third, row), s.name(), c.shape == *s) {
            c.shape = *s;
        }
    }
    y += row + gap + 4.0;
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
    let (undo, redo) = (history.can_undo(), history.can_redo());
    if ui.button_if(Rect::new(x, y, half, row), "Undo  Ctrl+Z", undo) {
        act.undo = true;
    }
    if ui.button_if(Rect::new(x + half + gap, y, half, row), "Redo  Ctrl+Y", redo) {
        act.redo = true;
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
    let fifth = (w - 4.0 * gap) / 5.0;
    for (k, (s, label)) in [(Style::Smooth, "Look"), (Style::Squares, "Grid"), (Style::Heat, "Heat"), (Style::Stress, "Stress"), (Style::Air, "Air")]
        .iter()
        .enumerate()
    {
        if ui.button(Rect::new(x + k as f32 * (fifth + gap), y, fifth, row), label, *style == *s) {
            *style = *s;
        }
    }
    y += row + gap;

    // Scenes.
    y += 8.0;
    ui.heading(x, y + 12.0, "SCENES");
    y += 20.0;
    for (k, (name, _)) in SCENES.iter().enumerate() {
        let r = Rect::new(x + (k % 3) as f32 * (third + gap), y + (k / 3) as f32 * (row + gap), third, row);
        if ui.button(r, name, c.scene == k && k != 1) {
            act.load_scene = Some(k);
        }
    }
    y += (SCENES.len() as f32 / 3.0).ceil() * (row + gap);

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

    let mut c = Controls { tools: [Tool::Paint(Material::Sand), Tool::Erase, Tool::Fling], brush: 6.0, shape: Shape::Circle, paused: false, scene: 0, debug: false };
    // A Shift (line) or Ctrl (rectangle) stroke in progress: where it started, and which
    // button (slot) drew it.
    let mut shaped: Option<(StrokeKind, SimVec, usize)> = None;
    let mut ui = Ui::new();
    let mut history = History::new();
    let mut accumulator = 0.0;
    let mut last_mouse: Option<SimVec> = None;
    // Which way the wind tool is blowing (it keeps blowing while held still).
    let mut wind_dir = SimVec::ZERO;
    // A left-button stroke belongs to whatever it started on: the sidebar or the world.
    let mut in_world = [false; 3];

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
    if args.iter().any(|a| a == "--air") {
        renderer.style = Style::Air;
    }
    if let Some(k) = args.iter().position(|a| a == "--scene") {
        let name = match args.get(k + 1).map(String::as_str) {
            Some("smash") => "Smash",
            Some("snow") => "On snow",
            Some("beam") => "Ice beam",
            Some("steam") => "Steam",
            Some("stone") => "Stone",
            Some("glass") => "Glass",
            Some("erosion") => "Erosion",
            Some("fire") => "Fire",
            Some("wood") => "Wood",
            Some("wind") => "Wind",
            Some("pressure") => "Pressure",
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
        // Ctrl+Z undoes, Ctrl+Y or Ctrl+Shift+Z redoes. While Ctrl is held the one-letter
        // shortcuts below are off (so Ctrl+C doesn't clear the world).
        let ctrl = is_key_down(KeyCode::LeftControl) || is_key_down(KeyCode::RightControl);
        let shift_held = is_key_down(KeyCode::LeftShift) || is_key_down(KeyCode::RightShift);
        let mut undo = ctrl && !shift_held && is_key_pressed(KeyCode::Z);
        let mut redo = ctrl && (is_key_pressed(KeyCode::Y) || (shift_held && is_key_pressed(KeyCode::Z)));
        let hit = |k: KeyCode| !ctrl && is_key_pressed(k);
        let number_keys = [
            KeyCode::Key1, KeyCode::Key2, KeyCode::Key3, KeyCode::Key4, KeyCode::Key5,
            KeyCode::Key6, KeyCode::Key7, KeyCode::Key8, KeyCode::Key9,
        ];
        for (k, key) in number_keys.iter().enumerate() {
            if hit(*key) {
                c.tools[0] = Tool::Paint(Material::ALL[k]);
            }
        }
        if hit(KeyCode::Tab) {
            c.shape = c.shape.next();
        }
        for (key, tool) in [(KeyCode::H, Tool::Heat), (KeyCode::F, Tool::Cool), (KeyCode::E, Tool::Erase), (KeyCode::G, Tool::Fling), (KeyCode::D, Tool::Drag), (KeyCode::W, Tool::Wind), (KeyCode::B, Tool::Blast)] {
            if hit(key) {
                c.tools[0] = tool;
            }
        }
        if hit(KeyCode::Space) {
            c.paused = !c.paused;
        }
        let mut load_scene = None;
        if hit(KeyCode::R) {
            load_scene = Some(c.scene);
        }
        if hit(KeyCode::C) {
            load_scene = Some(1);
        }
        if hit(KeyCode::Up) {
            world.params.substeps = (world.params.substeps + 1).min(32);
        }
        if hit(KeyCode::Down) {
            world.params.substeps = world.params.substeps.saturating_sub(1).max(1);
        }
        if hit(KeyCode::V) {
            renderer.style = if renderer.style == Style::Squares { Style::Smooth } else { Style::Squares };
        }
        if hit(KeyCode::S) {
            renderer.style = if renderer.style == Style::Stress { Style::Smooth } else { Style::Stress };
        }
        if hit(KeyCode::T) {
            renderer.style = if renderer.style == Style::Heat { Style::Smooth } else { Style::Heat };
        }
        if hit(KeyCode::A) {
            renderer.style = if renderer.style == Style::Air { Style::Smooth } else { Style::Air };
        }
        if hit(KeyCode::F3) {
            c.debug = !c.debug;
        }
        let mut step_once = c.paused && hit(KeyCode::Period);

        // --- Mouse in the world -------------------------------------------------------------
        let (mx, my) = (ui.mx, ui.my);
        let over_ui = show_ui && mx < SIDEBAR;
        // Each mouse button (slot) uses its own tool. A stroke belongs to the world only if it
        // started there (not on the sidebar).
        let pressed = ui::SLOT_BUTTONS.map(is_mouse_button_pressed);
        let down = ui::SLOT_BUTTONS.map(is_mouse_button_down);
        for k in 0..3 {
            if pressed[k] {
                in_world[k] = !over_ui;
            }
        }
        let wheel = mouse_wheel().1;
        if wheel != 0.0 && !over_ui {
            c.brush = (c.brush * if wheel > 0.0 { 1.15 } else { 1.0 / 1.15 }).clamp(1.0, 60.0);
        }
        let mouse = view.to_world(mx, my);
        let here = Area::Brush { c: mouse, r: c.brush, shape: c.shape };
        let mouse_v = last_mouse.map_or(SimVec::ZERO, |p| ((mouse - p) / frame_dt.max(1e-3)).clamp_length_max(400.0));
        // Every stroke in the world (any button) can be undone: remember the world as it was.
        if pressed.iter().any(|&p| p) && !over_ui {
            history.record(&world);
        }
        // Shift + drag draws a straight line, Ctrl + drag fills a rectangle, with whichever
        // button's tool: shown as an outline while held, applied once on release. Works for
        // painting, heat, freeze and erasing.
        let shapeable = |t: Tool| matches!(t, Tool::Paint(_) | Tool::Heat | Tool::Cool | Tool::Erase);
        if shaped.is_none() && !over_ui && (shift_held || ctrl) {
            if let Some(k) = (0..3).find(|&k| pressed[k] && shapeable(c.tools[k])) {
                let kind = if ctrl { StrokeKind::Rect } else { StrokeKind::Line };
                shaped = Some((kind, mouse, k));
            }
        }
        let shaped_area = shaped.map(|(kind, a, _)| match kind {
            StrokeKind::Line => Area::Line { a, b: mouse, r: c.brush, shape: c.shape },
            StrokeKind::Rect => Area::Rect { a, b: mouse },
        });
        let mut dragging = false;
        if let (Some((_, _, k)), Some(area)) = (shaped, &shaped_area) {
            if !down[k] {
                apply_once(&mut world, c.tools[k], area);
                shaped = None;
            }
        } else {
            for k in 0..3 {
                if !(down[k] && in_world[k]) {
                    continue;
                }
                match c.tools[k] {
                    Tool::Paint(m) => {
                        world.spawn_in(&here, m);
                    }
                    Tool::Heat => world.heat_in(&here, 900.0 * frame_dt),
                    Tool::Cool => world.heat_in(&here, -300.0 * frame_dt),
                    Tool::Erase => world.erase_in(&here),
                    // Fling particles with the mouse's velocity.
                    Tool::Fling => world.push_in(&here, mouse_v * 0.8),
                    // Blow along the stroke; held still, keep blowing the way it last went.
                    Tool::Wind => {
                        if pressed[k] {
                            wind_dir = SimVec::ZERO;
                        }
                        if mouse_v.length() > 5.0 {
                            wind_dir = mouse_v.clamp_length(60.0, 250.0);
                        }
                        if wind_dir != SimVec::ZERO {
                            world.air.blow(mouse, c.brush.max(3.0), wind_dir);
                        }
                    }
                    // A burst of pressure on each click: it spreads out as a blast wave.
                    Tool::Blast => {
                        if pressed[k] {
                            world.air.blast(mouse, c.brush.max(3.0), 40000.0);
                        }
                    }
                    // Grab what is under the brush when the button goes down, then carry it.
                    Tool::Drag => {
                        dragging = true;
                        if pressed[k] || world.drag.is_none() {
                            world.drag = Some((world.grab(&here), mouse));
                        } else if let Some(d) = world.drag.as_mut() {
                            d.1 = mouse;
                        }
                    }
                }
            }
        }
        // Let go of a drag when its button is released (what was held keeps its velocity).
        if !dragging {
            world.drag = None;
        }        last_mouse = Some(mouse);

        // --- Draw the world -------------------------------------------------------------
        let t_render = Instant::now();
        clear_background(ui::BG);
        draw_rectangle(view.ox, view.oy, world.width * view.scale, world.height * view.scale, Color::from_rgba(14, 16, 22, 255));
        renderer.draw(&world, view.ox, view.oy, view.scale);
        if shot.is_none() {
            // The brush (or the line or rectangle being drawn) as an outline.
            if let Some(area) = &shaped_area {
                draw_outline(area, &view, Color::new(1.0, 1.0, 1.0, 0.6));
            } else if !over_ui {
                draw_outline(&here, &view, Color::new(1.0, 1.0, 1.0, 0.35));
            }
        }        render_ms.add(t_render.elapsed().as_secs_f32() * 1000.0);

        // --- Sidebar ----------------------------------------------------------------------
        let probe = (0..world.len())
            .filter(|_| !over_ui)
            .min_by(|&a, &b| world.pos[a].distance_squared(mouse).total_cmp(&world.pos[b].distance_squared(mouse)))
            .filter(|&i| world.pos[i].distance(mouse) < 2.0)
            .map(|i| format!("{} {:.0} C", world.mat[i].name(), world.temp[i]))
            .unwrap_or_default();
        // The air pressure under the cursor, when it is off the open air's.
        let pressure = world.air.pressure_at(mouse);
        let probe = if over_ui || pressure.abs() < 20.0 {
            probe
        } else if probe.is_empty() {
            format!("air pressure {pressure:+.0}")
        } else {
            format!("{probe}   air {pressure:+.0}")
        };
        let info = [
            format!("{} fps   {} particles", get_fps(), world.len()),
            if probe.is_empty() { "point at something".to_owned() } else { probe },
        ];
        if show_ui {
            let act = sidebar(&mut ui, &mut c, &mut renderer.style, &mut world.params.substeps, &history, &info);
            step_once |= act.step;
            undo |= act.undo;
            redo |= act.redo;
            if act.load_scene.is_some() {
                load_scene = act.load_scene;
            }
        }
        if undo {
            history.undo(&mut world);
        } else if redo {
            history.redo(&mut world);
        }
        if let Some(k) = load_scene {
            history.record(&world);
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
                    "sim: grid {:.2}  neighbours {:.2}  density {:.2}  solve {:.2}  velocity {:.2}  heat {:.2}  air {:.2}",
                    s.grid_ms, s.neighbors_ms, s.density_ms, s.solve_ms, s.integrate_ms, s.heat_ms, s.air_ms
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
