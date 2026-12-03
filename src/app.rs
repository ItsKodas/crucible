//! Window, input, the sidebar UI, rendering and the stats overlay.

use crate::brush::{Area, Shape};
use crate::history::History;
use crate::render::{Renderer, Style};
use crate::scene::{self, WORLD_H, WORLD_W};
use crate::sim::{Edges, GravityMode, Material, Params, World};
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
    /// Place (or move) the microphone.
    Mic,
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
        Tool::Fling | Tool::Drag | Tool::Wind | Tool::Blast | Tool::Mic => {}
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

/// The microphone, at screen point `p`: a capsule on a stand.
fn draw_mic(p: Vec2, scale: f32, on: bool) {
    let s = (scale * 2.2).clamp(7.0, 14.0);
    let a = if on { 1.0 } else { 0.4 };
    let body = Color::new(0.85, 0.87, 0.92, a);
    let dark = Color::new(0.15, 0.16, 0.2, a);
    // Stand and cradle under the head.
    draw_line(p.x, p.y + s * 0.6, p.x, p.y + s * 1.5, 2.0, body);
    draw_line(p.x - s * 0.6, p.y + s * 1.5, p.x + s * 0.6, p.y + s * 1.5, 2.0, body);
    draw_circle_lines(p.x, p.y + s * 0.1, s * 0.75, 1.5, body);
    // The head (where it listens), with a grille.
    draw_rectangle(p.x - s * 0.4, p.y - s * 0.6, s * 0.8, s * 1.0, body);
    draw_circle(p.x, p.y - s * 0.6, s * 0.4, body);
    draw_circle(p.x, p.y + s * 0.4, s * 0.4, body);
    for k in 0..3 {
        let y = p.y - s * 0.55 + k as f32 * s * 0.35;
        draw_line(p.x - s * 0.3, y, p.x + s * 0.3, y, 1.0, dark);
    }
}

/// A starting scene: its button label and how to build it.
type Scene = (&'static str, fn(&mut World));
const SCENES: [Scene; 15] = [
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
    ("Workshop", scene::workshop),
    ("Foundry", scene::foundry),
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
    /// Which tab of the material palette is showing (see `TABS`).
    tab: usize,
    /// How fast simulated time runs against real time (below 1: slow motion).
    time_scale: f32,
    /// The microphone (see sound.rs), whether sound is on, and how loud. Kept here, not in the
    /// world, so reset, clear, undo and scene loads leave them alone.
    mic: Option<SimVec>,
    sound_on: bool,
    volume: f32,
}

/// The material palette's tabs: a name and what is on it.
const TABS: [(&str, &[Material]); 6] = [
    ("Powder", &[Material::Sand, Material::Ash, Material::Gunpowder, Material::Rust]),
    (
        "Liquid",
        &[
            Material::Water,
            Material::Oil,
            Material::Lava,
            Material::MoltenGlass,
            Material::MoltenWax,
            Material::MoltenIron,
            Material::MoltenSteel,
            Material::MoltenCopper,
            Material::MoltenTin,
            Material::MoltenBronze,
        ],
    ),
    ("Gas", &[Material::Steam, Material::Smoke, Material::Fire]),
    (
        "Solid",
        &[Material::Wall, Material::Ice, Material::Stone, Material::Glass, Material::Wood, Material::Wax, Material::Rubber, Material::String, Material::Fabric],
    ),
    ("Metal", &[Material::Iron, Material::Steel, Material::Copper, Material::Tin, Material::Bronze]),
    ("Special", &[Material::Tnt, Material::Pump, Material::Vacuum]),
];

/// A material's short name for the palette (molten forms are "Hot ...").
fn palette_label(m: Material) -> &'static str {
    match m {
        Material::MoltenGlass => "Hot glass",
        Material::MoltenWax => "Hot wax",
        Material::MoltenIron => "Hot iron",
        Material::MoltenSteel => "Hot steel",
        Material::MoltenCopper => "Hot copper",
        Material::MoltenTin => "Hot tin",
        Material::MoltenBronze => "Hot bronze",
        _ => m.name(),
    }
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
        Tool::Mic => "Mic",
    }
}

fn material_color(m: Material) -> Color {
    let [r, g, b] = crate::scene::color(m, 0.5, 0.0, m.spawn_temp());
    Color::new(r, g, b, 1.0)
}

/// Draw and handle the sidebar. `info` lines go at the bottom.
/// How the sound is doing, for the sidebar: not started yet, no audio device, or playing at
/// this level (0..1).
#[derive(Clone, Copy, PartialEq)]
enum AudioState {
    Idle,
    NoDevice,
    Playing(f32),
}

fn sidebar(ui: &mut Ui, c: &mut Controls, style: &mut Style, params: &mut Params, history: &History, audio: AudioState, info: &[String]) -> Actions {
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

    // Materials, a tab at a time (a tab with a material on one of the buttons is marked).
    y += 4.0;
    let third = (w - 2.0 * gap) / 3.0;
    // Two rows of three tabs.
    for (k, (name, mats)) in TABS.iter().enumerate() {
        let r = Rect::new(x + (k % 3) as f32 * (third + gap), y + (k / 3) as f32 * (row - 4.0 + gap), third, row - 4.0);
        let in_use = c.tools.iter().any(|t| matches!(t, Tool::Paint(m) if mats.contains(m)));
        if ui.button(r, name, c.tab == k) {
            c.tab = k;
        }
        if in_use && c.tab != k {
            draw_rectangle(r.x + 2.0, r.y + r.h - 3.0, r.w - 4.0, 2.0, ui::ACCENT);
        }
    }
    y += 2.0 * (row - 4.0 + gap) + 2.0;
    // Three columns, room for four rows whatever the tab, so nothing below jumps about.
    for (k, &m) in TABS[c.tab].1.iter().enumerate() {
        let r = Rect::new(x + (k % 3) as f32 * (third + gap), y + (k / 3) as f32 * (row + gap), third, row);
        let marks = c.tools.map(|t| t == Tool::Paint(m));
        if let Some(slot) = ui.swatch_cell(r, material_color(m), palette_label(m), marks) {
            c.tools[slot] = Tool::Paint(m);
        }
    }
    y += 4.0 * (row + gap);

    // Tools.
    y += 8.0;
    ui.heading(x, y + 12.0, "TOOLS   H F E G D W B M");
    y += 20.0;
    let tools = [
        (Tool::Heat, "Heat"),
        (Tool::Cool, "Freeze"),
        (Tool::Erase, "Erase"),
        (Tool::Fling, "Fling"),
        (Tool::Drag, "Drag"),
        (Tool::Wind, "Wind"),
        (Tool::Blast, "Blast"),
        (Tool::Mic, "Mic  M"),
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
    // Reset, clear, undo, redo in one row (their keys: R, C, Ctrl+Z, Ctrl+Y).
    let quarter = (w - 3.0 * gap) / 4.0;
    if ui.button(Rect::new(x, y, quarter, row), "Reset", false) {
        act.load_scene = Some(c.scene);
    }
    if ui.button(Rect::new(x + quarter + gap, y, quarter, row), "Clear", false) {
        act.load_scene = Some(1);
    }
    let (undo, redo) = (history.can_undo(), history.can_redo());
    if ui.button_if(Rect::new(x + 2.0 * (quarter + gap), y, quarter, row), "Undo", undo) {
        act.undo = true;
    }
    if ui.button_if(Rect::new(x + 3.0 * (quarter + gap), y, quarter, row), "Redo", redo) {
        act.redo = true;
    }
    y += row + gap;
    // Quality (substeps) on the left, the stats overlay on the right.
    let (small, stats_w) = (20.0, third);
    let qw = w - stats_w - gap;
    if ui.button(Rect::new(x, y, small, row), "-", false) {
        params.substeps = params.substeps.saturating_sub(1).max(1);
    }
    let q = format!("quality {}", params.substeps);
    let m = measure_text(&q, None, 15, 1.0);
    draw_text(&q, x + (qw - m.width) * 0.5, y + (row + m.offset_y) * 0.5 - 1.0, 15.0, ui::TEXT);
    if ui.button(Rect::new(x + qw - small, y, small, row), "+", false) {
        params.substeps = (params.substeps + 1).min(32);
    }
    if ui.button(Rect::new(x + qw + gap, y, stats_w, row), "Stats F3", c.debug) {
        c.debug = !c.debug;
    }
    y += row + gap;

    // The world: its edges, its gravity, and how hard pumps work.
    y += 4.0;
    ui.heading(x, y + 12.0, "WORLD");
    y += 20.0;
    for (k, (e, label)) in [(Edges::Walls, "Walls"), (Edges::Void, "No edge"), (Edges::Loop, "Loop")].iter().enumerate() {
        if ui.button(Rect::new(x + k as f32 * (third + gap), y, third, row), label, params.edges == *e) {
            params.edges = *e;
        }
    }
    y += row + gap;
    for (k, (g, label)) in [(GravityMode::Down, "Gravity"), (GravityMode::Off, "Floating"), (GravityMode::Radial, "Radial")].iter().enumerate() {
        if ui.button(Rect::new(x + k as f32 * (third + gap), y, third, row), label, params.gravity_mode == *g) {
            params.gravity_mode = *g;
        }
    }
    y += row + gap + 2.0;
    let label = format!("pump power x{:.1}", params.pump_power);
    let m = measure_text(&label, None, 16, 1.0);
    draw_text(&label, x, y + (18.0 + m.offset_y) * 0.5, 16.0, ui::MUTED);
    ui.slider_log(2, Rect::new(x + m.width + 10.0, y, w - m.width - 16.0, 18.0), &mut params.pump_power, 0.1, 10.0);
    y += 22.0;
    let label = format!("time x{:.2}", c.time_scale);
    let m = measure_text(&label, None, 16, 1.0);
    draw_text(&label, x, y + (18.0 + m.offset_y) * 0.5, 16.0, ui::MUTED);
    ui.slider_log(3, Rect::new(x + m.width + 10.0, y, w - m.width - 16.0, 18.0), &mut c.time_scale, 0.05, 2.0);
    y += 22.0;
    // Sound: on/off, volume, and a level meter (place a mic with the Mic tool to hear).
    let label = match (audio, c.sound_on) {
        (AudioState::NoDevice, _) => "No audio",
        (_, true) => "Sound on",
        (_, false) => "Sound off",
    };
    if ui.button(Rect::new(x, y, third, row - 4.0), label, c.sound_on) {
        c.sound_on = !c.sound_on;
    }
    let sx = x + third + gap + 8.0;
    ui.slider(4, Rect::new(sx, y + 1.0, x + w - 16.0 - sx, 18.0), &mut c.volume, 0.0, 2.0);
    let level = if let AudioState::Playing(l) = audio { l.clamp(0.0, 1.0) } else { 0.0 };
    let (mx, mh) = (x + w - 6.0, row - 4.0);
    draw_rectangle(mx, y, 6.0, mh, ui::BUTTON);
    let col = if level > 0.9 { Color::new(1.0, 0.45, 0.3, 1.0) } else { ui::ACCENT };
    draw_rectangle(mx, y + mh * (1.0 - level), 6.0, mh * level, col);
    y += row;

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
    let first = (screen_height() - 12.0 - 18.0 * (lines - 1.0)).max(y + 18.0);
    for (k, line) in info.iter().enumerate() {
        draw_text(line, x, first + 18.0 * k as f32, 16.0, ui::MUTED);
    }
    act
}

pub async fn run() {
    let mut world = World::new(WORLD_W, WORLD_H);
    scene::demo(&mut world);

    let mut c = Controls {
        tools: [Tool::Paint(Material::Sand), Tool::Erase, Tool::Fling],
        brush: 6.0,
        shape: Shape::Circle,
        paused: false,
        scene: 0,
        debug: false,
        tab: 0,
        time_scale: 1.0,
        mic: None,
        sound_on: true,
        volume: 1.0,
    };
    // The sound card, opened the first time a mic is placed (and whether that failed).
    let mut output: Option<crate::audio::Output> = None;
    let mut audio_failed = false;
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
    // World options: `--loop` / `--void` edges, `--radial` / `--floating` gravity.
    for (flag, set) in [
        ("--loop", (Some(Edges::Loop), None)),
        ("--void", (Some(Edges::Void), None)),
        ("--radial", (None, Some(GravityMode::Radial))),
        ("--floating", (None, Some(GravityMode::Off))),
    ] {
        if args.iter().any(|a| a == flag) {
            if let Some(e) = set.0 {
                world.params.edges = e;
            }
            if let Some(g) = set.1 {
                world.params.gravity_mode = g;
            }
        }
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
            Some("workshop") => "Workshop",
            Some("foundry") => "Foundry",
            _ => "Demo",
        };
        c.scene = SCENES.iter().position(|s| s.0 == name).unwrap_or(0);
        (SCENES[c.scene].1)(&mut world);
    }
    // `--mic x,y`: start with the microphone there (world units).
    if let Some(k) = args.iter().position(|a| a == "--mic") {
        let xy: Vec<f32> = args.get(k + 1).map(|s| s.split(',').filter_map(|v| v.trim().parse().ok()).collect()).unwrap_or_default();
        if xy.len() == 2 {
            c.mic = Some(SimVec::new(xy[0], xy[1]));
        }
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
        for (key, tool) in [(KeyCode::H, Tool::Heat), (KeyCode::F, Tool::Cool), (KeyCode::E, Tool::Erase), (KeyCode::G, Tool::Fling), (KeyCode::D, Tool::Drag), (KeyCode::W, Tool::Wind), (KeyCode::B, Tool::Blast), (KeyCode::M, Tool::Mic)] {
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
        // (Placing the mic doesn't change the world.)
        if (0..3).any(|k| pressed[k] && c.tools[k] != Tool::Mic) && !over_ui {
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
                            world.blast(mouse, c.brush.max(3.0), 40000.0);
                        }
                    }
                    // Put the microphone here (dragging moves it).
                    Tool::Mic => c.mic = Some(mouse),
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
            } else if !over_ui && c.tools[0] != Tool::Mic {
                draw_outline(&here, &view, Color::new(1.0, 1.0, 1.0, 0.35));
            }
        }        // The microphone (dimmed while sound is off).
        if let Some(m) = c.mic {
            draw_mic(vec2(view.ox + m.x * view.scale, view.oy + m.y * view.scale), view.scale, c.sound_on);
        }
        render_ms.add(t_render.elapsed().as_secs_f32() * 1000.0);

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
            let audio = match &output {
                _ if audio_failed => AudioState::NoDevice,
                Some(o) => AudioState::Playing(o.level()),
                None => AudioState::Idle,
            };
            let act = sidebar(&mut ui, &mut c, &mut renderer.style, &mut world.params, &history, audio, &info);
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
            world.sound.silence();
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
        // falling further and further behind. Slowed down (time scale below 1), each step moves
        // the world on by less, so slow motion stays smooth; sped up, more steps run.
        let sim_dt = DT * c.time_scale.min(1.0);
        // The microphone listens (the sound card opens the first time one is placed).
        world.sound.mic = c.mic;
        world.sound.on = c.sound_on;
        if c.mic.is_some() && c.sound_on && output.is_none() && !audio_failed && shot.is_none() {
            output = crate::audio::Output::open();
            audio_failed = output.is_none();
        }
        let mut steps = 0u32;
        if step_once || shot.is_some() {
            world.step(sim_dt);
            steps += 1;
            last_stats = world.stats;
        } else if !c.paused {
            accumulator = (accumulator + frame_dt * c.time_scale.max(1.0)).min(DT * 4.0);
            let budget = Instant::now();
            while accumulator >= DT {
                let t = Instant::now();
                world.step(sim_dt);
                steps += 1;
                sim_ms.add(t.elapsed().as_secs_f32() * 1000.0);
                last_stats = world.stats;
                accumulator -= DT;
                if budget.elapsed().as_secs_f32() > DT * 0.75 {
                    accumulator = 0.0;
                    break;
                }
            }
        }

        // What the mic heard this frame, to the speakers: the loudest of the steps run, played
        // over this frame, pitched by how fast the simulation ran against real time.
        let heard = world.sound.take_frames();
        if let (Some(o), false) = (&output, heard.is_empty()) {
            let mut hear = crate::sound::Hearing::default();
            for f in &heard {
                for v in 0..crate::sound::VOICES {
                    hear.left[v] = hear.left[v].max(f.left[v]);
                    hear.right[v] = hear.right[v].max(f.right[v]);
                }
            }
            let ran = steps as f32 * sim_dt;
            let speed = ran / frame_dt.max(1e-3);
            o.push(crate::audio::Control { hear, speed, volume: c.volume, seconds: frame_dt.clamp(1e-3, 0.1) });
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
