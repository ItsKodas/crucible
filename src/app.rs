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
#[path = "hud.rs"]
mod hud;

pub fn window_conf() -> Conf {
    Conf {
        window_title: "Crucible".to_owned(),
        icon: Some(crate::brand::icon()),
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
    /// Fit the world into the window, inside `left`, `top` and `bottom` pixels of UI.
    fn fit(w: &World, left: f32, right: f32, top: f32, bottom: f32) -> Self {
        let avail = (screen_width() - left - right).max(1.0);
        let tall = (screen_height() - top - bottom).max(1.0);
        let scale = (avail / w.width).min(tall / w.height);
        Self {
            scale,
            ox: left + (avail - w.width * scale) * 0.5,
            oy: top + (tall - w.height * scale) * 0.5,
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
    /// Heat or cool what is under it towards the temperature set on the gauge.
    Temperature,
    Erase,
    Fling,
    Drag,
    /// Blow air along the stroke (see air.rs).
    Wind,
    /// A burst of air outward from the cursor, on each click.
    Blast,
    /// Place (or move) the microphone.
    Mic,
    /// Spark the conductors under it (see electric.rs): once per click, or all the time it is
    /// held (Constant), at the voltage set beside it.
    Spark,
    /// A bolt of lightning from the sky, on each click.
    Lightning,
}

/// A Shift (straight line) or Ctrl (rectangle) stroke.
#[derive(Clone, Copy)]
enum StrokeKind {
    Line,
    Rect,
}

/// Copy and paste (Ctrl+C, Ctrl+V): off, picking the area to copy (from where the drag
/// started, once it has), or the copy following the cursor to be put down.
#[derive(Clone, Copy, PartialEq)]
enum ClipMode {
    Off,
    Select(Option<SimVec>),
    Paste,
}

/// Apply a tool once over a whole line or rectangle (when a Shift or Ctrl stroke ends).
fn apply_once(world: &mut World, tool: Tool, area: &Area, target: f32, instant: bool) {
    match tool {
        Tool::Paint(m) => {
            world.spawn_in(area, m);
        }
        // A one-off dose, as a third of a second of the tool held.
        Tool::Temperature if instant => {
            world.set_temperature_in(area, target);
            if crate::gpu::active() {
                world.gas.temper_in(area, target, 0.0, true);
            }
        }
        Tool::Temperature => {
            world.temper_in(area, target, 0.33);
            if crate::gpu::active() {
                world.gas.temper_in(area, target, crate::sim::TEMPERING * 0.33, false);
            }
        }
        Tool::Erase => {
            world.erase_in(area);
            if crate::gpu::active() {
                world.gas.erase_in(area);
            }
        }
        Tool::Spark => {
            let volts = world.params.voltage;
            world.spark_in(area, volts);
        }
        Tool::Fling | Tool::Drag | Tool::Wind | Tool::Blast | Tool::Mic | Tool::Lightning => {}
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

/// A starting scene: its button label, how to build it, and the world size it is built at
/// (None: laid out for the normal size, and fitted to whatever size the world is).
type Scene = (&'static str, fn(&mut World), Option<(u32, u32)>);
pub(crate) const SCENES: [Scene; 19] = [
    ("Demo", scene::demo, None),
    ("Empty", World::clear, None),
    ("Smash", scene::ice_smash, None),
    ("On snow", scene::ice_on_snow, None),
    ("Ice beam", scene::ice_beam, None),
    ("Steam", scene::steam_ramp, None),
    ("Stone", scene::stone, None),
    ("Glass", scene::glass, None),
    ("Erosion", scene::erosion, None),
    ("Fire", scene::fire, None),
    ("Wood", scene::wood, None),
    ("Wind", scene::wind, None),
    ("Pressure", scene::pressure, None),
    ("Workshop", scene::workshop, None),
    ("Foundry", scene::foundry, None),
    ("Machines", scene::machines, None),
    ("Demolition", scene::demolition, None),
    ("Harbour", scene::harbour, None),
    ("Waves", scene::waves, Some(scene::WAVES_SIZE)),
];

/// How finely the world is made: how many particles across the same screen (a share of the
/// normal 320 by 180 units). Finer is smaller particles and more of them (and slower).
const DENSITIES: [(&str, f32); 4] = [("Coarse", 0.75), ("Normal", 1.0), ("Fine", 1.25), ("Very fine", 1.5)];

/// Build scene `k` into `world`. The scenes are laid out for the normal world size; in a
/// coarser or finer world, it is built at that size and remade to fit, from bigger or smaller
/// particles (see `World::resample`).
/// One step of the world, on the GPU engine if it runs.
fn step_world(world: &mut World, gpu: &mut Option<crate::gpu::Gpu>, dt: f32) {
    match gpu {
        Some(g) => g.step(world, dt),
        None => world.step(dt),
    }
}

fn build_scene(world: &mut World, k: usize) {
    if SCENES[k].2.is_some() || ((world.width - WORLD_W).abs() < 0.5 && (world.height - WORLD_H).abs() < 0.5) {
        (SCENES[k].1)(world);
    } else {
        let mut normal = World::new(WORLD_W, WORLD_H);
        normal.params = world.params.clone();
        (SCENES[k].1)(&mut normal);
        world.resample(&normal);
    }
    // (On the GPU engine, only what it does so far.)
    if crate::gpu::active() {
        world.keep_only(crate::gpu::on_gpu);
    }
}

/// A world size that can be run (particles across and down): 32 to 1280 each way, and at most
/// about 590 thousand square units (1024 x 576), the GPU engine's grid growing with it.
fn clamp_world(w: u32, h: u32) -> (u32, u32) {
    let (mut w, mut h) = (w.clamp(32, 1280), h.clamp(32, 1280));
    let most = 1024.0 * 576.0;
    let area = w as f64 * h as f64;
    if area > most {
        let f = (most / area).sqrt();
        w = ((w as f64 * f) as u32).max(32);
        h = ((h as f64 * f) as u32).max(32);
    }
    (w, h)
}

/// A new, empty world of density `k` (see `DENSITIES`), with the same settings as `old`.
fn world_of_density(k: usize, old: &World) -> World {
    let f = DENSITIES[k].1;
    let mut w = World::new(WORLD_W * f, WORLD_H * f);
    w.params = old.params.clone();
    w
}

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
    /// How fast simulated time runs against real time (below 1: slow motion).
    time_scale: f32,
    /// The microphone (see sound.rs), whether sound is on, and how loud. Kept here, not in the
    /// world, so reset, clear, undo and scene loads leave them alone.
    mic: Option<SimVec>,
    sound_on: bool,
    volume: f32,
    /// What newly painted clones make and voids eat (see machines.rs).
    makes: crate::machines::Kit,
    eats: crate::machines::Kit,
    /// How many particles a second newly painted clones make from each open side.
    flow: f32,
    /// What the temperature tool heats or cools things to (deg C; set on its gauge).
    temperature: f32,
    /// The temperature tool sets things to its temperature at once (rather than bringing them
    /// there over a few seconds).
    instant: bool,
    /// The Spark tool sparks all the time it is held (rather than once per click).
    constant: bool,
    /// How finely the world is made (an index into `DENSITIES`).
    density: usize,
    /// A world size typed in Settings (overrides the density), and the size now.
    size: Option<(u32, u32)>,
    size_now: (u32, u32),
}

/// What the UI asked for this frame, beyond changing `Controls`.
#[derive(Default)]
struct Actions {
    step: bool,
    load_scene: Option<usize>,
    undo: bool,
    redo: bool,
    /// From the creations pop-up: place creation k, save the clipboard as a name, delete k.
    pick_creation: Option<usize>,
    save_creation: Option<String>,
    delete_creation: Option<usize>,
    /// From Settings: a new density (see `DENSITIES`).
    density: Option<usize>,
    /// From Settings: a world this many particles across and down.
    size: Option<(u32, u32)>,
    /// From Settings: check for an update, open the page to get it from.
    update_check: bool,
    update_open: bool,
}

fn tool_name(t: Tool) -> &'static str {
    match t {
        Tool::Paint(m) => m.name(),
        Tool::Temperature => "Temperature",
        Tool::Erase => "Erase",
        Tool::Fling => "Fling",
        Tool::Drag => "Drag",
        Tool::Wind => "Wind",
        Tool::Blast => "Blast",
        Tool::Mic => "Mic",
        Tool::Spark => "Spark",
        Tool::Lightning => "Lightning",
    }
}

fn material_color(m: Material) -> Color {
    let [r, g, b] = crate::scene::color(m, 0.5, 0.0, m.spawn_temp());
    Color::new(r, g, b, 1.0)
}

/// How the sound is doing, for the sidebar: not started yet, no audio device, or playing at
/// this level (0..1).
#[derive(Clone, Copy, PartialEq)]
enum AudioState {
    Idle,
    NoDevice,
    Playing(f32),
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
        time_scale: 1.0,
        mic: None,
        sound_on: true,
        volume: 1.0,
        makes: crate::machines::bit(Material::Water),
        eats: crate::machines::ALL,
        flow: crate::machines::FLOW,
        temperature: 1000.0,
        instant: false,
        constant: false,
        density: 1,
        size: None,
        size_now: (0, 0),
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
    // The continuous sounds last heard, and how enclosed the mic was (held between the steps of
    // slow motion).
    let mut last_heard = ([[0.0f32; crate::sound::TEXTURES]; 2], 0.0f32);
    let mut last_mouse: Option<SimVec> = None;
    // Which way the wind tool is blowing (it keeps blowing while held still).
    let mut wind_dir = SimVec::ZERO;
    // A Mic click that picked the microphone up (so holding the button doesn't put it back).
    let mut mic_removed = false;
    // A left-button stroke belongs to whatever it started on: the sidebar or the world.
    let mut in_world = [false; 3];
    // A left click that pinned (see below): it doesn't also paint, until it is let go.
    let mut pin_click = false;
    // Copy and paste.
    let mut density_change: Option<usize> = None;
    let mut size_change: Option<(u32, u32)> = None;
    let mut clip_mode = ClipMode::Off;
    let mut clipboard: Option<crate::clip::Clip> = None;
    // Ready-made and saved creations (see creations.rs).
    let mut library = crate::creations::Library::load();

    let (mut sim_ms, mut render_ms, mut frame_ms) = (Smooth(0.0), Smooth(0.0), Smooth(16.0));
    let timings = std::env::args().any(|a| a == "--timings");
    let mut timings_last = 0u64;
    let mut present_ms = Smooth(0.0);
    // How fast the simulation runs against real time when it can't keep up (1: it keeps up).
    let mut sim_speed = Smooth(1.0);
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
    if args.iter().any(|a| a == "--sound-view") {
        renderer.style = Style::Sound;
    }
    if args.iter().any(|a| a == "--flow") {
        renderer.style = Style::Flow;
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
            Some("machines") => "Machines",
            Some("demolition") => "Demolition",
            Some("empty") => "Empty",
            Some("harbour") => "Harbour",
            Some("waves") => "Waves",
            _ => "Demo",
        };
        c.scene = SCENES.iter().position(|s| s.0 == name).unwrap_or(0);
        if let Some((w, h)) = SCENES[c.scene].2 {
            let params = world.params.clone();
            world = World::new(w as f32, h as f32);
            world.params = params;
            c.size = Some((w, h));
        }
        build_scene(&mut world, c.scene);
    }
    // `--density coarse|normal|fine|very-fine`: start with the world that finely made.
    if let Some(k) = args.iter().position(|a| a == "--density").and_then(|k| args.get(k + 1)).and_then(|n| DENSITIES.iter().position(|d| d.0.to_lowercase().replace(' ', "-") == n.to_lowercase())) {
        c.density = k;
        world = world_of_density(k, &world);
        build_scene(&mut world, c.scene);
    }
    // The GPU engine (see gpu.rs), unless `--cpu` (or there is no graphics card it can use).
    // It starts in the background (compiling its programs takes a few seconds the first
    // time), while the window is already up; until then nothing moves.
    let mut gpu: Option<crate::gpu::Gpu> = None;
    let mut gpu_loading = if args.iter().any(|a| a == "--cpu") {
        None
    } else {
        crate::gpu::set_active(true);
        world.keep_only(crate::gpu::on_gpu);
        let (w, h) = (world.width, world.height);
        Some(std::thread::spawn(move || crate::gpu::Gpu::new(w, h)))
    };
    // `--mic x,y`: start with the microphone there (world units).
    if let Some(k) = args.iter().position(|a| a == "--mic") {
        let xy: Vec<f32> = args.get(k + 1).map(|s| s.split(',').filter_map(|v| v.trim().parse().ok()).collect()).unwrap_or_default();
        if xy.len() == 2 {
            c.mic = Some(SimVec::new(xy[0], xy[1]));
        }
    }
    // `--left NAME`: start with that tool or material on the left button (for screenshots).
    if let Some(name) = args.iter().position(|a| a == "--left").and_then(|k| args.get(k + 1)) {
        let tool = match name.to_lowercase().as_str() {
            "temperature" | "heat" => Some(Tool::Temperature),
            "erase" => Some(Tool::Erase),
            "fling" => Some(Tool::Fling),
            "drag" => Some(Tool::Drag),
            "wind" => Some(Tool::Wind),
            "blast" => Some(Tool::Blast),
            "mic" => Some(Tool::Mic),
            "spark" => Some(Tool::Spark),
            "lightning" => Some(Tool::Lightning),
            n => crate::catalog::search(n, 1).first().map(|&m| Tool::Paint(m)),
        };
        if let Some(t) = tool {
            c.tools[0] = t;
        }
    }
    // `--paint name,x,y[,r[,tri|square]]` (any number of times): start with a patch of that
    // material there, round unless a shape is given (for screenshots).
    for (k, _) in args.iter().enumerate().filter(|(_, a)| *a == "--paint") {
        let Some(v) = args.get(k + 1) else { continue };
        let parts: Vec<&str> = v.split(',').collect();
        let nums: Vec<f32> = parts.iter().skip(1).filter_map(|x| x.trim().parse().ok()).collect();
        let shape = match parts.last().map(|s| s.trim()) {
            Some("tri") => crate::brush::Shape::Triangle,
            Some("square") => crate::brush::Shape::Square,
            _ => crate::brush::Shape::Circle,
        };
        if let (Some(&m), true) = (crate::catalog::search(parts[0], 1).first(), nums.len() >= 2) {
            world.spawn_in(&crate::brush::Area::Brush { c: SimVec::new(nums[0], nums[1]), r: nums.get(2).copied().unwrap_or(8.0), shape }, m);
        }
    }
    // `--pin x,y` (any number of times): start with a pin there (for screenshots).
    for (k, _) in args.iter().enumerate().filter(|(_, a)| *a == "--pin") {
        let v: Vec<f32> = args.get(k + 1).map(|s| s.split(',').filter_map(|x| x.parse().ok()).collect()).unwrap_or_default();
        if v.len() >= 2 {
            world.toggle_pin(SimVec::new(v[0], v[1]));
        }
    }
    // `--creation NAME [x,y]`: start with that creation put down (its top-left corner at x,y;
    // or in the middle of the floor).
    if let Some(k) = args.iter().position(|a| a == "--creation") {
        if let Some(c) = args.get(k + 1).and_then(|n| library.items.iter().find(|c| c.name.eq_ignore_ascii_case(n))) {
            let xy: Vec<f32> = args.get(k + 2).map(|s| s.split(',').filter_map(|v| v.trim().parse().ok()).collect()).unwrap_or_default();
            let at = if xy.len() == 2 { SimVec::new(xy[0], xy[1]) } else { SimVec::new((world.width - c.clip.size.x) * 0.5, world.height - c.clip.size.y) };
            world.paste(&c.clip, at);
            if crate::gpu::active() {
                world.keep_only(crate::gpu::on_gpu);
            }
        }
    }
    // `--no-ui` hides the sidebar (for screenshots of the world alone).
    let show_ui = !args.iter().any(|a| a == "--no-ui");
    let (left, bottom) = if show_ui { (hud::RAIL, hud::BOTTOM + hud::STRIP) } else { (0.0, 0.0) };
    let mut hud = hud::Hud::default();
    // For screenshots of the UI: `--open N` opens rail panel N (0 up), `--settings`,
    // `--scenes` and `--search text` open those.
    if let Some(k) = args.iter().position(|a| a == "--open") {
        hud.open = args.get(k + 1).and_then(|s| s.parse().ok()).filter(|&k: &usize| k < crate::catalog::Category::ALL.len());
    }
    // `--pick clone|void` opens the Build panel with that list's grid.
    if let Some(k) = args.iter().position(|a| a == "--pick") {
        hud.open = crate::catalog::Category::ALL.iter().position(|&c| c == crate::catalog::Category::Special);
        hud.picking = Some(if args.get(k + 1).is_some_and(|s| s == "void") { Material::Void } else { Material::Clone });
    }
    if args.iter().any(|a| a == "--settings") {
        hud.popover = hud::Popover::Settings;
    }
    if args.iter().any(|a| a == "--scenes") {
        hud.popover = hud::Popover::Scenes;
    }
    if args.iter().any(|a| a == "--creations") {
        hud.popover = hud::Popover::Creations;
    }
    if let Some(k) = args.iter().position(|a| a == "--search") {
        hud.searching = true;
        hud.query = args.get(k + 1).cloned().unwrap_or_default();
    }
    let mut shot_frame = 0u32;
    // Crucible's own window frame (see frame.rs), put on once the window is up;
    // `--native-frame` keeps the system's.
    let mut frame_due = !args.iter().any(|a| a == "--native-frame");
    // Updates (see update.rs): what the last one left behind goes, and the latest release is
    // looked up in the background (not for screenshots, nor with `--no-update-check`).
    crate::update::clean_up();
    let updater = crate::update::Updater::new();
    if shot.is_none() && !args.iter().any(|a| a == "--no-update-check") {
        updater.check();
    }

    loop {
        // The GPU engine ready: run on it (or, if no graphics card would do, on the CPU, with
        // everything back on offer). Screenshots wait for it.
        if gpu_loading.as_ref().is_some_and(|t| t.is_finished() || shot.is_some()) {
            gpu = gpu_loading.take().and_then(|t| t.join().ok()).flatten();
            match gpu.as_mut() {
                Some(g) => g.set_size(world.width, world.height),
                None => crate::gpu::set_active(false),
            }
        }
        let frame_dt = get_frame_time();
        // (The top is measured each frame: Crucible's own frame, which adds the title strip,
        // only goes on once the window is up.)
        let top = if show_ui { hud::top() } else { 0.0 };
        let view = View::fit(&world, left, left, top, bottom);
        ui.begin();
        // Typing into the search takes the keyboard (every shortcut is off meanwhile).
        let typing = show_ui && hud.keyboard(&mut c);

        // --- Keys ----------------------------------------------------------------------
        // Ctrl+Z undoes, Ctrl+Y or Ctrl+Shift+Z redoes. While Ctrl is held the one-letter
        // shortcuts below are off (so Ctrl+C doesn't clear the world).
        let ctrl = is_key_down(KeyCode::LeftControl) || is_key_down(KeyCode::RightControl);
        let shift_held = is_key_down(KeyCode::LeftShift) || is_key_down(KeyCode::RightShift);
        let mut undo = ctrl && !shift_held && is_key_pressed(KeyCode::Z);
        let mut redo = ctrl && (is_key_pressed(KeyCode::Y) || (shift_held && is_key_pressed(KeyCode::Z)));
        let hit = |k: KeyCode| !ctrl && !typing && is_key_pressed(k);
        // 1-7: the views (as in Powder Toy).
        let number_keys = [KeyCode::Key1, KeyCode::Key2, KeyCode::Key3, KeyCode::Key4, KeyCode::Key5, KeyCode::Key6, KeyCode::Key7];
        for (k, key) in number_keys.iter().enumerate() {
            if hit(*key) {
                renderer.style = hud::VIEWS[k].0;
            }
        }
        if show_ui && hit(KeyCode::Slash) {
            hud.open_search();
        }
        // Ctrl+C: drag over an area to copy it. Ctrl+V: put the copy down with a click.
        if ctrl && !typing && is_key_pressed(KeyCode::C) {
            clip_mode = ClipMode::Select(None);
        }
        if ctrl && !typing && is_key_pressed(KeyCode::V) && clipboard.as_ref().is_some_and(|k| !k.is_empty()) {
            clip_mode = ClipMode::Paste;
        }
        if hit(KeyCode::Escape) && clip_mode != ClipMode::Off {
            clip_mode = ClipMode::Off;
        } else if show_ui && hit(KeyCode::Escape) {
            hud.escape();
        }
        if hit(KeyCode::Tab) {
            c.shape = c.shape.next();
        }
        for (key, tool) in [(KeyCode::H, Tool::Temperature), (KeyCode::E, Tool::Erase), (KeyCode::G, Tool::Fling), (KeyCode::D, Tool::Drag), (KeyCode::W, Tool::Wind), (KeyCode::B, Tool::Blast), (KeyCode::M, Tool::Mic), (KeyCode::K, Tool::Spark), (KeyCode::L, Tool::Lightning)] {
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
        let covers = if show_ui { hud.covers() } else { Vec::new() };
        let over_ui = covers.iter().any(|r| r.contains(vec2(mx, my)));
        // Each mouse button (slot) uses its own tool. A stroke belongs to the world only if it
        // started there (not on the sidebar).
        let mut pressed = ui::SLOT_BUTTONS.map(is_mouse_button_pressed);
        // A click away from an open pop-up (settings, scenes, search) only closes it.
        if show_ui && hud.has_popup() && pressed.iter().any(|&p| p) && !over_ui && hud.click_away(vec2(mx, my)) {
            pressed = [false; 3];
        }
        let down = ui::SLOT_BUTTONS.map(is_mouse_button_down);
        for k in 0..3 {
            if pressed[k] {
                in_world[k] = !over_ui;
            }
        }
        let wheel = mouse_wheel().1;
        let alt_down = is_key_down(KeyCode::LeftAlt) || is_key_down(KeyCode::RightAlt);
        if wheel != 0.0 && alt_down {
            // Alt + scroll: the held material's next state, cooler scrolling up, hotter down
            // (see the states key).
            if let Some(k) = hud::state_slot(&c.tools) {
                if let Tool::Paint(m) = c.tools[k] {
                    let step = if wheel > 0.0 { -1 } else { 1 };
                    // (Past states the engine can't do yet, to the next one it can, if any.)
                    let mut next = m;
                    for k in 1..=crate::catalog::family(m).states.len() as i32 {
                        let s = crate::catalog::step_state(m, step * k);
                        if crate::gpu::usable(s) {
                            next = s;
                            break;
                        }
                    }
                    c.tools[k] = Tool::Paint(next);
                }
            }
        } else if wheel != 0.0 && !over_ui {
            c.brush = (c.brush * if wheel > 0.0 { 1.15 } else { 1.0 / 1.15 }).clamp(1.0, 60.0);
        }
        let mouse = view.to_world(mx, my);
        let here = Area::Brush { c: mouse, r: c.brush, shape: c.shape };
        let mouse_v = last_mouse.map_or(SimVec::ZERO, |p| ((mouse - p) / frame_dt.max(1e-3)).clamp_length_max(400.0));
        // Alt + left click pins the solid bit under the cursor to the world, or takes a pin out
        // (see pins.rs).
        let alt = is_key_down(KeyCode::LeftAlt) || is_key_down(KeyCode::RightAlt);
        if alt && pressed[0] && !over_ui && clip_mode == ClipMode::Off && !crate::gpu::active() {
            history.record(&world);
            world.toggle_pin(mouse);
            pin_click = true;
        }
        if pin_click {
            if down[0] {
                pressed[0] = false;
                in_world[0] = false;
            } else {
                pin_click = false;
            }
        }
        // Copying or pasting: the mouse is for that (a right click cancels), not the tools.
        if clip_mode != ClipMode::Off {
            if pressed[1] || pressed[2] {
                clip_mode = ClipMode::Off;
            }
            match clip_mode {
                ClipMode::Select(None) if pressed[0] && !over_ui => clip_mode = ClipMode::Select(Some(mouse)),
                ClipMode::Select(Some(a)) if !down[0] => {
                    let copied = world.copy_rect(a, mouse);
                    if !copied.is_empty() {
                        clipboard = Some(copied);
                    }
                    clip_mode = ClipMode::Off;
                }
                ClipMode::Paste if pressed[0] && !over_ui => {
                    if let Some(k) = &clipboard {
                        history.record(&world);
                        world.paste(k, mouse - k.size * 0.5);
                        if crate::gpu::active() {
                            world.keep_only(crate::gpu::on_gpu);
                        }
                    }
                    clip_mode = ClipMode::Off;
                }
                _ => {}
            }
            pressed = [false; 3];
            in_world = [false; 3];
        }
        // Every stroke in the world (any button) can be undone: remember the world as it was.
        // (Placing the mic doesn't change the world.)
        if (0..3).any(|k| pressed[k] && c.tools[k] != Tool::Mic) && !over_ui {
            history.record(&world);
        }
        // Shift + drag draws a straight line, Ctrl + drag fills a rectangle, with whichever
        // button's tool: shown as an outline while held, applied once on release. Works for
        // painting, heat, freeze and erasing.
        let shapeable = |t: Tool| matches!(t, Tool::Paint(_) | Tool::Temperature | Tool::Erase | Tool::Spark);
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
        // (Painted light flies, and lasers shine, the way the brush is going.)
        if mouse_v.length() > 5.0 {
            world.paint_dir = mouse_v.normalize();
        }
        let mut dragging = false;
        if let (Some((_, _, k)), Some(area)) = (shaped, &shaped_area) {
            if !down[k] {
                if hud::tool_ok(c.tools[k]) {
                    apply_once(&mut world, c.tools[k], area, c.temperature, c.instant);
                }
                shaped = None;
            }
        } else {
            for k in 0..3 {
                // (On the GPU engine, only the tools and materials it does so far.)
                if !(down[k] && in_world[k]) || !hud::tool_ok(c.tools[k]) {
                    continue;
                }
                match c.tools[k] {
                    Tool::Paint(m) => {
                        world.spawn_in(&here, m);
                    }
                    // (On the GPU engine gases are the air's, not particles: the tools work on
                    // the air under them too.)
                    Tool::Temperature if c.instant => {
                        world.set_temperature_in(&here, c.temperature);
                        if crate::gpu::active() {
                            world.gas.temper_in(&here, c.temperature, 0.0, true);
                        }
                    }
                    Tool::Temperature => {
                        world.temper_in(&here, c.temperature, frame_dt);
                        if crate::gpu::active() {
                            world.gas.temper_in(&here, c.temperature, crate::sim::TEMPERING * frame_dt, false);
                        }
                    }
                    Tool::Erase => {
                        world.erase_in(&here);
                        if crate::gpu::active() {
                            world.gas.erase_in(&here);
                        }
                    }
                    Tool::Spark => {
                        if pressed[k] || c.constant {
                            let volts = world.params.voltage;
                            world.spark_in(&here, volts);
                        }
                    }
                    // Fling particles with the mouse's velocity.
                    Tool::Fling => {
                        world.push_in(&here, mouse_v * 0.8);
                        if crate::gpu::active() {
                            world.gas.push_in(&here, mouse_v * 0.8);
                        }
                    }
                    // Blow along the stroke; held still, keep blowing the way it last went.
                    Tool::Wind => {
                        if pressed[k] {
                            wind_dir = SimVec::ZERO;
                        }
                        if mouse_v.length() > 5.0 {
                            wind_dir = mouse_v.clamp_length(60.0, 250.0);
                        }
                        if wind_dir != SimVec::ZERO {
                            if crate::gpu::active() {
                                world.gas.blow(mouse, c.brush.max(3.0), wind_dir);
                            } else {
                                world.air.blow(mouse, c.brush.max(3.0), wind_dir);
                            }
                        }
                    }
                    Tool::Lightning => {
                        if pressed[k] {
                            world.lightning(mouse);
                        }
                    }
                    // A burst of pressure on each click: it spreads out as a blast wave.
                    Tool::Blast => {
                        if pressed[k] {
                            world.blast(mouse, c.brush.max(3.0), 40000.0);
                        }
                    }
                    // Click on the microphone to take it away; anywhere else puts it there
                    // (and dragging moves it).
                    Tool::Mic => {
                        if pressed[k] {
                            // Within the drawn icon (about 2 units, or 12 pixels when zoomed out).
                            let reach = (12.0 / view.scale).max(2.0);
                            mic_removed = c.mic.is_some_and(|m| m.distance(mouse) < reach);
                            if mic_removed {
                                c.mic = None;
                            }
                        }
                        if !mic_removed {
                            c.mic = Some(mouse);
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
                        // (The air under it, gases and all, goes along with the cursor.)
                        if crate::gpu::active() {
                            world.gas.push_in(&here, mouse_v);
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
        // (Painting or erasing changed the particles since the last step: on the GPU engine
        // their neighbour lists, which the drawing reads, are made again first, or everything
        // was drawn as plain blobs while the mouse was held.)
        if gpu.is_some() && world.neighbor_count.len() != world.len() {
            world.refresh_neighbors();
        }
        let t_render = Instant::now();
        clear_background(ui::BG);
        draw_rectangle(view.ox, view.oy, world.width * view.scale, world.height * view.scale, Color::from_rgba(14, 16, 22, 255));
        // In slow motion steps come less often than frames: draw everything where it is
        // between the last step's start and end.
        let between = if c.time_scale < 0.999 && !c.paused && shot.is_none() { world.between_steps(accumulator / DT) } else { None };
        renderer.flow_pace = if c.paused { 0.0 } else { c.time_scale };
        if let Some(mut p) = between {
            std::mem::swap(&mut world.pos, &mut p);
            renderer.draw(&world, view.ox, view.oy, view.scale);
            std::mem::swap(&mut world.pos, &mut p);
        } else {
            renderer.draw(&world, view.ox, view.oy, view.scale);
        }
        // The wave paddle: a steel board at the left wall, on an arm back to the wall.
        if let Some(wave) = world.wave {
            let s = view.scale;
            let face = wave.x();
            let board = 2.0f32.min(face);
            let (top, h) = (view.oy, world.height * s);
            draw_rectangle(view.ox, top + h * 0.45, (face - board) * s, 1.2 * s, Color::from_rgba(70, 76, 88, 255));
            draw_rectangle(view.ox + (face - board) * s, top, board * s, h, Color::from_rgba(120, 128, 142, 255));
            draw_rectangle(view.ox + (face - 0.4) * s, top, 0.4 * s, h, Color::from_rgba(170, 178, 192, 255));
        }
        // Pins: a small silver head where each is.
        // Gravel, and rubble (loose stone, the same thing), as broken bits of the same rock:
        // rough chips of the stone's own colour, each its own shape (five to seven sides, any
        // way round, varied in size), with dark gaps between them, so a crack full of rubble
        // reads as broken stone rather than a tiled pattern (drawn as blobs it melted together
        // and into the rock; as neat pale hexagons it read as a honeycomb).
        {
            let r = crate::sim::RADIUS * view.scale;
            let gravel: Vec<usize> = (0..world.len()).filter(|&i| world.mat[i] == Material::Gravel || (world.mat[i] == Material::Stone && !world.is_solid(i))).collect();
            let hash = |i: usize, k: u32| ((i as u32).wrapping_mul(2654435761).wrapping_add(k.wrapping_mul(40503)) >> 16 & 0xff) as f32 / 255.0;
            let at = |i: usize| (view.ox + world.pos[i].x * view.scale, view.oy + world.pos[i].y * view.scale);
            // The dust first, under all of it, so the gaps between chips look powdery.
            for &i in &gravel {
                let (x, y) = at(i);
                draw_circle(x, y + r * 0.1, r * 1.3, Color::new(0.72, 0.68, 0.61, 0.10));
            }
            for &i in &gravel {
                let (x, y) = at(i);
                let (h1, h2, h3, h4) = (hash(i, 1), hash(i, 2), hash(i, 3), hash(i, 4));
                let [sr, sg, sb] = crate::scene::color(world.mat[i], world.tint[i], 0.0, world.temp[i]);
                let shade = 0.88 + 0.2 * h1;
                let sides = 5 + (h2 * 2.99) as u8;
                let rot = 360.0 * h3;
                let size = r * (0.9 + 0.3 * h4);
                draw_poly(x + r * 0.1, y + r * 0.15, sides, size * 1.05, rot, Color::new(0.0, 0.0, 0.0, 0.35));
                draw_poly(x, y, sides, size, rot, Color::new(sr * shade, sg * shade, sb * shade, 1.0));
                draw_poly(x - size * 0.22, y - size * 0.26, sides, size * 0.45, rot, Color::new(1.0, 0.98, 0.92, 0.10));
            }
        }
        // Bits of metal torn off on their own: jagged shards, each its own shape, so they read
        // as broken-off chunks, not as part of the piece they came from.
        {
            let r = crate::sim::RADIUS * view.scale;
            let mut linked = vec![false; world.len()];
            for l in &world.links {
                if l.rest >= 0.0 {
                    for e in [l.a as usize, l.b as usize] {
                        if let Some(x) = linked.get_mut(e) {
                            *x = true;
                        }
                    }
                }
            }
            let hash = |i: usize, k: u32| ((i as u32).wrapping_mul(2246822519).wrapping_add(k.wrapping_mul(3266489917)) >> 16 & 0xff) as f32 / 255.0;
            for i in 0..world.len() {
                if linked[i] || !world.mat[i].props().link.is_some_and(|l| l.plastic.is_some()) {
                    continue;
                }
                let (x, y) = (view.ox + world.pos[i].x * view.scale, view.oy + world.pos[i].y * view.scale);
                let (h1, h2, h3) = (hash(i, 1), hash(i, 2), hash(i, 3));
                let sides = 3 + (h1 * 2.999) as u8;
                let rot = h2 * 360.0;
                let size = r * (0.95 + 0.35 * h3);
                let base = crate::scene::color(world.mat[i], h1, 0.0, world.temp[i]);
                let t = 0.85 + 0.25 * h2;
                draw_poly(x + r * 0.1, y + r * 0.14, sides, size, rot, Color::new(0.0, 0.0, 0.0, 0.3));
                draw_poly(x, y, sides, size, rot, Color::new(base[0] * t, base[1] * t, base[2] * t, 1.0));
                draw_poly_lines(x, y, sides, size, rot, (0.08 * view.scale).max(1.0), Color::new(1.0, 1.0, 1.0, 0.25));
            }
        }
        // Cracks that haven't opened: one dark line along each (the stone is drawn solid
        // across them; see mesh.rs), each touching pair's share a short stroke across its gap.
        {
            let w = (0.3 * view.scale).max(1.5);
            let ink = Color::new(0.08, 0.07, 0.06, 0.85);
            // Strong where the crack is a clean narrow break, fading out where it crumbles into
            // debris. Each stroke is the shared edge of the two particles' cells, so
            // neighbouring strokes link up into one line.
            let half = crate::sim::DIAMETER / (2.0 * 3f32.sqrt());
            let (pairs, damage) = crate::mesh::cracks(&world);
            let mut strokes = Vec::new();
            for (a, b) in pairs {
                let d = damage[a].max(damage[b]);
                let strength = ((crate::mesh::CLEAN_CRACK - d) / 0.2).clamp(0.0, 1.0);
                if strength <= 0.0 {
                    continue;
                }
                let (pa, pb) = (world.pos[a], world.pos[b]);
                let mid = (pa + pb) * 0.5;
                let across = (pb - pa).perp().normalize_or_zero() * half;
                let (s, e) = (mid - across, mid + across);
                strokes.push((Vec2::new(view.ox + s.x * view.scale, view.oy + s.y * view.scale), Vec2::new(view.ox + e.x * view.scale, view.oy + e.y * view.scale), strength));
            }
            // Drawn as a groove, in layers so strokes don't overlap each other's: a soft shadow
            // spilling around it, the dark core, and the lower lip catching the light.
            let lip = Vec2::new(0.0, w * 0.9);
            for &(s, e, k) in &strokes {
                draw_line(s.x, s.y, e.x, e.y, w * 2.6, Color::new(0.0, 0.0, 0.0, 0.18 * k));
            }
            for &(s, e, k) in &strokes {
                draw_line(s.x + lip.x, s.y + lip.y, e.x + lip.x, e.y + lip.y, w * 0.6, Color::new(1.0, 0.96, 0.9, 0.16 * k));
            }
            for &(s, e, k) in &strokes {
                draw_line(s.x, s.y, e.x, e.y, w, Color::new(ink.r, ink.g, ink.b, ink.a * k));
            }
        }
        for p in world.pins.values() {
            let (x, y) = (view.ox + p.x * view.scale, view.oy + p.y * view.scale);
            let r = (view.scale * 0.8).clamp(3.0, 7.0);
            draw_circle(x + 1.0, y + 1.5, r + 1.0, Color::new(0.0, 0.0, 0.0, 0.45));
            draw_circle(x, y, r + 1.0, Color::new(0.2, 0.21, 0.24, 1.0));
            draw_circle(x, y, r, Color::new(0.78, 0.8, 0.84, 1.0));
            draw_circle(x - r * 0.3, y - r * 0.3, r * 0.35, Color::new(1.0, 1.0, 1.0, 0.85));
        }
        if shot.is_none() {
            // The brush (or the line or rectangle being drawn) as an outline.
            if let Some(area) = &shaped_area {
                draw_outline(area, &view, Color::new(1.0, 1.0, 1.0, 0.6));
            } else if !over_ui && c.tools[0] != Tool::Mic && clip_mode == ClipMode::Off {
                draw_outline(&here, &view, Color::new(1.0, 1.0, 1.0, 0.35));
            }
        }
        // Copy: the area being picked, highlighted. Paste: the copy, see-through, where it
        // would go. And what to do, at the top of the world.
        let on_screen = |p: SimVec| vec2(view.ox + p.x * view.scale, view.oy + p.y * view.scale);
        let highlight = |a: SimVec, b: SimVec| {
            let (lo, hi) = (on_screen(a.min(b)), on_screen(a.max(b)));
            draw_rectangle(lo.x, lo.y, hi.x - lo.x, hi.y - lo.y, Color::new(0.35, 0.6, 1.0, 0.14));
            draw_rectangle_lines(lo.x, lo.y, hi.x - lo.x, hi.y - lo.y, 1.5, Color::new(0.55, 0.78, 1.0, 0.9));
        };
        let hint = match clip_mode {
            ClipMode::Off => None,
            ClipMode::Select(start) => {
                if let Some(a) = start {
                    highlight(a, mouse);
                }
                Some("Copy: drag over what to copy   (Esc or right-click cancels)")
            }
            ClipMode::Paste => {
                if let Some(k) = &clipboard {
                    let o = mouse - k.size * 0.5;
                    let s = crate::sim::DIAMETER * view.scale;
                    for (p, m) in k.preview() {
                        let q = on_screen(o + p);
                        let col = material_color(m);
                        draw_rectangle(q.x - s * 0.5, q.y - s * 0.5, s, s, Color::new(col.r, col.g, col.b, 0.55));
                    }
                    highlight(o, o + k.size);
                }
                Some("Paste: click to put it down   (Esc or right-click cancels)")
            }
        };
        if let Some(text) = hint {
            let m = measure_text(text, None, 16, 1.0);
            let x = view.ox + world.width * view.scale * 0.5 - m.width * 0.5;
            let y = view.oy + 22.0;
            draw_rectangle(x - 10.0, y - 16.0, m.width + 20.0, 24.0, Color::new(0.08, 0.09, 0.11, 0.85));
            draw_text(text, x, y, 16.0, Color::new(0.85, 0.9, 1.0, 1.0));
        }        // The microphone (dimmed while sound is off).
        if let Some(m) = c.mic {
            draw_mic(vec2(view.ox + m.x * view.scale, view.oy + m.y * view.scale), view.scale, c.sound_on);
        }
        render_ms.add(t_render.elapsed().as_secs_f32() * 1000.0);

        // --- The UI ------------------------------------------------------------------------
        let probe = (0..world.len())
            .filter(|_| !over_ui)
            .min_by(|&a, &b| world.pos[a].distance_squared(mouse).total_cmp(&world.pos[b].distance_squared(mouse)))
            .filter(|&i| world.pos[i].distance(mouse) < 2.0)
            .map(|i| match world.mat[i] {
                Material::Clone | Material::Void => crate::machines::describe(world.mat[i], world.kit_of(i), world.flow_of(i)),
                // (A particle soaking up the heat to boil or melt shows the point it holds at.)
                m => {
                    let t = world.temp[i];
                    let note = crate::thermal::changing(m, t).map(|n| format!(" ({n})")).unwrap_or_default();
                    format!("{} {}{note}", m.name(), scene::temperature_text(crate::thermal::felt(m, t)))
                }
            })
            .unwrap_or_default();
        // The air under the cursor: its temperature, pressure and what gas is in it (GPU engine).
        let air = (!over_ui && crate::gpu::active()).then(|| world.gas.cell(mouse)).flatten().map(|k| {
            let g = &world.gas;
            let atm = crate::gas::atmospheres(g.b[k][3]);
            let gas = crate::gas::GASES
                .iter()
                .map(|&(m, f, ch)| (m, g.field(f)[k][ch]))
                .filter(|&(_, a)| a > 0.02)
                .max_by(|a, b| a.1.total_cmp(&b.1))
                .map(|(m, _)| format!(", {}", m.name().to_lowercase()))
                .unwrap_or_default();
            format!("air {}, {atm:.2} atm{gas}", scene::temperature_text(g.b[k][0]))
        });
        let pressure = world.air.pressure_at(mouse);
        let probe = if let Some(air) = air {
            if probe.is_empty() { air } else { format!("{probe}
{air}") }
        } else if over_ui || pressure.abs() < 20.0 {
            probe
        } else if probe.is_empty() {
            format!("air pressure {pressure:+.0}")
        } else {
            format!("{probe}   air {pressure:+.0}")
        };
        if show_ui {
            let audio = match &output {
                _ if audio_failed => AudioState::NoDevice,
                Some(o) => AudioState::Playing(o.level()),
                None => AudioState::Idle,
            };
            let info = hud::Info {
                fps: get_fps(),
                speed: sim_speed.0,
                cursor: vec2(mx, my),
                particles: world.len(),
                probe,
                world: Rect::new(view.ox, view.oy, world.width * view.scale, world.height * view.scale),
                update: updater.state(),
            };
            hud.creations = library.items.iter().map(|k| (k.name.clone(), k.builtin)).collect();
            hud.has_clip = clipboard.as_ref().is_some_and(|k| !k.is_empty());
            let act = hud::draw(&mut ui, &mut hud, &mut c, &mut renderer.style, &mut world.params, &mut world.wave, &history, audio, &info);
            step_once |= act.step;
            undo |= act.undo;
            redo |= act.redo;
            if act.load_scene.is_some() {
                load_scene = act.load_scene;
            }
            // A creation picked: it is on the clipboard, following the cursor to be put down.
            if let Some(k) = act.pick_creation.and_then(|k| library.items.get(k)) {
                clipboard = Some(k.clip.clone());
                clip_mode = ClipMode::Paste;
            }
            if let (Some(name), Some(k)) = (&act.save_creation, &clipboard) {
                let _ = library.save(name, k);
            }
            if let Some(k) = act.delete_creation {
                library.delete(k);
            }
            if act.density.is_some() {
                density_change = act.density;
            }
            if act.size.is_some() {
                size_change = act.size;
            }
            if act.update_check {
                updater.check();
            }
            if act.update_open {
                crate::update::open_release_page();
            }
        }
        if undo {
            history.undo(&mut world);
        } else if redo {
            history.redo(&mut world);
        }
        if let Some(k) = load_scene {
            // (Leaving the wave tank for a scene of the normal kind: back to the normal size.)
            let leaving = SCENES[c.scene].2.is_some() && c.size == SCENES[c.scene].2 && SCENES[k].2.is_none();
            if k != 1 {
                c.scene = k;
            }
            // A scene with a size of its own (the wave tank) gets a new world that size, and
            // no undo across it.
            match SCENES[k].2 {
                Some((w, h)) if c.size_now != (w, h) => {
                    let mut fresh = World::new(w as f32, h as f32);
                    fresh.params = world.params.clone();
                    world = fresh;
                    if let Some(g) = gpu.as_mut() {
                        g.set_size(world.width, world.height);
                    }
                    c.size = Some((w, h));
                    history = History::new();
                }
                None if leaving => {
                    world = world_of_density(c.density, &world);
                    if let Some(g) = gpu.as_mut() {
                        g.set_size(world.width, world.height);
                    }
                    c.size = None;
                    history = History::new();
                }
                _ => history.record(&world),
            }
            build_scene(&mut world, k);
            world.sound.silence();
        }
        // A new density, or a world size typed in: a new, empty world (R builds the scene in
        // it), and no undo across it: the old world's particles don't fit the new one.
        let resized = if let Some(k) = density_change.take() {
            c.density = k;
            c.size = None;
            Some(world_of_density(k, &world))
        } else if let Some((w, h)) = size_change.take() {
            c.size = Some((w, h));
            let mut fresh = World::new(w as f32, h as f32);
            fresh.params = world.params.clone();
            Some(fresh)
        } else {
            None
        };
        if let Some(fresh) = resized {
            world = fresh;
            if let Some(g) = gpu.as_mut() {
                g.set_size(world.width, world.height);
            }
            build_scene(&mut world, 1);
            history = History::new();
            world.sound.silence();
        }
        c.size_now = (world.width.round() as u32, world.height.round() as u32);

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
        // `--timings`: where the time goes, printed once a second.
        if timings && get_frame_time() > 0.0 && (get_time() * 1.0) as u64 != timings_last {
            timings_last = (get_time() * 1.0) as u64;
            let s = last_stats;
            println!(
                "{} particles | present {:.1} ms | frame {:.1} ms | sim {:.1} ms (grid {:.1} neighbours {:.1} density {:.1} solve {:.1} velocity {:.1} heat+air {:.1}) | draw {:.1} ms | rest {:.1} ms",
                world.len(),
                present_ms.0,
                frame_ms.0,
                sim_ms.0,
                s.grid_ms,
                s.neighbors_ms,
                s.density_ms,
                s.solve_ms,
                s.integrate_ms,
                s.heat_ms,
                render_ms.0,
                frame_ms.0 - sim_ms.0 - render_ms.0
            );
        }
        if c.paused && shot.is_none() {
            let t = "PAUSED";
            let m = measure_text(t, None, 22, 1.0);
            draw_text(t, view.ox + world.width * view.scale - m.width - 14.0, view.oy + 28.0, 22.0, ui::ACCENT);
        }

        // --- Simulation: fixed 60 Hz steps ----------------------------------------------
        // If a step costs more than a frame, run one step per frame (slow motion) rather than
        // falling further and further behind. The step is always the same length (the solver
        // turns its corrections into velocity by dividing by it, so shorter steps made packed
        // water and piles jump): slowed down (time scale below 1) steps just come less often,
        // and the drawing slides between them; sped up, more steps run.
        let sim_dt = DT;
        // The microphone listens (the sound card opens the first time one is placed).
        // (No sound on the GPU engine yet.)
        if crate::gpu::active() {
            c.mic = None;
        }
        world.sound.mic = c.mic;
        (world.makes, world.eats, world.flow) = (c.makes, c.eats, c.flow);
        world.sound.on = c.sound_on;
        world.sound.show = renderer.style == Style::Sound;
        if c.mic.is_some() && c.sound_on && output.is_none() && !audio_failed && shot.is_none() {
            output = crate::audio::Output::open();
            audio_failed = output.is_none();
        }
        let mut steps = 0u32;
        if gpu_loading.is_some() {
            // (Nothing moves until the GPU engine is ready.)
        } else if step_once || shot.is_some() {
            step_world(&mut world, &mut gpu, sim_dt);
            steps += 1;
            last_stats = world.stats;
        } else if !c.paused {
            accumulator = (accumulator + frame_dt * c.time_scale).min(DT * 4.0);
            let budget = Instant::now();
            while accumulator >= DT {
                let t = Instant::now();
                step_world(&mut world, &mut gpu, sim_dt);
                steps += 1;
                sim_ms.add(t.elapsed().as_secs_f32() * 1000.0);
                last_stats = world.stats;
                accumulator -= DT;
                if budget.elapsed().as_secs_f32() > DT * 0.75 {
                    accumulator = 0.0;
                    break;
                }
            }
            // (Against the time scale asked for: slow motion picked on purpose isn't "behind".)
            if frame_dt > 0.0 && c.time_scale > 0.0 {
                sim_speed.add((steps as f32 * DT / (frame_dt * c.time_scale)).min(1.0));
            }
        }

        // What the mic heard this frame, to the speakers: every strike that arrived, and the
        // loudest of the continuous sounds over the steps run, played over this frame, pitched
        // by how fast the simulation ran against real time.
        let heard = world.sound.take_frames();
        // (In slow motion most frames run no step: the continuous sounds carry on as they were
        // rather than fading between steps.)
        if let (Some(o), true, false) = (&output, heard.is_empty(), c.paused) {
            if c.time_scale < 0.999 && c.mic.is_some() {
                let held = crate::sound::Heard { strikes: Vec::new(), texture: last_heard.0, enclosure: last_heard.1, pressure: Vec::new() };
                o.push(crate::audio::Control { heard: held, speed: c.time_scale, volume: c.volume, seconds: frame_dt.clamp(1e-3, 0.1) });
            }
        }
        if let (Some(o), false) = (&output, heard.is_empty()) {
            let mut all = crate::sound::Heard::default();
            for h in heard {
                all.strikes.extend(h.strikes);
                all.pressure.extend(h.pressure);
                for ear in 0..2 {
                    for k in 0..crate::sound::TEXTURES {
                        all.texture[ear][k] = all.texture[ear][k].max(h.texture[ear][k]);
                    }
                }
                all.enclosure = h.enclosure;
            }
            // How fast the simulation runs against real time: the time scale, or slower if the
            // steps can't keep up.
            let ran = steps as f32 * sim_dt;
            let speed = if c.time_scale < 0.999 { c.time_scale } else { ran / frame_dt.max(1e-3) };
            last_heard = (all.texture, all.enclosure);
            o.push(crate::audio::Control { heard: all, speed, volume: c.volume, seconds: frame_dt.clamp(1e-3, 0.1) });
        }

        // --- Screenshot mode: run N frames, save the screen, quit -----------------------
        if let Some((path, frames)) = &shot {
            shot_frame += 1;
            // `--blast x,y[,power]`: a blast there one second in (to see things break).
            if shot_frame == 60 {
                if let Some(k) = args.iter().position(|a| a == "--blast") {
                    let v: Vec<f32> = args.get(k + 1).map(|s| s.split(',').filter_map(|x| x.parse().ok()).collect()).unwrap_or_default();
                    if v.len() >= 2 {
                        world.blast(SimVec::new(v[0], v[1]), 6.0, v.get(2).copied().unwrap_or(40000.0));
                    }
                }
                // `--lightning x,y`: lightning aimed there.
                if let Some(k) = args.iter().position(|a| a == "--lightning") {
                    let v: Vec<f32> = args.get(k + 1).map(|s| s.split(',').filter_map(|x| x.parse().ok()).collect()).unwrap_or_default();
                    if v.len() >= 2 {
                        world.lightning(SimVec::new(v[0], v[1]));
                    }
                }
                // `--plasma x,y[,r]`: a ball of plasma there (to see it glow).
                if let Some(k) = args.iter().position(|a| a == "--plasma") {
                    let v: Vec<f32> = args.get(k + 1).map(|s| s.split(',').filter_map(|x| x.parse().ok()).collect()).unwrap_or_default();
                    if v.len() >= 2 {
                        world.spawn_in(&crate::brush::Area::circle(SimVec::new(v[0], v[1]), v.get(2).copied().unwrap_or(10.0)), Material::Plasma);
                    }
                }
            }
            if shot_frame >= *frames {
                get_screen_data().export_png(path);
                return;
            }
        }

        // The loading screen, over everything, while the GPU engine starts.
        if gpu_loading.is_some() {
            crate::loading::draw(get_time());
        }
        let tp = Instant::now();
        next_frame().await;
        if timings {
            present_ms.add(tp.elapsed().as_secs_f32() * 1000.0);
        }
        if frame_due {
            crate::frame::install();
            frame_due = false;
        }
    }
}
