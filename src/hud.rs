//! The game's UI around the world: a top bar (views, search, creations, scenes, settings), a
//! rail of tools on the left, a rail of material categories on the right, a strip above the
//! bottom bar of the picked category's materials (as in Powder Toy), a bottom bar (what each
//! mouse button holds, the brush, and at the right the stats and playback: time, undo, reset),
//! a small card for what is under the cursor, and the settings, scenes and search pop-ups.
//! Built for finding things: everything is grouped, named on hover and searchable.

use super::*;
use crate::catalog::{self, Category};
use crate::icons::{self, Icon};
use crate::machines::{self, Kit};

/// Bar sizes (pixels): the title strip (Crucible's own frame: its name and the window's
/// buttons, the rest of it free to drag the window by), the toolbar under it, the bottom bar,
/// and the rails (one each side).
const TITLE: f32 = 30.0;
const TOOLBAR: f32 = 40.0;
pub(super) const BOTTOM: f32 = 38.0;
/// The strip of the open category's materials, above the bottom bar (as in Powder Toy).
pub(super) const STRIP: f32 = 34.0;
/// Each material's block on the strip, and the gap between them.
const ELEMENT_W: f32 = 54.0;
const ELEMENT_GAP: f32 = 4.0;

/// The bottom of the world on screen: the top of the strip.
fn floor_y() -> f32 {
    screen_height() - BOTTOM - STRIP
}

/// The strip, between the rails.
fn strip_rect() -> Rect {
    Rect::new(RAIL, floor_y(), screen_width() - 2.0 * RAIL, STRIP)
}

/// The title strip's height (none with Windows' own frame, which has its own title bar).
fn title() -> f32 {
    if crate::frame::custom() { TITLE } else { 0.0 }
}

/// The height of everything along the top (the title strip and the toolbar).
pub(super) fn top() -> f32 {
    title() + TOOLBAR
}
pub(super) const RAIL: f32 = 48.0;

/// The tools, with their keys and icons (always showing, down the left rail). (The microphone
/// is hidden for now, as is the sound view.)
const TOOLS: [(Tool, &str, &str, Icon); 8] = [
    (Tool::Temperature, "Temperature", "H", Icon::Heat),
    (Tool::Erase, "Erase", "E", Icon::Erase),
    (Tool::Fling, "Fling", "G", Icon::Fling),
    (Tool::Drag, "Drag", "D", Icon::Drag),
    (Tool::Wind, "Wind", "W", Icon::Wind),
    (Tool::Pressure, "Pressure", "P", Icon::Pressure),
    (Tool::Spark, "Spark", "K", Icon::Spark),
    (Tool::Lightning, "Lightning", "L", Icon::Lightning),
];

/// The views, in key order (the readouts from 3).
pub(super) const VIEWS: [(Style, &str, Icon); 5] = [
    (Style::Smooth, "Normal: no readout", Icon::ViewNormal),
    (Style::Heat, "Heat   3", Icon::ViewHeat),
    (Style::Stress, "Stress: how hard each bond pulls or pushes   4", Icon::ViewStress),
    (Style::Air, "Air: pressure and wind   5", Icon::ViewAir),
    (Style::Flow, "Flow: how everything moves   6", Icon::ViewFlow),
];
/// The looks: shaded, or a flat square per particle.
const LOOKS: [&str; 2] = ["Shaders", "Pixel"];
/// Width of each look's half of the switch.
const LOOK_W: f32 = 64.0;

/// The right rail's icons: the material categories.
/// How often (seconds) the frame rate readout changes.
const FPS_EVERY: f32 = 0.5;

const RAIL_ICONS: [Icon; 9] = [Icon::Powder, Icon::Liquids, Icon::Solid, Icon::Flexible, Icon::Fire, Icon::Gas, Icon::Electricity, Icon::Radiation, Icon::Special];

/// Whether a tool (or material) can be used now: on the GPU engine, only what it does so far
/// (see gpu.rs); the rest show greyed out.
pub(super) fn tool_ok(t: Tool) -> bool {
    match t {
        Tool::Paint(m) => crate::gpu::usable(m),
        Tool::Erase | Tool::Fling | Tool::Drag | Tool::Temperature | Tool::Wind | Tool::Spark | Tool::Lightning => true,
        // (Only the GPU engine's air holds a pressure to set.)
        Tool::Pressure => crate::gpu::active(),
        _ => !crate::gpu::active(),
    }
}

/// Dims a button that can't be used yet.
fn dim(r: Rect) {
    ui::fill(r, Color::new(ui::th().bg.r, ui::th().bg.g, ui::th().bg.b, 0.72));
}

/// The mouse button whose material Alt + scroll steps through the states of (and the key
/// shows): the left one, or the first holding a material.
pub(super) fn state_slot(tools: &[Tool; 3]) -> Option<usize> {
    (0..3).find(|&k| k == 0 && matches!(tools[0], Tool::Paint(_))).or_else(|| (0..3).find(|&k| matches!(tools[k], Tool::Paint(_))))
}

#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub(super) enum Popover {
    #[default]
    None,
    Settings,
    Scenes,
    Creations,
}

/// What is open in the UI.
#[derive(Default)]
pub(super) struct Hud {
    /// The category whose materials the strip shows (None: the first).
    pub open: Option<usize>,
    /// How far the strip is scrolled (pixels), when its materials don't all fit.
    scroll: f32,
    /// The material just picked from the strip, and when (its name and description show for
    /// a moment).
    shown: Option<(Material, f64)>,
    /// Whether the Clone and Void settings show (one of them is on a mouse button, or its
    /// list is being picked).
    kit_on: [bool; 2],
    /// The states key: the family it shows, and where along it the highlight is (eased
    /// towards the state held, so stepping through them slides).
    key_family: Option<&'static str>,
    key_at: f32,
    pub popover: Popover,
    /// Typing into the search.
    pub searching: bool,
    pub query: String,
    /// A name to show by the cursor this frame (hover help).
    /// The tooltip: its text, where it goes, and its top if it won't fit there (above what
    /// it's for, so it doesn't cover it).
    tip: Option<(String, Vec2, f32)>,
    /// The material grid beside the Build panel, for Clone's Makes or Void's Eats list.
    pub picking: Option<Material>,
    /// The Makes and Eats lists as last drawn (for sizing the panel).
    kits: [Kit; 2],
    /// The creations (name, built in), set by the app each frame, and whether there is a copy
    /// on the clipboard to save.
    pub creations: Vec<(String, bool)>,
    pub has_clip: bool,
    /// Typing a name to save the clipboard as.
    pub naming: bool,
    pub creation_name: String,
    /// Typing a world size in Settings: which box (0 width, 1 height), and what's in them.
    size_edit: Option<usize>,
    /// A world size box being dragged left or right: which, where the mouse went down, and
    /// the number it started at.
    size_scrub: Option<(usize, f32, i32)>,
    /// The frame rate shown, and the frames and time counted toward the next reading (it
    /// changes every `FPS_EVERY` seconds, the average over that time, so it can be read).
    fps_shown: i32,
    fps_count: (u32, f32),
    size_text: [String; 2],
    size_apply: bool,
    save_now: bool,
    /// Crucible's mark, drawn once (see brand.rs).
    mark: Option<Texture2D>,
    /// The temperature gauge's panel, while it shows (the temperature tool is on a button).
    gauge: Option<Rect>,
    /// How much the gauge shows (1: all of it, while the mouse is on it; faint otherwise).
    gauge_seen: f32,
    /// The Spark tool's settings, while they show (the tool is on a button).
    spark_panel: Option<Rect>,
    /// The pressure gauge's panel, while it shows (the Pressure tool is on a button), and how
    /// much it shows (as `gauge_seen`).
    press_gauge: Option<Rect>,
    press_seen: f32,
    /// The wave machine's controls, while they show (the world has a wave paddle).
    wave_panel: Option<Rect>,
    /// The hover card's opacity slider was moved: remember it once it's let go.
    card_dirty: bool,
}

/// One cell of a Makes or Eats row.
#[derive(Clone, Copy, PartialEq)]
enum KitCell {
    Label,
    All,
    Has(Material),
    Add,
}

/// A Makes or Eats row's cells: its label, what is on the list ("All" for a void that eats
/// everything), and the "+" that opens the grid.
fn kit_cells(kit: Kit, void: bool) -> Vec<KitCell> {
    let mut v = vec![KitCell::Label];
    if void && kit == machines::ALL {
        v.push(KitCell::All);
    } else {
        v.extend(machines::materials(kit).into_iter().filter(|&m| machines::movable(m)).map(KitCell::Has));
    }
    v.push(KitCell::Add);
    v
}

const KIT_COLS: usize = 3;
const CHIP_H: f32 = 22.0;

/// Rows of chips a Makes or Eats row takes.
fn kit_rows(kit: Kit, void: bool) -> usize {
    kit_cells(kit, void).len().div_ceil(KIT_COLS)
}

/// What can go on a list: everything that moves.
fn kit_choices() -> Vec<Material> {
    Material::ALL.into_iter().filter(|&m| machines::movable(m)).collect()
}

/// One search result: a material or a tool.
#[derive(Clone, Copy, PartialEq)]
enum Found {
    Material(Material),
    Tool(Tool, &'static str),
}

impl Hud {
    /// The screen areas the UI covers this frame (the mouse over them isn't in the world).
    pub fn covers(&self) -> Vec<Rect> {
        let (w, h) = (screen_width(), screen_height());
        let mut r = vec![Rect::new(0.0, 0.0, w, top()), Rect::new(0.0, h - BOTTOM, w, BOTTOM), Rect::new(0.0, top(), RAIL, h - top() - BOTTOM), Rect::new(w - RAIL, top(), RAIL, h - top() - BOTTOM), strip_rect()];
        if let Some(k) = self.kit_rect() {
            r.push(k);
        }
        if let Some(p) = self.picker_rect() {
            r.push(p);
        }
        if let Some(g) = self.gauge {
            r.push(g);
        }
        if let Some(g) = self.spark_panel {
            r.push(g);
        }
        if let Some(g) = self.press_gauge {
            r.push(g);
        }
        if let Some(g) = self.wave_panel {
            r.push(g);
        }
        match self.popover {
            Popover::Settings => r.push(settings_rect()),
            Popover::Scenes => r.push(scenes_rect()),
            Popover::Creations => r.push(self.creations_rect()),
            Popover::None => {}
        }
        if self.searching {
            r.push(self.results_rect());
        }
        r
    }

    /// A pop-up (settings, scenes, search) is open: a click anywhere else closes it, and doesn't
    /// paint.
    pub fn has_popup(&self) -> bool {
        self.popover != Popover::None || self.searching
    }

    /// The mouse went down at `at`: close a pop-up it isn't on. True if one closed (so the
    /// click is used up).
    pub fn click_away(&mut self, at: Vec2) -> bool {
        let mut closed = false;
        let on = |r: Rect| r.contains(at);
        if self.popover != Popover::None {
            let (area, toggle) = match self.popover {
                Popover::Settings => (settings_rect(), top_layout().gear),
                Popover::Creations => (self.creations_rect(), top_layout().creations),
                _ => (scenes_rect(), top_layout().scenes),
            };
            if !on(area) && !on(toggle) {
                self.popover = Popover::None;
                self.naming = false;
                closed = true;
            }
        }
        if self.searching && !on(top_layout().search) && !on(self.results_rect()) {
            self.close_search();
            closed = true;
        }
        if let Some(p) = self.picker_rect() {
            if !on(p) && !self.kit_rect().is_some_and(|k| on(k)) {
                self.picking = None;
                closed = true;
            }
        }
        closed
    }

    /// Esc: close the search, else a pop-up, else the Makes / Eats grid.
    pub fn escape(&mut self) {
        if self.searching {
            self.close_search();
        } else if self.popover != Popover::None {
            self.popover = Popover::None;
            self.naming = false;
        } else {
            self.picking = None;
        }
    }

    pub fn open_search(&mut self) {
        self.searching = true;
        self.query.clear();
        // (The key that opened it isn't typed into it.)
        while get_char_pressed().is_some() {}
    }

    fn close_search(&mut self) {
        self.searching = false;
        self.query.clear();
    }

    /// Typing into the search (call once a frame, before the shortcuts). True while it has the
    /// keyboard: every other shortcut is off.
    pub fn keyboard(&mut self, c: &mut Controls) -> bool {
        // Naming a creation to save.
        if self.naming && self.popover == Popover::Creations {
            while let Some(ch) = get_char_pressed() {
                if !ch.is_control() && self.creation_name.chars().count() < 32 {
                    self.creation_name.push(ch);
                }
            }
            if is_key_pressed(KeyCode::Backspace) {
                self.creation_name.pop();
            }
            if is_key_pressed(KeyCode::Escape) {
                self.naming = false;
            } else if is_key_pressed(KeyCode::Enter) || is_key_pressed(KeyCode::KpEnter) {
                self.save_now = true;
            }
            return true;
        }
        self.naming = false;
        // Typing a world size: digits, Backspace, Tab to the other box, Enter applies.
        if self.popover != Popover::Settings {
            self.size_edit = None;
        }
        if let Some(k) = self.size_edit {
            while let Some(ch) = get_char_pressed() {
                if ch.is_ascii_digit() && self.size_text[k].len() < 4 {
                    self.size_text[k].push(ch);
                }
            }
            if is_key_pressed(KeyCode::Backspace) {
                self.size_text[k].pop();
            }
            if is_key_pressed(KeyCode::Tab) {
                self.size_edit = Some(1 - k);
            }
            if is_key_pressed(KeyCode::Escape) {
                self.size_edit = None;
            } else if is_key_pressed(KeyCode::Enter) || is_key_pressed(KeyCode::KpEnter) {
                self.size_apply = true;
                self.size_edit = None;
            }
            return true;
        }
        if !self.searching {
            while get_char_pressed().is_some() {}
            return false;
        }
        while let Some(ch) = get_char_pressed() {
            if !ch.is_control() && self.query.len() < 24 {
                self.query.push(ch);
            }
        }
        if is_key_pressed(KeyCode::Backspace) {
            self.query.pop();
        }
        if is_key_pressed(KeyCode::Escape) {
            self.close_search();
        } else if is_key_pressed(KeyCode::Enter) || is_key_pressed(KeyCode::KpEnter) {
            if let Some(f) = self.results().first() {
                c.tools[0] = match *f {
                    Found::Material(m) => Tool::Paint(m),
                    Found::Tool(t, _) => t,
                };
            }
            self.close_search();
        }
        true
    }

    /// What the search finds: materials (by their name or their substance's), then tools.
    fn results(&self) -> Vec<Found> {
        let q = self.query.trim().to_lowercase();
        if q.is_empty() {
            return Vec::new();
        }
        let mut out: Vec<Found> = catalog::search(&q, 64).into_iter().filter(|&m| crate::gpu::usable(m)).take(MAX_RESULTS).map(Found::Material).collect();
        for (t, name, _, _) in TOOLS {
            if name.to_lowercase().contains(&q) && tool_ok(t) {
                out.push(Found::Tool(t, name));
            }
        }
        out.truncate(MAX_RESULTS);
        out
    }

    /// The creations pop-up: a row per creation, then the name box and Save.
    fn creations_rect(&self) -> Rect {
        let t = top_layout();
        let w = 300.0;
        let rows = self.creations.len() as f32;
        Rect::new((t.creations.x + t.creations.w - w).max(RAIL + 4.0), top() + 4.0, w, 34.0 + rows * (ROW + 3.0) + 82.0)
    }

    fn results_rect(&self) -> Rect {
        let s = top_layout().search;
        let n = self.results().len().max(1) as f32;
        Rect::new(s.x, s.y + s.h + 4.0, s.w, n * (ROW + 3.0) + 8.0)
    }

    /// The Clone and Void settings (what each makes or eats, and Clone's flow), at the bottom
    /// right over the world, above the line naming the material; None when neither shows.
    fn kit_rect(&self) -> Option<Rect> {
        let mut tall = 8.0;
        for k in 0..2 {
            if self.kit_on[k] {
                tall += KIT_HEAD + kit_rows(self.kits[k], k == 1) as f32 * (CHIP_H + 3.0) + 6.0;
                if k == 0 {
                    tall += CHIP_H + 3.0;
                }
            }
        }
        (tall > 8.0).then(|| Rect::new(screen_width() - RAIL - 6.0 - PANEL_W, floor_y() - 32.0 - tall, PANEL_W, tall))
    }

    /// The material grid for a Makes or Eats list, beside the Clone / Void settings.
    fn picker_rect(&self) -> Option<Rect> {
        self.picking?;
        let panel = self.kit_rect()?;
        let n = kit_choices().len() + 1;
        let rows = n.div_ceil(KIT_COLS) as f32;
        let pw = 3.0 * 104.0 + 16.0 + 6.0;
        let ph = 30.0 + rows * (ROW + 3.0) + 6.0;
        // (Its bottom level with the panel's.)
        let y = (panel.y + panel.h - ph).max(top() + 6.0);
        Some(Rect::new(panel.x - 6.0 - pw, y, pw, ph))
    }

    fn tip(&mut self, text: impl Into<String>, at: Vec2) {
        self.tip = Some((text.into(), at, at.y - 30.0));
    }

    /// A tooltip under the control `r`, or above it when there's no room below.
    fn tip_under(&mut self, text: impl Into<String>, r: Rect) {
        self.tip = Some((text.into(), vec2(r.x, r.y + r.h + 4.0), r.y - 26.0));
    }
}

const ROW: f32 = 26.0;
/// The heading over each of Clone's and Void's settings.
const KIT_HEAD: f32 = 22.0;
const PANEL_W: f32 = 236.0;
const MAX_RESULTS: usize = 8;
/// Settings pop-up width and height, and the scenes pop-up's grid.
const SETTINGS_W: f32 = 340.0;
const SETTINGS_H: f32 = 756.0;
const SCENE_W: f32 = 96.0;

/// Where the top bar's controls sit (shared by drawing and by hit-testing).
struct TopLayout {
    search: Rect,
    looks: [Rect; 2],
    views: [Rect; VIEWS.len()],
    gear: Rect,
    scenes: Rect,
    creations: Rect,
    /// The window's own minimise, maximise and close (with Crucible's own frame, see frame.rs).
    window: Option<[Rect; 3]>,
}

/// Width of each window button.
const WINDOW_BUTTON: f32 = 46.0;

fn top_layout() -> TopLayout {
    let w = screen_width();
    let (y, bh) = (title() + 7.0, TOOLBAR - 14.0);
    let b = |x: f32, w: f32| Rect::new(x, y, w, bh);
    let window = crate::frame::custom().then(|| std::array::from_fn(|k| Rect::new(w - WINDOW_BUTTON * (3 - k) as f32, 0.0, WINDOW_BUTTON, TITLE)));
    // The views at the left; the settings at the far right, with Creations and Scenes left
    // of it; the search in the middle of the bar (or of the room left between them).
    // (The look switch, then the readouts as one joined row of icons.)
    let looks = std::array::from_fn(|k| b(8.0 + k as f32 * LOOK_W, LOOK_W));
    let vx = 8.0 + 2.0 * LOOK_W + 12.0;
    let vw = bh + 6.0;
    let views = std::array::from_fn(|k| b(vx + k as f32 * vw, vw));
    let gear = b(w - 8.0 - 34.0, 34.0);
    let scenes = b(gear.x - 6.0 - 88.0, 88.0);
    let creations = b(scenes.x - 6.0 - 106.0, 106.0);
    let (left, right) = (vx + VIEWS.len() as f32 * vw + 16.0, creations.x - 16.0);
    let sw = (right - left).min(280.0).max(120.0);
    let search = b((w * 0.5 - sw * 0.5).clamp(left, (right - sw).max(left)), sw);
    TopLayout { search, looks, views, gear, scenes, creations, window }
}

/// Where the playback controls sit, at the right of the bottom bar: right to left from the
/// corner, play, step, the time, undo, redo, reset and clear (the stats to their left).
struct PlayLayout {
    play: Rect,
    step: Rect,
    time_label: Vec2,
    time: Rect,
    undo: Rect,
    redo: Rect,
    reset: Rect,
    clear: Rect,
}

fn play_layout() -> PlayLayout {
    let (w, h) = (screen_width(), screen_height());
    let (y, bh) = (h - BOTTOM + 7.0, BOTTOM - 14.0);
    let b = |x: f32, w: f32| Rect::new(x, y, w, bh);
    let o = w - 452.0;
    PlayLayout {
        clear: b(o + 8.0, 32.0),
        reset: b(o + 44.0, 32.0),
        redo: b(o + 88.0, 32.0),
        undo: b(o + 124.0, 32.0),
        time: b(o + 172.0, 110.0),
        time_label: vec2(o + 292.0, y + bh * 0.5 + 5.0),
        step: b(o + 376.0, 32.0),
        play: b(o + 412.0, 32.0),
    }
}

fn settings_rect() -> Rect {
    let t = top_layout();
    Rect::new((t.gear.x + t.gear.w - SETTINGS_W).max(RAIL + 4.0), top() + 4.0, SETTINGS_W, SETTINGS_H)
}

fn scenes_rect() -> Rect {
    let t = top_layout();
    let rows = SCENES.len().div_ceil(3) as f32;
    let w = 3.0 * SCENE_W + 4.0 * 4.0;
    Rect::new((t.scenes.x + t.scenes.w - w).max(RAIL + 4.0), top() + 4.0, w, rows * (ROW + 4.0) + 8.0)
}

/// A button showing an icon (and its name when hovered). True when clicked.
fn icon_button(ui: &mut Ui, hud: &mut Hud, r: Rect, icon: Icon, name: &str, active: bool, enabled: bool) -> bool {
    let clicked = if enabled { ui.button(r, "", active) } else { ui.button_if(r, "", false) };
    let col = if !enabled { Color::new(ui::th().muted.r, ui::th().muted.g, ui::th().muted.b, 0.5) } else if active { ui::th().lit } else { ui::th().text };
    icons::draw(icon, vec2(r.x + r.w * 0.5, r.y + r.h * 0.5), r.h * 0.62, col);
    if ui.over(r) {
        hud.tip_under(name, r);
    }
    clicked
}

/// A panel's background.
fn panel(r: Rect) {
    ui::window(r, 1.0);
}

/// What the hover card shows.
pub(super) struct Info {
    pub fps: i32,
    /// How fast the simulation keeps up with real time (below 1: its steps cost more than a
    /// frame, so everything moves in slow motion).
    pub speed: f32,
    /// The mouse, on screen (the hover card sits beside it).
    pub cursor: Vec2,
    pub particles: usize,
    /// What is under the cursor (empty: nothing).
    pub probe: String,
    /// The world's rectangle on screen.
    pub world: Rect,
    /// Where updating Crucible is at (see update.rs).
    pub update: crate::update::State,
}

/// Draw and handle the whole UI for this frame.
pub(super) fn draw(ui: &mut Ui, hud: &mut Hud, c: &mut Controls, style: &mut Style, pixel: &mut bool, params: &mut Params, wave: &mut Option<crate::sim::WavePaddle>, breeze: &mut Option<crate::sim::Breeze>, history: &History, audio: AudioState, info: &Info) -> Actions {
    let mut act = Actions::default();
    hud.tip = None;
    let (w, h) = (screen_width(), screen_height());

    // The hover card, beside the cursor (kept on screen).
    if !info.probe.is_empty() {
        let lines: Vec<&str> = info.probe.lines().collect();
        let wide = lines.iter().map(|l| ui::measure(l, (16) as f32).width).fold(0.0, f32::max);
        let (cw, ch) = (wide + 18.0, 8.0 + 20.0 * lines.len() as f32);
        let mut x = info.cursor.x + 18.0;
        let mut y = info.cursor.y + 18.0;
        // (Kept clear of the bars, which are drawn over it: past the strip it goes above the
        // cursor instead, past the right rail to its left.)
        if x + cw > w - RAIL - 4.0 {
            x = info.cursor.x - 18.0 - cw;
        }
        if y + ch > floor_y() - 4.0 {
            y = info.cursor.y - 18.0 - ch;
        }
        let r = Rect::new(x.max(RAIL + 4.0), y.max(top() + 4.0), cw, ch);
        ui::window(r, ui::card().opacity);
        for (n, l) in lines.iter().enumerate() {
            ui::text(l, r.x + 9.0, r.y + 18.0 + 20.0 * n as f32, 16.0, if n == 0 { ui::th().text } else { ui::th().muted });
        }
    }

    // --- The states key, at the world's top left: the held material among its family's
    // states, coolest at the top, hottest at the bottom (Alt + scroll steps through them; the
    // highlight slides along). Faint, so the world shows through. ---
    if let Some(Tool::Paint(m)) = state_slot(&c.tools).map(|k| c.tools[k]) {
        let fam = catalog::family(m);
        let k = fam.states.iter().position(|&s| s == m).unwrap_or(0) as f32;
        if hud.key_family != Some(fam.name) {
            hud.key_family = Some(fam.name);
            hud.key_at = k;
        }
        hud.key_at += (k - hud.key_at) * (1.0 - (-14.0 * get_frame_time()).exp());
        let n = fam.states.len();
        // Each row grows towards full size the nearer the highlight is to it.
        let near = |i: usize| (1.0 - (i as f32 - hud.key_at).abs()).clamp(0.0, 1.0);
        let row_h = |i: usize| 20.0 + 14.0 * near(i);
        let widest = fam.states.iter().map(|s| ui::measure(s.name(), (20) as f32).width).fold(0.0, f32::max);
        let hint = n > 1;
        let tall = (0..n).map(row_h).sum::<f32>() + 3.0 * (n - 1) as f32 + 12.0 + if hint { 18.0 } else { 0.0 };
        let back = Rect::new(info.world.x + 10.0, info.world.y + 10.0, widest + 58.0, tall);
        ui::fill(back, Color::new(ui::th().bg.r, ui::th().bg.g, ui::th().bg.b, 0.55));
        let mut y = back.y + 6.0;
        for (i, &s) in fam.states.iter().enumerate() {
            let (rh, t) = (row_h(i), near(i));
            let a = 0.3 + 0.6 * t;
            let side = rh - 8.0;
            let col = material_color(s);
            draw_rectangle(back.x + 8.0, y + 4.0, side, side, Color::new(col.r, col.g, col.b, a));
            draw_rectangle_lines(back.x + 8.0, y + 4.0, side, side, 1.0, Color::new(0.0, 0.0, 0.0, 0.4 * a));
            let size = 14.0 + 6.0 * t;
            ui::text(s.name(), back.x + 16.0 + side, y + rh * 0.5 + size * 0.32, size, Color::new(ui::th().text.r, ui::th().text.g, ui::th().text.b, a));
            y += rh + 3.0;
        }
        if hint {
            ui::text("Alt + scroll", back.x + 10.0, back.y + back.h - 8.0, 14.0, Color::new(ui::th().muted.r, ui::th().muted.g, ui::th().muted.b, 0.6));
        }
    } else {
        hud.key_family = None;
    }

    // --- The wave machine's controls, at the top of the world (only in a world with one):
    // on or off, how far the paddle pushes (wave height) and how long a swing takes. ---
    hud.wave_panel = None;
    if let Some(p) = wave.as_mut() {
        let r = Rect::new(info.world.x + info.world.w * 0.5 - 330.0, info.world.y + 8.0, 660.0, 34.0);
        hud.wave_panel = Some(r);
        panel(r);
        let mid = r.y + r.h * 0.5;
        ui::text("WAVE MACHINE", r.x + 12.0, mid + 5.0, 15.0, ui::th().muted);
        if ui.button(Rect::new(r.x + 124.0, r.y + 5.0, 56.0, r.h - 10.0), if p.on { "On" } else { "Off" }, p.on) {
            p.on = !p.on;
        }
        ui::text(&format!("Push {:2.0}", p.reach), r.x + 196.0, mid + 5.0, 16.0, ui::th().text);
        ui.slider(9, Rect::new(r.x + 266.0, mid - 9.0, 130.0, 18.0), &mut p.reach, 2.0, 40.0);
        ui::text(&format!("Swing {:.1} s", p.period), r.x + 416.0, mid + 5.0, 16.0, ui::th().text);
        ui.slider_log(10, Rect::new(r.x + 512.0, mid - 9.0, 134.0, 18.0), &mut p.period, 0.8, 8.0);
        if ui.over(r) {
            hud.tip("Push: how far the paddle moves (taller waves). Swing: seconds per push and back (longer: longer waves)", vec2(r.x, r.y + r.h + 4.0));
        }
    }
    // (Or the steady wind's: on or off, how fast, and how close to the water it's driven.)
    if let Some(b) = breeze.as_mut() {
        let r = Rect::new(info.world.x + info.world.w * 0.5 - 330.0, info.world.y + 8.0, 660.0, 34.0);
        hud.wave_panel = Some(r);
        panel(r);
        let mid = r.y + r.h * 0.5;
        ui::text("WIND MACHINE", r.x + 12.0, mid + 5.0, 15.0, ui::th().muted);
        if ui.button(Rect::new(r.x + 124.0, r.y + 5.0, 56.0, r.h - 10.0), if b.on { "On" } else { "Off" }, b.on) {
            b.on = !b.on;
        }
        ui::text(&format!("Speed {:3.0}", b.speed), r.x + 196.0, mid + 5.0, 16.0, ui::th().text);
        ui.slider(9, Rect::new(r.x + 276.0, mid - 9.0, 120.0, 18.0), &mut b.speed, 0.0, 400.0);
        ui::text(&format!("Clear {:2.0}", b.gap), r.x + 416.0, mid + 5.0, 16.0, ui::th().text);
        ui.slider(10, Rect::new(r.x + 496.0, mid - 9.0, 150.0, 18.0), &mut b.gap, 1.0, 60.0);
        if ui.over(r) {
            hud.tip("Speed: the wind's speed, left to right. Clear: how far above the still water it is driven (the air below is left to the water)", vec2(r.x, r.y + r.h + 4.0));
        }
    }

    // --- Top bar ---
    draw_rectangle(0.0, 0.0, w, top(), ui::th().panel);
    draw_rectangle(0.0, top() - 2.0, w, 2.0, ui::th().button);
    // The title strip: Crucible's mark and name (the window's buttons come later), on a
    // darker band; all of it but the buttons drags the window.
    if title() > 0.0 {
        draw_rectangle(0.0, 0.0, w, title(), Color::new(0.0, 0.0, 0.0, 0.22));
        draw_line(0.0, title(), w, title(), 1.0, Color::new(1.0, 1.0, 1.0, 0.05));
        let mark = hud.mark.get_or_insert_with(|| {
            // (The 32 one: scaled down from the 128 without mipmaps, the pixel art aliased.)
            let (size, px) = crate::brand::mark(32);
            let t = Texture2D::from_rgba8(size as u16, size as u16, &px);
            t.set_filter(FilterMode::Linear);
            t
        });
        let ms = title() - 8.0;
        draw_texture_ex(mark, 12.0, 4.0, WHITE, DrawTextureParams { dest_size: Some(vec2(ms, ms)), ..Default::default() });
        ui::text("Crucible", 12.0 + ms + 8.0, title() * 0.5 + 5.0, 17.0, ui::th().muted);
    }
    let t = top_layout();
    // Search box.
    {
        let s = t.search;
        let hot = ui.over(s);
        ui::fill(s, ui::th().bg);
        ui::outline(s, 2.0, if hud.searching { ui::th().accent } else if hot { ui::th().border } else { ui::th().button });
        icons::draw(Icon::Search, vec2(s.x + 14.0, s.y + s.h * 0.5), 14.0, ui::th().muted);
        let (text, col) = if hud.searching {
            let blink = if (get_time() * 2.0) as i64 % 2 == 0 { "|" } else { "" };
            (format!("{}{}", hud.query, blink), ui::th().text)
        } else {
            ("Search materials and tools   /".to_owned(), ui::th().muted)
        };
        ui::text(&text, s.x + 28.0, s.y + s.h * 0.5 + 5.0, 16.0, col);
        if hot && is_mouse_button_pressed(MouseButton::Left) && !hud.searching {
            hud.open_search();
        }
    }
    // The look: a switch between shaders and pixels.
    for (k, name) in LOOKS.iter().enumerate() {
        if ui.button(t.looks[k], name, *pixel == (k == 1)) {
            *pixel = k == 1;
        }
        if ui.over(t.looks[k]) {
            hud.tip_under(format!("{name}   {}", k + 1), t.looks[k]);
        }
    }
    // The readouts over it, as icons (picked again: off).
    for (k, (s, name, icon)) in VIEWS.iter().enumerate() {
        if icon_button(ui, hud, t.views[k], *icon, name, *style == *s, true) {
            *style = if *style == *s { Style::Smooth } else { *s };
        }
    }
    if *style != Style::Smooth {
        legend(*style);
    }
    if icon_button(ui, hud, t.gear, Icon::Gear, "World and sound settings", hud.popover == Popover::Settings, true) {
        hud.popover = if hud.popover == Popover::Settings { Popover::None } else { Popover::Settings };
    }
    // An update waiting: a dot on the settings button (it is offered in there).
    if matches!(info.update, crate::update::State::Available { .. }) {
        draw_rectangle(t.gear.x + t.gear.w - 9.0, t.gear.y + 2.0, 7.0, 7.0, Color::new(0.95, 0.48, 0.06, 1.0));
        if ui.over(t.gear) {
            hud.tip("A newer Crucible is out: see Settings", vec2(t.gear.x - 120.0, t.gear.y + t.gear.h + 26.0));
        }
    }
    if ui.button(t.scenes, "     Scenes", hud.popover == Popover::Scenes) {
        hud.popover = if hud.popover == Popover::Scenes { Popover::None } else { Popover::Scenes };
    }
    icons::draw(Icon::Scenes, vec2(t.scenes.x + 16.0, t.scenes.y + t.scenes.h * 0.5), 14.0, ui::th().text);
    if ui.over(t.scenes) {
        hud.tip("Load a test scene", vec2(t.scenes.x - 60.0, t.scenes.y + t.scenes.h + 4.0));
    }
    if ui.button(t.creations, "Creations", hud.popover == Popover::Creations) {
        hud.popover = if hud.popover == Popover::Creations { Popover::None } else { Popover::Creations };
        hud.naming = false;
    }
    if ui.over(t.creations) {
        hud.tip("Place a ready-made creation, or save what you copied (Ctrl+C)", vec2(t.creations.x - 160.0, t.creations.y + t.creations.h + 4.0));
    }
    // The window's own buttons (Crucible draws its own frame), and where the bar's controls
    // are, so the rest of it drags the window.
    if let Some([min, max, close]) = t.window {
        let line = ui::th().text;
        for (k, r) in [min, max, close].into_iter().enumerate() {
            let hot = ui.over(r);
            if hot {
                draw_rectangle(r.x, r.y, r.w, r.h, if k == 2 { Color::new(0.77, 0.17, 0.17, 1.0) } else { Color::new(1.0, 1.0, 1.0, 0.08) });
            }
            let (cx, cy) = (r.x + r.w * 0.5, r.y + r.h * 0.5);
            match k {
                0 => draw_line(cx - 5.0, cy, cx + 5.0, cy, 1.0, line),
                1 if crate::frame::maximised() => {
                    draw_rectangle_lines(cx - 5.0, cy - 3.0, 8.0, 8.0, 1.0, line);
                    draw_line(cx - 3.0, cy - 5.0, cx + 5.0, cy - 5.0, 1.0, line);
                    draw_line(cx + 5.0, cy - 5.0, cx + 5.0, cy + 3.0, 1.0, line);
                }
                1 => draw_rectangle_lines(cx - 5.0, cy - 5.0, 10.0, 10.0, 1.0, line),
                _ => {
                    draw_line(cx - 5.0, cy - 5.0, cx + 5.0, cy + 5.0, 1.0, line);
                    draw_line(cx + 5.0, cy - 5.0, cx - 5.0, cy + 5.0, 1.0, line);
                }
            }
            if hot && is_mouse_button_released(MouseButton::Left) {
                match k {
                    0 => crate::frame::minimise(),
                    1 => crate::frame::toggle_maximise(),
                    _ => crate::frame::close(),
                }
            }
        }
        let controls: Vec<[f32; 4]> = [t.search, t.gear, t.scenes, t.creations, min, max, close]
            .iter()
            .chain(t.views.iter())
            .chain(t.looks.iter())
            .map(|r| [r.x, r.y, r.w, r.h])
            .collect();
        crate::frame::set_bar(top(), controls);
    }

    // --- The left rail: the tools, stacked up from the bottom (smaller if the window is
    // short), each picked by whichever mouse button clicks it ---
    draw_rectangle(0.0, top(), RAIL, h - top() - BOTTOM, ui::th().panel);
    draw_rectangle(RAIL - 2.0, top(), 2.0, h - top() - BOTTOM, ui::th().button);
    let pitch = ((h - top() - BOTTOM - 14.0) / TOOLS.len() as f32).clamp(22.0, 42.0);
    for (k, (tool, name, key, icon)) in TOOLS.into_iter().enumerate() {
        let r = Rect::new(7.0, h - BOTTOM - 2.0 - (TOOLS.len() - k) as f32 * pitch, RAIL - 14.0, pitch - 6.0);
        let held = c.tools.map(|t| t == tool);
        let ok = tool_ok(tool);
        if let Some(slot) = ui.tool_button(r, "", held) {
            if ok {
                c.tools[slot] = tool;
            }
        }
        let lit = held.iter().any(|&b| b);
        icons::draw(icon, vec2(r.x + r.w * 0.5, r.y + r.h * 0.5), (r.h * 0.6).min(20.0), if lit { ui::th().lit } else { ui::th().text });
        if !ok {
            dim(r);
        }
        if ui.over(r) {
            let tip = if ok { format!("{name}   {key}") } else { format!("{name}: coming to the GPU engine soon") };
            hud.tip(tip, vec2(r.x + r.w + 8.0, r.y + 6.0));
        }
    }

    // --- The right rail: the material categories, stacked up from the bottom; the one picked
    // shows its materials on the strip ---
    let rx = w - RAIL;
    draw_rectangle(rx, top(), RAIL, h - top() - BOTTOM, ui::th().panel);
    draw_rectangle(rx, top(), 2.0, h - top() - BOTTOM, ui::th().button);
    for k in 0..RAIL_ICONS.len() {
        let r = Rect::new(rx + 7.0, h - BOTTOM - 2.0 - (RAIL_ICONS.len() - k) as f32 * 42.0, RAIL - 14.0, 36.0);
        let (icon, name) = (RAIL_ICONS[k], Category::ALL[k].name());
        // Marked when one of the mouse buttons holds something from it.
        let holds = c.tools.iter().any(|t| matches!(t, Tool::Paint(m) if catalog::category_of(*m) == Category::ALL[k]));
        let open = hud.open.unwrap_or(0) == k;
        if ui.button(r, "", open) {
            hud.open = Some(k);
        }
        icons::draw(icon, vec2(r.x + r.w * 0.5, r.y + r.h * 0.5), 22.0, if open { ui::th().lit } else { ui::th().text });
        if holds && !open {
            draw_rectangle(r.x + 2.0, r.y + 2.0, 5.0, 5.0, ui::th().accent);
        }
        if ui.over(r) {
            let tw = ui::measure(name, (15) as f32).width;
            hud.tip(name, vec2(r.x - tw - 20.0, r.y + 8.0));
        }
    }

    // --- The strip: the open category's materials, each a block of its colour with its short
    // code (as in Powder Toy), picked by whichever mouse button clicks it. When they don't all
    // fit, moving the mouse along the strip scrolls it. ---
    let strip = strip_rect();
    draw_rectangle(strip.x, strip.y, strip.w, strip.h, ui::th().panel);
    draw_rectangle(strip.x, strip.y, strip.w, 2.0, ui::th().button);
    // Each entry shows the state of it a mouse button holds (glass on sand's block, once
    // Alt + scroll has stepped sand to glass), else itself.
    let entries = Category::ALL[hud.open.unwrap_or(0).min(Category::ALL.len() - 1)].entries();
    let mats: Vec<Material> = entries
        .iter()
        .map(|&e| {
            let held = state_slot(&c.tools).into_iter().chain(0..3).find_map(|k| match c.tools[k] {
                Tool::Paint(m) if m != e && catalog::stands_for(e, m) => Some(m),
                _ => None,
            });
            held.unwrap_or(e)
        })
        .collect();
    let total = mats.len() as f32 * (ELEMENT_W + ELEMENT_GAP) - ELEMENT_GAP;
    let (inner_x, inner_w) = (strip.x + 8.0, strip.w - 16.0);
    let spare = total - inner_w;
    if spare <= 0.0 {
        hud.scroll = 0.0;
    } else if ui.over(strip) {
        // The mouse's place along the strip is the place along the list (a margin at each end
        // reaches the very first and last).
        let t = ((ui.mx - inner_x - 40.0) / (inner_w - 80.0).max(1.0)).clamp(0.0, 1.0);
        hud.scroll = t * spare;
    }
    hud.scroll = hud.scroll.clamp(0.0, spare.max(0.0));
    // Right-aligned beside the categories when they all fit.
    let x0 = if spare <= 0.0 { inner_x + inner_w - total } else { inner_x - hud.scroll };
    let mut hovered = None;
    // (Clipped to the strip: a block scrolled half out of it is cut off at the edge.)
    unsafe { get_internal_gl() }.quad_gl.scissor(Some((inner_x as i32, strip.y as i32, inner_w as i32, strip.h as i32)));
    for (k, &m) in mats.iter().enumerate() {
        let r = Rect::new(x0 + k as f32 * (ELEMENT_W + ELEMENT_GAP), strip.y + 6.0, ELEMENT_W, strip.h - 12.0);
        let (l, rr) = (r.x.max(inner_x), (r.x + r.w).min(inner_x + inner_w));
        if rr <= l {
            continue;
        }
        let hit = Rect::new(l, r.y, rr - l, r.h);
        let ok = crate::gpu::usable(m);
        if let Some(slot) = ui.element(r, hit, material_color(m), m.code(), c.tools.map(|t| t == Tool::Paint(m))) {
            if ok {
                c.tools[slot] = Tool::Paint(m);
                hud.shown = Some((m, get_time()));
            }
        }
        if !ok {
            dim(r);
        }
        if ui.over(hit) {
            hovered = Some(m);
        }
    }
    unsafe { get_internal_gl() }.quad_gl.scissor(None);
    // The material's full name and what it does: the one under the mouse, or for a moment the
    // one just picked.
    let named = hovered.or(hud.shown.filter(|&(_, at)| get_time() - at < 3.0).map(|(m, _)| m));
    if let Some(m) = named {
        let text = if crate::gpu::usable(m) { format!("{}: {}", m.name(), m.about()) } else { format!("{}: coming to the GPU engine soon", m.name()) };
        let tw = ui::measure(&text, (16) as f32).width;
        let (tx, ty) = (strip.x + strip.w - 10.0 - tw, strip.y - 9.0);
        let back = Rect::new(tx - 8.0, ty - 17.0, tw + 16.0, 24.0);
        ui::fill(back, Color::new(ui::th().bg.r, ui::th().bg.g, ui::th().bg.b, 0.85));
        ui::outline(back, 2.0, ui::th().border);
        ui::text(&text, tx, ty, 16.0, ui::th().text);
    }

    // --- Clone's and Void's settings, while one of them is on a mouse button: what it makes
    // or eats (a chip for each, click to take it off, and "+" for the grid of everything) and
    // how fast Clone makes them ---
    hud.kits = [c.makes, c.eats];
    hud.kit_on = [Material::Clone, Material::Void].map(|m| c.tools.contains(&Tool::Paint(m)) || hud.picking == Some(m));
    if let Some(r) = hud.kit_rect() {
        panel(r);
        let (x, inner) = (r.x + 8.0, r.w - 16.0);
        let mut y = r.y + 8.0;
        for (k, m0) in [Material::Clone, Material::Void].into_iter().enumerate() {
            if !hud.kit_on[k] {
                continue;
            }
            let void = k == 1;
            ui.heading(x, y + 15.0, if void { "VOID" } else { "CLONE" });
            y += KIT_HEAD;
            let kit = if void { c.eats } else { c.makes };
            let cw = (inner - (KIT_COLS as f32 - 1.0) * 3.0) / KIT_COLS as f32;
            let cells = kit_cells(kit, void);
            for (j, cell) in cells.iter().enumerate() {
                let cr = Rect::new(x + (j % KIT_COLS) as f32 * (cw + 3.0), y + (j / KIT_COLS) as f32 * (CHIP_H + 3.0), cw, CHIP_H);
                match *cell {
                    KitCell::Label => {
                        ui::text(if void { "Eats" } else { "Makes" }, cr.x + 2.0, cr.y + 16.0, 15.0, ui::th().muted);
                    }
                    KitCell::All => {
                        ui.button(cr, "All", false);
                        if ui.over(cr) {
                            hud.tip("Eats everything that moves: + to pick some", vec2(cr.x, cr.y + cr.h + 4.0));
                        }
                    }
                    KitCell::Has(m) => {
                        if ui.swatch_cell(cr, material_color(m), m.name(), [false; 3]).is_some() {
                            let left = kit & !machines::bit(m);
                            let left = if void && left == 0 { machines::ALL } else { left };
                            if void { c.eats = left } else { c.makes = left }
                        }
                        if ui.over(cr) {
                            hud.tip(format!("{}: click to take it off", m.name()), vec2(cr.x, cr.y + cr.h + 4.0));
                        }
                    }
                    KitCell::Add => {
                        let open = hud.picking == Some(m0);
                        if ui.button(cr, "+", open) {
                            hud.picking = if open { None } else { Some(m0) };
                        }
                        if ui.over(cr) {
                            hud.tip(if void { "Pick what it eats" } else { "Pick what it makes" }, vec2(cr.x, cr.y + cr.h + 4.0));
                        }
                    }
                }
            }
            y += cells.len().div_ceil(KIT_COLS) as f32 * (CHIP_H + 3.0);
            // Clone: how fast it makes them (an ooze to a jet).
            if !void {
                ui::text("Flow", x + 2.0, y + 16.0, 15.0, ui::th().muted);
                let sr = Rect::new(x + cw + 3.0, y + 3.0, inner - cw - 3.0 - 44.0, CHIP_H - 6.0);
                ui.slider_log(5, sr, &mut c.flow, machines::FLOW_MIN, machines::FLOW_MAX);
                ui::text(&format!("{:.0}/s", c.flow), sr.x + sr.w + 6.0, y + 16.0, 15.0, ui::th().text);
                if ui.over(Rect::new(x, y, inner, CHIP_H)) {
                    hud.tip("Particles a second from each open side: low oozes, high jets out", vec2(x - 300.0, y + CHIP_H + 4.0));
                }
                y += CHIP_H + 3.0;
            }
            y += 6.0;
        }
    }

    // --- The Makes / Eats grid, beside the Clone / Void settings ---
    if let (Some(r), Some(m0)) = (hud.picker_rect(), hud.picking) {
        let void = m0 == Material::Void;
        panel(r);
        let (x, y0) = (r.x + 8.0, r.y + 8.0);
        ui::text(if void { "Void eats" } else { "Clone makes" }, x, y0 + 14.0, 16.0, ui::th().muted);
        let kit = if void { c.eats } else { c.makes };
        let mut cells: Vec<Option<Material>> = Vec::new();
        if void {
            cells.push(None);
        }
        cells.extend(kit_choices().into_iter().map(Some));
        let cw = 104.0 - 3.0;
        for (j, cell) in cells.iter().enumerate() {
            let cr = Rect::new(x + (j % KIT_COLS) as f32 * 104.0, y0 + 24.0 + (j / KIT_COLS) as f32 * (ROW + 3.0), cw, ROW);
            match *cell {
                None => {
                    if ui.button(cr, "All", kit == machines::ALL) {
                        c.eats = machines::ALL;
                    }
                }
                Some(m) => {
                    let on = kit != machines::ALL && kit & machines::bit(m) != 0;
                    if ui.swatch_cell(cr, material_color(m), m.name(), [on, false, false]).is_some() {
                        let base = if kit == machines::ALL { 0 } else { kit };
                        let next = base ^ machines::bit(m);
                        let next = if void && next == 0 { machines::ALL } else { next };
                        if void { c.eats = next } else { c.makes = next }
                    }
                }
            }
        }
    }

    // --- The temperature gauge: shown while the temperature tool is on a button, at the
    // bottom left over the world. Coloured as the Heat view colours temperatures; drag it (or
    // scroll over it) to set what the tool heats or cools things to.
    hud.gauge = None;
    if c.tools.contains(&Tool::Temperature) {
        let bar_h = (floor_y() - top() - 140.0).clamp(140.0, 320.0);
        // (Room under the bar for the Instant / Gradual switch.)
        let bar = Rect::new(RAIL + 22.0, floor_y() - 46.0 - bar_h, 22.0, bar_h);
        // As wide as what it shows: the marks beside the bar, and the temperature above it.
        let value = crate::scene::temperature_short(c.temperature);
        let marks_right = bar.x + bar.w + 8.0 + ui::measure("100k", (14) as f32).width;
        let value_right = bar.x + bar.w * 0.5 + 13.0 + ui::measure(&value, (15) as f32).width;
        let left = bar.x - 12.0;
        let switch_right = left + 6.0 + ui::measure("Gradual", (14) as f32).width + 18.0;
        let back = Rect::new(left, bar.y - 40.0, marks_right.max(value_right).max(switch_right) + 10.0 - left, bar_h + 80.0);
        // Faint (to see the world behind it) unless the mouse is on it.
        let near = ui.over(back) || ui.drag == Some(6);
        let goal = if near { 1.0 } else { 0.2 };
        hud.gauge_seen += (goal - hud.gauge_seen) * (1.0 - (-12.0 * get_frame_time()).exp());
        let a = hud.gauge_seen;
        let fade = |c: Color| Color::new(c.r, c.g, c.b, c.a * a);
        ui::window(back, a);
        hud.gauge = Some(back);
        let mut place = crate::sim::gauge_place(c.temperature);
        let grab = Rect::new(bar.x - 10.0, bar.y - 6.0, bar.w + 20.0, bar.h + 12.0);
        if ui.slider_vertical(6, grab, &mut place) {
            c.temperature = crate::sim::gauge_temperature(place);
        }
        if ui.over(back) {
            let wheel = mouse_wheel().1;
            if wheel != 0.0 {
                c.temperature = crate::sim::gauge_temperature(place + wheel.signum() * 0.01);
            }
        }
        // The colours, bottom to top.
        const SLICES: usize = 64;
        for k in 0..SLICES {
            let (s0, s1) = (k as f32 / SLICES as f32, (k + 1) as f32 / SLICES as f32);
            let [r, g, b] = crate::scene::heat_color(crate::sim::gauge_temperature((s0 + s1) * 0.5));
            let (y0, y1) = (bar.y + bar.h * (1.0 - s1), bar.y + bar.h * (1.0 - s0));
            draw_rectangle(bar.x, y0, bar.w, y1 - y0 + 0.5, Color::new(r, g, b, a));
        }
        ui::outline(Rect::new(bar.x - 2.0, bar.y - 2.0, bar.w + 4.0, bar.h + 4.0), 2.0, fade(ui::th().border));
        // Marks along it.
        for (t, label) in [(crate::sim::ABSOLUTE_ZERO, "0 K"), (0.0, "0 C"), (100.0, "100"), (1000.0, "1k"), (100_000.0, "100k"), (crate::sim::HOTTEST, "15M")] {
            let y = bar.y + bar.h * (1.0 - crate::sim::gauge_place(t));
            draw_line(bar.x + bar.w, y, bar.x + bar.w + 5.0, y, 1.0, fade(ui::th().muted));
            ui::text(label, bar.x + bar.w + 8.0, y + 5.0, 14.0, fade(ui::th().muted));
        }
        // Where it is set: a handle across it, and the temperature above.
        let y = bar.y + bar.h * (1.0 - place);
        draw_rectangle(bar.x - 5.0, y - 2.0, bar.w + 10.0, 4.0, fade(WHITE));
        draw_triangle(vec2(bar.x - 11.0, y - 6.0), vec2(bar.x - 11.0, y + 6.0), vec2(bar.x - 4.0, y), fade(WHITE));
        let [r, g, b] = crate::scene::heat_color(c.temperature);
        ui::fill(Rect::new(bar.x + bar.w * 0.5 - 7.0, back.y + 9.0, 14.0, 14.0), Color::new(r, g, b, a));
        ui::text(&value, bar.x + bar.w * 0.5 + 13.0, back.y + 21.0, 15.0, fade(ui::th().text));
        // Instant (straight to the temperature) or gradual (there over a few seconds).
        let switch = Rect::new(back.x + 6.0, bar.y + bar.h + 12.0, back.w - 12.0, 22.0);
        let hot = ui.over(switch);
        let fill = if c.instant { ui::th().active } else if hot { ui::th().hover } else { ui::th().button };
        ui::fill(switch, fade(fill));
        let label = if c.instant { "Instant" } else { "Gradual" };
        let lw = ui::measure(label, (14) as f32).width;
        ui::text(label, switch.x + (switch.w - lw) * 0.5, switch.y + 15.0, 14.0, fade(ui::th().text));
        if hot && ui.pressed {
            c.instant = !c.instant;
        }
        if hot {
            let tip = if c.instant { "Instant: what the tool touches is that temperature at once (click for gradual)" } else { "Gradual: what the tool touches gets there over a few seconds (click for instant)" };
            hud.tip(tip, vec2(back.x + back.w + 8.0, switch.y));
        } else if ui.over(back) {
            hud.tip("What the Temperature tool heats or cools things to: drag, or scroll here", vec2(back.x + back.w + 8.0, back.y + 10.0));
        }
    }

    // --- The pressure gauge: shown while the Pressure tool is on a button, at the bottom left
    // (beside the temperature gauge, if that shows too). Drag it (or scroll over it) to set
    // the pressure the tool brings the air to, from no air at all to `gas::PRESS_MAX`.
    hud.press_gauge = None;
    if c.tools.contains(&Tool::Pressure) && crate::gpu::active() {
        let bar_h = (floor_y() - top() - 140.0).clamp(140.0, 320.0);
        let x0 = hud.gauge.map_or(RAIL + 10.0, |g| g.x + g.w + 10.0);
        let bar = Rect::new(x0 + 12.0, floor_y() - 18.0 - bar_h, 22.0, bar_h);
        let value = press_text(c.pressure);
        let marks_right = bar.x + bar.w + 8.0 + ui::measure("100 atm", (14) as f32).width;
        let value_right = bar.x + bar.w * 0.5 + 13.0 + ui::measure(&value, (15) as f32).width;
        let back = Rect::new(x0, bar.y - 40.0, marks_right.max(value_right) + 10.0 - x0, bar_h + 52.0);
        let near = ui.over(back) || ui.drag == Some(11);
        let goal = if near { 1.0 } else { 0.2 };
        hud.press_seen += (goal - hud.press_seen) * (1.0 - (-12.0 * get_frame_time()).exp());
        let a = hud.press_seen;
        let fade = |c: Color| Color::new(c.r, c.g, c.b, c.a * a);
        ui::window(back, a);
        hud.press_gauge = Some(back);
        let mut place = crate::gas::press_place(c.pressure);
        let grab = Rect::new(bar.x - 10.0, bar.y - 6.0, bar.w + 20.0, bar.h + 12.0);
        if ui.slider_vertical(11, grab, &mut place) {
            c.pressure = snap_atm(crate::gas::press_atm(place));
        }
        if ui.over(back) {
            let wheel = mouse_wheel().1;
            if wheel != 0.0 {
                c.pressure = snap_atm(crate::gas::press_atm(place + wheel.signum() * 0.01));
            }
        }
        const SLICES: usize = 64;
        for k in 0..SLICES {
            let (s0, s1) = (k as f32 / SLICES as f32, (k + 1) as f32 / SLICES as f32);
            let [r, g, b] = press_color(crate::gas::press_atm((s0 + s1) * 0.5));
            let (y0, y1) = (bar.y + bar.h * (1.0 - s1), bar.y + bar.h * (1.0 - s0));
            draw_rectangle(bar.x, y0, bar.w, y1 - y0 + 0.5, Color::new(r, g, b, a));
        }
        ui::outline(Rect::new(bar.x - 2.0, bar.y - 2.0, bar.w + 4.0, bar.h + 4.0), 2.0, fade(ui::th().border));
        for (atm, label) in [(0.0, "vacuum"), (0.1, "0.1"), (1.0, "1 atm"), (10.0, "10"), (20.0, "20"), (100.0, "100 atm")] {
            let y = bar.y + bar.h * (1.0 - crate::gas::press_place(atm));
            draw_line(bar.x + bar.w, y, bar.x + bar.w + 5.0, y, 1.0, fade(ui::th().muted));
            ui::text(label, bar.x + bar.w + 8.0, y + 5.0, 14.0, fade(ui::th().muted));
        }
        let y = bar.y + bar.h * (1.0 - place);
        draw_rectangle(bar.x - 5.0, y - 2.0, bar.w + 10.0, 4.0, fade(WHITE));
        draw_triangle(vec2(bar.x - 11.0, y - 6.0), vec2(bar.x - 11.0, y + 6.0), vec2(bar.x - 4.0, y), fade(WHITE));
        let [r, g, b] = press_color(c.pressure);
        ui::fill(Rect::new(bar.x + bar.w * 0.5 - 7.0, back.y + 9.0, 14.0, 14.0), Color::new(r, g, b, a));
        ui::text(&value, bar.x + bar.w * 0.5 + 13.0, back.y + 21.0, 15.0, fade(ui::th().text));
        if ui.over(back) {
            hud.tip("What the Pressure tool brings the air to: drag, or scroll here (ice forms past 20 atm)", vec2(back.x + back.w + 8.0, back.y + 10.0));
        }
    }

    // --- The Spark tool's settings: shown while it is on a button, at the bottom left (beside
    // the temperature gauge, if that shows too): one spark per click or all the time, and the
    // voltage (which batteries use too).
    hud.spark_panel = None;
    if c.tools.contains(&Tool::Spark) {
        let x0 = hud.press_gauge.or(hud.gauge).map_or(RAIL + 10.0, |g| g.x + g.w + 10.0);
        let back = Rect::new(x0, floor_y() - 18.0 - 86.0, 196.0, 86.0);
        panel(back);
        hud.spark_panel = Some(back);
        ui.heading(back.x + 10.0, back.y + 18.0, "SPARK");
        let half = (back.w - 24.0) * 0.5;
        for (k, label) in ["Pulse", "Constant"].into_iter().enumerate() {
            let r = Rect::new(back.x + 10.0 + k as f32 * (half + 4.0), back.y + 26.0, half, 22.0);
            if ui.button(r, label, c.constant == (k == 1)) {
                c.constant = k == 1;
            }
            if ui.over(r) {
                let tip = if k == 0 { "One spark per click" } else { "Sparks all the time it is held down" };
                hud.tip(tip, vec2(back.x + back.w + 8.0, r.y));
            }
        }
        ui::text(&format!("Voltage {:.0}", params.voltage), back.x + 10.0, back.y + 72.0, 15.0, ui::th().muted);
        let slider = Rect::new(back.x + 92.0, back.y + 60.0, back.w - 102.0, 18.0);
        ui.slider(8, slider, &mut params.voltage, crate::electric::MIN_VOLTS, crate::electric::MAX_VOLTS);
        params.voltage = params.voltage.round();
        if ui.over(slider) {
            hud.tip("Higher heats more, and above 4 jumps gaps (batteries use it too)", vec2(back.x + back.w + 8.0, slider.y));
        }
    }

    // --- Bottom bar ---
    draw_rectangle(0.0, h - BOTTOM, w, BOTTOM, ui::th().panel);
    draw_rectangle(0.0, h - BOTTOM, w, 2.0, ui::th().button);
    let by = h - BOTTOM + 7.0;
    let bh = BOTTOM - 14.0;
    let mut x = 10.0;
    for (k, label) in ["L", "R", "M"].iter().enumerate() {
        let text = format!("{label}  {}", tool_name(c.tools[k]));
        let m = ui::measure(&text, (16) as f32);
        let r = Rect::new(x, by, m.width + 20.0, bh);
        ui::fill(r, ui::th().button);
        ui::outline(r, 2.0, ui::SLOT_COLORS[k]);
        if let Tool::Paint(mat) = c.tools[k] {
            draw_rectangle(r.x + 4.0, r.y + 4.0, 4.0, r.h - 8.0, material_color(mat));
        }
        ui::text(&text, r.x + 11.0, r.y + r.h * 0.5 + 5.0, 16.0, ui::th().text);
        x += r.w + 6.0;
    }
    if ui.over(Rect::new(10.0, by, x - 10.0, bh)) {
        hud.tip("Each mouse button has its own tool: click a material or tool with that button", vec2(10.0, by - 26.0));
    }
    // Brush: shape and size.
    x += 18.0;
    for s in Shape::ALL {
        let r = Rect::new(x, by, 30.0, bh);
        if ui.button(r, "", c.shape == s) {
            c.shape = s;
        }
        let (cx, cy, q) = (r.x + r.w * 0.5, r.y + r.h * 0.5, 6.0);
        match s {
            Shape::Circle => draw_circle(cx, cy, q, ui::th().text),
            Shape::Square => draw_rectangle(cx - q, cy - q, 2.0 * q, 2.0 * q, ui::th().text),
            Shape::Triangle => draw_triangle(vec2(cx, cy - q), vec2(cx - q, cy + q), vec2(cx + q, cy + q), ui::th().text),
        }
        if ui.over(r) {
            hud.tip(format!("{} brush  (Tab)", s.name()), vec2(r.x, by - 26.0));
        }
        x += 33.0;
    }
    x += 10.0;
    let size = format!("Size {:.0}", c.brush);
    ui::text(&size, x, by + bh * 0.5 + 5.0, 16.0, ui::th().muted);
    x += ui::measure(&size, (16) as f32).width + 10.0;
    ui.slider_log(1, Rect::new(x, by, 140.0, bh), &mut c.brush, 1.0, 60.0);
    let brush_end = x + 140.0;
    // The playback controls, at the right (see `play_layout`), and the stats left of them
    // (if there is room).
    let t = play_layout();
    if icon_button(ui, hud, t.play, if c.paused { Icon::Play } else { Icon::Pause }, if c.paused { "Play  (Space)" } else { "Pause  (Space)" }, c.paused, true) {
        c.paused = !c.paused;
    }
    if icon_button(ui, hud, t.step, Icon::Step, "Step one frame  (.)", false, true) {
        c.paused = true;
        act.step = true;
    }
    ui::text(&format!("Time {:.2}x", c.time_scale), t.time_label.x, t.time_label.y, 16.0, ui::th().muted);
    ui.slider_log(3, t.time, &mut c.time_scale, 0.05, 2.0);
    // The wheel over it: 0.01x a notch, for fine settings.
    let wheel = mouse_wheel().1;
    if wheel != 0.0 && ui.over(t.time) {
        c.time_scale = ((c.time_scale + wheel.signum() * 0.01) * 100.0).round().clamp(5.0, 200.0) / 100.0;
    }
    // (Not while it's being dragged: you're watching the number.)
    if ui.over(t.time) && ui.drag != Some(3) {
        hud.tip_under("How fast time runs (slow motion below 1): drag, or scroll for 0.01 steps", t.time);
    }
    if icon_button(ui, hud, t.undo, Icon::Undo, "Undo  (Ctrl+Z)", false, history.can_undo()) {
        act.undo = true;
    }
    if icon_button(ui, hud, t.redo, Icon::Redo, "Redo  (Ctrl+Y)", false, history.can_redo()) {
        act.redo = true;
    }
    if icon_button(ui, hud, t.reset, Icon::Reset, "Reset the scene  (R)", false, true) {
        act.load_scene = Some(c.scene);
    }
    if icon_button(ui, hud, t.clear, Icon::Clear, "Clear everything  (C)", false, true) {
        act.load_scene = Some(1);
    }
    // (When the steps can't keep up, everything moves in slow motion: say so.)
    let behind = if info.speed < 0.9 { format!("   {:.0}% speed", info.speed * 100.0) } else { String::new() };
    hud.fps_count.0 += 1;
    hud.fps_count.1 += get_frame_time();
    if hud.fps_count.1 >= FPS_EVERY || hud.fps_shown == 0 {
        hud.fps_shown = if hud.fps_count.1 > 0.0 { (hud.fps_count.0 as f32 / hud.fps_count.1).round() as i32 } else { info.fps };
        hud.fps_count = (0, 0.0);
    }
    let stats = format!("{} fps   {} particles{behind}", hud.fps_shown, info.particles);
    let m = ui::measure(&stats, (15) as f32);
    let sx = t.clear.x - m.width - 18.0;
    if sx > brush_end + 12.0 {
        ui::text(&stats, sx, by + bh * 0.5 + 5.0, 15.0, ui::th().muted);
    }

    // --- Pop-ups ---
    match hud.popover {
        Popover::Settings => settings(ui, hud, c, params, audio, &info.update, &mut act),
        Popover::Scenes => {
            let r = scenes_rect();
            panel(r);
            for (k, (name, ..)) in SCENES.iter().enumerate() {
                let b = Rect::new(r.x + 4.0 + (k % 3) as f32 * (SCENE_W + 4.0), r.y + 4.0 + (k / 3) as f32 * (ROW + 4.0), SCENE_W, ROW);
                if ui.button(b, name, c.scene == k && k != 1) {
                    act.load_scene = Some(k);
                    hud.popover = Popover::None;
                }
            }
        }
        Popover::Creations => {
            let r = hud.creations_rect();
            panel(r);
            let (x, inner) = (r.x + 8.0, r.w - 16.0);
            let mut y = r.y + 8.0;
            ui::text("Click one to place it", x, y + 14.0, 15.0, ui::th().muted);
            y += 24.0;
            let names = hud.creations.clone();
            for (k, (name, builtin)) in names.iter().enumerate() {
                let w = if *builtin { inner } else { inner - 30.0 };
                if ui.button(Rect::new(x, y, w, ROW), name, false) {
                    act.pick_creation = Some(k);
                    hud.popover = Popover::None;
                    hud.naming = false;
                }
                if !*builtin {
                    let del = Rect::new(x + inner - 26.0, y, 26.0, ROW);
                    if ui.button(del, "x", false) {
                        act.delete_creation = Some(k);
                    }
                    if ui.over(del) {
                        hud.tip(format!("Delete {name}"), vec2(del.x - 40.0, del.y + del.h + 4.0));
                    }
                }
                y += ROW + 3.0;
            }
            y += 6.0;
            ui::text(if hud.has_clip { "Save what you copied as:" } else { "Copy something (Ctrl+C) to save it" }, x, y + 14.0, 15.0, ui::th().muted);
            y += 22.0;
            let field = Rect::new(x, y, inner - 74.0, ROW);
            if ui.button(field, "", hud.naming) {
                hud.naming = true;
                while get_char_pressed().is_some() {}
            }
            let shown = if hud.creation_name.is_empty() && !hud.naming { "name".to_owned() } else { hud.creation_name.clone() };
            let caret = if hud.naming && (get_time() * 2.0) as i64 % 2 == 0 { "|" } else { "" };
            ui::text(&format!("{shown}{caret}"), field.x + 8.0, field.y + field.h * 0.5 + 5.0, 16.0, if hud.creation_name.is_empty() { ui::th().muted } else { ui::th().text });
            let can = hud.has_clip && !hud.creation_name.trim().is_empty();
            let save = Rect::new(x + inner - 68.0, y, 68.0, ROW);
            if (ui.button_if(save, "Save", can) || hud.save_now) && can {
                act.save_creation = Some(hud.creation_name.trim().to_owned());
                hud.creation_name.clear();
                hud.naming = false;
            }
            hud.save_now = false;
        }
        Popover::None => {}
    }
    if hud.searching {
        let r = hud.results_rect();
        panel(r);
        let found = hud.results();
        if found.is_empty() {
            let text = if hud.query.trim().is_empty() { "Type a name: sand, steam, copper, erase..." } else { "Nothing by that name" };
            ui::text(text, r.x + 10.0, r.y + 22.0, 16.0, ui::th().muted);
        }
        for (k, f) in found.iter().enumerate() {
            let b = Rect::new(r.x + 4.0, r.y + 4.0 + k as f32 * (ROW + 3.0), r.w - 8.0, ROW);
            let picked = match *f {
                Found::Material(m) => {
                    let (cat, fam) = (catalog::category_of(m), catalog::family(m));
                    let label = if fam.states.len() > 1 { format!("{}   ({}, {})", m.name(), fam.name, cat.name()) } else { format!("{}   ({})", m.name(), cat.name()) };
                    ui.swatch_cell(b, material_color(m), &label, c.tools.map(|t| t == Tool::Paint(m))).map(|s| (s, Tool::Paint(m)))
                }
                Found::Tool(t, name) => ui.tool_button(b, &format!("{name}   (tool)"), c.tools.map(|x| x == t)).map(|s| (s, t)),
            };
            if let Some((slot, tool)) = picked {
                c.tools[slot] = tool;
                hud.close_search();
                break;
            }
        }
    }

    // --- Hover help, over everything ---
    if let Some((text, at, above)) = hud.tip.take() {
        let m = ui::measure(&text, (15) as f32);
        let x = at.x.min(w - m.width - 16.0).max(2.0);
        let y = if at.y + 24.0 > h { above } else { at.y };
        let back = Rect::new(x, y, m.width + 12.0, 22.0);
        ui::fill(back, Color::new(ui::th().bg.r, ui::th().bg.g, ui::th().bg.b, 0.94));
        ui::outline(back, 2.0, ui::th().border);
        ui::text(&text, x + 6.0, y + 16.0, 15.0, ui::th().text);
    }
    act
}

/// The settings pop-up: the world (edges, gravity, pumps, quality), sound and stats.
fn settings(ui: &mut Ui, hud: &mut Hud, c: &mut Controls, params: &mut Params, audio: AudioState, update: &crate::update::State, act: &mut Actions) {
    let r = settings_rect();
    panel(r);
    let (x, w) = (r.x + 12.0, r.w - 24.0);
    let (row, gap) = (26.0, 4.0);
    let third = (w - 2.0 * gap) / 3.0;
    let mut y = r.y + 10.0;
    // The UI's colours: step through the themes (remembered for next time).
    ui.heading(x, y + 12.0, "COLOUR THEME");
    y += 18.0;
    {
        let (n, k) = (ui::THEMES.len(), ui::theme_index());
        if ui.button(Rect::new(x, y, row, row), "<", false) {
            ui::set_theme((k + n - 1) % n);
        }
        if ui.button(Rect::new(x + row + gap, y, w - 2.0 * (row + gap), row), ui::th().name, true) {
            ui::set_theme((k + 1) % n);
        }
        if ui.button(Rect::new(x + w - row, y, row, row), ">", false) {
            ui::set_theme((k + 1) % n);
        }
    }
    y += row + 10.0;
    ui.heading(x, y + 12.0, "EDGES");
    y += 18.0;
    for (k, (e, label)) in [(Edges::Walls, "Walls"), (Edges::Void, "No edge"), (Edges::Loop, "Loop")].iter().enumerate() {
        if ui.button(Rect::new(x + k as f32 * (third + gap), y, third, row), label, params.edges == *e) {
            params.edges = *e;
        }
    }
    y += row + 10.0;
    ui.heading(x, y + 12.0, "DENSITY  (starts empty)");
    y += 18.0;
    let quarter = (w - 3.0 * gap) / 4.0;
    for (k, (name, _)) in DENSITIES.iter().enumerate() {
        let on = c.density == k && c.size.is_none();
        if ui.button(Rect::new(x + k as f32 * (quarter + gap), y, quarter, row), name, on) && !on {
            act.density = Some(k);
        }
    }
    y += row + 10.0;
    // Any world size, typed in (in particles across and down), or dragged left and right on
    // a box (a particle a pixel; Apply or Enter makes it so): the world takes its shape.
    ui.heading(x, y + 12.0, &format!("WORLD SIZE  (now {} x {} particles)", c.size_now.0, c.size_now.1));
    y += 18.0;
    let bw = 90.0;
    let boxes = [0usize, 1].map(|k| Rect::new(x + k as f32 * (bw + 30.0), y, bw, row));
    for (k, &b) in boxes.iter().enumerate() {
        if ui.pressed && ui.over(b) {
            if hud.size_edit.is_none() {
                hud.size_text = [c.size_now.0.to_string(), c.size_now.1.to_string()];
            }
            hud.size_edit = Some(k);
            let from = hud.size_text[k].parse::<i32>().unwrap_or([c.size_now.0, c.size_now.1][k] as i32);
            hud.size_scrub = Some((k, ui.mx, from));
            ui.drag = Some(30 + k as u32);
        }
        if let Some((sk, x0, from)) = hud.size_scrub {
            if sk == k {
                if ui.drag != Some(30 + k as u32) {
                    hud.size_scrub = None;
                } else if (ui.mx - x0).abs() > 3.0 {
                    hud.size_text[k] = (from + (ui.mx - x0).round() as i32).clamp(32, 1280).to_string();
                }
            }
        }
        if ui.over(b) && hud.size_edit.is_none() {
            hud.tip("Type a size, or drag left or right on it", vec2(b.x, b.y + b.h + 4.0));
        }
        let typing = hud.size_edit == Some(k);
        draw_rectangle(b.x, b.y, b.w, b.h, ui::th().button);
        ui::outline(b, 2.0, if typing { ui::th().accent } else { ui::th().border });
        let shown = if hud.size_edit.is_some() { hud.size_text[k].clone() } else { [c.size_now.0, c.size_now.1][k].to_string() };
        let caret = if typing && (get_time() * 2.0) as i64 % 2 == 0 { "|" } else { "" };
        ui::text(&format!("{shown}{caret}"), b.x + 8.0, b.y + 18.0, 18.0, ui::th().text);
        if k == 0 {
            ui::text("x", b.x + bw + 11.0, b.y + 18.0, 18.0, ui::th().muted);
        }
    }
    let apply = Rect::new(x + 2.0 * (bw + 30.0), y, w - 2.0 * (bw + 30.0), row);
    if ui.button(apply, "Apply", false) && hud.size_edit.is_some() {
        hud.size_apply = true;
        hud.size_edit = None;
    } else if ui.pressed && hud.size_edit.is_some() && !ui.over(apply) && !boxes.iter().any(|&b| ui.over(b)) {
        // (A click anywhere else stops typing without applying.)
        hud.size_edit = None;
    }
    if std::mem::take(&mut hud.size_apply) {
        let n = |s: &str| s.parse::<u32>().ok();
        if let (Some(w), Some(h)) = (n(&hud.size_text[0]), n(&hud.size_text[1])) {
            act.size = Some(clamp_world(w, h));
        }
    }
    y += row + 10.0;
    ui.heading(x, y + 12.0, "GRAVITY");
    y += 18.0;
    for (k, (g, label)) in [(GravityMode::Down, "Down"), (GravityMode::Off, "Floating"), (GravityMode::Radial, "Radial")].iter().enumerate() {
        if ui.button(Rect::new(x + k as f32 * (third + gap), y, third, row), label, params.gravity_mode == *g) {
            params.gravity_mode = *g;
        }
    }
    y += row + 10.0;
    // Air: the world full of it (things burn in it), or none (only painted oxygen feeds a fire).
    let half = (w - gap) * 0.5;
    ui.heading(x, y + 12.0, "AIR  (None: only oxygen feeds a fire)");
    y += 18.0;
    for (k, label) in ["Normal", "None"].into_iter().enumerate() {
        if ui.button(Rect::new(x + k as f32 * (half + gap), y, half, row), label, params.atmosphere == (k == 0)) {
            params.atmosphere = k == 0;
        }
    }
    y += row + 10.0;
    // Air density: gases float or sink by their weight beside air's, or (off) just spread.
    // (With no air there is nothing to float in: it doesn't apply.)
    ui.heading(x, y + 12.0, "AIR DENSITY  (gases float or sink)");
    y += 18.0;
    for (k, label) in ["On", "Off"].into_iter().enumerate() {
        let r = Rect::new(x + k as f32 * (half + gap), y, half, row);
        let on = params.air_density == (k == 0);
        if params.atmosphere {
            if ui.button(r, label, on) {
                params.air_density = k == 0;
            }
        } else {
            ui.button_if(r, label, false);
        }
    }
    y += row + 10.0;
    // Walls: airtight, or leaking (a sealed box's pressure slowly evens out with the room's).
    ui.heading(x, y + 12.0, "WALLS  (Leaky: air seeps through)");
    y += 18.0;
    for (k, label) in ["Airtight", "Walls leak air"].into_iter().enumerate() {
        if ui.button(Rect::new(x + k as f32 * (half + gap), y, half, row), label, params.leaky == (k == 1)) {
            params.leaky = k == 1;
        }
    }
    y += row + 12.0;
    // The environment's temperature: what everything drifts to and new things start at.
    let label = format!("Environment {:.0} C", params.ambient);
    ui::text(&label, x, y + 14.0, 16.0, ui::th().muted);
    let reset = Rect::new(x + w - 40.0, y - 2.0, 40.0, 22.0);
    ui.slider(7, Rect::new(x + 150.0, y + 2.0, w - 150.0 - 48.0, 18.0), &mut params.ambient, crate::sim::ABSOLUTE_ZERO, 400.0);
    params.ambient = params.ambient.round();
    if ui.button(reset, "20", (params.ambient - crate::sim::AMBIENT_TEMP).abs() < 0.5) {
        params.ambient = crate::sim::AMBIENT_TEMP;
    }
    y += 26.0;
    let label = format!("Pump power x{:.1}", params.pump_power);
    ui::text(&label, x, y + 14.0, 16.0, ui::th().muted);
    ui.slider_log(2, Rect::new(x + 130.0, y + 2.0, w - 136.0, 18.0), &mut params.pump_power, 0.1, 10.0);
    y += 26.0;
    if ui.button(Rect::new(x, y, row, row), "-", false) {
        params.substeps = params.substeps.saturating_sub(1).max(1);
    }
    let q = format!("Quality {}  (Up/Down)", params.substeps);
    let m = ui::measure(&q, (16) as f32);
    ui::text(&q, x + (w - m.width) * 0.5, y + 18.0, 16.0, ui::th().text);
    if ui.button(Rect::new(x + w - row, y, row, row), "+", false) {
        params.substeps = (params.substeps + 1).min(32);
    }
    y += row + 12.0;
    // The cursor's hover card: which lines it shows, and how see-through its box is.
    ui.heading(x, y + 12.0, "CURSOR INFO");
    y += 18.0;
    {
        let mut card = ui::card();
        let before = card;
        for (k, (label, on)) in [("Particle", &mut card.particle), ("Air", &mut card.air), ("Gas mix", &mut card.mix)].into_iter().enumerate() {
            let b = Rect::new(x + k as f32 * (third + gap), y, third, row);
            if ui.button(b, label, *on) {
                *on = !*on;
            }
            if ui.over(b) {
                let tip = ["What's under the cursor, and how hot", "The air's temperature and pressure", "What the air under the brush is made of: 90% air, 10% steam"][k];
                hud.tip(tip, vec2(b.x, b.y + b.h + 4.0));
            }
        }
        y += row + 8.0;
        let label = format!("Box opacity {:.0}%", card.opacity * 100.0);
        ui::text(&label, x, y + 14.0, 16.0, ui::th().muted);
        ui.slider(11, Rect::new(x + 150.0, y + 2.0, w - 150.0, 18.0), &mut card.opacity, 0.0, 1.0);
        card.opacity = (card.opacity * 20.0).round() / 20.0;
        let toggled = card.particle != before.particle || card.air != before.air || card.mix != before.mix;
        hud.card_dirty |= card.opacity != before.opacity;
        let save = toggled || (hud.card_dirty && ui.drag != Some(11));
        if save {
            hud.card_dirty = false;
        }
        if card != before || save {
            ui::set_card(card, save);
        }
        y += 26.0;
    }
    ui.heading(x, y + 12.0, "SOUND  (place a mic with the Mic tool)");
    y += 18.0;
    let label = match (audio, c.sound_on) {
        (AudioState::NoDevice, _) => "No audio",
        (_, true) => "Sound on",
        (_, false) => "Sound off",
    };
    if ui.button(Rect::new(x, y, third, row), label, c.sound_on) {
        c.sound_on = !c.sound_on;
    }
    let sx = x + third + gap + 8.0;
    ui.slider(4, Rect::new(sx, y + 4.0, x + w - 16.0 - sx, 18.0), &mut c.volume, 0.0, 2.0);
    let level = if let AudioState::Playing(l) = audio { l.clamp(0.0, 1.0) } else { 0.0 };
    let (mx, mh) = (x + w - 6.0, row);
    draw_rectangle(mx, y, 6.0, mh, ui::th().button);
    let col = if level > 0.9 { Color::new(1.0, 0.45, 0.3, 1.0) } else { ui::th().accent };
    draw_rectangle(mx, y + mh * (1.0 - level), 6.0, mh * level, col);
    y += row + 14.0;
    if ui.button(Rect::new(x, y, w, row), "Stats  (F3)", c.debug) {
        c.debug = !c.debug;
    }
    // Updates: this version, and checking for a newer one (got from its release page).
    y += row + 12.0;
    use crate::update::State;
    ui.heading(x, y + 12.0, &format!("CRUCIBLE v{}", crate::update::VERSION));
    y += 18.0;
    let note = |text: &str, col: Color| ui::text(text, x, y + 18.0, 15.0, col);
    let half = (w - gap) * 0.5;
    let button = Rect::new(x + w - half, y, half, row);
    match update {
        State::Idle => {
            note("Updates", ui::th().muted);
            if ui.button(button, "Check now", false) {
                act.update_check = true;
            }
        }
        State::Checking => {
            note("Checking for updates...", ui::th().muted);
        }
        State::UpToDate => {
            note("Up to date", ui::th().text);
            if ui.button(button, "Check again", false) {
                act.update_check = true;
            }
        }
        State::Available { version } => {
            note(&format!("v{version} is out"), Color::new(0.98, 0.62, 0.2, 1.0));
            if ui.button(button, "Get it", true) {
                act.update_open = true;
            }
        }
        State::Failed(why) => {
            note(why, Color::new(1.0, 0.5, 0.45, 1.0));
            if ui.button(button, "Try again", false) {
                act.update_check = true;
            }
        }
    }
}

/// A Pressure tool setting, as shown: "vacuum", "0.35 atm", "4.2 atm", "65 atm".
fn press_text(atm: f32) -> String {
    if atm <= 0.0 {
        "vacuum".to_string()
    } else if atm < 1.0 {
        format!("{atm:.2} atm")
    } else if atm < 10.0 {
        format!("{atm:.1} atm")
    } else {
        format!("{atm:.0} atm")
    }
}

/// A gauge setting rounded as `press_text` shows it (so what is set is what it says).
fn snap_atm(atm: f32) -> f32 {
    if atm < 0.005 {
        0.0
    } else if atm < 1.0 {
        (atm * 100.0).round() / 100.0
    } else if atm < 10.0 {
        (atm * 10.0).round() / 10.0
    } else {
        atm.round()
    }
}

/// The pressure gauge's colours: deep blue at no air, grey at the open air's, through orange
/// to white-hot red at the top.
fn press_color(atm: f32) -> [f32; 3] {
    let s = crate::gas::press_place(atm);
    let one = crate::gas::press_place(1.0);
    let mix = |a: [f32; 3], b: [f32; 3], t: f32| [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
    if s <= one {
        mix([0.05, 0.08, 0.35], [0.55, 0.58, 0.62], s / one)
    } else {
        let t = (s - one) / (1.0 - one);
        if t < 0.5 { mix([0.55, 0.58, 0.62], [0.95, 0.55, 0.15], t / 0.5) } else { mix([0.95, 0.55, 0.15], [1.0, 0.9, 0.85], (t - 0.5) / 0.5) }
    }
}

/// What a readout's colours mean: a small key in the screen's lower left corner (beside the
/// tool rail, above the bottom bars, wherever the world happens to sit).
fn legend(style: Style) {
    let t = ui::th();
    let (title, foot): (&str, &str) = match style {
        Style::Heat => ("Temperature", ""),
        Style::Stress => ("Bond load", "Brighter: closer to breaking"),
        Style::Air => ("Air pressure", "Arrows: the wind, brighter the faster"),
        Style::Sound => ("Sound", "Brighter: louder"),
        Style::Flow => ("Movement", "Streaks run the way things move"),
        Style::Smooth => return,
    };
    let (w, h) = (280.0, if foot.is_empty() { 54.0 } else { 70.0 });
    let r = Rect::new(RAIL + 10.0, floor_y() - h - 10.0, w, h);
    ui::window(r, 0.92);
    ui::text(title, r.x + 10.0, r.y + 18.0, 15.0, t.muted);
    let bar = Rect::new(r.x + 10.0, r.y + 25.0, w - 20.0, 10.0);
    // The bar's colour at a place along it (0..1), and the labels under it.
    let slice = |f: f32| -> Color {
        match style {
            Style::Heat => {
                let [r, g, b] = crate::scene::heat_color(crate::sim::gauge_temperature(f));
                Color::new(r, g, b, 1.0)
            }
            Style::Stress => {
                // (As the stress view draws a bond: blue squeezed, red stretched.)
                let load = f * 2.0 - 1.0;
                let k = load.abs().min(1.0).sqrt();
                let (r, g, b) = if load >= 0.0 { (1.0, 0.25 + 0.5 * (1.0 - k), 0.2) } else { (0.25, 0.55 + 0.3 * (1.0 - k), 1.0) };
                let a = 0.2 + 0.8 * k;
                Color::new(r * a, g * a, b * a, 1.0)
            }
            Style::Air => {
                // (As the air view tints the air: blue low, orange high.)
                let p = f * 2.0 - 1.0;
                let k = p.abs();
                let (r, g, b) = if p > 0.0 { (1.0, 0.25 + 0.55 * k * k, 0.15) } else { (0.25, 0.5, 1.0) };
                let a = if k < 0.08 { 0.0 } else { 0.1 + 0.5 * k };
                Color::new(0.05 + (r - 0.05) * a, 0.05 + (g - 0.05) * a, 0.06 + (b - 0.06) * a, 1.0)
            }
            Style::Sound => {
                let k = f.sqrt() * 0.9;
                Color::new(0.43 * k, 0.88 * k, 1.0 * k, 1.0)
            }
            _ => Color::new(f, f, f * 0.9 + 0.1, 1.0),
        }
    };
    const SLICES: usize = 56;
    for k in 0..SLICES {
        let f = (k as f32 + 0.5) / SLICES as f32;
        let x0 = bar.x + bar.w * k as f32 / SLICES as f32;
        draw_rectangle(x0, bar.y, bar.w / SLICES as f32 + 0.5, bar.h, slice(f));
    }
    ui::outline(Rect::new(bar.x - 2.0, bar.y - 2.0, bar.w + 4.0, bar.h + 4.0), 2.0, t.border);
    let marks: Vec<(f32, &str)> = match style {
        Style::Heat => vec![
            (crate::sim::gauge_place(crate::sim::ABSOLUTE_ZERO), "0 K"),
            (crate::sim::gauge_place(0.0), "0 C"),
            (crate::sim::gauge_place(1000.0), "1000 C"),
            (crate::sim::gauge_place(crate::sim::HOTTEST), "15M"),
        ],
        Style::Stress => vec![(0.0, "Squeezed"), (0.5, "None"), (1.0, "Stretched")],
        Style::Air => vec![(0.0, "Low"), (0.5, "Normal"), (1.0, "High")],
        Style::Sound => vec![(0.0, "Quiet"), (1.0, "Loud")],
        _ => vec![(0.0, "Still"), (1.0, "Fast")],
    };
    for (f, label) in marks {
        let m = ui::measure(label, 14.0);
        let x = (bar.x + bar.w * f - m.width * 0.5).clamp(bar.x, bar.x + bar.w - m.width);
        ui::text(label, x, bar.y + bar.h + 14.0, 14.0, t.text);
    }
    if !foot.is_empty() {
        ui::text(foot, r.x + 10.0, r.y + h - 8.0, 14.0, t.muted);
    }
}
