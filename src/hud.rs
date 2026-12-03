//! The game's UI around the world: a top bar (playback, time, undo, search, views, settings,
//! scenes), an icon rail on the left whose categories open a panel of their substances (and
//! a substance its states), a bottom bar (what each mouse button holds, the brush), a small
//! card for what is under the cursor, and the settings, scenes and search pop-ups.
//! Built for finding things: everything is grouped, named on hover and searchable.

use super::*;
use crate::catalog::{self, Category};
use crate::icons::{self, Icon};
use crate::machines::{self, Kit};

/// Bar sizes (pixels): the title strip (Crucible's own frame: its name and the window's
/// buttons, the rest of it free to drag the window by), the toolbar under it, the bottom bar,
/// and the rail.
const TITLE: f32 = 30.0;
const TOOLBAR: f32 = 40.0;
pub(super) const BOTTOM: f32 = 38.0;

/// The title strip's height (none with Windows' own frame, which has its own title bar).
fn title() -> f32 {
    if crate::frame::custom() { TITLE } else { 0.0 }
}

/// The height of everything along the top (the title strip and the toolbar).
pub(super) fn top() -> f32 {
    title() + TOOLBAR
}
pub(super) const RAIL: f32 = 48.0;

/// The tools, with their keys and icons (always showing, down the bottom of the rail).
const TOOLS: [(Tool, &str, &str, Icon); 9] = [
    (Tool::Temperature, "Temperature", "H", Icon::Heat),
    (Tool::Erase, "Erase", "E", Icon::Erase),
    (Tool::Fling, "Fling", "G", Icon::Fling),
    (Tool::Drag, "Drag", "D", Icon::Drag),
    (Tool::Wind, "Wind", "W", Icon::Wind),
    (Tool::Blast, "Blast", "B", Icon::Blast),
    (Tool::Mic, "Mic", "M", Icon::Mic),
    (Tool::Spark, "Spark", "K", Icon::Spark),
    (Tool::Lightning, "Lightning", "L", Icon::Lightning),
];

/// The views, in key order (1..6).
pub(super) const VIEWS: [(Style, &str); 6] =
    [(Style::Smooth, "Look"), (Style::Squares, "Grid"), (Style::Heat, "Heat"), (Style::Stress, "Stress"), (Style::Air, "Air"), (Style::Sound, "Sound")];

/// The rail's icons: the six categories (the tools sit below them, see `TOOLS`).
const RAIL_ICONS: [Icon; 8] = [Icon::Earth, Icon::Water, Icon::Metal, Icon::Fire, Icon::Gas, Icon::Soft, Icon::Build, Icon::Power];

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
    /// The rail category whose panel is open.
    pub open: Option<usize>,
    /// The substance whose states are showing: (category, substance).
    pub expanded: Option<(usize, usize)>,
    pub popover: Popover,
    /// Typing into the search.
    pub searching: bool,
    pub query: String,
    /// A name to show by the cursor this frame (hover help).
    tip: Option<(String, Vec2)>,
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
    save_now: bool,
    /// Crucible's mark, drawn once (see brand.rs).
    mark: Option<Texture2D>,
    /// The temperature gauge's panel, while it shows (the temperature tool is on a button).
    gauge: Option<Rect>,
    /// How much the gauge shows (1: all of it, while the mouse is on it; faint otherwise).
    gauge_seen: f32,
    /// The Spark tool's settings, while they show (the tool is on a button).
    spark_panel: Option<Rect>,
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
        let mut r = vec![Rect::new(0.0, 0.0, w, top()), Rect::new(0.0, h - BOTTOM, w, BOTTOM), Rect::new(0.0, top(), RAIL, h - top() - BOTTOM)];
        if let Some(k) = self.open {
            r.push(self.panel_rect(k));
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
            if !on(p) && !self.open.is_some_and(|k| on(self.panel_rect(k))) {
                self.picking = None;
                closed = true;
            }
        }
        closed
    }

    /// Esc: close the search, else a pop-up, else the open panel.
    pub fn escape(&mut self) {
        if self.searching {
            self.close_search();
        } else if self.popover != Popover::None {
            self.popover = Popover::None;
            self.naming = false;
        } else if self.picking.is_some() {
            self.picking = None;
        } else {
            self.open = None;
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
        let mut out: Vec<Found> = catalog::search(&q, MAX_RESULTS).into_iter().map(Found::Material).collect();
        for (t, name, _, _) in TOOLS {
            if name.to_lowercase().contains(&q) {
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

    /// The panel a rail icon opens: its size from what is in it.
    fn panel_rect(&self, k: usize) -> Rect {
        let cat = Category::ALL[k];
        let extra = match self.expanded {
            Some((c, s)) if c == k && cat.substances()[s].states.len() > 1 => 1.0,
            _ => 0.0,
        };
        let rows = cat.substances().len() as f32 + extra;
        // Clone's and Void's lists, under them.
        let mut chips = 0;
        for s in cat.substances() {
            match s.states[0] {
                // (And its Flow slider.)
                Material::Clone => chips += kit_rows(self.kits[0], false) + 1,
                Material::Void => chips += kit_rows(self.kits[1], true),
                _ => {}
            }
        }
        Rect::new(RAIL + 6.0, top() + 6.0, PANEL_W, 30.0 + rows * (ROW + 4.0) + chips as f32 * (CHIP_H + 3.0) + 6.0)
    }

    /// The material grid for a Makes or Eats list, beside the open panel.
    fn picker_rect(&self) -> Option<Rect> {
        self.picking?;
        let panel = self.panel_rect(self.open?);
        let n = kit_choices().len() + 1;
        let rows = n.div_ceil(KIT_COLS) as f32;
        Some(Rect::new(panel.x + panel.w + 6.0, panel.y, 3.0 * 104.0 + 16.0 + 6.0, 30.0 + rows * (ROW + 3.0) + 6.0))
    }

    fn tip(&mut self, text: impl Into<String>, at: Vec2) {
        self.tip = Some((text.into(), at));
    }
}

const ROW: f32 = 26.0;
const PANEL_W: f32 = 236.0;
const MAX_RESULTS: usize = 8;
/// Settings pop-up width and height, and the scenes pop-up's grid.
const SETTINGS_W: f32 = 300.0;
const SETTINGS_H: f32 = 520.0;
const SCENE_W: f32 = 96.0;

/// Where the top bar's controls sit (shared by drawing and by hit-testing).
struct TopLayout {
    play: Rect,
    step: Rect,
    time_label: Vec2,
    time: Rect,
    undo: Rect,
    redo: Rect,
    reset: Rect,
    clear: Rect,
    search: Rect,
    views: [Rect; 6],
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
    let o = 0.0;
    let play = b(o + 8.0, 32.0);
    let step = b(o + 44.0, 32.0);
    let time_label = vec2(o + 86.0, y + bh * 0.5 + 5.0);
    let time = b(o + 170.0, 110.0);
    let undo = b(o + 296.0, 32.0);
    let redo = b(o + 332.0, 32.0);
    let reset = b(o + 376.0, 32.0);
    let clear = b(o + 412.0, 32.0);
    let window = crate::frame::custom().then(|| std::array::from_fn(|k| Rect::new(w - WINDOW_BUTTON * (3 - k) as f32, 0.0, WINDOW_BUTTON, TITLE)));
    let right = w;
    let scenes = b(right - 96.0, 88.0);
    let creations = b(scenes.x - 112.0, 106.0);
    let gear = b(creations.x - 40.0, 34.0);
    let vw = 64.0;
    let v0 = gear.x - 10.0 - 6.0 * (vw + 3.0);
    let views = std::array::from_fn(|k| b(v0 + k as f32 * (vw + 3.0), vw));
    // The search in what is left in the middle.
    let (left, right) = (clear.x + clear.w + 16.0, v0 - 16.0);
    let sw = (right - left).min(280.0).max(120.0);
    let search = b(left + ((right - left) - sw).max(0.0) * 0.5, sw);
    TopLayout { play, step, time_label, time, undo, redo, reset, clear, search, views, gear, scenes, creations, window }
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
    let col = if enabled { ui::TEXT } else { Color::new(ui::MUTED.r, ui::MUTED.g, ui::MUTED.b, 0.5) };
    icons::draw(icon, vec2(r.x + r.w * 0.5, r.y + r.h * 0.5), r.h * 0.62, col);
    if ui.over(r) {
        hud.tip(name, vec2(r.x, r.y + r.h + 4.0));
    }
    clicked
}

/// A panel's background.
fn panel(r: Rect) {
    draw_rectangle(r.x + 3.0, r.y + 4.0, r.w, r.h, Color::new(0.0, 0.0, 0.0, 0.35));
    draw_rectangle(r.x, r.y, r.w, r.h, Color::new(0.12, 0.13, 0.165, 0.97));
    draw_rectangle_lines(r.x, r.y, r.w, r.h, 1.0, Color::new(1.0, 1.0, 1.0, 0.08));
}

/// What the hover card shows.
pub(super) struct Info {
    pub fps: i32,
    pub particles: usize,
    /// What is under the cursor (empty: nothing).
    pub probe: String,
    /// The world's rectangle on screen.
    pub world: Rect,
    /// Where updating Crucible is at (see update.rs).
    pub update: crate::update::State,
}

/// Draw and handle the whole UI for this frame.
pub(super) fn draw(ui: &mut Ui, hud: &mut Hud, c: &mut Controls, style: &mut Style, params: &mut Params, history: &History, audio: AudioState, info: &Info) -> Actions {
    let mut act = Actions::default();
    hud.tip = None;
    let (w, h) = (screen_width(), screen_height());

    // The hover card, at the world's bottom right.
    if !info.probe.is_empty() {
        let m = measure_text(&info.probe, None, 16, 1.0);
        let r = Rect::new(info.world.x + info.world.w - m.width - 26.0, info.world.y + info.world.h - 34.0, m.width + 18.0, 26.0);
        panel(r);
        draw_text(&info.probe, r.x + 9.0, r.y + 18.0, 16.0, ui::TEXT);
    }

    // --- Top bar ---
    draw_rectangle(0.0, 0.0, w, top(), ui::PANEL);
    draw_line(0.0, top(), w, top(), 1.0, Color::new(0.0, 0.0, 0.0, 0.6));
    // The title strip: Crucible's mark and name (the window's buttons come later), on a
    // darker band; all of it but the buttons drags the window.
    if title() > 0.0 {
        draw_rectangle(0.0, 0.0, w, title(), Color::new(0.0, 0.0, 0.0, 0.22));
        draw_line(0.0, title(), w, title(), 1.0, Color::new(1.0, 1.0, 1.0, 0.05));
        let mark = hud.mark.get_or_insert_with(|| {
            let (size, px) = crate::brand::mark(128);
            let t = Texture2D::from_rgba8(size as u16, size as u16, &px);
            t.set_filter(FilterMode::Linear);
            t
        });
        let ms = title() - 8.0;
        draw_texture_ex(mark, 12.0, 4.0, WHITE, DrawTextureParams { dest_size: Some(vec2(ms, ms)), ..Default::default() });
        draw_text("Crucible", 12.0 + ms + 8.0, title() * 0.5 + 5.0, 17.0, ui::MUTED);
    }
    let t = top_layout();
    if icon_button(ui, hud, t.play, if c.paused { Icon::Play } else { Icon::Pause }, if c.paused { "Play  (Space)" } else { "Pause  (Space)" }, c.paused, true) {
        c.paused = !c.paused;
    }
    if icon_button(ui, hud, t.step, Icon::Step, "Step one frame  (.)", false, true) {
        c.paused = true;
        act.step = true;
    }
    draw_text(&format!("Time {:.2}x", c.time_scale), t.time_label.x, t.time_label.y, 16.0, ui::MUTED);
    ui.slider_log(3, t.time, &mut c.time_scale, 0.05, 2.0);
    if ui.over(t.time) {
        hud.tip("How fast time runs (slow motion below 1)", vec2(t.time.x, t.time.y + t.time.h + 4.0));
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
    // Search box.
    {
        let s = t.search;
        let hot = ui.over(s);
        draw_rectangle(s.x, s.y, s.w, s.h, Color::new(0.06, 0.065, 0.085, 1.0));
        draw_rectangle_lines(s.x, s.y, s.w, s.h, 1.0, if hud.searching { ui::ACCENT } else if hot { ui::HOVER } else { ui::BUTTON });
        icons::draw(Icon::Search, vec2(s.x + 14.0, s.y + s.h * 0.5), 14.0, ui::MUTED);
        let (text, col) = if hud.searching {
            let blink = if (get_time() * 2.0) as i64 % 2 == 0 { "|" } else { "" };
            (format!("{}{}", hud.query, blink), ui::TEXT)
        } else {
            ("Search materials and tools   /".to_owned(), ui::MUTED)
        };
        draw_text(&text, s.x + 28.0, s.y + s.h * 0.5 + 5.0, 16.0, col);
        if hot && is_mouse_button_pressed(MouseButton::Left) && !hud.searching {
            hud.open_search();
        }
    }
    // Views.
    for (k, (s, name)) in VIEWS.iter().enumerate() {
        if ui.button(t.views[k], &format!("{} {name}", k + 1), *style == *s) {
            *style = *s;
        }
    }
    if icon_button(ui, hud, t.gear, Icon::Gear, "World and sound settings", hud.popover == Popover::Settings, true) {
        hud.popover = if hud.popover == Popover::Settings { Popover::None } else { Popover::Settings };
    }
    // An update waiting: a dot on the settings button (it is offered in there).
    if matches!(info.update, crate::update::State::Available { .. }) {
        draw_circle(t.gear.x + t.gear.w - 5.0, t.gear.y + 5.0, 4.0, Color::new(0.95, 0.48, 0.06, 1.0));
        if ui.over(t.gear) {
            hud.tip("A newer Crucible is out: see Settings", vec2(t.gear.x - 120.0, t.gear.y + t.gear.h + 26.0));
        }
    }
    if ui.button(t.scenes, "     Scenes", hud.popover == Popover::Scenes) {
        hud.popover = if hud.popover == Popover::Scenes { Popover::None } else { Popover::Scenes };
    }
    icons::draw(Icon::Scenes, vec2(t.scenes.x + 16.0, t.scenes.y + t.scenes.h * 0.5), 14.0, ui::TEXT);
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
        let line = Color::new(0.85, 0.88, 0.92, 1.0);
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
        let controls: Vec<[f32; 4]> = [t.play, t.step, t.time, t.undo, t.redo, t.reset, t.clear, t.search, t.gear, t.scenes, t.creations, min, max, close]
            .iter()
            .chain(t.views.iter())
            .map(|r| [r.x, r.y, r.w, r.h])
            .collect();
        crate::frame::set_bar(top(), controls);
    }

    // --- Rail ---
    draw_rectangle(0.0, top(), RAIL, h - top() - BOTTOM, ui::PANEL);
    draw_line(RAIL, top(), RAIL, h - BOTTOM, 1.0, Color::new(0.0, 0.0, 0.0, 0.6));
    let slot_r = |k: usize| Rect::new(7.0, top() + 8.0 + k as f32 * 42.0, RAIL - 14.0, 36.0);
    for k in 0..RAIL_ICONS.len() {
        let r = slot_r(k);
        let (icon, name) = (RAIL_ICONS[k], Category::ALL[k].name());
        // Marked when one of the mouse buttons holds something from it.
        let holds = c.tools.iter().any(|t| matches!(t, Tool::Paint(m) if Category::of(*m).0 == Category::ALL[k]));
        let open = hud.open == Some(k);
        if ui.button(r, "", open) {
            hud.open = if open { None } else { Some(k) };
        }
        icons::draw(icon, vec2(r.x + r.w * 0.5, r.y + r.h * 0.5), 22.0, if open { Color::new(1.0, 1.0, 1.0, 1.0) } else { ui::TEXT });
        if holds && !open {
            draw_circle(r.x + r.w - 4.0, r.y + 4.0, 3.0, ui::ACCENT);
        }
        if ui.over(r) {
            hud.tip(name, vec2(r.x + r.w + 8.0, r.y + 8.0));
        }
    }
    // The tools, always showing, stacked up from the bottom of the rail (smaller if the window
    // is short), each picked by whichever mouse button clicks it.
    let below = slot_r(RAIL_ICONS.len() - 1).y + 36.0 + 14.0;
    let pitch = ((h - BOTTOM - 8.0 - below) / TOOLS.len() as f32).clamp(22.0, 38.0);
    let tools_top = h - BOTTOM - 6.0 - pitch * TOOLS.len() as f32;
    draw_line(9.0, tools_top - 7.0, RAIL - 9.0, tools_top - 7.0, 1.0, Color::new(1.0, 1.0, 1.0, 0.1));
    for (k, (tool, name, key, icon)) in TOOLS.into_iter().enumerate() {
        let r = Rect::new(7.0, tools_top + k as f32 * pitch, RAIL - 14.0, pitch - 4.0);
        let held = c.tools.map(|t| t == tool);
        if let Some(slot) = ui.tool_button(r, "", held) {
            c.tools[slot] = tool;
        }
        let lit = held.iter().any(|&b| b);
        icons::draw(icon, vec2(r.x + r.w * 0.5, r.y + r.h * 0.5), (r.h * 0.6).min(20.0), if lit { Color::new(1.0, 1.0, 1.0, 1.0) } else { ui::TEXT });
        if ui.over(r) {
            hud.tip(format!("{name}   {key}"), vec2(r.x + r.w + 8.0, r.y + 6.0));
        }
    }

    // --- The open panel ---
    if let Some(k) = hud.open {
        let r = hud.panel_rect(k);
        panel(r);
        let (x, inner) = (r.x + 8.0, r.w - 16.0);
        let mut y = r.y + 8.0;
        draw_text(Category::ALL[k].name(), x, y + 14.0, 16.0, ui::MUTED);
        y += 24.0;
        {
            for (si, sub) in Category::ALL[k].substances().iter().enumerate() {
                let holds = c.tools.map(|t| matches!(t, Tool::Paint(m) if sub.states.contains(&m)));
                let label = if sub.states.len() > 1 { format!("{}  >", sub.name) } else { sub.name.to_owned() };
                if let Some(slot) = ui.swatch_cell(Rect::new(x, y, inner, ROW), material_color(sub.states[0]), &label, holds) {
                    c.tools[slot] = Tool::Paint(sub.states[0]);
                    hud.expanded = if sub.states.len() > 1 { Some((k, si)) } else { None };
                }
                y += ROW + 4.0;
                if hud.expanded == Some((k, si)) && sub.states.len() > 1 {
                    let n = sub.states.len() as f32;
                    let cw = (inner - 14.0 - (n - 1.0) * 3.0) / n;
                    for (j, &m) in sub.states.iter().enumerate() {
                        let cr = Rect::new(x + 14.0 + j as f32 * (cw + 3.0), y, cw, ROW);
                        if let Some(slot) = ui.swatch_cell(cr, material_color(m), m.name(), c.tools.map(|t| t == Tool::Paint(m))) {
                            c.tools[slot] = Tool::Paint(m);
                        }
                        if ui.over(cr) {
                            hud.tip(m.name(), vec2(cr.x, cr.y + cr.h + 4.0));
                        }
                    }
                    y += ROW + 4.0;
                }
                // Clone's Makes and Void's Eats lists: a chip for each (click to take it off),
                // and "+" for the grid of everything.
                let m0 = sub.states[0];
                if matches!(m0, Material::Clone | Material::Void) {
                    let void = m0 == Material::Void;
                    let kit = if void { c.eats } else { c.makes };
                    let cw = (inner - 14.0 - (KIT_COLS as f32 - 1.0) * 3.0) / KIT_COLS as f32;
                    let cells = kit_cells(kit, void);
                    for (j, cell) in cells.iter().enumerate() {
                        let cr = Rect::new(x + 14.0 + (j % KIT_COLS) as f32 * (cw + 3.0), y + (j / KIT_COLS) as f32 * (CHIP_H + 3.0), cw, CHIP_H);
                        match *cell {
                            KitCell::Label => {
                                draw_text(if void { "Eats" } else { "Makes" }, cr.x + 2.0, cr.y + 16.0, 15.0, ui::MUTED);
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
                        draw_text("Flow", x + 16.0, y + 16.0, 15.0, ui::MUTED);
                        let sr = Rect::new(x + 14.0 + cw + 3.0, y + 3.0, inner - 14.0 - cw - 3.0 - 44.0, CHIP_H - 6.0);
                        ui.slider_log(5, sr, &mut c.flow, machines::FLOW_MIN, machines::FLOW_MAX);
                        draw_text(&format!("{:.0}/s", c.flow), sr.x + sr.w + 6.0, y + 16.0, 15.0, ui::TEXT);
                        if ui.over(Rect::new(x, y, inner, CHIP_H)) {
                            hud.tip("Particles a second from each open side: low oozes, high jets out", vec2(x, y + CHIP_H + 4.0));
                        }
                        y += CHIP_H + 3.0;
                    }
                }
            }
        }
    }
    hud.kits = [c.makes, c.eats];
    if hud.open.is_none() {
        hud.picking = None;
    }

    // --- The Makes / Eats grid, beside the panel ---
    if let (Some(r), Some(m0)) = (hud.picker_rect(), hud.picking) {
        let void = m0 == Material::Void;
        panel(r);
        let (x, y0) = (r.x + 8.0, r.y + 8.0);
        draw_text(if void { "Void eats" } else { "Clone makes" }, x, y0 + 14.0, 16.0, ui::MUTED);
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
        let bar_h = (h - top() - BOTTOM - 140.0).clamp(140.0, 320.0);
        // (Room under the bar for the Instant / Gradual switch.)
        let bar = Rect::new(RAIL + 22.0, h - BOTTOM - 46.0 - bar_h, 22.0, bar_h);
        // As wide as what it shows: the marks beside the bar, and the temperature above it.
        let value = crate::scene::temperature_short(c.temperature);
        let marks_right = bar.x + bar.w + 8.0 + measure_text("100k", None, 14, 1.0).width;
        let value_right = bar.x + bar.w * 0.5 + 13.0 + measure_text(&value, None, 15, 1.0).width;
        let left = bar.x - 12.0;
        let switch_right = left + 6.0 + measure_text("Gradual", None, 14, 1.0).width + 18.0;
        let back = Rect::new(left, bar.y - 40.0, marks_right.max(value_right).max(switch_right) + 10.0 - left, bar_h + 80.0);
        // Faint (to see the world behind it) unless the mouse is on it.
        let near = ui.over(back) || ui.drag == Some(6);
        let goal = if near { 1.0 } else { 0.2 };
        hud.gauge_seen += (goal - hud.gauge_seen) * (1.0 - (-12.0 * get_frame_time()).exp());
        let a = hud.gauge_seen;
        let fade = |c: Color| Color::new(c.r, c.g, c.b, c.a * a);
        draw_rectangle(back.x + 3.0, back.y + 4.0, back.w, back.h, fade(Color::new(0.0, 0.0, 0.0, 0.35)));
        draw_rectangle(back.x, back.y, back.w, back.h, fade(Color::new(0.12, 0.13, 0.165, 0.97)));
        draw_rectangle_lines(back.x, back.y, back.w, back.h, 1.0, fade(Color::new(1.0, 1.0, 1.0, 0.08)));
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
        draw_rectangle_lines(bar.x, bar.y, bar.w, bar.h, 1.0, fade(Color::new(1.0, 1.0, 1.0, 0.25)));
        // Marks along it.
        for (t, label) in [(crate::sim::ABSOLUTE_ZERO, "0 K"), (0.0, "0 C"), (100.0, "100"), (1000.0, "1k"), (100_000.0, "100k"), (crate::sim::HOTTEST, "15M")] {
            let y = bar.y + bar.h * (1.0 - crate::sim::gauge_place(t));
            draw_line(bar.x + bar.w, y, bar.x + bar.w + 5.0, y, 1.0, fade(ui::MUTED));
            draw_text(label, bar.x + bar.w + 8.0, y + 5.0, 14.0, fade(ui::MUTED));
        }
        // Where it is set: a handle across it, and the temperature above.
        let y = bar.y + bar.h * (1.0 - place);
        draw_rectangle(bar.x - 5.0, y - 2.0, bar.w + 10.0, 4.0, fade(WHITE));
        draw_triangle(vec2(bar.x - 11.0, y - 6.0), vec2(bar.x - 11.0, y + 6.0), vec2(bar.x - 4.0, y), fade(WHITE));
        let [r, g, b] = crate::scene::heat_color(c.temperature);
        draw_circle(bar.x + bar.w * 0.5, back.y + 16.0, 7.0, Color::new(r, g, b, a));
        draw_text(&value, bar.x + bar.w * 0.5 + 13.0, back.y + 21.0, 15.0, fade(ui::TEXT));
        // Instant (straight to the temperature) or gradual (there over a few seconds).
        let switch = Rect::new(back.x + 6.0, bar.y + bar.h + 12.0, back.w - 12.0, 22.0);
        let hot = ui.over(switch);
        let fill = if c.instant { ui::ACTIVE } else if hot { ui::HOVER } else { ui::BUTTON };
        draw_rectangle(switch.x, switch.y, switch.w, switch.h, fade(fill));
        let label = if c.instant { "Instant" } else { "Gradual" };
        let lw = measure_text(label, None, 14, 1.0).width;
        draw_text(label, switch.x + (switch.w - lw) * 0.5, switch.y + 15.0, 14.0, fade(ui::TEXT));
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

    // --- The Spark tool's settings: shown while it is on a button, at the bottom left (beside
    // the temperature gauge, if that shows too): one spark per click or all the time, and the
    // voltage (which batteries use too).
    hud.spark_panel = None;
    if c.tools.contains(&Tool::Spark) {
        let x0 = hud.gauge.map_or(RAIL + 10.0, |g| g.x + g.w + 10.0);
        let back = Rect::new(x0, h - BOTTOM - 18.0 - 86.0, 196.0, 86.0);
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
        draw_text(&format!("Voltage {:.0}", params.voltage), back.x + 10.0, back.y + 72.0, 15.0, ui::MUTED);
        let slider = Rect::new(back.x + 92.0, back.y + 60.0, back.w - 102.0, 18.0);
        ui.slider(8, slider, &mut params.voltage, crate::electric::MIN_VOLTS, crate::electric::MAX_VOLTS);
        params.voltage = params.voltage.round();
        if ui.over(slider) {
            hud.tip("Higher heats more, and above 4 jumps gaps (batteries use it too)", vec2(back.x + back.w + 8.0, slider.y));
        }
    }

    // --- Bottom bar ---
    draw_rectangle(0.0, h - BOTTOM, w, BOTTOM, ui::PANEL);
    draw_line(0.0, h - BOTTOM, w, h - BOTTOM, 1.0, Color::new(0.0, 0.0, 0.0, 0.6));
    let by = h - BOTTOM + 7.0;
    let bh = BOTTOM - 14.0;
    let mut x = 10.0;
    for (k, label) in ["L", "R", "M"].iter().enumerate() {
        let text = format!("{label}  {}", tool_name(c.tools[k]));
        let m = measure_text(&text, None, 16, 1.0);
        let r = Rect::new(x, by, m.width + 20.0, bh);
        draw_rectangle(r.x, r.y, r.w, r.h, ui::BUTTON);
        draw_rectangle_lines(r.x, r.y, r.w, r.h, 2.0, ui::SLOT_COLORS[k]);
        if let Tool::Paint(mat) = c.tools[k] {
            draw_rectangle(r.x + 4.0, r.y + 4.0, 4.0, r.h - 8.0, material_color(mat));
        }
        draw_text(&text, r.x + 11.0, r.y + r.h * 0.5 + 5.0, 16.0, ui::TEXT);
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
            Shape::Circle => draw_circle(cx, cy, q, ui::TEXT),
            Shape::Square => draw_rectangle(cx - q, cy - q, 2.0 * q, 2.0 * q, ui::TEXT),
            Shape::Triangle => draw_triangle(vec2(cx, cy - q), vec2(cx - q, cy + q), vec2(cx + q, cy + q), ui::TEXT),
        }
        if ui.over(r) {
            hud.tip(format!("{} brush  (Tab)", s.name()), vec2(r.x, by - 26.0));
        }
        x += 33.0;
    }
    x += 10.0;
    let size = format!("Size {:.0}", c.brush);
    draw_text(&size, x, by + bh * 0.5 + 5.0, 16.0, ui::MUTED);
    x += measure_text(&size, None, 16, 1.0).width + 10.0;
    ui.slider_log(1, Rect::new(x, by, 140.0, bh), &mut c.brush, 1.0, 60.0);
    let stats = format!("{} fps   {} particles", info.fps, info.particles);
    let m = measure_text(&stats, None, 15, 1.0);
    draw_text(&stats, w - m.width - 12.0, by + bh * 0.5 + 5.0, 15.0, ui::MUTED);

    // --- Pop-ups ---
    match hud.popover {
        Popover::Settings => settings(ui, c, params, audio, &info.update, &mut act),
        Popover::Scenes => {
            let r = scenes_rect();
            panel(r);
            for (k, (name, _)) in SCENES.iter().enumerate() {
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
            draw_text("Click one to place it", x, y + 14.0, 15.0, ui::MUTED);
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
            draw_text(if hud.has_clip { "Save what you copied as:" } else { "Copy something (Ctrl+C) to save it" }, x, y + 14.0, 15.0, ui::MUTED);
            y += 22.0;
            let field = Rect::new(x, y, inner - 74.0, ROW);
            if ui.button(field, "", hud.naming) {
                hud.naming = true;
                while get_char_pressed().is_some() {}
            }
            let shown = if hud.creation_name.is_empty() && !hud.naming { "name".to_owned() } else { hud.creation_name.clone() };
            let caret = if hud.naming && (get_time() * 2.0) as i64 % 2 == 0 { "|" } else { "" };
            draw_text(&format!("{shown}{caret}"), field.x + 8.0, field.y + field.h * 0.5 + 5.0, 16.0, if hud.creation_name.is_empty() { ui::MUTED } else { ui::TEXT });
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
            draw_text(text, r.x + 10.0, r.y + 22.0, 16.0, ui::MUTED);
        }
        for (k, f) in found.iter().enumerate() {
            let b = Rect::new(r.x + 4.0, r.y + 4.0 + k as f32 * (ROW + 3.0), r.w - 8.0, ROW);
            let picked = match *f {
                Found::Material(m) => {
                    let (cat, sub) = Category::of(m);
                    let label = if sub.states.len() > 1 { format!("{}   ({}, {})", m.name(), sub.name, cat.name()) } else { format!("{}   ({})", m.name(), cat.name()) };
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
    if let Some((text, at)) = hud.tip.take() {
        let m = measure_text(&text, None, 15, 1.0);
        let x = at.x.min(w - m.width - 16.0).max(2.0);
        let y = if at.y + 24.0 > h { at.y - 30.0 } else { at.y };
        draw_rectangle(x, y, m.width + 12.0, 22.0, Color::new(0.0, 0.0, 0.0, 0.88));
        draw_text(&text, x + 6.0, y + 16.0, 15.0, ui::TEXT);
    }
    act
}

/// The settings pop-up: the world (edges, gravity, pumps, quality), sound and stats.
fn settings(ui: &mut Ui, c: &mut Controls, params: &mut Params, audio: AudioState, update: &crate::update::State, act: &mut Actions) {
    let r = settings_rect();
    panel(r);
    let (x, w) = (r.x + 12.0, r.w - 24.0);
    let (row, gap) = (26.0, 4.0);
    let third = (w - 2.0 * gap) / 3.0;
    let mut y = r.y + 10.0;
    ui.heading(x, y + 12.0, "EDGES");
    y += 18.0;
    for (k, (e, label)) in [(Edges::Walls, "Walls"), (Edges::Void, "No edge"), (Edges::Loop, "Loop")].iter().enumerate() {
        if ui.button(Rect::new(x + k as f32 * (third + gap), y, third, row), label, params.edges == *e) {
            params.edges = *e;
        }
    }
    y += row + 10.0;
    ui.heading(x, y + 12.0, "DENSITY  (restarts the scene)");
    y += 18.0;
    let quarter = (w - 3.0 * gap) / 4.0;
    for (k, (name, _)) in DENSITIES.iter().enumerate() {
        if ui.button(Rect::new(x + k as f32 * (quarter + gap), y, quarter, row), name, c.density == k) && c.density != k {
            act.density = Some(k);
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
    y += row + 12.0;
    // The environment's temperature: what everything drifts to and new things start at.
    let label = format!("Environment {:.0} C", params.ambient);
    draw_text(&label, x, y + 14.0, 16.0, ui::MUTED);
    let reset = Rect::new(x + w - 40.0, y - 2.0, 40.0, 22.0);
    ui.slider(7, Rect::new(x + 150.0, y + 2.0, w - 150.0 - 48.0, 18.0), &mut params.ambient, crate::sim::ABSOLUTE_ZERO, 400.0);
    params.ambient = params.ambient.round();
    if ui.button(reset, "20", (params.ambient - crate::sim::AMBIENT_TEMP).abs() < 0.5) {
        params.ambient = crate::sim::AMBIENT_TEMP;
    }
    y += 26.0;
    let label = format!("Pump power x{:.1}", params.pump_power);
    draw_text(&label, x, y + 14.0, 16.0, ui::MUTED);
    ui.slider_log(2, Rect::new(x + 130.0, y + 2.0, w - 136.0, 18.0), &mut params.pump_power, 0.1, 10.0);
    y += 26.0;
    if ui.button(Rect::new(x, y, row, row), "-", false) {
        params.substeps = params.substeps.saturating_sub(1).max(1);
    }
    let q = format!("Quality {}  (Up/Down)", params.substeps);
    let m = measure_text(&q, None, 16, 1.0);
    draw_text(&q, x + (w - m.width) * 0.5, y + 18.0, 16.0, ui::TEXT);
    if ui.button(Rect::new(x + w - row, y, row, row), "+", false) {
        params.substeps = (params.substeps + 1).min(32);
    }
    y += row + 12.0;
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
    draw_rectangle(mx, y, 6.0, mh, ui::BUTTON);
    let col = if level > 0.9 { Color::new(1.0, 0.45, 0.3, 1.0) } else { ui::ACCENT };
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
    let note = |text: &str, col: Color| draw_text(text, x, y + 18.0, 15.0, col);
    let half = (w - gap) * 0.5;
    let button = Rect::new(x + w - half, y, half, row);
    match update {
        State::Idle => {
            note("Updates", ui::MUTED);
            if ui.button(button, "Check now", false) {
                act.update_check = true;
            }
        }
        State::Checking => {
            note("Checking for updates...", ui::MUTED);
        }
        State::UpToDate => {
            note("Up to date", ui::TEXT);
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
