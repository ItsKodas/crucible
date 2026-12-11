//! A tiny immediate-mode UI drawn straight into the window: flat buttons, a slider and
//! section labels for the sidebar. Each widget is drawn and handled in one call, every frame.

use macroquad::prelude::*;

/// A colour theme for the UI (not the simulation, whose colours mean things): picked in
/// Settings and remembered between runs.
#[derive(Clone, Copy)]
pub struct Theme {
    pub name: &'static str,
    /// Behind everything; the bars and rails; buttons, and buttons under the mouse.
    pub bg: Color,
    pub panel: Color,
    pub button: Color,
    pub hover: Color,
    /// What fills something picked, and what's drawn on it.
    pub active: Color,
    pub lit: Color,
    /// The theme's main colour (marks, slider fills, outlines of what's under the mouse).
    pub accent: Color,
    /// Outlines of boxes and windows; numbers and readouts.
    pub border: Color,
    pub number: Color,
    pub text: Color,
    pub muted: Color,
    /// Floating windows and panels.
    pub window: Color,
}

const fn hex(c: u32) -> Color {
    Color::new(((c >> 16) & 255) as f32 / 255.0, ((c >> 8) & 255) as f32 / 255.0, (c & 255) as f32 / 255.0, 1.0)
}
const fn alpha(c: Color, a: f32) -> Color {
    Color::new(c.r, c.g, c.b, a)
}

pub const THEMES: [Theme; 6] = [
    // (The first is the default.)
    Theme {
        name: "Dark classic",
        bg: Color::new(0.035, 0.040, 0.052, 1.0),
        panel: Color::new(0.058, 0.064, 0.080, 1.0),
        button: Color::new(0.095, 0.104, 0.128, 1.0),
        hover: Color::new(0.135, 0.148, 0.180, 1.0),
        active: Color::new(0.150, 0.215, 0.330, 1.0),
        lit: Color::new(1.0, 1.0, 1.0, 1.0),
        accent: Color::new(0.45, 0.68, 1.0, 1.0),
        border: Color::new(0.20, 0.23, 0.29, 1.0),
        number: Color::new(0.88, 0.90, 0.94, 1.0),
        text: Color::new(0.88, 0.90, 0.94, 1.0),
        muted: Color::new(0.50, 0.53, 0.59, 1.0),
        window: Color::new(0.065, 0.071, 0.090, 0.97),
    },
    Theme {
        name: "Pink and purple",
        bg: hex(0x0c0517),
        panel: hex(0x160a27),
        button: hex(0x24103f),
        hover: hex(0x34195a),
        active: hex(0x4a1a56),
        lit: hex(0xff5ade),
        accent: hex(0xff3fd8),
        border: hex(0x9b5cff),
        number: hex(0x41f0ff),
        text: hex(0xf3dcff),
        muted: hex(0x9a7fb8),
        window: alpha(hex(0x160a27), 0.97),
    },
    Theme {
        name: "Green phosphor",
        bg: hex(0x020904),
        panel: hex(0x06140a),
        button: hex(0x0c2614),
        hover: hex(0x143a1f),
        active: hex(0x15502a),
        lit: hex(0x5dff94),
        accent: hex(0x3dff7f),
        border: hex(0x1f8f4a),
        number: hex(0xc4ffd8),
        text: hex(0xa8f5c2),
        muted: hex(0x4f9a68),
        window: alpha(hex(0x06140a), 0.97),
    },
    Theme {
        name: "Amber",
        bg: hex(0x0b0602),
        panel: hex(0x170d04),
        button: hex(0x2a1808),
        hover: hex(0x3d240d),
        active: hex(0x55380f),
        lit: hex(0xffc25e),
        accent: hex(0xffb43f),
        border: hex(0xa8641a),
        number: hex(0xffe3ad),
        text: hex(0xffd18a),
        muted: hex(0xa07444),
        window: alpha(hex(0x170d04), 0.97),
    },
    Theme {
        name: "Cold cyan",
        bg: hex(0x030912),
        panel: hex(0x07121f),
        button: hex(0x0e2236),
        hover: hex(0x16324d),
        active: hex(0x174a5e),
        lit: hex(0x62ecff),
        accent: hex(0x41e6ff),
        border: hex(0x2a6dff),
        number: hex(0xffffff),
        text: hex(0xcdeeff),
        muted: hex(0x5e8cab),
        window: alpha(hex(0x07121f), 0.97),
    },
    Theme {
        name: "Classic",
        bg: Color::new(0.075, 0.082, 0.105, 1.0),
        panel: Color::new(0.11, 0.12, 0.15, 1.0),
        button: Color::new(0.16, 0.17, 0.21, 1.0),
        hover: Color::new(0.21, 0.23, 0.28, 1.0),
        active: Color::new(0.24, 0.33, 0.48, 1.0),
        lit: Color::new(1.0, 1.0, 1.0, 1.0),
        accent: Color::new(0.45, 0.68, 1.0, 1.0),
        border: Color::new(0.30, 0.33, 0.40, 1.0),
        number: Color::new(0.90, 0.92, 0.95, 1.0),
        text: Color::new(0.90, 0.92, 0.95, 1.0),
        muted: Color::new(0.55, 0.58, 0.64, 1.0),
        window: Color::new(0.12, 0.13, 0.165, 0.97),
    },
];

static THEME: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// The theme in use.
pub fn th() -> &'static Theme {
    &THEMES[THEME.load(std::sync::atomic::Ordering::Relaxed).min(THEMES.len() - 1)]
}
pub fn theme_index() -> usize {
    THEME.load(std::sync::atomic::Ordering::Relaxed).min(THEMES.len() - 1)
}
/// Switch theme, and remember it for next time.
pub fn set_theme(k: usize) {
    THEME.store(k.min(THEMES.len() - 1), std::sync::atomic::Ordering::Relaxed);
    save_settings();
}

/// The cursor's hover card: how opaque its box is (0..1; its text always shows), and which
/// lines it shows (the particle under it; the air's temperature and pressure; what the air is
/// made of). Remembered for next time.
#[derive(Clone, Copy, PartialEq)]
pub struct Card {
    pub opacity: f32,
    pub particle: bool,
    pub air: bool,
    pub mix: bool,
}

impl Default for Card {
    fn default() -> Self {
        Card { opacity: 1.0, particle: true, air: true, mix: true }
    }
}

static CARD: std::sync::Mutex<Card> = std::sync::Mutex::new(Card { opacity: 1.0, particle: true, air: true, mix: true });

pub fn card() -> Card {
    *CARD.lock().unwrap()
}
/// Change the hover card's settings; `save`: remember them now (not while a slider is still
/// being dragged).
pub fn set_card(c: Card, save: bool) {
    *CARD.lock().unwrap() = c;
    if save {
        save_settings();
    }
}

/// Where settings are kept: `%APPDATA%\Crucible\settings.json` (next to the creations).
fn settings_path() -> Option<std::path::PathBuf> {
    let dir = std::path::PathBuf::from(std::env::var_os("APPDATA")?).join("Crucible");
    Some(dir.join("settings.json"))
}
fn save_settings() {
    let Some(path) = settings_path() else { return };
    let _ = std::fs::create_dir_all(path.parent().unwrap());
    let c = card();
    let json = serde_json::json!({ "theme": th().name, "card": { "opacity": c.opacity, "particle": c.particle, "air": c.air, "mix": c.mix } });
    let _ = std::fs::write(path, json.to_string());
}
/// Read the remembered settings (the theme), if any.
pub fn load_settings() {
    let Some(text) = settings_path().and_then(|p| std::fs::read_to_string(p).ok()) else { return };
    let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) else { return };
    if let Some(k) = v.get("theme").and_then(|t| t.as_str()).and_then(|n| THEMES.iter().position(|t| t.name == n)) {
        THEME.store(k, std::sync::atomic::Ordering::Relaxed);
    }
    if let Some(c) = v.get("card") {
        let d = Card::default();
        let flag = |name: &str, or: bool| c.get(name).and_then(|x| x.as_bool()).unwrap_or(or);
        set_card(
            Card {
                opacity: c.get("opacity").and_then(|x| x.as_f64()).map(|x| (x as f32).clamp(0.0, 1.0)).unwrap_or(d.opacity),
                particle: flag("particle", d.particle),
                air: flag("air", d.air),
                mix: flag("mix", d.mix),
            },
            false,
        );
    }
}

// --- The font: VT323, a narrow pixel font (SIL Open Font License, see assets/) ---

/// Whether the UI draws its text in the pixel font (false: macroquad's own font).
pub const PIXEL_FONT: bool = true;
/// How big the pixel font is drawn (a share of the size asked for), and how much wider than
/// that: VT323 is tall and narrow, so it's drawn shorter and stretched a little, keeping text
/// about as wide as the layout was made for.
pub const FONT_SCALE: f32 = 0.95;
pub const FONT_ASPECT: f32 = 1.2;

thread_local! {
    static FONT: std::cell::RefCell<Option<Font>> = const { std::cell::RefCell::new(None) };
}

/// Load the UI font (once, at start).
pub fn load_font() {
    if !PIXEL_FONT {
        return;
    }
    if let Ok(mut f) = load_ttf_font_from_bytes(include_bytes!("../assets/VT323-Regular.ttf")) {
        // (Smoothed when stretched, rather than some columns doubled.)
        f.set_filter(FilterMode::Linear);
        FONT.with(|cell| *cell.borrow_mut() = Some(f));
    }
}

/// The size a font size is drawn at.
pub fn px(size: f32) -> u16 {
    (size * FONT_SCALE).round().max(1.0) as u16
}

/// Draw text in the UI font, its baseline at `y`.
pub fn text(t: &str, x: f32, y: f32, size: f32, color: Color) -> TextDimensions {
    if !PIXEL_FONT {
        return draw_text(t, x, y, size, color);
    }
    FONT.with(|cell| {
        let f = cell.borrow();
        draw_text_ex(t, x.round(), y.round(), TextParams { font: f.as_ref(), font_size: px(size), font_scale_aspect: FONT_ASPECT, color, ..Default::default() })
    })
}

/// How big text in the UI font is.
pub fn measure(t: &str, size: f32) -> TextDimensions {
    if !PIXEL_FONT {
        return measure_text(t, None, size as u16, 1.0);
    }
    FONT.with(|cell| {
        let mut m = measure_text(t, cell.borrow().as_ref(), px(size), 1.0);
        m.width *= FONT_ASPECT;
        m
    })
}

// --- Pixel-cut boxes ---

/// How much each corner of a box is cut away (pixels).
pub const CUT: f32 = 2.0;

/// A filled box with its corners cut.
pub fn fill(r: Rect, c: Color) {
    let k = CUT.min(r.w * 0.5).min(r.h * 0.5);
    draw_rectangle(r.x + k, r.y, r.w - 2.0 * k, r.h, c);
    draw_rectangle(r.x, r.y + k, k, r.h - 2.0 * k, c);
    draw_rectangle(r.x + r.w - k, r.y + k, k, r.h - 2.0 * k, c);
}

/// A box's outline, `t` thick, its corners cut (the sides meet corner to corner).
pub fn outline(r: Rect, t: f32, c: Color) {
    let k = t.max(CUT);
    draw_rectangle(r.x + k, r.y, r.w - 2.0 * k, t, c);
    draw_rectangle(r.x + k, r.y + r.h - t, r.w - 2.0 * k, t, c);
    draw_rectangle(r.x, r.y + k, t, r.h - 2.0 * k, c);
    draw_rectangle(r.x + r.w - t, r.y + k, t, r.h - 2.0 * k, c);
    if k > t {
        // (The step between a side and the cut.)
        for (x, y) in [(r.x + t, r.y + t), (r.x + r.w - 2.0 * t, r.y + t), (r.x + t, r.y + r.h - 2.0 * t), (r.x + r.w - 2.0 * t, r.y + r.h - 2.0 * t)] {
            draw_rectangle(x, y, t, t, c);
        }
    }
}

/// A floating window or panel: its body and a frame in the theme's outline colour.
pub fn window(r: Rect, a: f32) {
    let t = th();
    fill(Rect::new(r.x + 3.0, r.y + 4.0, r.w, r.h), Color::new(0.0, 0.0, 0.0, 0.35 * a));
    fill(r, Color::new(t.window.r, t.window.g, t.window.b, t.window.a * a));
    outline(r, 2.0, Color::new(t.border.r, t.border.g, t.border.b, a));
}

/// Which mouse button a tool is on: left, right, middle (as in Powder Toy).
pub const SLOT_COLORS: [Color; 3] = [
    Color::new(0.95, 0.36, 0.36, 1.0),
    Color::new(0.40, 0.62, 1.0, 1.0),
    Color::new(0.40, 0.88, 0.50, 1.0),
];
/// The mouse buttons in slot order.
pub const SLOT_BUTTONS: [MouseButton; 3] = [MouseButton::Left, MouseButton::Right, MouseButton::Middle];

/// The size of a button's label (smaller only if it wouldn't fit).
pub const LABEL: f32 = 16.0;

/// Mouse state for one frame, plus which widget (if any) owns a drag in progress.
pub struct Ui {
    pub mx: f32,
    pub my: f32,
    /// The left button went down this frame.
    pub pressed: bool,
    /// Which buttons went down this frame, in slot order (left, right, middle).
    pressed_any: [bool; 3],
    down: bool,
    /// The id of the widget a held mouse button started on (for sliders).
    pub drag: Option<u32>,
}

impl Ui {
    pub fn new() -> Self {
        Self { mx: 0.0, my: 0.0, pressed: false, pressed_any: [false; 3], down: false, drag: None }
    }

    /// Read this frame's mouse.
    pub fn begin(&mut self) {
        let (x, y) = mouse_position();
        self.mx = x;
        self.my = y;
        self.pressed = is_mouse_button_pressed(MouseButton::Left);
        self.pressed_any = SLOT_BUTTONS.map(is_mouse_button_pressed);
        self.down = is_mouse_button_down(MouseButton::Left);
        if !self.down {
            self.drag = None;
        }
    }

    pub fn over(&self, r: Rect) -> bool {
        r.contains(vec2(self.mx, self.my))
    }

    /// A flat button; `active` draws it selected. Returns true on the frame it is clicked.
    pub fn button(&mut self, r: Rect, label: &str, active: bool) -> bool {
        let hot = self.over(r);
        let t = th();
        fill(r, if active { t.active } else if hot { t.hover } else { t.button });
        if active || hot {
            outline(r, 2.0, if active { t.accent } else { t.border });
        }
        // Shrink the label to fit a narrow button.
        let full = measure(label, LABEL).width;
        let size = (LABEL * ((r.w - 8.0) / full).min(1.0)).max(11.0).floor();
        let m = measure(label, (size as u16) as f32);
        text(label, r.x + (r.w - m.width) * 0.5, r.y + (r.h + m.offset_y) * 0.5 - 1.0, size, if active { t.lit } else { t.text });
        hot && self.pressed
    }

    /// A button that can be greyed out: when `enabled` is false it shows dimmed and ignores
    /// clicks.
    pub fn button_if(&mut self, r: Rect, label: &str, enabled: bool) -> bool {
        if enabled {
            return self.button(r, label, false);
        }
        fill(r, alpha(th().button, 0.5));
        let size = LABEL;
        let m = measure(label, (size as u16) as f32);
        text(label, r.x + (r.w - m.width) * 0.5, r.y + (r.h + m.offset_y) * 0.5 - 1.0, size, alpha(th().muted, 0.5));
        false
    }

    /// Which mouse button (slot) clicked the rectangle this frame, if any.
    fn picked(&self, r: Rect) -> Option<usize> {
        if !self.over(r) {
            return None;
        }
        self.pressed_any.iter().position(|&p| p)
    }

    /// Outlines in each slot's colour for the slots this item is on, nested so several show.
    fn draw_marks(r: Rect, marks: [bool; 3]) {
        let mut inset = 0.0;
        for (k, &on) in marks.iter().enumerate() {
            if on {
                outline(Rect::new(r.x + inset, r.y + inset, r.w - 2.0 * inset, r.h - 2.0 * inset), 2.0, SLOT_COLORS[k]);
                inset += 2.0;
            }
        }
    }

    /// A tool button that any mouse button can pick: returns the slot (0 left, 1 right,
    /// 2 middle) that clicked it. marks says which slots already hold this tool.
    pub fn tool_button(&mut self, r: Rect, label: &str, marks: [bool; 3]) -> Option<usize> {
        let hot = self.over(r);
        let t = th();
        let on = marks.iter().any(|&m| m);
        fill(r, if on { t.active } else if hot { t.hover } else { t.button });
        Self::draw_marks(r, marks);
        let size = LABEL;
        let m = measure(label, (size as u16) as f32);
        text(label, r.x + (r.w - m.width) * 0.5, r.y + (r.h + m.offset_y) * 0.5 - 1.0, size, if on { t.lit } else { t.text });
        self.picked(r)
    }

    /// A material on the strip (as in Powder Toy): a block of its colour with its short code,
    /// picked by any mouse button. `hit` is the part of it that can be clicked (it may be
    /// partly scrolled out of sight).
    pub fn element(&mut self, r: Rect, hit: Rect, fill: Color, code: &str, marks: [bool; 3]) -> Option<usize> {
        self::fill(r, fill);
        if self.over(hit) {
            self::fill(r, Color::new(1.0, 1.0, 1.0, 0.2));
            outline(r, 2.0, th().accent);
        }
        Self::draw_marks(r, marks);
        // Dark letters on a light colour, light on a dark one.
        let light = 0.299 * fill.r + 0.587 * fill.g + 0.114 * fill.b > 0.55;
        let ink = if light { Color::new(0.06, 0.06, 0.08, 1.0) } else { Color::new(0.95, 0.96, 0.98, 1.0) };
        let m = measure(code, (17) as f32);
        text(code, r.x + (r.w - m.width) * 0.5, r.y + (r.h + m.offset_y) * 0.5 - 1.0, 17.0, ink);
        self.picked(hit)
    }

    /// A compact palette cell: a small swatch and a name, picked by any mouse button.
    pub fn swatch_cell(&mut self, r: Rect, swatch: Color, label: &str, marks: [bool; 3]) -> Option<usize> {
        let hot = self.over(r);
        let t = th();
        let on = marks.iter().any(|&m| m);
        fill(r, if on { t.active } else if hot { t.hover } else { t.button });
        Self::draw_marks(r, marks);
        let s = r.h - 12.0;
        draw_rectangle(r.x + 7.0, r.y + 6.0, s, s, swatch);
        draw_rectangle_lines(r.x + 7.0, r.y + 6.0, s, s, 1.0, Color::new(0.0, 0.0, 0.0, 0.45));
        // Shrink the label to fit a narrow cell.
        let room = r.w - 13.0 - s - 4.0;
        let full = measure(label, (16) as f32).width;
        let size = (16.0 * (room / full).min(1.0)).max(10.0).floor();
        let m = measure(label, (size as u16) as f32);
        text(label, r.x + 13.0 + s, r.y + (r.h + m.offset_y) * 0.5 - 1.0, size, if on { t.lit } else { t.text });
        self.picked(r)
    }

    /// A horizontal slider over `lo..=hi` on a log scale (good for sizes). Drags that start on
    /// it keep control until the button is released.
    pub fn slider_log(&mut self, id: u32, r: Rect, value: &mut f32, lo: f32, hi: f32) {
        if self.pressed && self.over(r) {
            self.drag = Some(id);
        }
        if self.drag == Some(id) && self.down {
            let t = ((self.mx - r.x) / r.w).clamp(0.0, 1.0);
            *value = (lo.ln() + (hi.ln() - lo.ln()) * t).exp();
        }
        let t = ((value.ln() - lo.ln()) / (hi.ln() - lo.ln())).clamp(0.0, 1.0);
        let mid = r.y + r.h * 0.5;
        let th = th();
        fill(Rect::new(r.x, mid - 3.0, r.w, 6.0), th.button);
        draw_rectangle(r.x, mid - 3.0, r.w * t, 6.0, th.border);
        let hot = self.over(r) || self.drag == Some(id);
        let knob = Rect::new((r.x + r.w * t - 5.0).round(), (mid - 9.0).round(), 10.0, 18.0);
        fill(knob, if hot { th.text } else { th.accent });
        outline(knob, 2.0, th.text);
    }

    /// A horizontal slider over `lo..=hi`, evenly spaced. Drags that start on it keep control
    /// until the button is released.
    pub fn slider(&mut self, id: u32, r: Rect, value: &mut f32, lo: f32, hi: f32) {
        if self.pressed && self.over(r) {
            self.drag = Some(id);
        }
        if self.drag == Some(id) && self.down {
            let t = ((self.mx - r.x) / r.w).clamp(0.0, 1.0);
            *value = lo + (hi - lo) * t;
        }
        let t = ((*value - lo) / (hi - lo)).clamp(0.0, 1.0);
        let mid = r.y + r.h * 0.5;
        let th = th();
        fill(Rect::new(r.x, mid - 3.0, r.w, 6.0), th.button);
        draw_rectangle(r.x, mid - 3.0, r.w * t, 6.0, th.border);
        let hot = self.over(r) || self.drag == Some(id);
        let knob = Rect::new((r.x + r.w * t - 5.0).round(), (mid - 9.0).round(), 10.0, 18.0);
        fill(knob, if hot { th.text } else { th.accent });
        outline(knob, 2.0, th.text);
    }

    /// A vertical slider over 0..1 (0 at the bottom), drawn by the caller. True while it is
    /// being dragged.
    pub fn slider_vertical(&mut self, id: u32, r: Rect, value: &mut f32) -> bool {
        if self.pressed && self.over(r) {
            self.drag = Some(id);
        }
        let held = self.drag == Some(id) && self.down;
        if held {
            *value = (1.0 - (self.my - r.y) / r.h).clamp(0.0, 1.0);
        }
        held
    }

    /// A small upper-case section label. (A hint after it in brackets is drawn smaller.)
    pub fn heading(&self, x: f32, y: f32, text: &str) {
        let (head, hint) = match text.find("  (") {
            Some(k) => (&text[..k], Some(text[k..].trim_start())),
            None => (text, None),
        };
        let m = self::text(head, x, y, 16.0, th().muted);
        if let Some(hint) = hint {
            self::text(hint, x + m.width + 8.0, y, 15.0, alpha(th().muted, 0.75));
        }
    }
}
