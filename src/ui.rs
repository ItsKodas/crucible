//! A tiny immediate-mode UI drawn straight into the window: flat buttons, a slider and
//! section labels for the sidebar. Each widget is drawn and handled in one call, every frame.

use macroquad::prelude::*;

pub const BG: Color = Color::new(0.075, 0.082, 0.105, 1.0);
pub const PANEL: Color = Color::new(0.11, 0.12, 0.15, 1.0);
pub const BUTTON: Color = Color::new(0.16, 0.17, 0.21, 1.0);
pub const HOVER: Color = Color::new(0.21, 0.23, 0.28, 1.0);
pub const ACTIVE: Color = Color::new(0.24, 0.33, 0.48, 1.0);
pub const ACCENT: Color = Color::new(0.45, 0.68, 1.0, 1.0);
pub const TEXT: Color = Color::new(0.90, 0.92, 0.95, 1.0);
pub const MUTED: Color = Color::new(0.55, 0.58, 0.64, 1.0);
/// Which mouse button a tool is on: left, right, middle (as in Powder Toy).
pub const SLOT_COLORS: [Color; 3] = [
    Color::new(0.95, 0.36, 0.36, 1.0),
    Color::new(0.40, 0.62, 1.0, 1.0),
    Color::new(0.40, 0.88, 0.50, 1.0),
];
/// The mouse buttons in slot order.
pub const SLOT_BUTTONS: [MouseButton; 3] = [MouseButton::Left, MouseButton::Right, MouseButton::Middle];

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
        let fill = if active { ACTIVE } else if hot { HOVER } else { BUTTON };
        draw_rectangle(r.x, r.y, r.w, r.h, fill);
        if active {
            draw_rectangle(r.x, r.y, 3.0, r.h, ACCENT);
        }
        // Shrink the label to fit a narrow button.
        let full = measure_text(label, None, 18, 1.0).width;
        let size = (18.0 * ((r.w - 8.0) / full).min(1.0)).max(11.0).floor();
        let m = measure_text(label, None, size as u16, 1.0);
        draw_text(label, r.x + (r.w - m.width) * 0.5, r.y + (r.h + m.offset_y) * 0.5 - 1.0, size, TEXT);
        hot && self.pressed
    }

    /// A button that can be greyed out: when `enabled` is false it shows dimmed and ignores
    /// clicks.
    pub fn button_if(&mut self, r: Rect, label: &str, enabled: bool) -> bool {
        if enabled {
            return self.button(r, label, false);
        }
        draw_rectangle(r.x, r.y, r.w, r.h, Color::new(BUTTON.r, BUTTON.g, BUTTON.b, 0.5));
        let size = 18.0;
        let m = measure_text(label, None, size as u16, 1.0);
        draw_text(label, r.x + (r.w - m.width) * 0.5, r.y + (r.h + m.offset_y) * 0.5 - 1.0, size, Color::new(MUTED.r, MUTED.g, MUTED.b, 0.5));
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
                draw_rectangle_lines(r.x + inset, r.y + inset, r.w - 2.0 * inset, r.h - 2.0 * inset, 2.0, SLOT_COLORS[k]);
                inset += 2.0;
            }
        }
    }

    /// A tool button that any mouse button can pick: returns the slot (0 left, 1 right,
    /// 2 middle) that clicked it. marks says which slots already hold this tool.
    pub fn tool_button(&mut self, r: Rect, label: &str, marks: [bool; 3]) -> Option<usize> {
        let hot = self.over(r);
        let fill = if marks.iter().any(|&m| m) { ACTIVE } else if hot { HOVER } else { BUTTON };
        draw_rectangle(r.x, r.y, r.w, r.h, fill);
        Self::draw_marks(r, marks);
        let size = 18.0;
        let m = measure_text(label, None, size as u16, 1.0);
        draw_text(label, r.x + (r.w - m.width) * 0.5, r.y + (r.h + m.offset_y) * 0.5 - 1.0, size, TEXT);
        self.picked(r)
    }

    /// A material on the strip (as in Powder Toy): a block of its colour with its short code,
    /// picked by any mouse button. `hit` is the part of it that can be clicked (it may be
    /// partly scrolled out of sight).
    pub fn element(&mut self, r: Rect, hit: Rect, fill: Color, code: &str, marks: [bool; 3]) -> Option<usize> {
        draw_rectangle(r.x, r.y, r.w, r.h, fill);
        if self.over(hit) {
            draw_rectangle(r.x, r.y, r.w, r.h, Color::new(1.0, 1.0, 1.0, 0.2));
        }
        draw_rectangle_lines(r.x, r.y, r.w, r.h, 1.0, Color::new(0.0, 0.0, 0.0, 0.35));
        Self::draw_marks(r, marks);
        // Dark letters on a light colour, light on a dark one.
        let light = 0.299 * fill.r + 0.587 * fill.g + 0.114 * fill.b > 0.55;
        let ink = if light { Color::new(0.06, 0.06, 0.08, 1.0) } else { Color::new(0.95, 0.96, 0.98, 1.0) };
        let m = measure_text(code, None, 17, 1.0);
        draw_text(code, r.x + (r.w - m.width) * 0.5, r.y + (r.h + m.offset_y) * 0.5 - 1.0, 17.0, ink);
        self.picked(hit)
    }

    /// A compact palette cell: a small swatch and a name, picked by any mouse button.
    pub fn swatch_cell(&mut self, r: Rect, swatch: Color, label: &str, marks: [bool; 3]) -> Option<usize> {
        let hot = self.over(r);
        let fill = if marks.iter().any(|&m| m) { ACTIVE } else if hot { HOVER } else { BUTTON };
        draw_rectangle(r.x, r.y, r.w, r.h, fill);
        Self::draw_marks(r, marks);
        let s = r.h - 12.0;
        draw_rectangle(r.x + 7.0, r.y + 6.0, s, s, swatch);
        draw_rectangle_lines(r.x + 7.0, r.y + 6.0, s, s, 1.0, Color::new(0.0, 0.0, 0.0, 0.45));
        // Shrink the label to fit a narrow cell.
        let room = r.w - 13.0 - s - 4.0;
        let full = measure_text(label, None, 16, 1.0).width;
        let size = (16.0 * (room / full).min(1.0)).max(10.0).floor();
        let m = measure_text(label, None, size as u16, 1.0);
        draw_text(label, r.x + 13.0 + s, r.y + (r.h + m.offset_y) * 0.5 - 1.0, size, TEXT);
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
        draw_rectangle(r.x, mid - 2.0, r.w, 4.0, BUTTON);
        draw_rectangle(r.x, mid - 2.0, r.w * t, 4.0, ACCENT);
        let knob = if self.over(r) || self.drag == Some(id) { 8.0 } else { 7.0 };
        draw_circle(r.x + r.w * t, mid, knob, TEXT);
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
        draw_rectangle(r.x, mid - 2.0, r.w, 4.0, BUTTON);
        draw_rectangle(r.x, mid - 2.0, r.w * t, 4.0, ACCENT);
        let knob = if self.over(r) || self.drag == Some(id) { 8.0 } else { 7.0 };
        draw_circle(r.x + r.w * t, mid, knob, TEXT);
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

    /// A small upper-case section label.
    pub fn heading(&self, x: f32, y: f32, text: &str) {
        draw_text(text, x, y, 16.0, MUTED);
    }
}
