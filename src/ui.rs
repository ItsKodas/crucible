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

/// Mouse state for one frame, plus which widget (if any) owns a drag in progress.
pub struct Ui {
    pub mx: f32,
    pub my: f32,
    pressed: bool,
    down: bool,
    /// The id of the widget a held mouse button started on (for sliders).
    pub drag: Option<u32>,
}

impl Ui {
    pub fn new() -> Self {
        Self { mx: 0.0, my: 0.0, pressed: false, down: false, drag: None }
    }

    /// Read this frame's mouse.
    pub fn begin(&mut self) {
        let (x, y) = mouse_position();
        self.mx = x;
        self.my = y;
        self.pressed = is_mouse_button_pressed(MouseButton::Left);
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
        let size = 18.0;
        let m = measure_text(label, None, size as u16, 1.0);
        draw_text(label, r.x + (r.w - m.width) * 0.5, r.y + (r.h + m.offset_y) * 0.5 - 1.0, size, TEXT);
        hot && self.pressed
    }

    /// A list row: a colour swatch, a name and a key hint on the right. Returns true when
    /// clicked.
    pub fn swatch_row(&mut self, r: Rect, swatch: Color, label: &str, key: &str, active: bool) -> bool {
        let hot = self.over(r);
        let fill = if active { ACTIVE } else if hot { HOVER } else { BUTTON };
        draw_rectangle(r.x, r.y, r.w, r.h, fill);
        if active {
            draw_rectangle(r.x, r.y, 3.0, r.h, ACCENT);
        }
        let s = r.h - 10.0;
        draw_rectangle(r.x + 9.0, r.y + 5.0, s, s, swatch);
        draw_rectangle_lines(r.x + 9.0, r.y + 5.0, s, s, 1.0, Color::new(0.0, 0.0, 0.0, 0.45));
        let size = 18.0;
        let m = measure_text(label, None, size as u16, 1.0);
        draw_text(label, r.x + 17.0 + s, r.y + (r.h + m.offset_y) * 0.5 - 1.0, size, TEXT);
        let k = measure_text(key, None, 16, 1.0);
        draw_text(key, r.x + r.w - k.width - 9.0, r.y + (r.h + k.offset_y) * 0.5 - 1.0, 16.0, MUTED);
        hot && self.pressed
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

    /// A small upper-case section label.
    pub fn heading(&self, x: f32, y: f32, text: &str) {
        draw_text(text, x, y, 16.0, MUTED);
    }
}
