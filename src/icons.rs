//! The UI's icons, drawn from simple shapes (macroquad's font has no symbols, and nothing has
//! to be shipped with the game). Each is drawn centred on a point at a given size (about the
//! height it fills).

use macroquad::prelude::*;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Icon {
    /// Categories.
    Earth,
    Water,
    Metal,
    Fire,
    Gas,
    Soft,
    Build,
    Power,
    /// The tools.
    Heat,
    Erase,
    Fling,
    Drag,
    Wind,
    Blast,
    Mic,
    Spark,
    Lightning,
    /// The top bar.
    Play,
    Pause,
    Step,
    Undo,
    Redo,
    Reset,
    Clear,
    Search,
    Gear,
    Scenes,
}

/// Draw `icon` centred on `c`, about `s` pixels tall, in `col`.
pub fn draw(icon: Icon, c: Vec2, s: f32, col: Color) {
    let h = s * 0.5;
    let w = (s * 0.08).max(1.5);
    match icon {
        Icon::Earth => {
            // Two mountains.
            draw_triangle(vec2(c.x - h, c.y + h * 0.8), vec2(c.x - h * 0.15, c.y - h * 0.7), vec2(c.x + h * 0.6, c.y + h * 0.8), col);
            let back = Color::new(col.r, col.g, col.b, col.a * 0.6);
            draw_triangle(vec2(c.x - h * 0.1, c.y + h * 0.8), vec2(c.x + h * 0.45, c.y - h * 0.25), vec2(c.x + h, c.y + h * 0.8), back);
        }
        Icon::Water => {
            // A droplet.
            draw_circle(c.x, c.y + h * 0.3, h * 0.55, col);
            draw_triangle(vec2(c.x - h * 0.52, c.y + h * 0.15), vec2(c.x, c.y - h * 0.85), vec2(c.x + h * 0.52, c.y + h * 0.15), col);
        }
        Icon::Metal => {
            // An ingot: a trapezoid, its top face lighter.
            let (t, b) = (c.y - h * 0.35, c.y + h * 0.55);
            draw_triangle(vec2(c.x - h * 0.9, b), vec2(c.x - h * 0.55, t), vec2(c.x + h * 0.9, b), col);
            draw_triangle(vec2(c.x - h * 0.55, t), vec2(c.x + h * 0.55, t), vec2(c.x + h * 0.9, b), col);
            draw_line(c.x - h * 0.55, t, c.x + h * 0.55, t, w, Color::new(1.0, 1.0, 1.0, col.a * 0.6));
        }
        Icon::Fire => {
            // A flame: a rounded base with three tongues of different heights licking up.
            draw_circle(c.x, c.y + h * 0.45, h * 0.5, col);
            draw_triangle(vec2(c.x - h * 0.5, c.y + h * 0.42), vec2(c.x - h * 0.42, c.y - h * 0.3), vec2(c.x - h * 0.05, c.y + h * 0.3), col);
            draw_triangle(vec2(c.x - h * 0.3, c.y + h * 0.35), vec2(c.x + h * 0.05, c.y - h * 0.95), vec2(c.x + h * 0.32, c.y + h * 0.35), col);
            draw_triangle(vec2(c.x + h * 0.05, c.y + h * 0.3), vec2(c.x + h * 0.48, c.y - h * 0.45), vec2(c.x + h * 0.5, c.y + h * 0.42), col);
            // Its hot heart.
            draw_circle(c.x, c.y + h * 0.55, h * 0.22, Color::new(0.08, 0.09, 0.11, col.a * 0.5));
        }
        Icon::Gas => {
            // A cloud of bubbles rising: big low, smaller higher, rings.
            for (dx, dy, r) in [(-0.4f32, 0.45f32, 0.38f32), (0.35, 0.3, 0.3), (-0.05, -0.2, 0.25), (0.4, -0.6, 0.17), (-0.45, -0.55, 0.13)] {
                draw_circle_lines(c.x + dx * h, c.y + dy * h, r * h, w * 1.2, col);
            }
        }
        Icon::Soft => {
            // A leaf: two arcs of a lens, and its vein.
            for k in 0..12 {
                let t = k as f32 / 11.0;
                let y = c.y + h * 0.8 - t * h * 1.6;
                let r = (t * std::f32::consts::PI).sin() * h * 0.55;
                draw_line(c.x - r + (t - 0.5) * h * 0.4, y, c.x + r + (t - 0.5) * h * 0.4, y, h * 0.17, col);
            }
            draw_line(c.x - h * 0.3, c.y + h * 0.9, c.x + h * 0.25, c.y - h * 0.6, w, Color::new(0.08, 0.09, 0.11, col.a * 0.6));
        }
        Icon::Build => {
            // Bricks: two courses, offset.
            let (bw, bh, gap) = (h * 0.85, h * 0.5, h * 0.12);
            for (row, off) in [(-1.0f32, 0.0f32), (0.0, bw * 0.5), (1.0, 0.0)] {
                let y = c.y - bh * 0.5 + row * (bh + gap);
                let mut x = c.x - h - off;
                while x < c.x + h {
                    let x0 = x.max(c.x - h);
                    let x1 = (x + bw).min(c.x + h);
                    if x1 > x0 {
                        draw_rectangle(x0, y, x1 - x0, bh, col);
                    }
                    x += bw + gap;
                }
            }
        }
        Icon::Power => {
            // A lightning bolt.
            let pts = [vec2(0.25, -0.95), vec2(-0.45, 0.1), vec2(0.0, 0.1), vec2(-0.25, 0.95), vec2(0.5, -0.15), vec2(0.05, -0.15)];
            let p = |k: usize| vec2(c.x + pts[k].x * h, c.y + pts[k].y * h);
            draw_triangle(p(0), p(1), p(2), col);
            draw_triangle(p(0), p(2), p(5), col);
            draw_triangle(p(5), p(2), p(4), col);
            draw_triangle(p(2), p(3), p(4), col);
        }
        Icon::Heat => {
            // Three wavy lines of heat rising off a hot plate.
            draw_rectangle(c.x - h * 0.85, c.y + h * 0.62, h * 1.7, h * 0.26, col);
            for k in -1..=1 {
                let x0 = c.x + k as f32 * h * 0.5;
                let mut last = vec2(x0, c.y + h * 0.45);
                for s in 1..=8 {
                    let t = s as f32 / 8.0;
                    let p = vec2(x0 + (t * std::f32::consts::TAU).sin() * h * 0.16, c.y + h * 0.45 - t * h * 1.3);
                    draw_line(last.x, last.y, p.x, p.y, w * 1.3, col);
                    last = p;
                }
            }
        }
        Icon::Erase => {
            // An eraser, tilted, its tip a darker band, on the line it rubs out.
            let (u, v) = (Vec2::from_angle(-0.7), Vec2::from_angle(-0.7 + std::f32::consts::FRAC_PI_2));
            let o = c + vec2(-h * 0.05, -h * 0.1);
            let corner = |a: f32, b: f32| o + u * a * h + v * b * h;
            let quad = |a0: f32, a1: f32, colr: Color| {
                draw_triangle(corner(a0, -0.38), corner(a1, -0.38), corner(a1, 0.38), colr);
                draw_triangle(corner(a0, -0.38), corner(a1, 0.38), corner(a0, 0.38), colr);
            };
            quad(-0.3, 0.85, col);
            quad(-0.85, -0.3, Color::new(col.r, col.g, col.b, col.a * 0.5));
            draw_line(c.x - h * 0.9, c.y + h * 0.85, c.x + h * 0.9, c.y + h * 0.85, w, col);
        }
        Icon::Fling => {
            // An arrow thrown up and right, with speed lines behind it.
            let (from, to) = (vec2(c.x - h * 0.35, c.y + h * 0.35), vec2(c.x + h * 0.75, c.y - h * 0.75));
            draw_line(from.x, from.y, to.x, to.y, w * 1.5, col);
            arrow_head(to, (to - from).normalize(), h * 0.5, col);
            for k in 0..2 {
                let o = vec2(-h * 0.25, h * 0.25) * (k as f32 + 1.0) + vec2(h * 0.05, h * 0.25) * (if k == 0 { -1.0 } else { 1.0 });
                let a = from + o;
                draw_line(a.x, a.y, a.x - h * 0.35, a.y + h * 0.35, w * 1.1, col);
            }
        }
        Icon::Drag => {
            // A move cross: four arrows out from the middle.
            draw_line(c.x - h * 0.8, c.y, c.x + h * 0.8, c.y, w * 1.4, col);
            draw_line(c.x, c.y - h * 0.8, c.x, c.y + h * 0.8, w * 1.4, col);
            for d in [vec2(1.0, 0.0), vec2(-1.0, 0.0), vec2(0.0, 1.0), vec2(0.0, -1.0)] {
                arrow_head(c + d * h * 0.95, d, h * 0.42, col);
            }
            draw_circle(c.x, c.y, h * 0.2, col);
        }
        Icon::Wind => {
            // Three gusts, each curling over at its end.
            for (k, (len, y)) in [(1.3f32, -0.45f32), (1.6, 0.05), (1.0, 0.55)].into_iter().enumerate() {
                let y = c.y + y * h;
                let x0 = c.x - h * 0.85;
                let x1 = x0 + len * h * 0.85;
                draw_line(x0, y, x1, y, w * 1.3, col);
                if k != 2 {
                    let r = h * 0.2;
                    let mut last = vec2(x1, y);
                    for s in 1..=8 {
                        let a = std::f32::consts::FRAC_PI_2 - s as f32 / 8.0 * std::f32::consts::PI * 1.4;
                        let p = vec2(x1 + a.cos() * r, y - r + a.sin() * r);
                        draw_line(last.x, last.y, p.x, p.y, w * 1.2, col);
                        last = p;
                    }
                }
            }
        }
        Icon::Blast => {
            // A starburst: long and short spikes in turn round a core.
            for k in 0..10 {
                let a = k as f32 * std::f32::consts::TAU / 10.0 - std::f32::consts::FRAC_PI_2;
                let len = if k % 2 == 0 { 0.95 } else { 0.6 };
                let tip = c + Vec2::from_angle(a) * h * len;
                let side = Vec2::from_angle(a + std::f32::consts::FRAC_PI_2) * h * 0.2;
                draw_triangle(tip, c + side, c - side, col);
            }
            draw_circle(c.x, c.y, h * 0.4, col);
        }
        Icon::Spark => {
            // A zigzag of current ending in a little burst.
            let pts = [vec2(-0.8, -0.7), vec2(-0.2, -0.35), vec2(-0.45, 0.05), vec2(0.15, 0.4)];
            for k in 0..3 {
                let (a, b) = (pts[k], pts[k + 1]);
                draw_line(c.x + a.x * h, c.y + a.y * h, c.x + b.x * h, c.y + b.y * h, w * 1.4, col);
            }
            let burst = vec2(c.x + 0.35 * h, c.y + 0.55 * h);
            for k in 0..6 {
                let a = k as f32 * std::f32::consts::TAU / 6.0 + 0.3;
                let r = if k % 2 == 0 { 0.45 } else { 0.28 };
                draw_line(burst.x, burst.y, burst.x + a.cos() * r * h, burst.y + a.sin() * r * h, w, col);
            }
        }
        Icon::Lightning => {
            // A cloud with a bolt coming out of it.
            for (dx, dy, r) in [(-0.4f32, -0.45f32, 0.3f32), (0.0, -0.6, 0.38), (0.4, -0.45, 0.3)] {
                draw_circle(c.x + dx * h, c.y + dy * h, r * h, col);
            }
            draw_rectangle(c.x - 0.7 * h, c.y - 0.5 * h, 1.4 * h, 0.3 * h, col);
            let pts = [vec2(0.1, -0.15), vec2(-0.25, 0.35), vec2(0.05, 0.35), vec2(-0.2, 0.95)];
            for k in 0..3 {
                let (a, b) = (pts[k], pts[k + 1]);
                draw_line(c.x + a.x * h, c.y + a.y * h, c.x + b.x * h, c.y + b.y * h, w * 1.5, col);
            }
        }
        Icon::Mic => {
            // A microphone: a capsule in a cradle, on a stand.
            let (cw, top, bot) = (h * 0.42, c.y - h * 0.9, c.y + h * 0.15);
            draw_circle(c.x, top + cw * 0.5, cw * 0.5, col);
            draw_circle(c.x, bot - cw * 0.5, cw * 0.5, col);
            draw_rectangle(c.x - cw * 0.5, top + cw * 0.5, cw, bot - top - cw, col);
            let r = h * 0.42;
            let mut last = vec2(c.x - r, c.y - h * 0.15);
            for s in 1..=10 {
                let a = std::f32::consts::PI * (1.0 - s as f32 / 10.0);
                let p = vec2(c.x + a.cos() * r, c.y - h * 0.15 + a.sin() * r);
                draw_line(last.x, last.y, p.x, p.y, w * 1.2, col);
                last = p;
            }
            draw_line(c.x, c.y + h * 0.27, c.x, c.y + h * 0.75, w * 1.3, col);
            draw_line(c.x - h * 0.35, c.y + h * 0.8, c.x + h * 0.35, c.y + h * 0.8, w * 1.4, col);
        }
        Icon::Play => {
            draw_triangle(vec2(c.x - h * 0.55, c.y - h * 0.75), vec2(c.x - h * 0.55, c.y + h * 0.75), vec2(c.x + h * 0.75, c.y), col);
        }
        Icon::Pause => {
            draw_rectangle(c.x - h * 0.6, c.y - h * 0.7, h * 0.4, h * 1.4, col);
            draw_rectangle(c.x + h * 0.2, c.y - h * 0.7, h * 0.4, h * 1.4, col);
        }
        Icon::Step => {
            draw_triangle(vec2(c.x - h * 0.7, c.y - h * 0.7), vec2(c.x - h * 0.7, c.y + h * 0.7), vec2(c.x + h * 0.35, c.y), col);
            draw_rectangle(c.x + h * 0.4, c.y - h * 0.7, h * 0.3, h * 1.4, col);
        }
        Icon::Undo | Icon::Redo | Icon::Reset => {
            // A circular arrow (undo turns back left, redo right, reset all the way round).
            let (from, to) = match icon {
                Icon::Undo => (0.2f32, 1.25f32),
                Icon::Redo => (0.2, 1.25),
                _ => (0.15, 1.85),
            };
            let flip = if icon == Icon::Redo { -1.0 } else { 1.0 };
            let r = h * 0.6;
            let steps = 14;
            let mut last = None;
            for k in 0..=steps {
                let a = std::f32::consts::PI * (from + (to - from) * k as f32 / steps as f32);
                let p = vec2(c.x + flip * a.cos() * r, c.y + a.sin() * r * -1.0);
                if let Some(q) = last {
                    let q: Vec2 = q;
                    draw_line(q.x, q.y, p.x, p.y, w * 1.2, col);
                }
                last = Some(p);
            }
            // The arrow head at the start.
            let a = std::f32::consts::PI * from;
            let p = vec2(c.x + flip * a.cos() * r, c.y - a.sin() * r);
            draw_triangle(vec2(p.x - flip * h * 0.35, p.y - h * 0.05), vec2(p.x + flip * h * 0.3, p.y - h * 0.05), vec2(p.x, p.y + h * 0.4), col);
        }
        Icon::Clear => {
            draw_line(c.x - h * 0.6, c.y - h * 0.6, c.x + h * 0.6, c.y + h * 0.6, w * 1.4, col);
            draw_line(c.x + h * 0.6, c.y - h * 0.6, c.x - h * 0.6, c.y + h * 0.6, w * 1.4, col);
        }
        Icon::Search => {
            draw_circle_lines(c.x - h * 0.15, c.y - h * 0.15, h * 0.5, w * 1.3, col);
            draw_line(c.x + h * 0.2, c.y + h * 0.2, c.x + h * 0.75, c.y + h * 0.75, w * 1.8, col);
        }
        Icon::Gear => {
            for k in 0..8 {
                let a = k as f32 * std::f32::consts::TAU / 8.0;
                draw_line(c.x, c.y, c.x + a.cos() * h * 0.85, c.y + a.sin() * h * 0.85, h * 0.3, col);
            }
            draw_circle(c.x, c.y, h * 0.6, col);
            draw_circle(c.x, c.y, h * 0.25, crate::ui::PANEL);
        }
        Icon::Scenes => {
            let q = h * 0.42;
            for (dx, dy) in [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
                draw_rectangle(c.x + dx * q * 1.1 - q * 0.5 - q * 0.45, c.y + dy * q * 1.1 - q * 0.45 - q * 0.5, q * 1.8, q * 1.8, col);
            }
        }
    }
}

/// A filled arrow head with its tip at `tip`, pointing along `dir` (a unit vector), `len` long.
fn arrow_head(tip: Vec2, dir: Vec2, len: f32, col: Color) {
    let back = tip - dir * len;
    let side = dir.perp() * len * 0.6;
    draw_triangle(tip, back + side, back - side, col);
}
