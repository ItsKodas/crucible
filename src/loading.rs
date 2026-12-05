//! The loading screen, while the GPU engine starts: Crucible's pixel-art mark, big and crisp,
//! its orbs of molten metal cut out of the art and floating up out of the pot over and over,
//! and its name under it in a pixel font.

use macroquad::prelude::*;
use std::cell::RefCell;

/// Screen pixels per art pixel.
const PX: f32 = 3.0;
/// In the 5x art (512 square): where the pot's mouth is, across and down.
const MOUTH: (f32, f32, f32) = (121.0, 390.0, 175.0);

/// The art cut apart: the pot on its own, and each orb above it (its picture, and where it sat
/// in the art).
struct Art {
    pot: Texture2D,
    orbs: Vec<(Texture2D, Vec2)>,
}

thread_local! {
    static ART: RefCell<Option<std::rc::Rc<Art>>> = const { RefCell::new(None) };
}

/// Cut the art into its pieces (everything joined pixel to pixel is one): the biggest is the
/// pot, the rest are the orbs.
fn cut() -> Art {
    let (size, px) = crate::brand::art();
    let solid = |i: usize| px[i * 4 + 3] > 0;
    let mut piece = vec![u32::MAX; size * size];
    let mut pieces: Vec<Vec<usize>> = Vec::new();
    for start in 0..size * size {
        if !solid(start) || piece[start] != u32::MAX {
            continue;
        }
        let id = pieces.len() as u32;
        let (mut stack, mut all) = (vec![start], Vec::new());
        piece[start] = id;
        while let Some(i) = stack.pop() {
            all.push(i);
            let (x, y) = ((i % size) as i32, (i / size) as i32);
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let (nx, ny) = (x + dx, y + dy);
                    if nx >= 0 && ny >= 0 && (nx as usize) < size && (ny as usize) < size {
                        let j = ny as usize * size + nx as usize;
                        if solid(j) && piece[j] == u32::MAX {
                            piece[j] = id;
                            stack.push(j);
                        }
                    }
                }
            }
        }
        pieces.push(all);
    }
    let pot = (0..pieces.len()).max_by_key(|&k| pieces[k].len()).unwrap_or(0);
    let texture = |w: usize, h: usize, rgba: &[u8]| {
        let t = Texture2D::from_rgba8(w as u16, h as u16, rgba);
        t.set_filter(FilterMode::Nearest);
        t
    };
    // The pot: the art with the orbs taken out.
    let mut pot_px = px.clone();
    for (k, p) in pieces.iter().enumerate() {
        if k != pot {
            for &i in p {
                pot_px[i * 4..i * 4 + 4].copy_from_slice(&[0, 0, 0, 0]);
            }
        }
    }
    let orbs = pieces
        .iter()
        .enumerate()
        .filter(|&(k, _)| k != pot)
        .map(|(_, p)| {
            let (x0, y0) = (p.iter().map(|&i| i % size).min().unwrap(), p.iter().map(|&i| i / size).min().unwrap());
            let (x1, y1) = (p.iter().map(|&i| i % size).max().unwrap(), p.iter().map(|&i| i / size).max().unwrap());
            let (w, h) = (x1 - x0 + 1, y1 - y0 + 1);
            let mut rgba = vec![0u8; w * h * 4];
            for &i in p {
                let (x, y) = (i % size - x0, i / size - y0);
                rgba[(y * w + x) * 4..(y * w + x) * 4 + 4].copy_from_slice(&px[i * 4..i * 4 + 4]);
            }
            (texture(w, h, &rgba), vec2(x0 as f32, y0 as f32))
        })
        .collect();
    Art { pot: texture(size, size, &pot_px), orbs }
}

/// A 5 x 7 pixel font, just the letters it needs: rows top to bottom, bit 4 the left column.
fn glyph(c: char) -> [u8; 7] {
    match c {
        'C' => [0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110],
        'R' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001],
        'U' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'I' => [0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        'B' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110],
        'L' => [0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111],
        'E' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111],
        'O' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'A' => [0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'D' => [0b11110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b11110],
        'N' => [0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001],
        'G' => [0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01111],
        '.' => [0, 0, 0, 0, 0, 0b01100, 0b01100],
        _ => [0; 7],
    }
}

/// `text` in the pixel font, each font pixel `size` square, centred on `cx` with its top at
/// `y`; `shade` gives each row's colour (0 the top row).
fn pixel_text(text: &str, cx: f32, y: f32, size: f32, shade: impl Fn(usize) -> Color) {
    let w = text.chars().count() as f32 * 6.0 * size - size;
    let x0 = (cx - w * 0.5).round();
    for (k, c) in text.chars().enumerate() {
        let g = glyph(c);
        for (row, bits) in g.iter().enumerate() {
            for col in 0..5 {
                if bits & (1 << (4 - col)) != 0 {
                    let x = x0 + (k as f32 * 6.0 + col as f32) * size;
                    draw_rectangle(x, y + row as f32 * size, size, size, shade(row));
                }
            }
        }
    }
}

/// A steady pseudo-random number in 0..1 for `k`.
fn hash(k: u32) -> f32 {
    let mut x = k.wrapping_mul(0x9E37_79B9) ^ 0x85EB_CA6B;
    x ^= x >> 15;
    x = x.wrapping_mul(0x2C1B_3C6D);
    x ^= x >> 12;
    (x & 0xFFFF) as f32 / 65535.0
}

/// Draw the loading screen over everything, at time `t` (seconds).
pub fn draw(t: f64) {
    let (w, h) = (screen_width(), screen_height());
    draw_rectangle(0.0, 0.0, w, h, Color::new(0.035, 0.04, 0.055, 1.0));
    let art = ART.with(|a| a.borrow_mut().get_or_insert_with(|| std::rc::Rc::new(cut())).clone());
    // The art at 5x drawn at 3/5: every art pixel exactly 3 screen pixels.
    let s = PX / 5.0;
    let side = 512.0 * s;
    let (ax, ay) = (((w - side) * 0.5).round(), ((h - side) * 0.5 - 70.0).round());
    let t = t as f32;
    let snap = |v: f32| (v / PX).round() * PX;

    // The orbs float up out of the pot's mouth, sway, and fade as they rise, over and over;
    // each starts where it sat in the art, shifted down into the pot, so they rise in the art's
    // own arrangement. (Behind the pot, so they come up out of it.)
    let (mx0, mx1, my) = (ax + MOUTH.0 * s, ax + MOUTH.1 * s, ay + MOUTH.2 * s);
    let rise = 150.0;
    for (k, (tex, at)) in art.orbs.iter().enumerate() {
        for copy in 0..2u32 {
            let key = k as u32 * 2 + copy;
            let life = 2.4 + hash(key * 7 + 1) * 1.2;
            let phase = ((t + hash(key * 13 + 5) * life + copy as f32 * life * 0.5) / life).fract();
            let (tw, th) = (tex.width() * s, tex.height() * s);
            // Across: where it sat in the art, or (the second of each) somewhere else over the
            // mouth.
            let x = if copy == 0 { ax + at.x * s } else { mx0 + hash(key * 31 + 2) * (mx1 - mx0 - tw) };
            let x = x + (t * 1.7 + key as f32).sin() * 5.0 * phase;
            let y = my - th * 0.5 - phase * rise - (if copy == 0 { (my - (ay + at.y * s)) * 0.15 } else { 0.0 });
            let a = (phase * 6.0).min(1.0) * (1.0 - phase).powf(0.7);
            draw_texture_ex(tex, snap(x), snap(y), Color::new(1.0, 1.0, 1.0, a), DrawTextureParams { dest_size: Some(vec2(tw, th)), ..Default::default() });
        }
    }
    draw_texture_ex(&art.pot, ax, ay, WHITE, DrawTextureParams { dest_size: Some(vec2(side, side)), ..Default::default() });

    // The name, warm and bright at the top fading to ember orange, and what is happening.
    let name_y = ay + side + 18.0;
    pixel_text("CRUCIBLE", w * 0.5, name_y, 6.0, |row| {
        let f = row as f32 / 6.0;
        Color::new(1.0, 0.93 - 0.35 * f, 0.62 - 0.5 * f, 1.0)
    });
    let dots = ((t * 2.5) as usize) % 4;
    let mut status = String::from("LOADING");
    status.push_str(&".".repeat(dots));
    status.push_str(&" ".repeat(3 - dots));
    pixel_text(&status, w * 0.5, name_y + 7.0 * 6.0 + 22.0, 3.0, |_| Color::new(0.55, 0.57, 0.62, 1.0));
}
