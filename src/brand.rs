//! Crucible's mark: a pixel-art iron crucible brimming with molten metal, droplets rising from
//! it (`assets/crucible.png`, the art at 5x; ready-made smaller sizes beside it, scaled down by
//! averaging so they stay clean when tiny). Built into the game: the window and taskbar icon, and the mark
//! at the top-left of the top bar.

const PNG_16: &[u8] = include_bytes!("../assets/crucible-16.png");
const PNG_32: &[u8] = include_bytes!("../assets/crucible-32.png");
const PNG_64: &[u8] = include_bytes!("../assets/crucible-64.png");
const PNG_128: &[u8] = include_bytes!("../assets/crucible-128.png");
/// The art at 5x (512 square), for showing big and crisp (the loading screen).
const PNG_ART: &[u8] = include_bytes!("../assets/crucible.png");

/// A PNG as (width, height, RGBA pixels, row-major).
fn decode(bytes: &[u8]) -> (usize, usize, Vec<u8>) {
    let mut d = png::Decoder::new(bytes);
    d.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut r = d.read_info().expect("Crucible's mark is a PNG");
    let mut buf = vec![0; r.output_buffer_size()];
    let info = r.next_frame(&mut buf).expect("Crucible's mark reads");
    let (w, h) = (info.width as usize, info.height as usize);
    let px = match info.color_type {
        png::ColorType::Rgba => buf[..w * h * 4].to_vec(),
        png::ColorType::Rgb => buf[..w * h * 3].chunks(3).flat_map(|c| [c[0], c[1], c[2], 255]).collect(),
        png::ColorType::GrayscaleAlpha => buf[..w * h * 2].chunks(2).flat_map(|c| [c[0], c[0], c[0], c[1]]).collect(),
        _ => buf[..w * h].iter().flat_map(|&g| [g, g, g, 255]).collect(),
    };
    (w, h, px)
}

/// The mark as `size` x `size` RGBA pixels (row-major), for `size` 16, 32, 64 or 128 (any
/// other: the 128 one), with its size.
/// The mark at 5x (each art pixel 5 pixels: 512 square), as RGBA pixels, with its size.
pub fn art() -> (usize, Vec<u8>) {
    let (w, _, px) = decode(PNG_ART);
    (w, px)
}

pub fn mark(size: usize) -> (usize, Vec<u8>) {
    let bytes = match size {
        16 => PNG_16,
        32 => PNG_32,
        64 => PNG_64,
        _ => PNG_128,
    };
    let (w, _, px) = decode(bytes);
    (w, px)
}

/// The window and taskbar icon.
pub fn icon() -> macroquad::miniquad::conf::Icon {
    let mut i = macroquad::miniquad::conf::Icon { small: [0; 16 * 16 * 4], medium: [0; 32 * 32 * 4], big: [0; 64 * 64 * 4] };
    i.small.copy_from_slice(&mark(16).1);
    i.medium.copy_from_slice(&mark(32).1);
    i.big.copy_from_slice(&mark(64).1);
    i
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_mark_comes_in_every_size_on_a_clear_ground() {
        for size in [16, 32, 64, 128] {
            let (w, px) = mark(size);
            assert_eq!((w, px.len()), (size, size * size * 4), "{size}");
            assert_eq!(px[3], 0, "clear in the corner at {size}");
            // Somewhere in it, molten orange.
            assert!(px.chunks(4).any(|p| p[3] > 200 && p[0] > 220 && p[1] > 90 && p[2] < 80), "molten metal at {size}");
        }
        let _ = icon();
    }
}
