//! Light: photons, tiny specks of light that fly in straight lines and ignore gravity. Each
//! has a colour (`wave`, red 0 to violet 1), or is white (`WHITE`: light as lamps and lasers
//! give it, every colour at once, until something clear splits it: the first time a white
//! photon goes into glass, water or ice it becomes one colour, at random). They are
//! not particles (nothing pushes them): a list of their own, moved in short steps.
//!
//! What a photon meets decides what it does. Clear things (glass, water, ice) bend it as it
//! goes in and out (Snell's law), each colour a little differently (violet more than red,
//! made stronger than in life so a rainbow fits in the world), and a ray too shallow to get
//! out reflects inside. Metal mirrors it. Gases, flames and the light blocks let it through.
//! Anything else soaks it up and warms a little.
//!
//! Photons come from painting them (they fly the way the brush was dragged), from lamps (every
//! way) and from lasers (one way: the way the brush was dragged when the laser was painted).

use crate::brush::Area;
use crate::sim::{DIAMETER, Material, World};
use glam::Vec2;

#[derive(Clone, Copy, Debug)]
pub struct Photon {
    pub pos: Vec2,
    pub dir: Vec2,
    /// Its colour: red 0 to violet 1, or `WHITE`.
    pub wave: f32,
}

/// The colour of white light (every colour at once, not yet split).
pub const WHITE: f32 = -1.0;

/// A flare where light struck something or bounced off it (to draw), and how old it is (s).
#[derive(Clone, Copy, Debug)]
pub struct Glint {
    pub pos: Vec2,
    pub wave: f32,
    pub age: f32,
}

/// How long a glint shows (s), and at most how many at once.
pub const GLINT_LIFE: f32 = 0.25;
const GLINTS: usize = 600;

/// How fast light goes (world units/s; slowed, so it can be seen going).
pub const SPEED: f32 = 150.0;
/// The longest step it takes at once (world units).
const STEP: f32 = 0.25;
/// At most this many photons at once (more are not made).
const MOST: usize = 3000;
/// Photons a second from each bit of a lamp, and of a laser.
const LAMP_RATE: f32 = 4.0;
const LASER_RATE: f32 = 80.0;
/// The share of the brush's spots that give off a photon each frame, painting light.
const PAINT_SHARE: f32 = 0.12;
/// Heat a photon soaked up gives (deg C).
const ABSORB_HEAT: f32 = 0.6;
/// A point is in a material if one of its particles is this close (world units).
const INSIDE: f32 = 0.75;
/// The neighbourhood a surface's facing is worked out over (world units): wide, so a face
/// built of particles reads as flat rather than as the bumps of its particles.
const FACING: f32 = 3.5;

/// What light does in a material.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum Optics {
    /// Goes straight through (air, gas, flame, the light blocks).
    Pass,
    /// Clear: bends it, with this refractive index at the middle of the spectrum, spread this
    /// much from red to violet.
    Clear(f32, f32),
    Mirror,
    Absorb,
}

impl Material {
    fn optics(self) -> Optics {
        use Material::*;
        match self {
            // (Glass like quartz glass, its colours spread several times more than real glass,
            // but not so far that a beam straight on at a prism is caught inside it.)
            Glass | MoltenGlass => Optics::Clear(1.46, 0.06),
            Water => Optics::Clear(1.333, 0.04),
            Ice => Optics::Clear(1.31, 0.03),
            LiquidOxygen | LiquidHydrogen => Optics::Clear(1.22, 0.02),
            LiquidHelium | SuperfluidHelium => Optics::Clear(1.03, 0.01),
            PressedIce => Optics::Clear(1.31, 0.03),
            Acid | Lye | SaltWater => Optics::Clear(1.34, 0.04),
            Iron | Steel | Copper | Tin | Bronze | MoltenIron | MoltenSteel | MoltenCopper | MoltenTin | MoltenBronze => Optics::Mirror,
            Lamp | Laser | Photon => Optics::Pass,
            m if m.is_gas() || m.props().ghost => Optics::Pass,
            _ => Optics::Absorb,
        }
    }
}

/// Refractive index at colour `wave`.
pub(crate) fn index(base: f32, spread: f32, wave: f32) -> f32 {
    base + spread * (wave.max(0.0) - 0.5)
}

/// The colour of light of colour `wave` (red 0 to violet 1), as RGB.
pub fn spectrum(wave: f32) -> [f32; 3] {
    if wave < 0.0 {
        return [1.0, 0.97, 0.92];
    }
    let h = wave.clamp(0.0, 1.0) * 0.78 * 6.0;
    let x = 1.0 - ((h % 2.0) - 1.0).abs();
    match h as i32 {
        0 => [1.0, x, 0.0],
        1 => [x, 1.0, 0.0],
        2 => [0.0, 1.0, x],
        3 => [0.0, x, 1.0],
        4 => [x, 0.0, 1.0],
        _ => [1.0, 0.0, x],
    }
}

impl World {
    /// A photon at `pos` heading along `dir`, of colour `wave` (none if there are too many).
    pub fn emit_photon(&mut self, pos: Vec2, dir: Vec2, wave: f32) {
        if self.photons.len() < MOST && dir != Vec2::ZERO {
            let wave = if wave < 0.0 { WHITE } else { wave.min(1.0) };
            self.photons.push(Photon { pos, dir: dir.normalize(), wave });
        }
    }

    /// Painting light: white photons from spots in `area`, flying the way the brush is going
    /// (`paint_dir`). How many.
    pub(crate) fn paint_light(&mut self, area: &Area) -> usize {
        let (lo, hi) = area.bounds();
        let dir = self.paint_dir;
        let mut made = 0;
        let mut y = lo.y;
        while y <= hi.y {
            let mut x = lo.x;
            while x <= hi.x {
                let p = Vec2::new(x, y);
                if area.contains(p) && self.rand() < PAINT_SHARE {
                    self.emit_photon(p, dir, WHITE);
                    made += 1;
                }
                x += DIAMETER;
            }
            y += DIAMETER;
        }
        made
    }

    /// Lasers just painted (from `first` on) shine the way the brush was going.
    pub(crate) fn aim_lasers(&mut self, first: usize) {
        for i in first..self.len() {
            if self.mat[i] == Material::Laser {
                if let Some(&id) = self.ids.get(i) {
                    self.beams.insert(id, self.paint_dir);
                }
            }
        }
    }

    /// The particle nearest `p` within `INSIDE`, if any.
    pub(crate) fn nearest(&self, p: Vec2) -> Option<usize> {
        let (n, mut best, mut found) = (self.len(), INSIDE * INSIDE, None);
        self.grid.for_each_near(p, |j| {
            if j < n {
                let d2 = self.pos[j].distance_squared(p);
                if d2 < best {
                    best = d2;
                    found = Some(j);
                }
            }
        });
        found
    }

    /// The way a surface of `m` near `p` faces (out of it), or zero if it can't be told.
    pub(crate) fn facing(&self, p: Vec2, m: Material) -> Vec2 {
        let n = self.len();
        let mut sum = Vec2::ZERO;
        let mut seen: Vec<usize> = Vec::with_capacity(64);
        // (The grid's near search reaches about two diameters: look round a ring too.)
        for off in [Vec2::ZERO, Vec2::X, -Vec2::X, Vec2::Y, -Vec2::Y] {
            self.grid.for_each_near(p + off * 2.0 * DIAMETER, |j| {
                if j < n && self.mat[j] == m && !seen.contains(&j) {
                    seen.push(j);
                    let d = p - self.pos[j];
                    let l = d.length();
                    if l < FACING && l > 1e-4 {
                        sum += d / l * (FACING - l);
                    }
                }
            });
        }
        sum.normalize_or_zero()
    }

    /// What light meets at `p`: how it acts there, and the particle (if any).
    pub(crate) fn optics_at(&self, p: Vec2) -> (Optics, Option<usize>) {
        match self.nearest(p) {
            Some(j) => (self.mat[j].optics(), Some(j)),
            None => (Optics::Pass, None),
        }
    }

    /// Lamps and lasers shine, and the light moves on (see the module's notes). Once a frame.
    pub(crate) fn move_light(&mut self, dt: f32) {
        let n = self.len();
        self.glints.retain_mut(|g| {
            g.age += dt;
            g.age < GLINT_LIFE
        });
        let has_lights = self.mat.iter().any(|&m| m == Material::Lamp || (m == Material::Laser && !crate::gpu::active()));
        if self.photons.is_empty() && !has_lights {
            return;
        }
        self.ensure_grid();
        // Lamps every way, lasers their way, from their surface.
        for i in 0..n {
            let (rate, dir) = match self.mat[i] {
                Material::Lamp => (LAMP_RATE, Vec2::from_angle(self.rand() * std::f32::consts::TAU)),
                // (On the GPU engine a laser is a beam: see beam.rs.)
                Material::Laser if crate::gpu::active() => continue,
                Material::Laser => (LASER_RATE, self.ids.get(i).and_then(|id| self.beams.get(id)).copied().unwrap_or(Vec2::X)),
                _ => continue,
            };
            if self.rand() < rate * dt {
                self.emit_photon(self.pos[i] + dir * 0.6, dir, WHITE);
            }
        }
        let steps = ((SPEED * dt) / STEP).ceil().max(1.0) as usize;
        let h = SPEED * dt / steps as f32;
        let (w, ht) = (self.width, self.height);
        let mut photons = std::mem::take(&mut self.photons);
        let mut heat: Vec<usize> = Vec::new();
        let mut glints: Vec<Glint> = Vec::new();
        // (Colours for white light split by something clear.)
        let mut seed = (self.photons_split as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut colour = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f32 / (1u64 << 53) as f32
        };
        photons.retain_mut(|ph| {
            for _ in 0..steps {
                let next = ph.pos + ph.dir * h;
                if next.x < 0.0 || next.y < 0.0 || next.x > w || next.y > ht {
                    return false;
                }
                let (here, _) = self.optics_at(ph.pos);
                let (there, j) = self.optics_at(next);
                match there {
                    Optics::Absorb => {
                        if let Some(j) = j {
                            heat.push(j);
                        }
                        glints.push(Glint { pos: next, wave: ph.wave, age: 0.0 });
                        return false;
                    }
                    Optics::Mirror => {
                        let m = self.mat[j.unwrap()];
                        let face = self.facing(next, m);
                        if ph.dir.dot(face) < 0.0 {
                            ph.dir = (ph.dir - 2.0 * ph.dir.dot(face) * face).normalize_or(-ph.dir);
                            glints.push(Glint { pos: next, wave: ph.wave, age: 0.0 });
                        } else if face == Vec2::ZERO {
                            ph.dir = -ph.dir;
                        }
                        continue;
                    }
                    _ => {}
                }
                if here == there {
                    ph.pos = next;
                    continue;
                }
                // Crossing a surface: in or out of something clear, or between two. White light
                // going into something clear is split: it becomes one colour.
                if ph.wave < 0.0 && matches!(there, Optics::Clear(..)) {
                    ph.wave = colour();
                }
                let n1 = if let Optics::Clear(b, s) = here { index(b, s, ph.wave) } else { 1.0 };
                let n2 = if let Optics::Clear(b, s) = there { index(b, s, ph.wave) } else { 1.0 };
                // The surface's facing, from whichever side is clear.
                let mut face = match (there, j) {
                    (Optics::Clear(..), Some(j)) => self.facing(next, self.mat[j]),
                    _ => self.nearest(ph.pos).map_or(Vec2::ZERO, |k| self.facing(ph.pos, self.mat[k])),
                };
                if face == Vec2::ZERO {
                    ph.pos = next;
                    continue;
                }
                if face.dot(ph.dir) > 0.0 {
                    face = -face;
                }
                let eta = n1 / n2;
                let cos_i = -face.dot(ph.dir);
                let k = 1.0 - eta * eta * (1.0 - cos_i * cos_i);
                if k < 0.0 {
                    // Too shallow to get out: it reflects back in.
                    ph.dir = (ph.dir + 2.0 * cos_i * face).normalize_or(-ph.dir);
                } else {
                    ph.dir = (eta * ph.dir + (eta * cos_i - k.sqrt()) * face).normalize_or(ph.dir);
                    ph.pos = next;
                }
            }
            true
        });
        self.photons = photons;
        self.photons_split = self.photons_split.wrapping_add(1);
        let room = GLINTS.saturating_sub(self.glints.len());
        self.glints.extend(glints.into_iter().take(room));
        for j in heat {
            let c = self.mat[j].props().heat_capacity.max(0.3);
            self.temp[j] = (self.temp[j] + ABSORB_HEAT / c).min(crate::sim::HOTTEST);
        }
    }
}
