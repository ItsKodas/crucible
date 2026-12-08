//! Laser beams on the GPU engine. A laser shines a beam of white light the way the brush was
//! dragged when it was painted, there all at once (not specks flying along): each frame the
//! beam is traced from every bit on the laser's front, straight on through air, gas and
//! flame, mirrored off metal, and bent going into and out of clear things (glass, water,
//! ice; see light.rs for how each bends light). The first time the white beam goes into
//! something clear it fans out into the colours of the rainbow, each bent its own amount.
//! Where a beam ends in something that soaks light up, it heats it, hard: a laser burns
//! through wood, melts wax and metal, lights gunpowder.

use crate::light::{Optics, WHITE, index};
use crate::sim::{DIAMETER, Material, World};
use glam::Vec2;

/// A straight run of a beam (to draw): from `a` to `b`, of colour `wave` (or `WHITE`),
/// carrying `power` (a share of one laser bit's).
#[derive(Clone, Copy, Debug)]
pub struct Ray {
    pub a: Vec2,
    pub b: Vec2,
    pub wave: f32,
    pub power: f32,
}

/// Heat a beam gives what soaks it up (deg C a second, for one laser bit's whole beam, before
/// the material's heat capacity).
pub const BEAM_HEAT: f32 = 1500.0;
/// The colours white light fans out into in something clear.
pub const COLOURS: usize = 7;
/// Share of a beam's power a mirror keeps.
pub const MIRROR_KEEP: f32 = 0.9;
/// Share of a beam's power left after a world unit through something clear (water, glass
/// soak up a little of it, and warm).
pub const CLEAR_KEEP: f32 = 0.995;
/// At most this many turns (bounces, bends) a beam makes, and this far (world units) it goes.
pub const MOST_TURNS: u32 = 40;
pub const MOST_LENGTH: f32 = 1500.0;
/// At most this many runs of beam at once, over all lasers.
const MOST_RAYS: usize = 4000;
/// How far a beam goes in a step as it is traced (world units).
const STEP: f32 = 0.25;

/// Keep a run of beam to draw (not the empty ones where a beam turns on the spot).
fn add_ray(rays: &mut Vec<Ray>, r: Ray) {
    if r.a.distance_squared(r.b) > 0.01 {
        rays.push(r);
    }
}

/// A beam still to trace: where from, which way, its colour and power, turns so far, and how
/// far it has gone.
struct Leg {
    pos: Vec2,
    dir: Vec2,
    wave: f32,
    power: f32,
    turns: u32,
    gone: f32,
}

impl World {
    /// Trace every laser's beam for this frame (see the module's notes).
    pub(crate) fn gpu_beams(&mut self, dt: f32) {
        self.rays.clear();
        let n = self.len();
        let lasers: Vec<usize> = (0..n).filter(|&i| self.mat[i] == Material::Laser).collect();
        if lasers.is_empty() {
            return;
        }
        self.ensure_grid();
        let mut legs: Vec<Leg> = Vec::new();
        for &i in &lasers {
            let dir = self.ids.get(i).and_then(|id| self.beams.get(id)).copied().unwrap_or(Vec2::X).normalize_or(Vec2::X);
            // (Only from the laser's front: a bit with more laser just ahead of it shines into
            // its own block.)
            let ahead = self.pos[i] + dir * DIAMETER;
            if self.nearest(ahead).is_some_and(|j| self.mat[j] == Material::Laser) {
                continue;
            }
            legs.push(Leg { pos: self.pos[i] + dir * 0.6, dir, wave: WHITE, power: 1.0, turns: 0, gone: 0.0 });
        }
        let (w, h) = (self.width, self.height);
        let mut heat: Vec<(usize, f32)> = Vec::new();
        let mut glints = Vec::new();
        while let Some(mut leg) = legs.pop() {
            if self.rays.len() >= MOST_RAYS {
                break;
            }
            let mut start = leg.pos;
            loop {
                let next = leg.pos + leg.dir * STEP;
                let outside = next.x < 0.0 || next.y < 0.0 || next.x > w || next.y > h;
                if outside || leg.gone > MOST_LENGTH || leg.turns > MOST_TURNS || leg.power < 0.01 {
                    add_ray(&mut self.rays, Ray { a: start, b: leg.pos, wave: leg.wave, power: leg.power });
                    break;
                }
                let (here, _) = self.optics_at(leg.pos);
                let (there, j) = self.optics_at(next);
                match there {
                    Optics::Absorb => {
                        add_ray(&mut self.rays, Ray { a: start, b: next, wave: leg.wave, power: leg.power });
                        if let Some(j) = j {
                            heat.push((j, leg.power));
                        }
                        glints.push(crate::light::Glint { pos: next, wave: leg.wave, age: 0.0 });
                        break;
                    }
                    Optics::Mirror => {
                        let face = self.facing(next, self.mat[j.unwrap()]);
                        add_ray(&mut self.rays, Ray { a: start, b: leg.pos, wave: leg.wave, power: leg.power });
                        leg.dir = if face == Vec2::ZERO || leg.dir.dot(face) >= 0.0 { -leg.dir } else { (leg.dir - 2.0 * leg.dir.dot(face) * face).normalize_or(-leg.dir) };
                        leg.power *= MIRROR_KEEP;
                        leg.turns += 1;
                        start = leg.pos;
                        continue;
                    }
                    _ => {}
                }
                if here == there {
                    if let (Optics::Clear(..), Some(j)) = (there, j) {
                        // (Something clear soaks up a little, and warms.)
                        let lost = leg.power * (1.0 - CLEAR_KEEP.powf(STEP));
                        heat.push((j, lost));
                        leg.power -= lost;
                    }
                    leg.pos = next;
                    leg.gone += STEP;
                    continue;
                }
                // Crossing a surface. White light going into something clear fans out into
                // its colours: each goes on from here on its own.
                if leg.wave < 0.0 && matches!(there, Optics::Clear(..)) {
                    add_ray(&mut self.rays, Ray { a: start, b: leg.pos, wave: leg.wave, power: leg.power });
                    for c in 0..COLOURS {
                        legs.push(Leg { wave: (c as f32 + 0.5) / COLOURS as f32, power: leg.power / COLOURS as f32, ..leg });
                    }
                    break;
                }
                let n1 = if let Optics::Clear(b, s) = here { index(b, s, leg.wave) } else { 1.0 };
                let n2 = if let Optics::Clear(b, s) = there { index(b, s, leg.wave) } else { 1.0 };
                let mut face = match (there, j) {
                    (Optics::Clear(..), Some(j)) => self.facing(next, self.mat[j]),
                    _ => self.nearest(leg.pos).map_or(Vec2::ZERO, |k| self.facing(leg.pos, self.mat[k])),
                };
                if face == Vec2::ZERO {
                    leg.pos = next;
                    leg.gone += STEP;
                    continue;
                }
                if face.dot(leg.dir) > 0.0 {
                    face = -face;
                }
                add_ray(&mut self.rays, Ray { a: start, b: leg.pos, wave: leg.wave, power: leg.power });
                let eta = n1 / n2;
                let cos_i = -face.dot(leg.dir);
                let k = 1.0 - eta * eta * (1.0 - cos_i * cos_i);
                if k < 0.0 {
                    // Too shallow to get out: it reflects back in.
                    leg.dir = (leg.dir + 2.0 * cos_i * face).normalize_or(-leg.dir);
                } else {
                    leg.dir = (eta * leg.dir + (eta * cos_i - k.sqrt()) * face).normalize_or(leg.dir);
                    leg.pos = next;
                    leg.gone += STEP;
                }
                leg.turns += 1;
                start = leg.pos;
            }
        }
        for (j, power) in heat {
            let c = self.mat[j].props().heat_capacity.max(0.3);
            self.temp[j] = (self.temp[j] + BEAM_HEAT * power * dt / c).min(crate::sim::HOTTEST);
        }
        // (A glint where each beam ends, kept few.)
        let room = 600usize.saturating_sub(self.glints.len()).min(64);
        self.glints.extend(glints.into_iter().take(room));
    }
}
