//! Sound: what a microphone placed in the world hears.
//!
//! The pressure layer in air.rs can't carry audible sound (its cells are two units wide and
//! its waves slowed to 150 units/s, so nothing above ~37 Hz fits), so sound has a grid of its
//! own on the same cells: a damped 2D wave equation, one layer per voice (a thud, a clang, a
//! tink and a hiss). Things that happen in the world (a stone landing, glass snapping, a
//! blast) add a pulse to their voices' layers where they happen; the pulse spreads out at the
//! speed of sound, fades with distance, reflects off solids (and is muffled going through
//! them), leaks through gaps and rings round sealed spaces. What reaches the mic becomes a
//! loudness per voice per ear (`Hearing`), which audio.rs turns into sound.

use crate::air::CELL;
use crate::sim::{Edges, Material, World};
use glam::Vec2;

/// How many voices (layers) there are.
pub const VOICES: usize = 4;

/// The kinds of sound, each with its own layer and its own sound in the synth (the index of
/// each voice in a `Mix`).
#[allow(dead_code)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Voice {
    /// Heavy, dull: stone, sand, wood, a blast's boom.
    Thud = 0,
    /// Ringing metal.
    Clang = 1,
    /// Glass and ice: high and glassy.
    Tink = 2,
    /// Noise: splashes, fire, boiling, rope fibres.
    Hiss = 3,
}

/// A weight (or level) per voice.
pub type Mix = [f32; VOICES];

/// What the mic hears in one step: a loudness per voice for each ear.
#[derive(Clone, Copy, Default, Debug)]
pub struct Hearing {
    pub left: Mix,
    pub right: Mix,
}

/// Speed of sound (world units/s), the same as the pressure waves'.
const SPEED: f32 = 150.0;
/// Wave steps per `step`.
const SUBSTEPS: usize = 4;
/// How easily sound goes through a solid cell compared with open air (the coupling between
/// cells is the smaller of theirs): low, so most of a wave bounces off a solid surface.
const SOLID_K: f32 = 0.1;
/// Damping per wave step: in open air (so echoes die away in a second or two), and inside
/// solids (so what goes into a wall is muffled).
const AIR_DAMP: f32 = 0.012;
const SOLID_DAMP: f32 = 0.2;
/// Cells along an open edge that soak up sound going out, and how much the outermost takes
/// per wave step (as the air's sponge).
const SPONGE: usize = 8;
const SPONGE_TAKE: f32 = 0.2;
/// A source's bump: its radius (cells) and how far it reaches (cells).
const BUMP_R: f32 = 1.2;
const BUMP_REACH: isize = 3;
/// The mic hears changes in pressure, not a steady pressure: what a sound leaves behind (a
/// pulse added never leaves a closed space, and spreads out only slowly in the open) is taken
/// out, following the field over this long (seconds).
const MIC_HIGH_PASS: f32 = 0.05;
/// How fast the loudness follows the field (seconds), and how fast the direction does.
const ENVELOPE_TAU: f32 = 0.012;
const PAN_TAU: f32 = 0.06;
/// How far to one side a sound can be panned (1: only the near ear hears it).
const MAX_PAN: f32 = 0.85;
/// A layer whose every value is below this is set to exactly zero (silence), and skipped.
const QUIET: f32 = 1e-7;

/// One voice's layer: the field now and a step ago.
#[derive(Clone)]
struct Layer {
    u: Vec<f32>,
    prev: Vec<f32>,
    /// Whether anything is in it (a silent layer is skipped).
    live: bool,
    /// The steady part of the field at the mic (taken out: the mic hears changes), the
    /// smoothed loudness there, and the smoothed sound flow across it (x and size).
    steady: f32,
    env: f32,
    flow_x: f32,
    flow: f32,
}

pub struct Sound {
    /// Where the microphone is (none: nothing is heard, and nothing is worked out).
    pub mic: Option<Vec2>,
    /// Sound switched on.
    pub on: bool,
    nx: usize,
    ny: usize,
    layers: Vec<Layer>,
    /// Sources waiting for the next step: (where, per-voice weights, energy).
    queue: Vec<(Vec2, Mix, f32)>,
    /// What the mic heard, a step at a time, since the last `take_frames`.
    frames: Vec<Hearing>,
    /// The edges the field was last stepped with.
    edges: Edges,
    /// Per-cell coupling and damping, rebuilt from the solid map each step.
    k: Vec<f32>,
    damp: Vec<f32>,
    next: Vec<f32>,
}

impl Sound {
    pub fn new(width: f32, height: f32) -> Self {
        let nx = (width / CELL).ceil() as usize;
        let ny = (height / CELL).ceil() as usize;
        let n = nx * ny;
        let layer = Layer { u: vec![0.0; n], prev: vec![0.0; n], live: false, steady: 0.0, env: 0.0, flow_x: 0.0, flow: 0.0 };
        Self {
            mic: None,
            on: true,
            nx,
            ny,
            layers: vec![layer; VOICES],
            queue: Vec::new(),
            frames: Vec::new(),
            edges: Edges::Walls,
            k: vec![1.0; n],
            damp: vec![AIR_DAMP; n],
            next: vec![0.0; n],
        }
    }

    /// Whether anything is listening (sound on and a mic placed). Nothing is worked out
    /// otherwise.
    pub fn listening(&self) -> bool {
        self.on && self.mic.is_some()
    }

    /// A sound made at `at`, shared between the voices by `mix`, as loud as `energy` (it
    /// adds a pulse of size √energy, so loudness goes as the square root, like amplitude).
    pub fn emit(&mut self, at: Vec2, mix: Mix, energy: f32) {
        if !self.listening() || !(energy > 0.0) || !energy.is_finite() {
            return;
        }
        self.queue.push((at, mix, energy));
    }

    /// What the mic has heard since the last call, a `Hearing` per step.
    pub fn take_frames(&mut self) -> Vec<Hearing> {
        std::mem::take(&mut self.frames)
    }

    /// Silence: every layer and what the mic was hearing to zero.
    pub fn silence(&mut self) {
        for l in &mut self.layers {
            l.u.iter_mut().for_each(|v| *v = 0.0);
            l.prev.iter_mut().for_each(|v| *v = 0.0);
            l.live = false;
            l.steady = 0.0;
            l.env = 0.0;
            l.flow_x = 0.0;
            l.flow = 0.0;
        }
        self.queue.clear();
    }

    /// Moves the sound on by `dt`: adds the waiting sources, runs the wave steps over the
    /// `solid` cells (the air grid's cells, `nx * ny`) and records what the mic hears.
    pub fn step(&mut self, dt: f32, solid: &[bool], edges: Edges) {
        let Some(mic) = self.mic.filter(|_| self.on) else {
            self.queue.clear();
            return;
        };
        let (nx, ny) = (self.nx, self.ny);
        let n = nx * ny;
        if edges != self.edges {
            self.edges = edges;
        }
        // Coupling and damping per cell, with the sponge along open edges.
        for i in 0..n {
            let s = solid.get(i).copied().unwrap_or(false);
            self.k[i] = if s { SOLID_K } else { 1.0 };
            self.damp[i] = if s { SOLID_DAMP } else { AIR_DAMP };
        }
        if edges != Edges::Loop {
            let open_floor = edges == Edges::Void;
            for y in 0..ny {
                for x in 0..nx {
                    let mut d = x.min(nx - 1 - x).min(y);
                    if open_floor {
                        d = d.min(ny - 1 - y);
                    }
                    if d < SPONGE {
                        let t = 1.0 - d as f32 / SPONGE as f32;
                        let i = y * nx + x;
                        self.damp[i] = self.damp[i].max(SPONGE_TAKE * t * t);
                    }
                }
            }
        }
        // Sources.
        for (at, mix, energy) in std::mem::take(&mut self.queue) {
            let a = energy.sqrt();
            let (cx, cy) = (at.x / CELL - 0.5, at.y / CELL - 0.5);
            let (x0, y0) = (cx.round() as isize, cy.round() as isize);
            let mut bump = Vec::new();
            for dy in -BUMP_REACH..=BUMP_REACH {
                for dx in -BUMP_REACH..=BUMP_REACH {
                    let (x, y) = (x0 + dx, y0 + dy);
                    let Some(i) = self.index(x, y) else { continue };
                    let r2 = (x as f32 - cx).powi(2) + (y as f32 - cy).powi(2);
                    bump.push((i, a * (-r2 / (BUMP_R * BUMP_R)).exp()));
                }
            }
            for (v, w) in mix.iter().enumerate() {
                if *w <= 0.0 {
                    continue;
                }
                let layer = &mut self.layers[v];
                layer.live = true;
                for &(i, b) in &bump {
                    // Into both, so it starts still and spreads out both ways.
                    layer.u[i] += b * w;
                    layer.prev[i] += b * w;
                }
            }
        }
        // The waves.
        let h = dt / SUBSTEPS as f32;
        let c2 = (SPEED * h / CELL).powi(2);
        let env_k = 1.0 - (-h / ENVELOPE_TAU).exp();
        let pan_k = 1.0 - (-h / PAN_TAU).exp();
        let steady_k = 1.0 - (-h / MIC_HIGH_PASS).exp();
        let (mx, my) = (mic.x / CELL - 0.5, mic.y / CELL - 0.5);
        let mut hear = Hearing::default();
        for v in 0..VOICES {
            if !self.layers[v].live {
                let l = &mut self.layers[v];
                l.steady = 0.0;
                l.env = 0.0;
                l.flow_x = 0.0;
                l.flow = 0.0;
                continue;
            }
            let mut peak_l = 0.0f32;
            let mut peak_r = 0.0f32;
            for _ in 0..SUBSTEPS {
                self.wave_step(v, c2);
                let l = &self.layers[v];
                // Loudness and the direction the sound is going at the mic: the sound
                // flows along -u_t * grad u.
                let u = self.sample(&l.u, mx, my);
                let ut = (u - self.sample(&l.prev, mx, my)) / h;
                let gx = (self.sample(&l.u, mx + 0.5, my) - self.sample(&l.u, mx - 0.5, my)) / CELL;
                let gy = (self.sample(&l.u, mx, my + 0.5) - self.sample(&l.u, mx, my - 0.5)) / CELL;
                let fx = -ut * gx;
                let f = (ut * gx).hypot(ut * gy);
                let l = &mut self.layers[v];
                l.steady += (u - l.steady) * steady_k;
                l.env += ((u - l.steady).abs() - l.env) * env_k;
                l.flow_x += (fx - l.flow_x) * pan_k;
                l.flow += (f - l.flow) * pan_k;
                // Going right (+x) means it came from the left: louder in the left ear.
                let pan = if l.flow > 1e-12 { (l.flow_x / l.flow).clamp(-MAX_PAN, MAX_PAN) } else { 0.0 };
                peak_l = peak_l.max(l.env * ((1.0 + pan) * 0.5).sqrt());
                peak_r = peak_r.max(l.env * ((1.0 - pan) * 0.5).sqrt());
            }
            hear.left[v] = peak_l;
            hear.right[v] = peak_r;
            // A layer that has died away is silence.
            let l = &mut self.layers[v];
            if l.u.iter().zip(&l.prev).all(|(a, b)| a.abs() < QUIET && b.abs() < QUIET) {
                l.u.iter_mut().for_each(|x| *x = 0.0);
                l.prev.iter_mut().for_each(|x| *x = 0.0);
                l.live = false;
            }
        }
        self.frames.push(hear);
    }

    /// The index of cell (x, y), wrapping round in a looped world; none outside it.
    fn index(&self, x: isize, y: isize) -> Option<usize> {
        let (nx, ny) = (self.nx as isize, self.ny as isize);
        if self.edges == Edges::Loop {
            return Some((y.rem_euclid(ny) * nx + x.rem_euclid(nx)) as usize);
        }
        (x >= 0 && y >= 0 && x < nx && y < ny).then(|| (y * nx + x) as usize)
    }

    /// One wave step of layer `v`: u'' = div(k grad u), damped. Past an edge the field
    /// mirrors (a reflecting edge); open edges soak sound up in the sponge instead.
    fn wave_step(&mut self, v: usize, c2: f32) {
        let (nx, ny) = (self.nx, self.ny);
        let wrap = self.edges == Edges::Loop;
        let k = &self.k;
        let damp = &self.damp;
        let layer = &self.layers[v];
        let (u, prev) = (&layer.u, &layer.prev);
        let next = &mut self.next;
        for y in 0..ny {
            for x in 0..nx {
                let i = y * nx + x;
                let ui = u[i];
                let ki = k[i];
                let mut lap = 0.0;
                let mut side = |j: Option<usize>| {
                    if let Some(j) = j {
                        lap += ki.min(k[j]) * (u[j] - ui);
                    }
                };
                if wrap {
                    side(Some(y * nx + (x + nx - 1) % nx));
                    side(Some(y * nx + (x + 1) % nx));
                    side(Some(((y + ny - 1) % ny) * nx + x));
                    side(Some(((y + 1) % ny) * nx + x));
                } else {
                    side((x > 0).then(|| i - 1));
                    side((x + 1 < nx).then(|| i + 1));
                    side((y > 0).then(|| i - nx));
                    side((y + 1 < ny).then(|| i + nx));
                }
                let vel = (ui - prev[i]) * (1.0 - damp[i]);
                next[i] = ui + vel + c2 * lap;
            }
        }
        let layer = &mut self.layers[v];
        std::mem::swap(&mut layer.prev, &mut layer.u);
        std::mem::swap(&mut layer.u, &mut self.next);
    }

    /// Bilinear sample at fractional cell coordinates (cell centres at integers).
    fn sample(&self, f: &[f32], x: f32, y: f32) -> f32 {
        let (x0, y0) = (x.floor(), y.floor());
        let (tx, ty) = (x - x0, y - y0);
        let (x0, y0) = (x0 as isize, y0 as isize);
        let at = |x: isize, y: isize| -> f32 {
            let (nx, ny) = (self.nx as isize, self.ny as isize);
            let (x, y) = if self.edges == Edges::Loop { (x.rem_euclid(nx), y.rem_euclid(ny)) } else { (x.clamp(0, nx - 1), y.clamp(0, ny - 1)) };
            f[(y * nx + x) as usize]
        };
        let a = at(x0, y0) * (1.0 - tx) + at(x0 + 1, y0) * tx;
        let b = at(x0, y0 + 1) * (1.0 - tx) + at(x0 + 1, y0 + 1) * tx;
        a * (1.0 - ty) + b * ty
    }

    /// Grid size (cells across, cells down).
    #[allow(dead_code)]
    pub fn size(&self) -> (usize, usize) {
        (self.nx, self.ny)
    }
}

/// Mixes for the sounds the world makes.
pub const HISS: Mix = [0.0, 0.0, 0.0, 1.0];
const BOOM: Mix = [1.0, 0.0, 0.0, 0.35];
const HUM: Mix = [1.0, 0.0, 0.0, 0.0];

/// How loud each kind of sound is (in the units `emit` takes).
/// Impacts: per unit of movement energy lost (mass x speed^2 / 2).
const IMPACT: f32 = 1e-4;
/// A particle has to lose at least this much of its speed squared in a frame to make a sound
/// (resting, settling and slow flows are silent).
const IMPACT_MIN: f32 = 400.0;
/// A bond or link snapping, per unit of mass of the two ends.
const SNAP: f32 = 0.4;
/// A liquid particle boiling.
pub const BOIL: f32 = 0.15;
/// A burning particle's crackle (at most, and how often it crackles per frame), and an
/// explosive's bang per unit of gas it gives off.
const CRACKLE: f32 = 0.6;
const CRACKLE_ODDS: f32 = 0.08;
const BANG: f32 = 5e-3;
/// The Blast tool, per unit of pressure x radius.
const BLAST: f32 = 5e-3;
/// A pump's hum, per particle per frame.
const PUMP_HUM: f32 = 0.004;
/// Particles in an air cell for it to count as solid for sound (as the air's rule: 60% full).
const SOLID_COUNT: u32 = 3;

/// How a material sounds when it is hit or snaps: its share of each voice.
pub fn voices_of(m: Material) -> Mix {
    use Material::*;
    if m.is_gas() {
        return [0.0; VOICES];
    }
    match m {
        Iron | Steel | Copper | Tin | Bronze => [0.25, 1.0, 0.0, 0.0],
        Glass | Ice => [0.1, 0.0, 1.0, 0.0],
        String | Fabric => [0.15, 0.0, 0.0, 0.6],
        Sand | Ash | Gunpowder | Rust => [0.4, 0.0, 0.0, 0.7],
        _ if m.is_fluid() => [0.3, 0.0, 0.0, 1.0],
        _ => [1.0, 0.0, 0.0, 0.1],
    }
}

impl World {
    /// Impacts: whatever lost a lot of its movement this frame hit something. The movement
    /// energy lost is summed per air cell and voice, and each cell sounds once.
    pub(crate) fn hear_impacts(&mut self) {
        let n = self.len();
        if !self.sound.listening() || self.sound_v0.len() != n {
            return;
        }
        let cells = self.air.nx * self.air.ny;
        let mut lost = vec![[0.0f32; VOICES]; cells];
        let mut any = false;
        for i in 0..n {
            let drop = self.sound_v0[i].length_squared() - self.vel[i].length_squared();
            let inv = self.mat[i].props().inv_mass;
            if !(drop > IMPACT_MIN) || inv <= 0.0 {
                continue;
            }
            let e = 0.5 * drop / inv;
            let mix = voices_of(self.mat[i]);
            let c = &mut lost[self.air.cell_of(self.pos[i])];
            for v in 0..VOICES {
                c[v] += e * mix[v];
            }
            any = true;
        }
        if !any {
            return;
        }
        let nx = self.air.nx;
        for (c, l) in lost.iter().enumerate() {
            let total: f32 = l.iter().sum();
            if total <= 0.0 {
                continue;
            }
            let at = Vec2::new(((c % nx) as f32 + 0.5) * CELL, ((c / nx) as f32 + 0.5) * CELL);
            let mix = l.map(|x| x / total);
            self.sound.emit(at, mix, total * IMPACT);
        }
    }

    /// A bond or link between `a` and `b` snapped.
    pub(crate) fn snap_sound(&mut self, a: usize, b: usize) {
        if !self.sound.listening() {
            return;
        }
        let at = self.pos[a] + self.space().d(self.pos[b] - self.pos[a]) * 0.5;
        let mass = |i: usize| {
            let inv = self.mat[i].props().inv_mass;
            if inv > 0.0 { 1.0 / inv } else { 1.0 }
        };
        let e = SNAP * (mass(a) + mass(b));
        self.sound.emit(at, voices_of(self.mat[a]), e);
    }

    /// Particle `i` burning this frame: a fire crackles now and then; an explosive bangs by
    /// how much gas it gave off.
    pub(crate) fn burn_sound(&mut self, i: usize, explosive: bool, released: f32) {
        if !self.sound.listening() {
            return;
        }
        if explosive {
            self.sound.emit(self.pos[i], BOOM, released.max(0.0) * BANG);
        } else {
            // A cheap hash of the frame and the particle, for a random crackle.
            let h = (self.frame as u32).wrapping_mul(0x9E37_79B9) ^ (i as u32).wrapping_mul(0x85EB_CA6B);
            let h = (h ^ (h >> 15)).wrapping_mul(0x2C1B_3C6D);
            let r = (h >> 8) as f32 / (1u32 << 24) as f32;
            if r < CRACKLE_ODDS {
                self.sound.emit(self.pos[i], HISS, CRACKLE * (r / CRACKLE_ODDS));
            }
        }
    }

    /// A blast (the Blast tool): a burst of pressure, and its boom.
    pub fn blast(&mut self, c: Vec2, r: f32, pressure: f32) {
        self.air.blast(c, r, pressure);
        self.sound.emit(c, BOOM, pressure * r * BLAST);
    }

    /// Moves the sound on by a frame, if anything is listening: pumps hum, then the waves
    /// travel over this frame's solids.
    pub(crate) fn update_sound(&mut self, dt: f32) {
        if !self.sound.listening() {
            self.sound.step(dt, &[], self.params.edges);
            return;
        }
        let (nx, ny) = (self.air.nx, self.air.ny);
        let mut count = vec![0u32; nx * ny];
        for i in 0..self.len() {
            let m = self.mat[i];
            if m.props().pressure.is_some() {
                self.sound.emit(self.pos[i], HUM, PUMP_HUM);
            }
            let thin = m.props().link.is_some_and(|k| k.weave != crate::soft::Weave::Solid);
            if m.is_gas() || thin {
                continue;
            }
            count[self.air.cell_of(self.pos[i])] += 1;
        }
        let solid: Vec<bool> = count.iter().map(|&c| c >= SOLID_COUNT).collect();
        self.sound.step(dt, &solid, self.params.edges);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const W: f32 = 320.0;
    const H: f32 = 180.0;
    const DT: f32 = 1.0 / 60.0;
    const THUD: Mix = [1.0, 0.0, 0.0, 0.0];

    fn open(nx: usize, ny: usize) -> Vec<bool> {
        vec![false; nx * ny]
    }

    /// Runs `frames` steps after a Thud pulse at `src`, heard at `mic`; returns the summed
    /// (left + right) Thud level per frame, and the left and right peaks.
    fn run(src: Vec2, mic: Vec2, solid: &[bool], edges: Edges, frames: usize) -> (Vec<f32>, f32, f32) {
        let mut s = Sound::new(W, H);
        s.mic = Some(mic);
        s.edges = edges;
        s.emit(src, THUD, 1.0);
        let mut levels = Vec::new();
        let (mut pl, mut pr) = (0.0f32, 0.0f32);
        for _ in 0..frames {
            s.step(DT, solid, edges);
            for f in s.take_frames() {
                levels.push(f.left[0] + f.right[0]);
                pl = pl.max(f.left[0]);
                pr = pr.max(f.right[0]);
            }
        }
        (levels, pl, pr)
    }

    fn peak(levels: &[f32]) -> f32 {
        levels.iter().copied().fold(0.0, f32::max)
    }

    /// A solid map with the cells in `x0..x1, y0..y1` (cell coordinates) set.
    fn with_block(mut s: Vec<bool>, nx: usize, x0: usize, x1: usize, y0: usize, y1: usize) -> Vec<bool> {
        for y in y0..y1 {
            for x in x0..x1 {
                s[y * nx + x] = true;
            }
        }
        s
    }

    #[test]
    fn arrival_time_matches_distance() {
        let s = Sound::new(W, H);
        let (nx, ny) = s.size();
        let (levels, _, _) = run(Vec2::new(100.0, 80.0), Vec2::new(190.0, 80.0), &open(nx, ny), Edges::Walls, 90);
        let p = peak(&levels);
        assert!(p > 0.0, "heard nothing");
        // The front's arrival: the first loud frame that is louder than the next.
        let first = (1..levels.len() - 1).find(|&k| levels[k] > 0.25 * p && levels[k] >= levels[k + 1]).unwrap();
        let t = first as f32 * DT;
        let want = 90.0 / SPEED;
        assert!((t - want).abs() <= DT * 1.01, "arrived at {t:.3} s, expected {want:.3} s");
    }

    #[test]
    fn wall_muffles_and_gap_leaks() {
        let s = Sound::new(W, H);
        let (nx, ny) = s.size();
        let (src, mic) = (Vec2::new(120.0, 60.0), Vec2::new(200.0, 60.0));
        let (open_l, _, _) = run(src, mic, &open(nx, ny), Edges::Walls, 80);
        // A wall three cells thick from top to floor between them.
        let wall = with_block(open(nx, ny), nx, 79, 82, 0, ny);
        let (wall_l, _, _) = run(src, mic, &wall, Edges::Walls, 80);
        // The same wall with a four-cell gap level with them.
        let mut gap = wall.clone();
        for y in 28..32 {
            for x in 79..82 {
                gap[y * nx + x] = false;
            }
        }
        let (gap_l, _, _) = run(src, mic, &gap, Edges::Walls, 80);
        let (po, pw, pg) = (peak(&open_l), peak(&wall_l), peak(&gap_l));
        assert!(pw < po / 10.0, "wall should muffle: open {po:.4}, wall {pw:.4}");
        assert!(pg > pw, "a gap lets more through: wall {pw:.4}, gap {pg:.4}");
    }

    #[test]
    fn box_echoes() {
        let s = Sound::new(W, H);
        let (nx, ny) = s.size();
        // A sealed box (walls three cells thick) around source and mic, well off the floor.
        let mut b = open(nx, ny);
        b = with_block(b, nx, 50, 110, 10, 13);
        b = with_block(b, nx, 50, 110, 47, 50);
        b = with_block(b, nx, 50, 53, 10, 50);
        b = with_block(b, nx, 107, 110, 10, 50);
        let (src, mic) = (Vec2::new(140.0, 60.0), Vec2::new(170.0, 60.0));
        let (boxed, _, _) = run(src, mic, &b, Edges::Walls, 66);
        let (free, _, _) = run(src, mic, &open(nx, ny), Edges::Walls, 66);
        let late = |l: &[f32]| l[58..66].iter().sum::<f32>();
        assert!(late(&boxed) > 5.0 * late(&free), "box should ring on: box {:.5}, open {:.5}", late(&boxed), late(&free));
    }

    #[test]
    fn loop_carries_sound_across_join() {
        let mut s = Sound::new(W, H);
        let (nx, ny) = s.size();
        let solid = open(nx, ny);
        s.mic = Some(Vec2::new(300.0, 90.0));
        // A while with walls, then switched to a looped world before the pulse.
        for _ in 0..10 {
            s.step(DT, &solid, Edges::Walls);
        }
        s.emit(Vec2::new(10.0, 90.0), THUD, 1.0);
        let mut levels = Vec::new();
        for _ in 0..60 {
            s.step(DT, &solid, Edges::Loop);
            levels.extend(s.take_frames().iter().map(|f| f.left[0] + f.right[0]));
        }
        let p = peak(&levels);
        assert!(p > 0.0);
        let first = (1..levels.len() - 1).find(|&k| levels[k] > 0.25 * p && levels[k] >= levels[k + 1]).unwrap();
        let t = first as f32 * DT;
        assert!(t < 0.4, "came across the join (30 units) at {t:.3} s, not the long way round");
    }

    #[test]
    fn source_on_left_is_louder_left() {
        let s = Sound::new(W, H);
        let (nx, ny) = s.size();
        let solid = open(nx, ny);
        let mic = Vec2::new(160.0, 80.0);
        let (_, l, r) = run(mic - Vec2::new(60.0, 0.0), mic, &solid, Edges::Walls, 60);
        assert!(l > 1.5 * r, "left source: left {l:.4}, right {r:.4}");
        let (_, l, r) = run(mic + Vec2::new(60.0, 0.0), mic, &solid, Edges::Walls, 60);
        assert!(r > 1.5 * l, "right source: left {l:.4}, right {r:.4}");
    }

    #[test]
    fn mic_inside_solid_is_finite_and_muffled() {
        let s = Sound::new(W, H);
        let (nx, ny) = s.size();
        let (src, mic) = (Vec2::new(120.0, 60.0), Vec2::new(170.0, 60.0));
        let (free, _, _) = run(src, mic, &open(nx, ny), Edges::Walls, 60);
        let block = with_block(open(nx, ny), nx, 80, 90, 25, 36);
        let (inside, _, _) = run(src, mic, &block, Edges::Walls, 60);
        assert!(inside.iter().all(|l| l.is_finite()));
        assert!(peak(&inside) < peak(&free), "inside a solid is muffled");
    }

    #[test]
    fn pulse_dies_away() {
        // In the open, and in a sealed box (echoes, but they end): well under 1% of the peak
        // after a few seconds.
        let s = Sound::new(W, H);
        let (nx, ny) = s.size();
        let mut b = open(nx, ny);
        b = with_block(b, nx, 50, 110, 10, 13);
        b = with_block(b, nx, 50, 110, 47, 50);
        b = with_block(b, nx, 50, 53, 10, 50);
        b = with_block(b, nx, 107, 110, 10, 50);
        for (name, solid) in [("open", open(nx, ny)), ("box", b)] {
            let (levels, _, _) = run(Vec2::new(140.0, 60.0), Vec2::new(170.0, 60.0), &solid, Edges::Walls, 300);
            let p = peak(&levels);
            let tail = peak(&levels[240..]);
            assert!(tail < 0.01 * p, "{name}: still {tail:.5} after 4 s (peak {p:.5})");
        }
    }

    #[test]
    fn silent_when_nothing_emits() {
        let mut s = Sound::new(W, H);
        let (nx, ny) = s.size();
        s.mic = Some(Vec2::new(100.0, 100.0));
        let solid = open(nx, ny);
        for _ in 0..120 {
            s.step(DT, &solid, Edges::Walls);
        }
        for f in s.take_frames() {
            assert!(f.left.iter().chain(f.right.iter()).all(|&x| x == 0.0));
        }
    }
}
