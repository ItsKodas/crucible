//! Sound: what a microphone placed in the world hears.
//!
//! Things that happen make sounds where they happen. A solid piece that hits something
//! strikes once: one ding for a metal bar, one tink for a pane of glass, one thud for a rock,
//! however many of its particles touched. Cracks and blasts are gathered per spot and frame
//! into a few strikes, and the continuous sounds (sand pouring, water sloshing, boiling, fire
//! crackling, pumps humming) are gathered as levels. Each sound then travels to the mic
//! through the air: along the shortest path round whatever is in the way (through a solid
//! only at a high cost, muffled), arriving later the further it went (at the simulation's
//! speed of sound, the speed of the visible blast waves) and quieter, from the direction its
//! path comes in. How enclosed the mic is sets how much it echoes. audio.rs plays what
//! arrives.

use crate::air::CELL;
use crate::sim::{Edges, Material, World};
use glam::Vec2;
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};

/// How a strike sounds.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum Timbre {
    /// A ringing ding.
    Metal,
    /// A short, high tink.
    Glass,
    /// A dull thud.
    Stone,
    /// A hollow knock.
    Wood,
    /// A soft thump (rubber, wax, cloth).
    Soft,
    /// Something snapping.
    Crack,
    /// A blast.
    Boom,
}

/// The continuous sounds, as levels.
pub const TEXTURES: usize = 5;
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum Texture {
    /// Sand and powder pouring and sliding.
    Grit = 0,
    /// Liquid sloshing and splashing.
    Splash = 1,
    /// Boiling.
    Hiss = 2,
    /// Fire.
    Crackle = 3,
    /// Pumps.
    Hum = 4,
}

/// What makes a sound.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Source {
    /// A piece of `size` particles struck.
    Strike(Timbre, f32),
    /// Bonds snapping (gathered per spot and frame).
    Crack,
    /// A blast (gathered per spot and frame).
    Boom,
    /// A continuous sound (gathered per spot and frame).
    Texture(Texture),
}

/// A strike reaching the mic.
#[derive(Clone, Copy, Debug)]
pub struct Arrival {
    pub timbre: Timbre,
    /// How many particles the piece that struck has (bigger sounds lower).
    pub size: f32,
    /// How loud in each ear.
    pub left: f32,
    pub right: f32,
    /// How muffled (0 clear .. 1 through thick walls): quieter is already in the gains, this
    /// makes it duller.
    pub muffle: f32,
}

/// What the mic heard in one step.
#[derive(Clone, Debug, Default)]
pub struct Heard {
    pub strikes: Vec<Arrival>,
    /// Continuous sounds' levels, [left, right].
    pub texture: [[f32; TEXTURES]; 2],
    /// How enclosed the mic is (0 open air .. 1 shut in): how much it echoes.
    pub enclosure: f32,
    /// The real air's pressure at the mic's ears, every pressure step (see air.rs): the boom
    /// and rumble, as the air carried them.
    pub pressure: Vec<[f32; 2]>,
}

/// Speed of sound (world units/s), the same as the pressure waves'.
const SPEED: f32 = 150.0;
/// A path through a solid cell costs this many times one through air (so sound goes round
/// walls and through gaps when it can), and each solid cell crossed leaves this much of the
/// loudness and makes it duller.
const SOLID_COST: f32 = 40.0;
const SOLID_PASS: f32 = 0.5;
const SOLID_DULL: f32 = 0.7;
/// Loudness falls with distance as 1 / (1 + distance / `FALLOFF`).
const FALLOFF: f32 = 40.0;
/// How far to one side a sound can be panned (1: only the near ear hears it).
const MAX_PAN: f32 = 0.8;
/// Rays cast from the mic, and how far, to judge how enclosed it is.
const RAYS: usize = 16;
const RAY_REACH: f32 = 60.0;
/// Particles in an air cell for it to count as solid for sound (as the air's rule: 60% full).
const SOLID_COUNT: u32 = 3;
/// How far either side of the mic its ears are in the real air (world units).
const EAR: f32 = 2.5;

/// A sound on its way: when it arrives (simulation seconds) and how it will sound.
#[derive(Clone, Copy, Debug)]
struct Travelling {
    due: f32,
    source: Source,
    left: f32,
    right: f32,
    muffle: f32,
}

/// A cell in the path search.
#[derive(Clone, Copy, PartialEq)]
struct Visit(f32, usize);
impl Eq for Visit {}
impl Ord for Visit {
    fn cmp(&self, o: &Self) -> Ordering {
        o.0.total_cmp(&self.0)
    }
}
impl PartialOrd for Visit {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}

/// A sound spreading out, for the sound view: where it was made, when (simulation seconds),
/// how loud, and whether it was a blast.
#[derive(Clone, Copy, Debug)]
pub struct Ring {
    pub at: Vec2,
    pub born: f32,
    pub loud: f32,
    pub boom: bool,
}

pub struct Sound {
    /// Where the microphone is (none: nothing is heard, and nothing is worked out).
    pub mic: Option<Vec2>,
    /// Sound switched on.
    pub on: bool,
    /// The sound view is showing: sounds are worked out (to draw them spreading) with no mic.
    pub show: bool,
    /// Sounds spreading out, for the sound view (only while it shows).
    rings: Vec<Ring>,
    /// This step's solid cells (for drawing the rings).
    solid: Vec<bool>,
    nx: usize,
    ny: usize,
    edges: Edges,
    /// Simulation time (seconds), for arrivals.
    time: f32,
    /// Sounds made since the last step, and those on their way.
    made: Vec<(Vec2, Source, f32)>,
    travelling: Vec<Travelling>,
    /// What the mic heard, a step at a time, since the last `take_frames`.
    frames: Vec<Heard>,
    /// The paths to the mic from every cell: length (world units), solid cells crossed, and
    /// the way the path leaves the mic (unit vector; zero at the mic).
    dist: Vec<f32>,
    solids: Vec<u16>,
    dir: Vec<Vec2>,
    enclosure: f32,
    /// How hard each piece last struck (fading), so it doesn't strike again while it settles.
    recent: HashMap<u32, f32>,
}

impl Sound {
    pub fn new(width: f32, height: f32) -> Self {
        let nx = (width / CELL).ceil() as usize;
        let ny = (height / CELL).ceil() as usize;
        let n = nx * ny;
        Self {
            mic: None,
            on: true,
            show: false,
            rings: Vec::new(),
            solid: Vec::new(),
            nx,
            ny,
            edges: Edges::Walls,
            time: 0.0,
            made: Vec::new(),
            travelling: Vec::new(),
            frames: Vec::new(),
            dist: vec![f32::INFINITY; n],
            solids: vec![0; n],
            dir: vec![Vec2::ZERO; n],
            enclosure: 0.0,
            recent: HashMap::new(),
        }
    }

    /// Whether anything is listening (sound on and a mic placed). Nothing is worked out
    /// otherwise.
    pub fn listening(&self) -> bool {
        (self.on && self.mic.is_some()) || self.show
    }

    /// A sound made at `at`, as loud as `energy` (its loudness goes as the square root, like
    /// amplitude).
    pub fn emit(&mut self, at: Vec2, source: Source, energy: f32) {
        if !self.listening() || !(energy > 0.0) || !energy.is_finite() {
            return;
        }
        self.made.push((at, source, energy));
    }

    /// What the mic has heard since the last call, a `Heard` per step.
    pub fn take_frames(&mut self) -> Vec<Heard> {
        std::mem::take(&mut self.frames)
    }

    /// Silence: nothing on its way, nothing remembered.
    pub fn silence(&mut self) {
        self.made.clear();
        self.travelling.clear();
        self.recent.clear();
    }

    /// Whether the piece known by `key`, losing `energy` this frame, strikes: only on a sudden
    /// hit, much harder than anything it has lost lately (its own last strike, or the rubbing
    /// and settling since), so a piece that keeps grinding or settling doesn't strike again
    /// and again. Every call is remembered, struck or not.
    pub fn may_strike(&mut self, key: u32, energy: f32) -> bool {
        let last = self.recent.get(&key).copied().unwrap_or(0.0);
        self.recent.insert(key, energy.max(last));
        energy > RESTRIKE * last
    }

    /// Moves the sound on by `dt`: works out the paths to the mic over the `solid` cells (the
    /// air grid's cells, `nx * ny`), sends this step's sounds on their way and records what
    /// arrives.
    pub fn step(&mut self, dt: f32, solid: &[bool], edges: Edges) {
        if !self.listening() {
            self.made.clear();
            self.travelling.clear();
            self.rings.clear();
            return;
        }
        self.edges = edges;
        // The sound view: every sound spreads out as a ring, until it has crossed the world or
        // faded away.
        if self.show {
            self.solid.clear();
            self.solid.extend_from_slice(solid);
            let reach = (self.nx + self.ny) as f32 * CELL;
            let now = self.time;
            self.rings.retain(|r| {
                let radius = (now - r.born) * SPEED;
                radius < reach && r.loud / (1.0 + radius / FALLOFF) > RING_QUIET
            });
            for &(at, source, energy) in &self.made {
                if let Source::Texture(_) = source {
                    continue;
                }
                self.rings.push(Ring { at, born: now, loud: energy.sqrt(), boom: source == Source::Boom });
            }
            if self.rings.len() > MAX_RINGS {
                self.rings.sort_by(|a, b| b.loud.total_cmp(&a.loud));
                self.rings.truncate(MAX_RINGS);
            }
        } else {
            self.rings.clear();
        }
        let Some(mic) = self.mic.filter(|_| self.on) else {
            self.made.clear();
            self.travelling.clear();
            self.time += dt;
            return;
        };
        self.find_paths(mic, solid);
        self.enclosure = self.enclosure_at(mic, solid);
        // A strike's memory fades over a fraction of a second.
        let fade = (-dt / STRIKE_MEMORY).exp();
        self.recent.retain(|_, e| {
            *e *= fade;
            *e > 1e-6
        });
        // Cracks, blasts and the continuous sounds are gathered per cell and kind; strikes go
        // as they are.
        let mut gathered: HashMap<(usize, u8), (Vec2, f32, u32)> = HashMap::new();
        let mut out = Vec::new();
        for (at, source, energy) in std::mem::take(&mut self.made) {
            let key = match source {
                Source::Strike(..) => {
                    out.push((at, source, energy));
                    continue;
                }
                Source::Crack => 0u8,
                Source::Boom => 1,
                Source::Texture(t) => 2 + t as u8,
            };
            // Cracks and blasts over a wider area than the continuous sounds.
            let spot = if key < 2 { self.area_of(at) } else { self.cell_of(at) };
            let g = gathered.entry((spot, key)).or_insert((Vec2::ZERO, 0.0, 0));
            g.0 += at;
            g.1 += energy;
            g.2 += 1;
        }
        for ((spot, key), (sum, energy, count)) in gathered {
            // A spot that keeps cracking (crumbling, tearing) cracks again only on a burst.
            if key == 0 && (energy < CRACK_MIN || !self.may_strike(CRACK_KEY + spot as u32, energy)) {
                continue;
            }
            // Likewise a spot that keeps exploding (a fuse burning along) booms again only on a
            // much bigger burst; between, it fizzes.
            if key == 1 && (energy < BOOM_MIN || !self.may_strike(BOOM_KEY + spot as u32, energy)) {
                out.push((sum / count as f32, Source::Texture(Texture::Crackle), energy * FIZZ));
                continue;
            }
            let source = match key {
                0 => Source::Strike(Timbre::Crack, count as f32),
                1 => Source::Boom,
                k => Source::Texture(TEXTURE_OF[(k - 2) as usize]),
            };
            out.push((sum / count as f32, source, energy));
        }
        for (at, source, energy) in out {
            let c = self.cell_of(at);
            let len = self.dist[c];
            if !len.is_finite() {
                continue;
            }
            let crossed = self.solids[c] as i32;
            let loud = energy.sqrt() / (1.0 + len / FALLOFF) * SOLID_PASS.powi(crossed);
            // The path leaves the mic towards the source: a source to the left comes in on the
            // left.
            let pan = (-self.dir[c].x * MAX_PAN).clamp(-1.0, 1.0);
            self.travelling.push(Travelling {
                due: self.time + len / SPEED,
                source,
                left: loud * ((1.0 + pan) * 0.5).sqrt(),
                right: loud * ((1.0 - pan) * 0.5).sqrt(),
                muffle: 1.0 - SOLID_DULL.powi(crossed),
            });
        }
        self.time += dt;
        let mut heard = Heard { enclosure: self.enclosure, ..Default::default() };
        let now = self.time;
        self.travelling.retain(|t| {
            if t.due > now {
                return true;
            }
            match t.source {
                Source::Strike(timbre, size) => heard.strikes.push(Arrival { timbre, size, left: t.left, right: t.right, muffle: t.muffle }),
                Source::Boom => heard.strikes.push(Arrival { timbre: Timbre::Boom, size: 1.0, left: t.left, right: t.right, muffle: t.muffle }),
                Source::Texture(x) => {
                    heard.texture[0][x as usize] += t.left;
                    heard.texture[1][x as usize] += t.right;
                }
                Source::Crack => {}
            }
            false
        });
        self.frames.push(heard);
    }

    /// The area (`AREA` cells square) `p` is in, numbered.
    pub(crate) fn area_of(&self, p: Vec2) -> usize {
        let c = self.cell_of(p);
        let (x, y) = (c % self.nx / AREA, c / self.nx / AREA);
        y * (self.nx / AREA + 1) + x
    }

    /// The sound view: how strongly each cell's air is ringing right now (0.. about 1, and
    /// whether a blast is in it), from every ring's front: where its sound has got to by now
    /// along the cheapest way out from where it was made (bent round solids, faint through
    /// them), fainter as it spreads.
    pub fn wave_field(&self) -> (Vec<f32>, Vec<bool>, usize, usize) {
        let (nx, ny) = (self.nx, self.ny);
        let n = nx * ny;
        let mut field = vec![0.0f32; n];
        let mut boom = vec![false; n];
        if self.rings.is_empty() || self.solid.len() != n {
            return (field, boom, nx, ny);
        }
        let mut dist = vec![f32::INFINITY; n];
        let mut solids = vec![0u16; n];
        for r in &self.rings {
            let radius = (self.time - r.born) * SPEED;
            let front = RING_WIDTH * CELL;
            self.paths_from(r.at, radius + 2.0 * front, &mut dist, &mut solids);
            let loud = r.loud / (1.0 + radius / FALLOFF);
            for i in 0..n {
                let d = dist[i];
                if !d.is_finite() || (d - radius).abs() > 2.0 * front {
                    continue;
                }
                // A soft front, behind which the ring trails off.
                let x = (d - radius) / front;
                let v = loud * (-x * x).exp() * SOLID_PASS.powi(solids[i] as i32);
                field[i] += v;
                if r.boom && v > 0.05 {
                    boom[i] = true;
                }
            }
        }
        (field, boom, nx, ny)
    }

    /// The cheapest paths out from `from` (as `find_paths`, but only as far as `reach`):
    /// their length and how many solid cells they cross.
    fn paths_from(&self, from: Vec2, reach: f32, dist: &mut [f32], solids: &mut [u16]) {
        let (nx, ny) = (self.nx as isize, self.ny as isize);
        let wrap = self.edges == Edges::Loop;
        let mut cost = vec![f32::INFINITY; dist.len()];
        dist.iter_mut().for_each(|d| *d = f32::INFINITY);
        solids.iter_mut().for_each(|s| *s = 0);
        let start = self.cell_of(from);
        cost[start] = 0.0;
        dist[start] = 0.0;
        let mut heap = BinaryHeap::new();
        heap.push(Visit(0.0, start));
        // Sixteen directions (the eight neighbours and the knight's moves), so a ring in open
        // air comes out nearly round rather than an octagon.
        const S5: f32 = 2.236;
        const STEPS: [(isize, isize, f32); 16] = [
            (1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0), (1, 1, 1.414), (1, -1, 1.414), (-1, 1, 1.414), (-1, -1, 1.414),
            (2, 1, S5), (2, -1, S5), (-2, 1, S5), (-2, -1, S5), (1, 2, S5), (1, -2, S5), (-1, 2, S5), (-1, -2, S5),
        ];
        while let Some(Visit(c, i)) = heap.pop() {
            if c > cost[i] || dist[i] > reach {
                continue;
            }
            let (x, y) = ((i as isize) % nx, (i as isize) / nx);
            for &(dx, dy, step) in &STEPS {
                let (mut x2, mut y2) = (x + dx, y + dy);
                if wrap {
                    x2 = x2.rem_euclid(nx);
                    y2 = y2.rem_euclid(ny);
                } else if x2 < 0 || y2 < 0 || x2 >= nx || y2 >= ny {
                    continue;
                }
                let j = (y2 * nx + x2) as usize;
                let through = self.solid.get(j).copied().unwrap_or(false);
                let len = step * CELL;
                let c2 = c + len * if through { SOLID_COST } else { 1.0 };
                if c2 < cost[j] {
                    cost[j] = c2;
                    dist[j] = dist[i] + len;
                    solids[j] = solids[i] + through as u16;
                    heap.push(Visit(c2, j));
                }
            }
        }
    }

    /// The cell `p` is in (wrapping in a looped world, clamped otherwise).
    fn cell_of(&self, p: Vec2) -> usize {
        let (nx, ny) = (self.nx as isize, self.ny as isize);
        let (x, y) = ((p.x / CELL).floor() as isize, (p.y / CELL).floor() as isize);
        let (x, y) = if self.edges == Edges::Loop { (x.rem_euclid(nx), y.rem_euclid(ny)) } else { (x.clamp(0, nx - 1), y.clamp(0, ny - 1)) };
        (y * nx + x) as usize
    }

    /// The shortest paths from the mic to every cell, through air freely and through solid
    /// cells at `SOLID_COST` (Dijkstra over the eight neighbours).
    fn find_paths(&mut self, mic: Vec2, solid: &[bool]) {
        let (nx, ny) = (self.nx as isize, self.ny as isize);
        let n = (nx * ny) as usize;
        let wrap = self.edges == Edges::Loop;
        let mut cost = vec![f32::INFINITY; n];
        self.dist.iter_mut().for_each(|d| *d = f32::INFINITY);
        self.solids.iter_mut().for_each(|s| *s = 0);
        self.dir.iter_mut().for_each(|d| *d = Vec2::ZERO);
        let start = self.cell_of(mic);
        cost[start] = 0.0;
        self.dist[start] = 0.0;
        let mut heap = BinaryHeap::new();
        heap.push(Visit(0.0, start));
        const STEPS: [(isize, isize, f32); 8] =
            [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0), (1, 1, 1.414), (1, -1, 1.414), (-1, 1, 1.414), (-1, -1, 1.414)];
        while let Some(Visit(c, i)) = heap.pop() {
            if c > cost[i] {
                continue;
            }
            let (x, y) = ((i as isize) % nx, (i as isize) / nx);
            for &(dx, dy, step) in &STEPS {
                let (mut x2, mut y2) = (x + dx, y + dy);
                if wrap {
                    x2 = x2.rem_euclid(nx);
                    y2 = y2.rem_euclid(ny);
                } else if x2 < 0 || y2 < 0 || x2 >= nx || y2 >= ny {
                    continue;
                }
                let j = (y2 * nx + x2) as usize;
                let through = solid.get(j).copied().unwrap_or(false);
                let len = step * CELL;
                let c2 = c + len * if through { SOLID_COST } else { 1.0 };
                if c2 < cost[j] {
                    cost[j] = c2;
                    self.dist[j] = self.dist[i] + len;
                    self.solids[j] = self.solids[i] + through as u16;
                    self.dir[j] = if i == start { Vec2::new(dx as f32, dy as f32).normalize() } else { self.dir[i] };
                    heap.push(Visit(c2, j));
                }
            }
        }
    }

    /// How enclosed the mic is: the share of rays from it that meet a solid (or the floor)
    /// within `RAY_REACH`.
    fn enclosure_at(&self, mic: Vec2, solid: &[bool]) -> f32 {
        let (w, h) = (self.nx as f32 * CELL, self.ny as f32 * CELL);
        let mut hits = 0;
        for k in 0..RAYS {
            let a = k as f32 / RAYS as f32 * std::f32::consts::TAU;
            let d = Vec2::new(a.cos(), a.sin());
            let mut t = CELL;
            while t <= RAY_REACH {
                let p = mic + d * t;
                let outside = p.x < 0.0 || p.y < 0.0 || p.x >= w || p.y >= h;
                if outside && self.edges != Edges::Loop {
                    // The floor holds sound in (with walls); open edges let it out.
                    if self.edges == Edges::Walls && p.y >= h {
                        hits += 1;
                    }
                    break;
                }
                if solid.get(self.cell_of(p)).copied().unwrap_or(false) {
                    hits += 1;
                    break;
                }
                t += CELL;
            }
        }
        hits as f32 / RAYS as f32
    }

    /// The air's pressure at the ears over the step just taken, to the step's recording.
    fn attach_pressure(&mut self, pressure: Vec<[f32; 2]>) {
        if let Some(f) = self.frames.last_mut() {
            f.pressure = pressure;
        }
    }

    /// Grid size (cells across, cells down).
    #[allow(dead_code)]
    pub fn size(&self) -> (usize, usize) {
        (self.nx, self.ny)
    }
}

/// The sound view: the most rings drawn at once (the loudest), how faint a ring may get before
/// it is dropped, and how wide (cells) a ring's front is.
const MAX_RINGS: usize = 12;
const RING_QUIET: f32 = 0.01;
const RING_WIDTH: f32 = 0.7;

const TEXTURE_OF: [Texture; TEXTURES] = [Texture::Grit, Texture::Splash, Texture::Hiss, Texture::Crackle, Texture::Hum];

/// A piece remembers its last strike over this long (seconds, fading), and strikes again
/// sooner only if hit this many times harder.
const STRIKE_MEMORY: f32 = 0.4;
const RESTRIKE: f32 = 3.0;
/// Cracks and blasts are gathered over areas this many cells square; a spot's cracks sound
/// only past `CRACK_MIN` (a single bond letting go is too small to hear), and are remembered
/// under keys from `CRACK_KEY`.
const AREA: usize = 8;
const CRACK_MIN: f32 = 4.0;
const CRACK_KEY: u32 = 0xC000_0000;
/// Blasts, remembered under keys from `BOOM_KEY`; what doesn't boom fizzes, this loud.
const BOOM_KEY: u32 = 0xE000_0000;
const FIZZ: f32 = 0.02;
/// A blast smaller than this (a fuse burning along, a little powder) only fizzes; a charge going
/// off (TNT, a heap of powder, the Blast tool) booms.
const BOOM_MIN: f32 = 100.0;
/// Rubber and other link materials strike per area, remembered under keys from `LINK_KEY`.
const LINK_KEY: u32 = 0x8000_0000;

/// How loud each kind of sound is (in the units `emit` takes).
/// Strikes: per unit of movement energy lost (mass x speed^2 / 2).
const IMPACT: f32 = 1e-4;
/// A particle has to lose at least this much of its speed squared in a frame to count towards
/// a sound (resting, settling and slow flows are silent), and a piece has to lose this much
/// energy (in `emit` units) in all to strike.
const IMPACT_MIN: f32 = 400.0;
const STRIKE_MIN: f32 = 0.05;
/// The pressure a knock puts into the air, per unit of energy (in `emit` units), and at most.
const AIR_PUSH: f32 = 400.0;
const AIR_PUSH_MAX: f32 = 20000.0;
/// Loose stuff and liquids: their sliding and sloshing, per unit of energy lost.
const GRIT: f32 = 2e-5;
/// A bond or link snapping, per unit of mass of the two ends.
const SNAP: f32 = 0.4;
/// A liquid particle boiling.
pub const BOIL: f32 = 0.15;
/// A burning particle's crackle, and an explosive's bang per unit of gas it gives off.
const CRACKLE: f32 = 0.05;
const BANG: f32 = 5e-3;
/// The Blast tool, per unit of pressure x radius.
const BLAST: f32 = 5e-3;
/// A pump's hum, per particle per frame.
const PUMP_HUM: f32 = 0.004;

/// How a material sounds when a piece of it strikes something.
pub fn timbre_of(m: Material) -> Timbre {
    use Material::*;
    match m {
        Iron | Steel | Copper | Tin | Bronze => Timbre::Metal,
        Glass | Ice => Timbre::Glass,
        Wood => Timbre::Wood,
        Rubber | Wax | Fabric | String => Timbre::Soft,
        _ => Timbre::Stone,
    }
}

impl World {
    /// Impacts. A solid piece that lost a lot of its movement this frame hit something and
    /// strikes once (by its material, size and the energy lost), unless it struck just now;
    /// loose stuff and liquids add to their continuous sounds instead.
    pub(crate) fn hear_impacts(&mut self) {
        let n = self.len();
        if self.sound_v0.len() != n {
            return;
        }
        let listening = self.sound.listening();
        let bodies_known = self.bodies.body_of.len() == n;
        // Energy lost per piece: (weighted position, energy, link particles, material, key).
        // Rubber, string and cloth aren't rigid pieces: they strike per air cell. A metal piece
        // (held by links) strikes whole, like a rigid one: one ding.
        let mut pieces: HashMap<(u8, u32), (Vec2, f32, u32, Material, u32)> = HashMap::new();
        // Each metal particle's piece (worked out once), and each metal piece's motion: (mass,
        // momentum before, momentum now, mass-weighted position, lowest id, size, material).
        // A metal piece's knock is what the piece as a whole lost, not its particles one by
        // one: its links keep it trembling a little inside, which is no knock.
        let mut piece_of: Option<Vec<u32>> = None;
        let mut metal: HashMap<u32, (f32, Vec2, Vec2, Vec2, u32, u32, Material)> = HashMap::new();
        // But the air is pushed where its particles hit: per air area, (weighted position,
        // energy) (one big puff from the middle of a piece would blow its surface off).
        let mut metal_air: HashMap<usize, (Vec2, f32)> = HashMap::new();
        let mut loose: HashMap<(usize, u8), (Vec2, f32, u32)> = HashMap::new();
        for i in 0..n {
            let m = self.mat[i];
            let inv = m.props().inv_mass;
            if inv > 0.0 && m.props().link.is_some_and(|k| k.plastic.is_some()) {
                let piece = piece_of.get_or_insert_with(|| self.metal_pieces());
                let k = metal.entry(piece[i]).or_insert((0.0, Vec2::ZERO, Vec2::ZERO, Vec2::ZERO, u32::MAX, 0, m));
                let mass = 1.0 / inv;
                k.0 += mass;
                k.1 += self.sound_v0[i] * mass;
                k.2 += self.vel[i] * mass;
                k.3 += self.pos[i] * mass;
                k.4 = k.4.min(self.ids[i]);
                k.5 += 1;
                let drop = self.sound_v0[i].length_squared() - self.vel[i].length_squared();
                if drop > IMPACT_MIN {
                    let e = 0.5 * drop * mass;
                    let a = metal_air.entry(self.sound.area_of(self.pos[i])).or_insert((Vec2::ZERO, 0.0));
                    a.0 += self.pos[i] * e;
                    a.1 += e;
                }
                continue;
            }
            let drop = self.sound_v0[i].length_squared() - self.vel[i].length_squared();
            if !(drop > IMPACT_MIN) || inv <= 0.0 || m.is_gas() {
                continue;
            }
            let e = 0.5 * drop / inv;
            let body = if bodies_known { self.bodies.body_of[i] } else { u32::MAX };
            if body != u32::MAX && !self.bodies.is_loose(i, m) {
                let p = pieces.entry((0, body)).or_insert((Vec2::ZERO, 0.0, 0, m, u32::MAX));
                p.0 += self.pos[i] * e;
                p.1 += e;
            } else if m.props().link.is_some_and(|k| k.weave == crate::soft::Weave::Solid) {
                // Rubber: pieces of their own, a soft thump per area.
                let a = self.sound.area_of(self.pos[i]) as u32;
                let p = pieces.entry((2, a)).or_insert((Vec2::ZERO, 0.0, 0, m, LINK_KEY + a));
                p.0 += self.pos[i] * e;
                p.1 += e;
                p.2 += 1;
            } else if listening {
                // Loose stuff pours, liquids slosh, rope and cloth rustle.
                let t = if m.is_fluid() { Texture::Splash } else { Texture::Grit };
                let l = loose.entry((self.air.cell_of(self.pos[i]), t as u8)).or_insert((Vec2::ZERO, 0.0, 0));
                l.0 += self.pos[i];
                l.1 += e;
                l.2 += 1;
            }
        }
        for (root, (mass, before, now, at, key, size, m)) in metal {
            let e = 0.5 * (before.length_squared() - now.length_squared()) / mass;
            if e > 0.0 && e / size as f32 > 0.5 * IMPACT_MIN {
                pieces.insert((1, root), (at / mass * e, e, size, m, key));
            }
        }
        if self.params.air {
            for (sum, energy) in metal_air.into_values() {
                let e = energy * IMPACT;
                if e >= STRIKE_MIN {
                    self.air.puff(sum / energy, (e * AIR_PUSH).min(AIR_PUSH_MAX));
                }
            }
        }
        for ((kind, body), (sum, energy, links, m, key)) in pieces {
            let e = energy * IMPACT;
            // A hard knock pushes the air out of the way: a pulse of pressure that spreads as a
            // real wave (heard by the mic as the thump, and pushing on what it reaches).
            if e >= STRIKE_MIN && self.params.air && kind != 1 {
                self.air.puff(sum / energy, (e * AIR_PUSH).min(AIR_PUSH_MAX));
            }
            if !listening {
                continue;
            }
            // A rigid piece is known by its lowest particle id (the same frame to frame).
            let key = if kind > 0 {
                key
            } else {
                let (s, end) = self.bodies.ranges[body as usize];
                self.bodies.members[s as usize..end as usize].iter().map(|&i| self.ids[i as usize]).min().unwrap_or(key)
            };
            if e < STRIKE_MIN || !self.sound.may_strike(key, e) {
                continue;
            }
            let size = if kind > 0 {
                links as f32
            } else {
                let (s, end) = self.bodies.ranges[body as usize];
                (end - s) as f32
            };
            self.sound.emit(sum / energy, Source::Strike(timbre_of(m), size), e);
        }
        for ((_, t), (sum, energy, count)) in loose {
            let t = if t == Texture::Splash as u8 { Texture::Splash } else { Texture::Grit };
            self.sound.emit(sum / count as f32, Source::Texture(t), energy * GRIT);
        }
    }

    /// A bond or link between `a` and `b` snapped: both are on a break now (drawn jagged), and
    /// it cracks.
    pub(crate) fn snapped(&mut self, a: usize, b: usize) {
        for i in [a, b] {
            if let Some(&id) = self.ids.get(i) {
                self.torn.insert(id);
            }
        }
        self.snap_sound(a, b);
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
        self.sound.emit(at, Source::Crack, e);
    }

    /// Particle `i` burning this frame: a fire crackles; an explosive bangs by how much gas it
    /// gave off.
    pub(crate) fn burn_sound(&mut self, i: usize, explosive: bool, released: f32) {
        if !self.sound.listening() {
            return;
        }
        if explosive {
            self.sound.emit(self.pos[i], Source::Boom, released.max(0.0) * BANG);
        } else {
            self.sound.emit(self.pos[i], Source::Texture(Texture::Crackle), CRACKLE);
        }
    }

    /// A liquid particle at `at` boiled.
    pub(crate) fn boil_sound(&mut self, at: Vec2) {
        self.sound.emit(at, Source::Texture(Texture::Hiss), BOIL);
    }

    /// A blast (the Blast tool): a burst of pressure, and its boom.
    pub fn blast(&mut self, c: Vec2, r: f32, pressure: f32) {
        if crate::gpu::active() {
            self.gas.blast(c, r, pressure);
            return;
        }
        self.air.blast(c, r, pressure);
        self.sound.emit(c, Source::Boom, pressure * r * BLAST);
    }

    /// Moves the sound on by a frame, if anything is listening: pumps hum, then this frame's
    /// sounds travel towards the mic over this frame's solids.
    pub(crate) fn update_sound(&mut self, dt: f32) {
        // The mic's ears in the real air, for the next frame (half an ear apart either side).
        let heard = std::mem::take(&mut self.air.heard);
        self.air.ears = self.sound.mic.filter(|_| self.sound.on).map(|m| [m - Vec2::new(EAR, 0.0), m + Vec2::new(EAR, 0.0)]);
        if !self.sound.listening() {
            self.sound.step(dt, &[], self.params.edges);
            return;
        }
        let (nx, ny) = (self.air.nx, self.air.ny);
        let mut count = vec![0u32; nx * ny];
        for i in 0..self.len() {
            let m = self.mat[i];
            if m.props().pressure.is_some() {
                self.sound.emit(self.pos[i], Source::Texture(Texture::Hum), PUMP_HUM);
            }
            let thin = m.props().link.is_some_and(|k| k.weave != crate::soft::Weave::Solid);
            if m.is_gas() || thin {
                continue;
            }
            count[self.air.cell_of(self.pos[i])] += 1;
        }
        let solid: Vec<bool> = count.iter().map(|&c| c >= SOLID_COUNT).collect();
        self.sound.step(dt, &solid, self.params.edges);
        self.sound.attach_pressure(heard);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const W: f32 = 320.0;
    const H: f32 = 180.0;
    const DT: f32 = 1.0 / 60.0;
    const DING: Source = Source::Strike(Timbre::Metal, 20.0);

    fn open() -> Vec<bool> {
        let s = Sound::new(W, H);
        let (nx, ny) = s.size();
        vec![false; nx * ny]
    }

    /// The cells in `x0..x1, y0..y1` (cell coordinates) set solid.
    fn with_block(mut s: Vec<bool>, x0: usize, x1: usize, y0: usize, y1: usize) -> Vec<bool> {
        let nx = Sound::new(W, H).size().0;
        for y in y0..y1 {
            for x in x0..x1 {
                s[y * nx + x] = true;
            }
        }
        s
    }

    /// A sealed box (walls three cells thick) round cells 53..69 x 23..37.
    fn sealed_box() -> Vec<bool> {
        let mut b = open();
        b = with_block(b, 50, 72, 20, 23);
        b = with_block(b, 50, 72, 37, 40);
        b = with_block(b, 50, 53, 20, 40);
        with_block(b, 69, 72, 20, 40)
    }

    /// One strike at `src`, heard at `mic`: (the frame it arrived in, left, right, muffle),
    /// and how many arrivals there were in all.
    fn strike(src: Vec2, mic: Vec2, solid: &[bool], edges: Edges) -> (Option<(usize, f32, f32, f32)>, usize) {
        let mut s = Sound::new(W, H);
        s.mic = Some(mic);
        s.emit(src, DING, 1.0);
        let (mut first, mut all) = (None, 0);
        for f in 0..300 {
            s.step(DT, solid, edges);
            for h in s.take_frames() {
                for a in h.strikes {
                    all += 1;
                    first.get_or_insert((f, a.left, a.right, a.muffle));
                }
            }
        }
        (first, all)
    }

    #[test]
    fn arrival_delay_matches_distance() {
        let (hit, all) = strike(Vec2::new(100.0, 80.0), Vec2::new(190.0, 80.0), &open(), Edges::Walls);
        let (f, ..) = hit.expect("heard it");
        let t = (f + 1) as f32 * DT;
        assert!((t - 90.0 / SPEED).abs() <= 2.0 * DT, "arrived at {t:.3} s, expected {:.3}", 90.0 / SPEED);
        assert_eq!(all, 1, "one strike, one arrival");
    }

    #[test]
    fn round_a_corner_takes_longer() {
        // A wall from high up down to the floor, between source and mic.
        let solid = with_block(open(), 79, 82, 20, 90);
        let (straight, _) = strike(Vec2::new(120.0, 120.0), Vec2::new(200.0, 120.0), &open(), Edges::Walls);
        let (round, _) = strike(Vec2::new(120.0, 120.0), Vec2::new(200.0, 120.0), &solid, Edges::Walls);
        let (a, b) = (straight.unwrap().0, round.unwrap().0);
        assert!(b > a + 20, "over the wall takes longer ({a} vs {b} frames)");
    }

    #[test]
    fn wall_muffles_and_gap_leaks() {
        let (src, mic) = (Vec2::new(122.0, 60.0), Vec2::new(200.0, 60.0));
        let loud = |hit: Option<(usize, f32, f32, f32)>| hit.map_or(0.0, |h| h.1 + h.2);
        let (free, _) = strike(src, mic, &open(), Edges::Walls);
        let boxed = sealed_box();
        let (shut, _) = strike(src, mic, &boxed, Edges::Walls);
        // The same with a gap in its right wall.
        let mut gap = boxed.clone();
        let nx = Sound::new(W, H).size().0;
        for y in 28..32 {
            for x in 69..72 {
                gap[y * nx + x] = false;
            }
        }
        let (leak, _) = strike(src, mic, &gap, Edges::Walls);
        let (o, w, g) = (loud(free), loud(shut), loud(leak));
        assert!(w < o / 4.0, "the box muffles it: open {o:.4}, boxed {w:.4}");
        assert!(shut.unwrap().3 > 0.5, "and dulls it");
        assert!(g > 2.0 * w, "a gap lets more out: boxed {w:.4}, gap {g:.4}");
    }

    #[test]
    fn source_on_left_is_louder_left() {
        let mic = Vec2::new(160.0, 80.0);
        let (l, _) = strike(mic - Vec2::new(60.0, 0.0), mic, &open(), Edges::Walls);
        let (_, a, b, _) = l.unwrap();
        assert!(a > 1.5 * b, "left source: left {a:.4}, right {b:.4}");
        let (r, _) = strike(mic + Vec2::new(60.0, 0.0), mic, &open(), Edges::Walls);
        let (_, a, b, _) = r.unwrap();
        assert!(b > 1.5 * a, "right source: left {a:.4}, right {b:.4}");
    }

    #[test]
    fn loop_carries_sound_across_join() {
        let (hit, _) = strike(Vec2::new(10.0, 90.0), Vec2::new(300.0, 90.0), &open(), Edges::Loop);
        let t = (hit.unwrap().0 + 1) as f32 * DT;
        assert!(t < 0.3, "came across the join (30 units) at {t:.3} s, not the long way round");
    }

    #[test]
    fn a_sealed_box_echoes_and_open_air_doesnt() {
        let mut s = Sound::new(W, H);
        let boxed = sealed_box();
        s.mic = Some(Vec2::new(122.0, 60.0));
        s.step(DT, &boxed, Edges::Walls);
        let inside = s.take_frames()[0].enclosure;
        s.mic = Some(Vec2::new(240.0, 40.0));
        s.step(DT, &boxed, Edges::Walls);
        let outside = s.take_frames()[0].enclosure;
        assert!(inside > 0.8 && outside < 0.2, "enclosed {inside}, open {outside}");
    }

    #[test]
    fn silent_when_nothing_emits() {
        let mut s = Sound::new(W, H);
        s.mic = Some(Vec2::new(100.0, 100.0));
        for _ in 0..120 {
            s.step(DT, &open(), Edges::Walls);
        }
        for h in s.take_frames() {
            assert!(h.strikes.is_empty() && h.texture.iter().flatten().all(|&x| x == 0.0));
        }
    }

    #[test]
    fn a_piece_doesnt_strike_again_while_it_settles() {
        let mut s = Sound::new(W, H);
        s.mic = Some(Vec2::new(100.0, 100.0));
        assert!(s.may_strike(7, 1.0), "first hit strikes");
        assert!(!s.may_strike(7, 0.8), "settling doesn't");
        for _ in 0..30 {
            // Grinding along, a little each frame.
            s.step(DT, &open(), Edges::Walls);
            assert!(!s.may_strike(7, 0.6), "grinding doesn't");
        }
        assert!(s.may_strike(7, 10.0), "a sudden much harder hit does");
        assert!(s.may_strike(8, 0.5), "another piece can");
    }
}
