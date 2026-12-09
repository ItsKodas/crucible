//! The air everywhere, on a coarse grid: wind and pressure. Always on, and cheap (one cell per
//! two world units).
//!
//! The air moves in two layers that add up:
//!   * The flow: wind, the rising air over a fire, the air a falling block shoves aside. It
//!     can't be squeezed (a pressure solve keeps it that way each frame), which suits flows
//!     much slower than sound.
//!   * Pressure: gas from explosions and boiling water, pumps and vacuums, sealed spaces. Every
//!     cell holds a pressure (relative to the open air outside, which is 0); air is pushed from
//!     high pressure to low, and air crowding into a cell raises its pressure. So pressure
//!     travels as waves at the speed of sound (`SOUND`): a blast sends a front outward that
//!     bounces off walls and fades; a sealed space holds its pressure (or its vacuum) for as
//!     long as it stays sealed, and air rushes through any hole until it evens out. The
//!     world's sides and top are open sky, which soaks waves up; the floor is closed.
//!
//! Particles and air push each other:
//!   * A cell mostly filled by particles is an obstacle moving with them (the average velocity
//!     of the particles in it), so a falling block shoves the air ahead of it, and the air
//!     flows around piles and walls.
//!   * The air drags particles towards its own velocity, each material by its `air_drag`: smoke
//!     and steam go where the air goes, snow and ash drift, sand feels a stiff wind, rock and
//!     water barely notice. Particles inside a solid see air moving with them (their cell is an
//!     obstacle), so only surfaces feel the wind and a big block isn't blown about like dust.
//!   * Pressure pushes on surfaces: an obstacle cell is pushed by the pressure in each open
//!     cell beside it, so a wall with high pressure on one side and low on the other is pushed
//!     across, and pieces crack under the load (see rigid.rs). Loose grains in open cells are
//!     pushed down the pressure gradient.
//!   * Gas made inside a solid region (an explosive burning in a packed pile, water boiling at
//!     the bottom of a pool) is held in that cell and leaks into the open air next to it.
//!   * Pumps (`MaterialProps::pressure`) hold the open air around them at their pressure: high
//!     for a pump, a vacuum for a vacuum.
//!   * Heat from fire (the fine flame grid, see flame.rs) lifts the air, so a fire draws a
//!     column of rising air that carries its smoke and sparks; in turn the air carries the
//!     flames with it, so wind bends them.
//! Tools put wind in (blow air along the drag) or a blast (a burst of pressure).

use crate::sim::Edges;
use glam::Vec2;
use rayon::prelude::*;

/// World units per air cell.
pub const CELL: f32 = 2.0;
/// Speed of sound (world units/s): how fast pressure waves travel. Much slower than real
/// sound, so a blast front is something you can watch cross the screen.
const SOUND: f32 = 150.0;
/// Pressure steps per frame: a wave may only cross part of a cell per step.
const SOUND_STEPS: usize = 4;
/// Share of the gas held in an obstacle cell that leaks out into the open cells beside it,
/// per pressure step.
const LEAK: f32 = 0.5;
/// Air that pressure drives along walls and through gaps loses its speed, as a real jet loses
/// it to turbulence: at `WALL_LOSS` per second, plus `JET_LOSS` per second for every unit/s
/// it is going (a fast jet loses far more). Without it a vented box rings like a bottle you
/// blow across, swinging from pressure to vacuum and back; with it the air rushes out and
/// the box just empties. Waves in open air are left alone.
const WALL_LOSS: f32 = 3.0;
const JET_LOSS: f32 = 0.6;
/// All pressure-driven air loses its speed this fast (per second): air isn't frictionless,
/// and a flow once set going (by a pump starting up, say) shouldn't coast on for ever. Gentle
/// enough that blast waves still cross the screen.
const AIR_DRAG: f32 = 1.0;
/// Air still coasting the wrong way, from low pressure into high, loses its speed this fast
/// (per second). That is what stops air rushing out of a vented box from coasting on until
/// it has pulled the box into a vacuum.
const UPHILL_LOSS: f32 = 30.0;
/// Pressure fades back towards the open air's by this much per second, even when sealed in
/// (nothing is perfectly airtight).
const PRESSURE_FADE: f32 = 0.05;
/// Out in the open (any air with a way through to the sky) it fades this much faster: the
/// world is a slice of a wider one, and air also spreads out in front of and behind it, so a
/// pump venting into the open makes a local puff rather than filling the world.
const OUTDOOR_FADE: f32 = 1.5;
/// Cells along the open sky (sides and top) that soak up waves going out, so they leave
/// instead of bouncing back in (an edge held at the open air's pressure reflects them), and
/// how much of the wave the outermost cell takes per pressure step.
const SPONGE: usize = 6;
const SPONGE_TAKE: f32 = 0.25;
/// How far (cells) a puff looks for open air round a solid.
const PUFF_REACH: isize = 12;
/// Pressure-solve iterations per frame for the flow (red-black Gauss-Seidel with
/// over-relaxation), and the over-relaxation factor.
const PRESSURE_ITERS: usize = 14;
const SOR: f32 = 1.7;
/// Pressure limits. Below `-VACUUM` there is no air left to take out.
pub const VACUUM: f32 = 50000.0;
/// The hardest a vacuum pulls on this (CPU engine's) air. (Materials' pump targets are set for
/// the GPU engine's air, where a vacuum is a real one; this air was tuned for this much.)
const VACUUM_PULL: f32 = 15000.0;
const MAX_PRESSURE: f32 = 1_000_000.0;
/// Upward push on the air per degree of heat in it (world units/s^2 per deg C).
const BUOYANCY: f32 = 0.2;
/// Speed limit (world units/s).
const MAX_SPEED: f32 = 400.0;
/// How fast moving air calms down (per second): the air isn't perfectly slippery.
const CALM: f32 = 0.35;
/// Air slower than this (world units/s) stops: the last of a breeze dies away instead of
/// lingering for half a minute, so a scene at rest soon has still air (and skips the work).
const DEADBAND: f32 = 0.2;
/// A cell with at least this share of its area covered by particles is an obstacle.
const SOLID_FILL: f32 = 0.6;
/// Rows per parallel task (the grid is small: many tiny tasks cost more than they save).
const ROWS: usize = 8;

pub struct Air {
    pub nx: usize,
    pub ny: usize,
    /// The flow's velocity.
    pub vx: Vec<f32>,
    pub vy: Vec<f32>,
    /// What keeps the flow from being squeezed (last frame's, to start the next solve from).
    pub(crate) flow_p: Vec<f32>,
    /// Pressure, relative to the open air outside. In an obstacle cell it is gas held in it,
    /// waiting to leak out.
    pub p: Vec<f32>,
    /// The air motion pressure drives, across each cell face: `fx` through the face on a
    /// cell's left ((nx + 1) per row, the last one the right edge), `fy` through the face
    /// above it (ny + 1 rows, the last one the floor). Kept on faces, a face against an
    /// obstacle is simply shut, so a sealed space holds every bit of its air.
    fx: Vec<f32>,
    fy: Vec<f32>,
    /// The same, averaged to cell centres (for drawing and for what particles feel).
    pub ax: Vec<f32>,
    pub ay: Vec<f32>,
    /// Heat in the air (deg C above ambient), from the flame grid, for buoyancy.
    pub heat: Vec<f32>,
    /// Obstacle cells, and the velocity they move with.
    pub solid: Vec<bool>,
    pub solid_v: Vec<Vec2>,
    /// Pumps working this frame: (where, the pressure they hold, how fast per second).
    pub pumps: Vec<(Vec2, f32, f32)>,
    /// The world's edges (see `Edges`): with walls the floor is closed and the sides and top
    /// open to the sky; with none it is open all round; looped, the air wraps round too.
    pub edges: Edges,
    scratch: [Vec<f32>; 2],
    /// A microphone's two ears (see sound.rs): the pressure at each is recorded after every
    /// pressure step into `heard`, the real air's sound (taken and cleared by the sound).
    pub ears: Option<[Vec2; 2]>,
    pub heard: Vec<[f32; 2]>,
}

/// A cell's neighbour: another cell, the open sky past the sides and top, or the floor.
#[derive(Clone, Copy, PartialEq)]
enum Edge {
    Inside(usize),
    Sky,
    Floor,
}

/// Unit directions from a cell's left, right, upper and lower neighbour into the cell.
const INTO: [Vec2; 4] = [Vec2::new(1.0, 0.0), Vec2::new(-1.0, 0.0), Vec2::new(0.0, 1.0), Vec2::new(0.0, -1.0)];

impl Air {
    pub fn new(width: f32, height: f32) -> Self {
        let nx = (width / CELL).ceil() as usize;
        let ny = (height / CELL).ceil() as usize;
        let n = nx * ny;
        Self {
            nx,
            ny,
            vx: vec![0.0; n],
            vy: vec![0.0; n],
            flow_p: vec![0.0; n],
            p: vec![0.0; n],
            fx: vec![0.0; (nx + 1) * ny],
            fy: vec![0.0; nx * (ny + 1)],
            ax: vec![0.0; n],
            ay: vec![0.0; n],
            heat: vec![0.0; n],
            solid: vec![false; n],
            solid_v: vec![Vec2::ZERO; n],
            pumps: Vec::new(),
            edges: Edges::Walls,
            scratch: std::array::from_fn(|_| vec![0.0; n]),
            ears: None,
            heard: Vec::new(),
        }
    }

    pub fn clear(&mut self) {
        for v in [&mut self.vx, &mut self.vy, &mut self.flow_p, &mut self.p, &mut self.fx, &mut self.fy, &mut self.ax, &mut self.ay, &mut self.heat] {
            v.iter_mut().for_each(|x| *x = 0.0);
        }
    }

    /// Fractional cell coordinates of a world point (cell centres at integers).
    #[inline]
    fn coords(p: Vec2) -> (f32, f32) {
        (p.x / CELL - 0.5, p.y / CELL - 0.5)
    }

    /// The cell a world point is in (clamped to the grid).
    #[inline]
    pub fn cell_of(&self, p: Vec2) -> usize {
        let (nx, ny) = (self.nx as isize, self.ny as isize);
        let (x, y) = ((p.x / CELL).floor() as isize, (p.y / CELL).floor() as isize);
        let (x, y) = if self.edges == Edges::Loop { (x.rem_euclid(nx), y.rem_euclid(ny)) } else { (x.clamp(0, nx - 1), y.clamp(0, ny - 1)) };
        (y * nx + x) as usize
    }

    /// The four neighbours of cell `i`: left, right, up, down.
    #[inline]
    fn around(&self, i: usize) -> [Edge; 4] {
        let (nx, ny) = (self.nx, self.ny);
        let (x, y) = (i % nx, i / nx);
        if self.edges == Edges::Loop {
            let row = y * nx;
            return [
                Edge::Inside(row + (x + nx - 1) % nx),
                Edge::Inside(row + (x + 1) % nx),
                Edge::Inside(((y + ny - 1) % ny) * nx + x),
                Edge::Inside(((y + 1) % ny) * nx + x),
            ];
        }
        let below = if self.edges == Edges::Walls { Edge::Floor } else { Edge::Sky };
        [
            if x > 0 { Edge::Inside(i - 1) } else { Edge::Sky },
            if x + 1 < nx { Edge::Inside(i + 1) } else { Edge::Sky },
            if y > 0 { Edge::Inside(i - nx) } else { Edge::Sky },
            if y + 1 < ny { Edge::Inside(i + nx) } else { below },
        ]
    }

    /// Bilinear sample of a field at fractional cell coordinates (cell centres at integers),
    /// wrapping round in a looped world.
    #[inline]
    fn sample(&self, f: &[f32], x: f32, y: f32) -> f32 {
        if self.edges == Edges::Loop { bilinear_wrap(f, self.nx, self.ny, x, y) } else { bilinear(f, self.nx, self.ny, x, y) }
    }

    /// A neighbour's pressure as seen from open cell `i`: an obstacle or the floor reflects
    /// (it reads as `i`'s own), the open sky holds 0.
    #[inline]
    fn side_p(&self, i: usize, e: Edge) -> f32 {
        match e {
            Edge::Inside(j) if !self.solid[j] => self.p[j],
            Edge::Sky => 0.0,
            _ => self.p[i],
        }
    }

    /// The air velocity at a world point (bilinear): the flow plus what pressure drives.
    pub fn velocity_at(&self, p: Vec2) -> Vec2 {
        let (x, y) = Self::coords(p);
        Vec2::new(self.sample(&self.vx, x, y) + self.sample(&self.ax, x, y), self.sample(&self.vy, x, y) + self.sample(&self.ay, x, y))
    }

    /// The air velocity in cell `i` (flow plus pressure-driven).
    pub fn cell_velocity(&self, i: usize) -> Vec2 {
        Vec2::new(self.vx[i] + self.ax[i], self.vy[i] + self.ay[i])
    }

    /// The pressure in the cell at a world point.
    pub fn pressure_at(&self, p: Vec2) -> f32 {
        self.p[self.cell_of(p)]
    }

    /// The highest pressure in the cell at `p` and the four around it (what a particle there
    /// is hit by).
    pub fn peak_pressure_near(&self, p: Vec2) -> f32 {
        let i = self.cell_of(p);
        self.around(i).iter().fold(self.p[i], |m, e| match e {
            Edge::Inside(j) => m.max(self.p[*j]),
            _ => m,
        })
    }

    /// Put gas into the cell at `p` (or take it out, if negative).
    pub fn add_pressure(&mut self, p: Vec2, amount: f32) {
        let i = self.cell_of(p);
        self.p[i] = (self.p[i] + amount).clamp(-VACUUM, MAX_PRESSURE);
    }

    /// A puff of pressure from something at `p` (a knock): into the open air around it, shared
    /// between the open cells nearest it (the air inside a solid is no air).
    pub fn puff(&mut self, p: Vec2, amount: f32) {
        let (nx, ny) = (self.nx as isize, self.ny as isize);
        let c = self.cell_of(p) as isize;
        let (cx, cy) = (c % nx, c / nx);
        for reach in 0..=PUFF_REACH {
            let mut open = Vec::new();
            for dy in -reach..=reach {
                for dx in -reach..=reach {
                    if dx.abs().max(dy.abs()) != reach {
                        continue;
                    }
                    let (x, y) = (cx + dx, cy + dy);
                    let (x, y) = if self.edges == Edges::Loop { (x.rem_euclid(nx), y.rem_euclid(ny)) } else { (x, y) };
                    if x < 0 || y < 0 || x >= nx || y >= ny {
                        continue;
                    }
                    let j = (y * nx + x) as usize;
                    if !self.solid[j] {
                        open.push(j);
                    }
                }
            }
            if !open.is_empty() {
                let each = amount / open.len() as f32;
                for j in open {
                    self.p[j] = (self.p[j] + each).clamp(-VACUUM, MAX_PRESSURE);
                }
                return;
            }
        }
    }

    /// A pump at `p`: the open cells around it (and its own, if open) move share `k` of the
    /// way towards pressure `target`.
    pub fn hold_pressure(&mut self, p: Vec2, target: f32, k: f32) {
        let i = self.cell_of(p);
        let around = self.around(i);
        for e in std::iter::once(Edge::Inside(i)).chain(around) {
            if let Edge::Inside(j) = e {
                if !self.solid[j] {
                    self.p[j] += (target - self.p[j]) * k;
                }
            }
        }
    }

    /// Mark the obstacles: `cover` is, per cell, how much of it particles fill (0..1) and the
    /// sum of their velocities weighted the same way. The air in a cell that something has
    /// just moved into is pushed out into the open cells beside it (a falling block shoves
    /// the air ahead aside; it doesn't swallow it). Only gas made inside a solid region (see
    /// `add_pressure`) is held there.
    pub fn set_obstacles(&mut self, cover: &[(f32, Vec2)]) {
        let was = std::mem::take(&mut self.solid);
        self.solid = cover.iter().map(|&(f, _)| f >= SOLID_FILL).collect();
        for (k, &(f, v)) in cover.iter().enumerate() {
            self.solid_v[k] = if f > 0.0 { v / f } else { Vec2::ZERO };
        }
        for i in 0..self.solid.len() {
            if !self.solid[i] || was.get(i).copied().unwrap_or(false) || self.p[i] == 0.0 {
                continue;
            }
            let air = std::mem::take(&mut self.p[i]);
            let open: Vec<usize> = self
                .around(i)
                .iter()
                .filter_map(|e| if let Edge::Inside(j) = *e { (!self.solid[j]).then_some(j) } else { None })
                .collect();
            for &j in &open {
                self.p[j] = (self.p[j] + air / open.len() as f32).clamp(-VACUUM, MAX_PRESSURE);
            }
        }
    }

    /// Blow: the air in a circle is pushed towards velocity `v` (strongest in the middle).
    pub fn blow(&mut self, c: Vec2, r: f32, v: Vec2) {
        self.each_in(c, r, |air, i, w| {
            air.vx[i] += (v.x - air.vx[i]) * w;
            air.vy[i] += (v.y - air.vy[i]) * w;
        });
    }

    /// Blast: a burst of `pressure` in a circle (strongest in the middle). It spreads out as a
    /// pressure wave.
    pub fn blast(&mut self, c: Vec2, r: f32, pressure: f32) {
        self.each_in(c, r, |air, i, w| {
            air.p[i] = (air.p[i] + pressure * w).clamp(-VACUUM, MAX_PRESSURE);
        });
    }

    fn each_in(&mut self, c: Vec2, r: f32, mut f: impl FnMut(&mut Self, usize, f32)) {
        let (cx, cy) = (c.x / CELL, c.y / CELL);
        let rc = r / CELL + 0.5;
        let (x0, x1) = (((cx - rc).floor().max(0.0)) as usize, ((cx + rc).ceil() as usize).min(self.nx - 1));
        let (y0, y1) = (((cy - rc).floor().max(0.0)) as usize, ((cy + rc).ceil() as usize).min(self.ny - 1));
        for y in y0..=y1 {
            for x in x0..=x1 {
                let d = Vec2::new(x as f32 + 0.5 - cx, y as f32 + 0.5 - cy).length();
                if d <= rc {
                    let w = (1.0 - d / rc).clamp(0.0, 1.0).sqrt();
                    f(self, y * self.nx + x, w);
                }
            }
        }
    }

    /// Whether anything is going on: moving air, pressure, heat, or a moving obstacle.
    pub fn is_calm(&self) -> bool {
        let still = |v: &[f32], eps: f32| v.par_iter().with_min_len(1024).all(|x| x.abs() < eps);
        // (Obstacles creeping slower than half a unit a second, like a liquid at rest, don't
        // stir the air enough to matter.)
        still(&self.vx, 0.05)
            && still(&self.vy, 0.05)
            && still(&self.fx, 0.05)
            && still(&self.fy, 0.05)
            && still(&self.p, 1.0)
            && self.pumps.is_empty()
            && still(&self.heat, 0.5)
            && self.solid_v.par_iter().with_min_len(1024).all(|v| v.length_squared() < 0.25)
    }

    /// Advance the air by `dt` seconds.
    pub fn step(&mut self, dt: f32) {
        // Still air with nothing to stir it stays still: skip the work (a scene at rest).
        if self.is_calm() {
            for v in [&mut self.vx, &mut self.vy, &mut self.flow_p, &mut self.p, &mut self.fx, &mut self.fy, &mut self.ax, &mut self.ay] {
                v.iter_mut().for_each(|x| *x = 0.0);
            }
            if self.ears.is_some() {
                self.heard.extend(std::iter::repeat_n([0.0; 2], SOUND_STEPS));
            }
            return;
        }
        let nx = self.nx;
        let calm = (-CALM * dt).exp();
        // Forces: buoyancy from heat, calming, and obstacles moving with their particles.
        {
            let (heat, solid, solid_v) = (&self.heat, &self.solid, &self.solid_v);
            self.vx.par_iter_mut().zip(self.vy.par_iter_mut()).enumerate().with_min_len(ROWS * nx).for_each(|(i, (u, v))| {
                if solid[i] {
                    *u = solid_v[i].x;
                    *v = solid_v[i].y;
                } else {
                    *v -= BUOYANCY * heat[i] * dt;
                    *u *= calm;
                    *v *= calm;
                    if *u * *u + *v * *v < DEADBAND * DEADBAND {
                        *u = 0.0;
                        *v = 0.0;
                    }
                }
            });
        }
        self.advect(dt);
        if self.edges != Edges::Walls {
            self.project_open();
        } else {
            self.project();
            self.box_walls();
        }
        // Pressure, in small steps (a wave may only cross part of a cell per step).
        let h = dt / SOUND_STEPS as f32;
        for _ in 0..SOUND_STEPS {
            // Pumps push all the time, not in a burst once a frame.
            let pumps = std::mem::take(&mut self.pumps);
            for &(p, target, rate) in &pumps {
                self.hold_pressure(p, target, 1.0 - (-rate * h).exp());
            }
            self.pumps = pumps;
            self.leak();
            self.sound_step(h);
            self.soak_edges();
            // What the mic's ears hear: the pressure where each is.
            if let Some(ears) = self.ears {
                let at = |p: Vec2| self.sample(&self.p, p.x / CELL - 0.5, p.y / CELL - 0.5);
                let s = [at(ears[0]), at(ears[1])];
                self.heard.push(s);
            }
        }
        let (fade, outdoor_fade) = ((-PRESSURE_FADE * dt).exp(), (-(PRESSURE_FADE + OUTDOOR_FADE) * dt).exp());
        let outdoors = self.outdoors();
        self.p.par_iter_mut().zip(outdoors.par_iter()).with_min_len(ROWS * nx).for_each(|(p, &out)| *p *= if out { outdoor_fade } else { fade });
        self.lose_at_walls(dt);
        self.centre_motion();
    }

    /// The pressure-driven motion loses speed to the air's friction (`AIR_DRAG`), and much more
    /// along walls and in gaps.
    fn lose_at_walls(&mut self, dt: f32) {
        let (nx, ny) = (self.nx, self.ny);
        let this = &*self;
        let near_wall: Vec<bool> = (0..nx * ny)
            .into_par_iter()
            .with_min_len(ROWS * nx)
            .map(|i| this.around(i).iter().any(|e| matches!(e, Edge::Inside(j) if this.solid[*j])))
            .collect();
        let keep = |f: f32, near: bool| {
            let loss = if near { AIR_DRAG + WALL_LOSS + JET_LOSS * f.abs() } else { AIR_DRAG };
            (-loss * dt).exp()
        };
        let looped = self.edges == Edges::Loop;
        self.fx.par_chunks_mut(nx + 1).enumerate().with_min_len(ROWS).for_each(|(y, row)| {
            for (x, f) in row.iter_mut().enumerate() {
                let left = if x > 0 { Some(x - 1) } else if looped { Some(nx - 1) } else { None };
                let right = if x < nx { Some(x) } else if looped { Some(0) } else { None };
                let near = [left, right].iter().flatten().any(|&c| near_wall[y * nx + c]);
                *f *= keep(*f, near);
            }
        });
        self.fy.par_chunks_mut(nx).enumerate().with_min_len(ROWS).for_each(|(y, row)| {
            for (x, f) in row.iter_mut().enumerate() {
                let up = if y > 0 { Some(y - 1) } else if looped { Some(ny - 1) } else { None };
                let down = if y < ny { Some(y) } else if looped { Some(0) } else { None };
                let near = [up, down].iter().flatten().any(|&r| near_wall[r * nx + x]);
                *f *= keep(*f, near);
            }
        });
    }

    /// Average the face motion to cell centres.
    fn centre_motion(&mut self) {
        let nx = self.nx;
        let (fx, fy, solid) = (&self.fx, &self.fy, &self.solid);
        self.ax.par_chunks_mut(nx).zip(self.ay.par_chunks_mut(nx)).enumerate().with_min_len(ROWS).for_each(|(y, (rx, ry))| {
            for x in 0..nx {
                if solid[y * nx + x] {
                    rx[x] = 0.0;
                    ry[x] = 0.0;
                } else {
                    rx[x] = 0.5 * (fx[y * (nx + 1) + x] + fx[y * (nx + 1) + x + 1]);
                    ry[x] = 0.5 * (fy[y * nx + x] + fy[(y + 1) * nx + x]);
                }
            }
        });
    }

    /// Box walls: the flow doesn't pass through them.
    fn box_walls(&mut self) {
        let (nx, ny) = (self.nx, self.ny);
        for x in 0..nx {
            self.vy[x] = self.vy[x].max(0.0);
            self.vy[(ny - 1) * nx + x] = self.vy[(ny - 1) * nx + x].min(0.0);
        }
        for y in 0..ny {
            self.vx[y * nx] = self.vx[y * nx].max(0.0);
            self.vx[y * nx + nx - 1] = self.vx[y * nx + nx - 1].min(0.0);
        }
    }

    /// The flow made incompressible without walls: past an open edge is still air (its
    /// pressure 0, and air may leave or come in at whatever speed it has); in a looped world
    /// every cell's neighbours wrap round.
    fn project_open(&mut self) {
        let (nx, ny) = (self.nx, self.ny);
        let h = CELL;
        let mut div = std::mem::take(&mut self.scratch[0]);
        let mut p = std::mem::take(&mut self.flow_p);
        {
            let this = &*self;
            let vel = |e: Edge, i: usize, f: &[f32]| match e {
                Edge::Inside(j) => f[j],
                Edge::Sky => f[i],
                Edge::Floor => 0.0,
            };
            div.par_chunks_mut(nx).enumerate().with_min_len(ROWS).for_each(|(y, row)| {
                for x in 0..nx {
                    let i = y * nx + x;
                    if this.solid[i] {
                        row[x] = 0.0;
                        continue;
                    }
                    let [l, r, u, d] = this.around(i);
                    row[x] = (vel(r, i, &this.vx) - vel(l, i, &this.vx) + vel(d, i, &this.vy) - vel(u, i, &this.vy)) / (2.0 * h);
                }
            });
        }
        // Pockets of air walled in all round (see `settle_pockets`); open to the sky is
        // anything beside an open edge.
        self.settle_pockets(&mut div, &mut p, |air, i| air.around(i).iter().any(|e| *e == Edge::Sky));
        {
            let this = &*self;
            let div = &div;
            // Red-black Gauss-Seidel. Wrapping round, an odd number of cells across (or down)
            // would put two cells of one colour side by side at the join, so then it runs on one
            // thread.
            let parallel = this.edges != Edges::Loop || (nx % 2 == 0 && ny % 2 == 0);
            let shared = crate::sim::SharedSlice::new(&mut p);
            let relax = |y: usize, colour: usize| {
                for x in ((y + colour) % 2..nx).step_by(2) {
                    let i = y * nx + x;
                    if this.solid[i] {
                        continue;
                    }
                    let (mut sum, mut n) = (0.0, 0.0);
                    for e in this.around(i) {
                        match e {
                            // Safety: cells of one colour only read the other colour.
                            Edge::Inside(j) if !this.solid[j] => {
                                sum += unsafe { shared.get(j) };
                                n += 1.0;
                            }
                            Edge::Sky => n += 1.0,
                            _ => {}
                        }
                    }
                    if n > 0.0 {
                        let old = unsafe { shared.get(i) };
                        let gs = (sum - div[i] * h * h) / n;
                        unsafe { shared.set(i, old + SOR * (gs - old)) };
                    }
                }
            };
            for _ in 0..PRESSURE_ITERS {
                for colour in 0..2 {
                    if parallel {
                        (0..ny).into_par_iter().with_min_len(ROWS).for_each(|y| relax(y, colour));
                    } else {
                        (0..ny).for_each(|y| relax(y, colour));
                    }
                }
            }
        }
        self.flow_p = p;
        self.scratch[0] = div;
        let this_p = std::mem::take(&mut self.flow_p);
        let (mut vx, mut vy) = (std::mem::take(&mut self.vx), std::mem::take(&mut self.vy));
        {
            let this = &*self;
            let side = |i: usize, e: Edge| match e {
                Edge::Inside(j) if !this.solid[j] => this_p[j],
                Edge::Sky => 0.0,
                _ => this_p[i],
            };
            vx.par_chunks_mut(nx).zip(vy.par_chunks_mut(nx)).enumerate().with_min_len(ROWS).for_each(|(y, (rx, ry))| {
                for x in 0..nx {
                    let i = y * nx + x;
                    if this.solid[i] {
                        continue;
                    }
                    let [l, r, u, d] = this.around(i);
                    let v = Vec2::new(rx[x] - (side(i, r) - side(i, l)) / (2.0 * h), ry[x] - (side(i, d) - side(i, u)) / (2.0 * h))
                        .clamp_length_max(MAX_SPEED);
                    rx[x] = v.x;
                    ry[x] = v.y;
                }
            });
        }
        self.vx = vx;
        self.vy = vy;
        self.flow_p = this_p;
    }

    /// Air walled in on every side, out of reach of the open air: a pocket in boiling water,
    /// a sealed box. Air can't get into or out of it, so whatever its moving walls do, the air
    /// inside can't be made to flow in or out in total (the solve would have no answer, and
    /// its pressure ran away to hundreds of millions, flinging the water round it about). So
    /// each such pocket's walls are taken to let in, all told, nothing: the net of what they
    /// push in is shared out evenly and taken away, and its pressure is kept centred on zero.
    /// Obstacle cells keep no pressure of their own (a cell that opens up again starts afresh).
    /// `open(air, i)`: cell `i` is held at the open air's pressure.
    fn settle_pockets(&self, div: &mut [f32], p: &mut [f32], open: impl Fn(&Self, usize) -> bool) {
        let n = self.nx * self.ny;
        let mut seen = vec![false; n];
        let (mut stack, mut members) = (Vec::new(), Vec::new());
        for start in 0..n {
            if self.solid[start] {
                p[start] = 0.0;
                continue;
            }
            if seen[start] {
                continue;
            }
            seen[start] = true;
            stack.push(start);
            members.clear();
            let mut anchored = false;
            while let Some(i) = stack.pop() {
                members.push(i);
                anchored |= open(self, i);
                for e in self.around(i) {
                    if let Edge::Inside(j) = e {
                        if !self.solid[j] && !seen[j] {
                            seen[j] = true;
                            stack.push(j);
                        }
                    }
                }
            }
            if !anchored {
                let m = members.len() as f32;
                let (dm, pm) = members.iter().fold((0.0f32, 0.0f32), |a, &i| (a.0 + div[i], a.1 + p[i]));
                for &i in &members {
                    div[i] -= dm / m;
                    p[i] -= pm / m;
                }
            }
        }
    }

    /// Make the flow incompressible. Obstacle cells keep their own (particle) velocity, so a
    /// moving block pushes air ahead of it and draws air in behind it.
    fn project(&mut self) {
        let (nx, ny) = (self.nx, self.ny);
        let h = CELL;
        let mut div = std::mem::take(&mut self.scratch[0]);
        {
            let (solid, vx, vy) = (&self.solid, &self.vx, &self.vy);
            div.par_chunks_mut(nx).enumerate().with_min_len(ROWS).for_each(|(y, row)| {
                for x in 0..nx {
                    let i = y * nx + x;
                    row[x] = if solid[i] || x == 0 || y == 0 || x == nx - 1 || y == ny - 1 {
                        0.0
                    } else {
                        (vx[i + 1] - vx[i - 1] + vy[i + nx] - vy[i - nx]) / (2.0 * h)
                    };
                }
            });
        }
        // Pockets of air walled in all round (see `settle_pockets`); the box edge is held at
        // the open air's pressure.
        let mut flow_p = std::mem::take(&mut self.flow_p);
        self.settle_pockets(&mut div, &mut flow_p, |air, i| {
            let (x, y) = (i % air.nx, i / air.nx);
            x == 0 || y == 0 || x == air.nx - 1 || y == air.ny - 1
        });
        self.flow_p = flow_p;
        self.scratch[0] = div;
        let solid = &self.solid;
        // Warm start from last frame's solution (the flow changes slowly). The box edge holds
        // 0; obstacles let no air through (their side is left out).
        let div = &self.scratch[0];
        let p = crate::sim::SharedSlice::new(&mut self.flow_p);
        for _ in 0..PRESSURE_ITERS {
            for colour in 0..2 {
                (1..ny - 1).into_par_iter().with_min_len(ROWS).for_each(|y| {
                    let start = 1 + (y + 1 + colour) % 2;
                    for x in (start..nx - 1).step_by(2) {
                        let i = y * nx + x;
                        if solid[i] {
                            continue;
                        }
                        let (mut sum, mut n) = (0.0, 0.0);
                        for j in [i - 1, i + 1, i - nx, i + nx] {
                            if !solid[j] {
                                // Safety: cells of one colour only read the other colour.
                                sum += unsafe { p.get(j) };
                                n += 1.0;
                            }
                        }
                        if n > 0.0 {
                            let old = unsafe { p.get(i) };
                            let gs = (sum - div[i] * h * h) / n;
                            unsafe { p.set(i, old + SOR * (gs - old)) };
                        }
                    }
                });
            }
        }
        let p = &self.flow_p;
        let (vx, vy) = (&mut self.vx, &mut self.vy);
        vx.par_chunks_mut(nx).zip(vy.par_chunks_mut(nx)).enumerate().with_min_len(ROWS).for_each(|(y, (rx, ry))| {
            if y == 0 || y == ny - 1 {
                return;
            }
            for x in 1..nx - 1 {
                let i = y * nx + x;
                if solid[i] {
                    continue;
                }
                let pc = p[i];
                let side = |j: usize| if solid[j] { pc } else { p[j] };
                let v = Vec2::new(rx[x] - (side(i + 1) - side(i - 1)) / (2.0 * h), ry[x] - (side(i + nx) - side(i - nx)) / (2.0 * h))
                    .clamp_length_max(MAX_SPEED);
                rx[x] = v.x;
                ry[x] = v.y;
            }
        });
    }

    fn advect(&mut self, dt: f32) {
        let (nx, ny) = (self.nx, self.ny);
        let s = dt / CELL;
        let (mut a, mut b) = (std::mem::take(&mut self.scratch[0]), std::mem::take(&mut self.scratch[1]));
        let this = &*self;
        let (vx, vy, solid, solid_v) = (&this.vx, &this.vy, &this.solid, &this.solid_v);
        let _ = ny;
        a.par_chunks_mut(nx).zip(b.par_chunks_mut(nx)).enumerate().with_min_len(ROWS).for_each(|(y, (ra, rb))| {
            for x in 0..nx {
                let i = y * nx + x;
                if solid[i] {
                    ra[x] = solid_v[i].x;
                    rb[x] = solid_v[i].y;
                    continue;
                }
                let px = x as f32 - vx[i] * s;
                let py = y as f32 - vy[i] * s;
                let (u, v) = (this.sample(vx, px, py), this.sample(vy, px, py));
                let l = (u * u + v * v).sqrt();
                let k = if l > MAX_SPEED { MAX_SPEED / l } else { 1.0 };
                ra[x] = u * k;
                rb[x] = v * k;
            }
        });
        self.scratch[0] = std::mem::replace(&mut self.vx, a);
        self.scratch[1] = std::mem::replace(&mut self.vy, b);
    }

    /// Soak up pressure waves that reach the open sky: near the sides and top, pressure and the
    /// motion it drives fade, more strongly nearer the edge. (The flow is left alone: a steady
    /// wind blows out of the world unhindered.)
    fn soak_edges(&mut self) {
        if self.edges == Edges::Loop {
            return;
        }
        let (nx, ny) = (self.nx, self.ny);
        let open_floor = self.edges == Edges::Void;
        // How much a cell `d` cells from the sky keeps.
        let keep = |d: usize| {
            if d >= SPONGE {
                1.0
            } else {
                let t = 1.0 - d as f32 / SPONGE as f32;
                1.0 - SPONGE_TAKE * t * t
            }
        };
        let depth = |x: usize, y: usize| {
            let d = x.min(nx - 1 - x).min(y);
            if open_floor { d.min(ny - 1 - y.min(ny - 1)) } else { d }
        };
        let solid = &self.solid;
        self.p.par_chunks_mut(nx).enumerate().with_min_len(ROWS).for_each(|(y, row)| {
            for x in 0..nx {
                if !solid[y * nx + x] {
                    row[x] *= keep(depth(x, y));
                }
            }
        });
        self.fx.par_chunks_mut(nx + 1).enumerate().with_min_len(ROWS).for_each(|(y, row)| {
            for (x, f) in row.iter_mut().enumerate() {
                *f *= keep(depth(x.min(nx - 1), y));
            }
        });
        self.fy.par_chunks_mut(nx).enumerate().with_min_len(ROWS).for_each(|(y, row)| {
            for (x, f) in row.iter_mut().enumerate() {
                *f *= keep(depth(x, y.saturating_sub(1)));
            }
        });
    }

    /// Which open cells have a way through open cells to the sky (the sides and top). The rest
    /// are sealed in.
    pub fn outdoors(&self) -> Vec<bool> {
        let (nx, ny) = (self.nx, self.ny);
        let mut out = vec![false; nx * ny];
        // A looped world has no outside: it is all one closed space.
        if self.edges == Edges::Loop {
            return out;
        }
        let open_floor = self.edges == Edges::Void;
        let mut stack: Vec<usize> = Vec::new();
        for i in 0..nx * ny {
            let (x, y) = (i % nx, i / nx);
            if (x == 0 || x == nx - 1 || y == 0 || (open_floor && y == ny - 1)) && !self.solid[i] {
                out[i] = true;
                stack.push(i);
            }
        }
        while let Some(i) = stack.pop() {
            for e in self.around(i) {
                if let Edge::Inside(j) = e {
                    if !out[j] && !self.solid[j] {
                        out[j] = true;
                        stack.push(j);
                    }
                }
            }
        }
        out
    }

    /// Gas held in obstacle cells leaks into the open cells beside them.
    fn leak(&mut self) {
        for i in 0..self.p.len() {
            if !self.solid[i] || self.p[i] == 0.0 {
                continue;
            }
            let mut open = [0usize; 4];
            let mut n = 0;
            for e in self.around(i) {
                if let Edge::Inside(j) = e {
                    if !self.solid[j] {
                        open[n] = j;
                        n += 1;
                    }
                }
            }
            if n == 0 {
                continue;
            }
            let out = self.p[i] * LEAK;
            self.p[i] -= out;
            for &j in &open[..n] {
                self.p[j] = (self.p[j] + out / n as f32).clamp(-VACUUM, MAX_PRESSURE);
            }
        }
    }

    /// One pressure step: the pressure difference across each open face drives air through
    /// it, then the air arriving in a cell raises its pressure. Faces against an obstacle or
    /// the floor are shut; past the sides and top is open air at pressure 0.
    fn sound_step(&mut self, h: f32) {
        let (nx, ny) = (self.nx, self.ny);
        let k = SOUND * SOUND;
        let (p, solid) = (&self.p, &self.solid);
        let (looped, floor) = (self.edges == Edges::Loop, self.edges == Edges::Walls);
        // Pressure on either side of a face; None if it is an obstacle (the face is shut).
        // Past an open edge is still air at 0; looped, the far side.
        let side = |x: isize, y: isize| -> Option<f32> {
            let (x, y) = if looped { (x.rem_euclid(nx as isize), y.rem_euclid(ny as isize)) } else { (x, y) };
            if x < 0 || y < 0 || x >= nx as isize || y >= ny as isize {
                Some(0.0)
            } else {
                let i = y as usize * nx + x as usize;
                (!solid[i]).then(|| p[i])
            }
        };
        let uphill = (-UPHILL_LOSS * h).exp();
        // Drive a face by the pressure difference across it (a behind, b ahead).
        let drive = |f: f32, a: f32, b: f32| {
            let f = (f - (b - a) / CELL * h).clamp(-MAX_SPEED, MAX_SPEED);
            if f * (b - a) > 0.0 { f * uphill } else { f }
        };
        self.fx.par_chunks_mut(nx + 1).enumerate().with_min_len(ROWS).for_each(|(y, row)| {
            for (x, f) in row.iter_mut().enumerate() {
                let (x, y) = (x as isize, y as isize);
                *f = match (side(x - 1, y), side(x, y)) {
                    (Some(a), Some(b)) => drive(*f, a, b),
                    _ => 0.0,
                };
            }
        });
        self.fy.par_chunks_mut(nx).enumerate().with_min_len(ROWS).for_each(|(y, row)| {
            for (x, f) in row.iter_mut().enumerate() {
                if y == ny && floor {
                    *f = 0.0; // the floor
                    continue;
                }
                let (x, y) = (x as isize, y as isize);
                *f = match (side(x, y - 1), side(x, y)) {
                    (Some(a), Some(b)) => drive(*f, a, b),
                    _ => 0.0,
                };
            }
        });
        let (fx, fy) = (&self.fx, &self.fy);
        let solid = &self.solid;
        self.p.par_chunks_mut(nx).enumerate().with_min_len(ROWS).for_each(|(y, row)| {
            for x in 0..nx {
                if solid[y * nx + x] {
                    continue;
                }
                let div = (fx[y * (nx + 1) + x + 1] - fx[y * (nx + 1) + x] + fy[(y + 1) * nx + x] - fy[y * nx + x]) / CELL;
                row[x] = (row[x] - k * div * h).clamp(-VACUUM, MAX_PRESSURE);
            }
        });
    }

    /// The push of the air on one particle at world point `p` (force on one particle's worth
    /// of area). In an obstacle cell it is the pressure difference across each face it shares
    /// with an open cell (the open cell's pressure against any gas held in this one), shared
    /// among the `count` particles filling the cell: so pressure only acts on surfaces, air
    /// pressing on a wall pushes it in, and gas made inside a pile or a pool (an explosive
    /// burning, water boiling) pushes what is around it outward. In an open cell it is the
    /// pressure gradient.
    pub fn push_at(&self, p: Vec2, count: f32) -> Vec2 {
        let i = self.cell_of(p);
        let around = self.around(i);
        if self.solid[i] {
            let mut f = Vec2::ZERO;
            for (e, d) in around.iter().zip(INTO) {
                if let Edge::Inside(j) = *e {
                    if !self.solid[j] {
                        f += d * (self.p[j] - self.p[i]) * CELL;
                    }
                }
            }
            f / count.max(1.0)
        } else {
            let [l, r, u, d] = around;
            -Vec2::new(self.side_p(i, r) - self.side_p(i, l), self.side_p(i, d) - self.side_p(i, u)) / (2.0 * CELL)
        }
    }
}

/// Bilinear sample that wraps round (a looped world).
fn bilinear_wrap(f: &[f32], nx: usize, ny: usize, x: f32, y: f32) -> f32 {
    let (fx, fy) = (x.floor(), y.floor());
    let (tx, ty) = (x - fx, y - fy);
    let (x0, y0) = ((fx as isize).rem_euclid(nx as isize) as usize, (fy as isize).rem_euclid(ny as isize) as usize);
    let (x1, y1) = ((x0 + 1) % nx, (y0 + 1) % ny);
    let a = f[y0 * nx + x0] * (1.0 - tx) + f[y0 * nx + x1] * tx;
    let b = f[y1 * nx + x0] * (1.0 - tx) + f[y1 * nx + x1] * tx;
    a * (1.0 - ty) + b * ty
}

fn bilinear(f: &[f32], nx: usize, ny: usize, x: f32, y: f32) -> f32 {
    let x = x.clamp(0.0, (nx - 1) as f32);
    let y = y.clamp(0.0, (ny - 1) as f32);
    let (x0, y0) = (x.floor() as usize, y.floor() as usize);
    let (x1, y1) = ((x0 + 1).min(nx - 1), (y0 + 1).min(ny - 1));
    let (tx, ty) = (x - x0 as f32, y - y0 as f32);
    let a = f[y0 * nx + x0] * (1.0 - tx) + f[y0 * nx + x1] * tx;
    let b = f[y1 * nx + x0] * (1.0 - tx) + f[y1 * nx + x1] * tx;
    a * (1.0 - ty) + b * ty
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(a: &mut Air, frames: usize) {
        for _ in 0..frames {
            a.step(1.0 / 60.0);
        }
    }

    #[test]
    fn a_moving_block_pushes_the_air_ahead_of_it() {
        let mut a = Air::new(100.0, 60.0);
        // A block moving right at 50, in the middle.
        let mut cover = vec![(0.0, Vec2::ZERO); a.nx * a.ny];
        for y in 12..18 {
            for x in 20..26 {
                cover[y * a.nx + x] = (1.0, Vec2::new(50.0, 0.0));
            }
        }
        a.set_obstacles(&cover);
        run(&mut a, 10);
        let ahead = a.velocity_at(Vec2::new(27.5 * CELL, 15.0 * CELL)).x;
        let far = a.velocity_at(Vec2::new(45.0 * CELL, 15.0 * CELL)).x;
        assert!(ahead > 10.0, "air just ahead moves with the block ({ahead})");
        assert!(ahead > far, "and more than far away ({far})");
    }

    #[test]
    fn still_air_stays_still_and_wind_dies_down() {
        let mut a = Air::new(100.0, 60.0);
        run(&mut a, 60);
        assert!(a.vx.iter().chain(&a.vy).chain(&a.ax).chain(&a.ay).chain(&a.p).all(|v| v.abs() < 1e-4), "nothing stirs still air");
        a.blow(Vec2::new(50.0, 30.0), 10.0, Vec2::new(80.0, 0.0));
        assert!(a.velocity_at(Vec2::new(50.0, 30.0)).x > 40.0, "the wind tool blows");
        run(&mut a, 600);
        let left: f32 = a.vx.iter().chain(&a.vy).map(|v| v.abs()).fold(0.0, f32::max);
        assert!(left < 5.0, "and the wind dies down ({left})");
    }

    #[test]
    fn a_blast_sends_a_pressure_wave_outward() {
        let mut a = Air::new(200.0, 120.0);
        let c = Vec2::new(100.0, 60.0);
        a.blast(c, 6.0, 20000.0);
        // The front reaches 30 units out after about 30 / SOUND seconds, and it is a ring:
        // by then the middle has emptied out.
        let mut peak = (0.0f32, 0usize, Vec2::ZERO);
        for frame in 0..30 {
            a.step(1.0 / 60.0);
            let at = a.pressure_at(c + Vec2::new(30.0, 0.0));
            if at > peak.0 {
                peak = (at, frame, a.velocity_at(c + Vec2::new(30.0, 0.0)));
            }
        }
        let arrive = peak.1 as f32 / 60.0;
        assert!(peak.0 > 300.0, "the wave gets there ({})", peak.0);
        assert!((arrive - 30.0 / SOUND).abs() < 0.1, "at the speed of sound ({arrive} s)");
        assert!(peak.2.x > 2.0, "the front pushes the air outward ({})", peak.2);
        // Out in the open it all escapes.
        run(&mut a, 300);
        let left = a.p.iter().map(|p| p.abs()).fold(0.0, f32::max);
        assert!(left < 50.0, "and it spreads out to nothing ({left})");
    }

    /// A box of obstacle cells, x0..=x1 by y0..=y1 (its wall one cell thick), with `hole`
    /// cells of the right wall left open.
    fn walls(a: &Air, (x0, x1, y0, y1): (usize, usize, usize, usize), hole: usize) -> Vec<(f32, Vec2)> {
        let mut cover = vec![(0.0, Vec2::ZERO); a.nx * a.ny];
        for y in y0..=y1 {
            for x in x0..=x1 {
                let edge = x == x0 || x == x1 || y == y0 || y == y1;
                let open = x == x1 && y > y0 && y <= y0 + hole;
                if edge && !open {
                    cover[y * a.nx + x] = (1.0, Vec2::ZERO);
                }
            }
        }
        cover
    }

    #[test]
    fn a_sealed_box_holds_its_pressure_and_a_hole_lets_it_out() {
        let mut a = Air::new(100.0, 60.0);
        let b = (10, 30, 5, 20);
        let inside = |a: &Air| {
            let mut s = 0.0;
            for y in 7..19 {
                for x in 12..29 {
                    s += a.p[y * a.nx + x];
                }
            }
            s / (12.0 * 17.0)
        };
        a.set_obstacles(&walls(&a, b, 0));
        a.blast(Vec2::new(40.0, 25.0), 8.0, 20000.0);
        run(&mut a, 30);
        let held = inside(&a);
        run(&mut a, 120);
        let later = inside(&a);
        assert!(held > 200.0, "the box is pressurised ({held})");
        assert!(later > held * 0.8, "sealed, it holds ({held} -> {later})");
        let outside = a.pressure_at(Vec2::new(80.0, 25.0));
        assert!(outside.abs() < held * 0.1, "none got out ({outside})");
        // Open a hole in the right wall: the air rushes out through it.
        a.set_obstacles(&walls(&a, b, 3));
        let mut jet = 0.0f32;
        let mut lowest = 0.0f32;
        for _ in 0..150 {
            a.step(1.0 / 60.0);
            jet = jet.max(a.velocity_at(Vec2::new(30.5 * CELL, 6.5 * CELL)).x);
            lowest = lowest.min(inside(&a));
        }
        // (A jet runs at about pressure / SOUND: some 14 units/s for this mild pressure.)
        assert!(jet > 6.0, "air rushes out of the hole ({jet})");
        assert!(inside(&a).abs() < later * 0.2, "and the box empties ({})", inside(&a));
        assert!(lowest > -later * 0.25, "without swinging far into a vacuum ({lowest})");
    }

    #[test]
    fn a_pump_only_builds_pressure_where_the_air_cannot_get_away() {
        // In the open the air it pushes out just flows away (near the speed of sound), so it
        // hardly raises the pressure; sealed in a box, the pressure climbs towards the pump's.
        let run_pump = |sealed: bool| {
            let mut a = Air::new(100.0, 60.0);
            if sealed {
                a.set_obstacles(&walls(&a, (10, 30, 5, 20), 0));
            }
            a.pumps.push((Vec2::new(40.0, 25.0), 8000.0, 12.0));
            run(&mut a, 240);
            (a.pressure_at(Vec2::new(30.0, 20.0)), a.pressure_at(Vec2::new(90.0, 50.0)))
        };
        let (open, open_far) = run_pump(false);
        let (sealed, sealed_out) = run_pump(true);
        assert!(open.abs() < 300.0, "in the open it hardly builds up ({open})");
        assert!(open_far.abs() < 60.0, "nor far away ({open_far})");
        assert!(sealed > 3000.0, "sealed in, it climbs ({sealed})");
        assert!(sealed_out.abs() < 20.0, "and stays in ({sealed_out})");
    }

    #[test]
    fn in_a_looped_world_wind_and_blasts_carry_on_round_the_join() {
        let mut a = Air::new(100.0, 60.0);
        a.edges = Edges::Loop;
        for _ in 0..20 {
            a.blow(Vec2::new(95.0, 30.0), 6.0, Vec2::new(80.0, 0.0));
            a.step(1.0 / 60.0);
        }
        let came_round = a.velocity_at(Vec2::new(6.0, 30.0)).x;
        assert!(came_round > 5.0, "wind blown off the right comes in on the left ({came_round})");
        let mut b = Air::new(100.0, 60.0);
        b.edges = Edges::Loop;
        b.blast(Vec2::new(96.0, 30.0), 4.0, 20000.0);
        let mut peak = 0.0f32;
        for _ in 0..15 {
            b.step(1.0 / 60.0);
            peak = peak.max(b.pressure_at(Vec2::new(10.0, 30.0)));
        }
        assert!(peak > 200.0, "and the blast wave crosses the join ({peak})");
    }

    #[test]
    fn a_pocket_of_air_shut_in_by_moving_walls_stays_calm() {
        // Boiling water makes little pockets of air walled in by water that is moving, which
        // open and close from frame to frame: the flow can't get in or out of them, whatever
        // the walls do. It must stay put, not run away (it ran away to hundreds of thousands
        // of units/s, which flung the water about).
        for edges in [Edges::Walls, Edges::Void] {
            let mut a = Air::new(100.0, 60.0);
            a.edges = edges;
            let mut fastest = 0.0f32;
            for frame in 0..600 {
                let mut cover = vec![(0.0, Vec2::ZERO); a.nx * a.ny];
                for y in 10..17 {
                    for x in 20..27 {
                        // A two-cell pocket, its second cell now and then filled in.
                        let open = y == 13 && (x == 23 || (x == 24 && frame % 7 != 0));
                        if !open {
                            let to = Vec2::new(23.5 - x as f32, 13.0 - y as f32).normalize_or_zero() * 50.0;
                            cover[y * a.nx + x] = (1.0, to);
                        }
                    }
                }
                a.set_obstacles(&cover);
                a.step(1.0 / 60.0);
                fastest = fastest.max(a.velocity_at(Vec2::new(23.5 * CELL, 13.5 * CELL)).length());
            }
            assert!(fastest <= MAX_SPEED, "{edges:?}: the shut-in air stays within the speed limit ({fastest})");
            let worst = a.flow_p.iter().map(|p| p.abs()).fold(0.0, f32::max);
            assert!(worst < 1e5, "{edges:?}: and its pressure doesn't run away ({worst})");
        }
    }

    #[test]
    fn a_vacuum_in_a_sealed_box_pulls_its_walls_in() {
        let mut a = Air::new(100.0, 60.0);
        a.set_obstacles(&walls(&a, (10, 30, 5, 20), 0));
        a.pumps.push((Vec2::new(40.0, 25.0), -5000.0, 12.0));
        for _ in 0..240 {
            a.step(1.0 / 60.0);
        }
        let inside = a.pressure_at(Vec2::new(30.0, 20.0));
        assert!(inside < -2000.0, "the air is sucked out ({inside})");
        assert!(a.pressure_at(Vec2::new(80.0, 25.0)).abs() < 50.0, "the outside isn't");
        // The outside air pushes the right wall in (to the left), the floor of the box up.
        let right = a.push_at(Vec2::new(30.5 * CELL, 12.5 * CELL), 4.6);
        let bottom = a.push_at(Vec2::new(20.5 * CELL, 20.5 * CELL), 4.6);
        assert!(right.x < -500.0, "the right wall is pushed in ({right})");
        assert!(bottom.y < -500.0, "the bottom is pushed up ({bottom})");
    }
}

/// Share of an air cell one particle fills (a cell is CELL x CELL world units, and particles
/// one unit across pack about 4.6 to a cell).
const PARTICLE_FILL: f32 = 1.0 / 4.6;
/// A particle in a solid piece feels this share of its material's air drag: the piece is
/// heavy for the little of it the wind can catch (a block of ice isn't blown about like snow).
const PIECE_DRAG: f32 = 0.2;
/// How fast the fine flame air takes up the wind around it (per second).
const FLAME_FOLLOW: f32 = 4.0;
/// How hard the air's pressure pushes on particles, relative to how hard it pushes the air
/// itself. (Only the pressure layer pushes: wind makes no pressure, so a breeze against a
/// wall doesn't shove it.)
const PRESSURE_PUSH: f32 = 1.0;
/// How fast a pump brings the air around it to its pressure (per second, per particle of
/// pump: a bigger pump works faster). Both its pressure and this are scaled by
/// `Params::pump_power`.
const PUMP_RATE: f32 = 3.0;

/// What the air does to one particle this frame: the velocity it is dragged towards, how hard
/// (per second), and the pressure's push on it (an acceleration).
#[derive(Clone, Copy, Default)]
pub(crate) struct Wind {
    pub air: Vec2,
    pub k: f32,
    pub push: Vec2,
}

impl crate::sim::World {
    /// Once per frame, before the substeps: the particles mark what blocks the air, pumps and
    /// the fire's heat act on it, it steps, and each particle gets what the air does to it
    /// this frame (see `integrate`).
    pub(crate) fn update_wind(&mut self, dt: f32) {
        use crate::sim::Material;
        let n = self.len();
        let (nx, ny) = (self.air.nx, self.air.ny);
        self.air.edges = self.params.edges;
        if !self.params.air {
            // No air: gases are only slowed (as if the air were still), nothing else feels it.
            self.air.clear();
            self.wind.clear();
            let mat = &self.mat;
            self.wind.extend(mat.iter().map(|m| Wind { k: if m.is_gas() { m.props().drag } else { 0.0 }, ..Default::default() }));
            return;
        }
        let mut cover = vec![(0.0f32, Vec2::ZERO); nx * ny];
        for i in 0..n {
            let m = self.mat[i];
            // Gases, and string and cloth (air goes through and round them: counted as
            // filling the air, a rope's bits set the air's speed by their own and were dragged
            // after it, which fed on itself until the rope flailed and snapped), don't block it.
            let thin = m.props().link.is_some_and(|k| k.weave != crate::soft::Weave::Solid);
            if m.is_gas() || thin {
                continue;
            }
            let c = &mut cover[self.air.cell_of(self.pos[i])];
            c.0 += PARTICLE_FILL;
            c.1 += self.vel[i] * PARTICLE_FILL;
        }
        self.air.set_obstacles(&cover);
        // Pumps hold the air around them at their pressure.
        self.air.pumps.clear();
        for i in 0..n {
            if let Some(target) = self.mat[i].props().pressure {
                let target = target.max(-crate::air::VACUUM_PULL);
                let power = self.params.pump_power.max(0.0);
                self.air.pumps.push((self.pos[i], (target * power).clamp(-VACUUM, 200_000.0), PUMP_RATE * power));
            }
        }
        // Heat from the flame grid (finer), averaged over each air cell.
        if self.flame.active {
            let f = &self.flame;
            let k = (CELL / f.cell).round().max(1.0) as usize;
            self.air.heat.par_chunks_mut(nx).enumerate().for_each(|(y, row)| {
                for (x, h) in row.iter_mut().enumerate() {
                    let mut sum = 0.0;
                    let mut cnt = 0;
                    for fy in y * k..((y + 1) * k).min(f.ny) {
                        for fx in x * k..((x + 1) * k).min(f.nx) {
                            sum += f.heat[fy * f.nx + fx];
                            cnt += 1;
                        }
                    }
                    *h = if cnt > 0 { sum / cnt as f32 } else { 0.0 };
                }
            });
        } else {
            self.air.heat.iter_mut().for_each(|h| *h = 0.0);
        }
        self.air.step(dt);
        // The flames are carried by the wind (they bend in it).
        if self.flame.active {
            let air = &self.air;
            self.flame.follow(|p| air.velocity_at(p), 1.0 - (-FLAME_FOLLOW * dt).exp());
        }
        // What each particle feels.
        let mut wind = std::mem::take(&mut self.wind);
        wind.resize(n, Wind::default());
        let this = &*self;
        let _ = ny;
        wind.par_iter_mut().enumerate().with_min_len(1024).for_each(|(i, w)| {
            let m: Material = this.mat[i];
            let props = m.props();
            let p = this.pos[i];
            let k = if m.is_gas() {
                props.drag
            } else if this.is_solid(i) {
                props.air_drag * PIECE_DRAG
            } else {
                props.air_drag
            };
            // Gases go where the air goes (by drag); solids and liquids are pushed by pressure.
            let push = if m.is_gas() || props.inv_mass == 0.0 {
                Vec2::ZERO
            } else {
                let count = cover[this.air.cell_of(p)].0 / PARTICLE_FILL;
                this.air.push_at(p, count) * (PRESSURE_PUSH * props.inv_mass)
            };
            *w = Wind { air: this.air.velocity_at(p), k, push };
        });
        self.wind = wind;
    }
}
