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
/// Pressure-solve iterations per frame for the flow (red-black Gauss-Seidel with
/// over-relaxation), and the over-relaxation factor.
const PRESSURE_ITERS: usize = 14;
const SOR: f32 = 1.7;
/// Pressure limits. Below `-VACUUM` there is no air left to take out.
pub const VACUUM: f32 = 10000.0;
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
    flow_p: Vec<f32>,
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
    scratch: [Vec<f32>; 2],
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
            scratch: std::array::from_fn(|_| vec![0.0; n]),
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
        let x = ((p.x / CELL).max(0.0) as usize).min(self.nx - 1);
        let y = ((p.y / CELL).max(0.0) as usize).min(self.ny - 1);
        y * self.nx + x
    }

    /// The four neighbours of cell `i`: left, right, up, down.
    #[inline]
    fn around(&self, i: usize) -> [Edge; 4] {
        let (nx, ny) = (self.nx, self.ny);
        let (x, y) = (i % nx, i / nx);
        [
            if x > 0 { Edge::Inside(i - 1) } else { Edge::Sky },
            if x + 1 < nx { Edge::Inside(i + 1) } else { Edge::Sky },
            if y > 0 { Edge::Inside(i - nx) } else { Edge::Sky },
            if y + 1 < ny { Edge::Inside(i + nx) } else { Edge::Floor },
        ]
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
        let (nx, ny) = (self.nx, self.ny);
        Vec2::new(
            bilinear(&self.vx, nx, ny, x, y) + bilinear(&self.ax, nx, ny, x, y),
            bilinear(&self.vy, nx, ny, x, y) + bilinear(&self.ay, nx, ny, x, y),
        )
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
            return;
        }
        let (nx, ny) = (self.nx, self.ny);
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
        self.project();
        // Box walls: the flow doesn't pass through them.
        for x in 0..nx {
            self.vy[x] = self.vy[x].max(0.0);
            self.vy[(ny - 1) * nx + x] = self.vy[(ny - 1) * nx + x].min(0.0);
        }
        for y in 0..ny {
            self.vx[y * nx] = self.vx[y * nx].max(0.0);
            self.vx[y * nx + nx - 1] = self.vx[y * nx + nx - 1].min(0.0);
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
        self.fx.par_chunks_mut(nx + 1).enumerate().with_min_len(ROWS).for_each(|(y, row)| {
            for (x, f) in row.iter_mut().enumerate() {
                let near = (x > 0 && near_wall[y * nx + x - 1]) || (x < nx && near_wall[y * nx + x]);
                *f *= keep(*f, near);
            }
        });
        self.fy.par_chunks_mut(nx).enumerate().with_min_len(ROWS).for_each(|(y, row)| {
            for (x, f) in row.iter_mut().enumerate() {
                let near = (y > 0 && near_wall[(y - 1) * nx + x]) || (y < ny && near_wall[y * nx + x]);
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

    /// Make the flow incompressible. Obstacle cells keep their own (particle) velocity, so a
    /// moving block pushes air ahead of it and draws air in behind it.
    fn project(&mut self) {
        let (nx, ny) = (self.nx, self.ny);
        let h = CELL;
        let solid = &self.solid;
        let (vx, vy) = (&self.vx, &self.vy);
        let [div, _] = &mut self.scratch;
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
        // Warm start from last frame's solution (the flow changes slowly). The box edge holds
        // 0; obstacles let no air through (their side is left out).
        let div = &*div;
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
                rx[x] -= (side(i + 1) - side(i - 1)) / (2.0 * h);
                ry[x] -= (side(i + nx) - side(i - nx)) / (2.0 * h);
            }
        });
    }

    fn advect(&mut self, dt: f32) {
        let (nx, ny) = (self.nx, self.ny);
        let s = dt / CELL;
        let (vx, vy, solid, solid_v) = (&self.vx, &self.vy, &self.solid, &self.solid_v);
        let [a, b] = &mut self.scratch;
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
                let (u, v) = (bilinear(vx, nx, ny, px, py), bilinear(vy, nx, ny, px, py));
                let l = (u * u + v * v).sqrt();
                let k = if l > MAX_SPEED { MAX_SPEED / l } else { 1.0 };
                ra[x] = u * k;
                rb[x] = v * k;
            }
        });
        std::mem::swap(&mut self.vx, &mut self.scratch[0]);
        std::mem::swap(&mut self.vy, &mut self.scratch[1]);
    }

    /// Soak up pressure waves that reach the open sky: near the sides and top, pressure and the
    /// motion it drives fade, more strongly nearer the edge. (The flow is left alone: a steady
    /// wind blows out of the world unhindered.)
    fn soak_edges(&mut self) {
        let nx = self.nx;
        // How much a cell `d` cells from the sky keeps.
        let keep = |d: usize| {
            if d >= SPONGE {
                1.0
            } else {
                let t = 1.0 - d as f32 / SPONGE as f32;
                1.0 - SPONGE_TAKE * t * t
            }
        };
        let depth = |x: usize, y: usize| x.min(nx - 1 - x).min(y);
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
        let mut stack: Vec<usize> = Vec::new();
        for i in 0..nx * ny {
            let (x, y) = (i % nx, i / nx);
            if (x == 0 || x == nx - 1 || y == 0) && !self.solid[i] {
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
        // Pressure on either side of a face; None if it is an obstacle (the face is shut).
        let side = |x: isize, y: isize| -> Option<f32> {
            if x < 0 || y < 0 || x >= nx as isize {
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
                if y == ny {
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
/// pump: a bigger pump works faster).
const PUMP_RATE: f32 = 1.0;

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
        let mut cover = vec![(0.0f32, Vec2::ZERO); nx * ny];
        for i in 0..n {
            let m = self.mat[i];
            if m.is_gas() {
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
                self.air.pumps.push((self.pos[i], target, PUMP_RATE));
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
