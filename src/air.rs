//! The air everywhere, on a coarse grid: the wind. Always on, and cheap (one cell per two world
//! units).
//!
//! Particles and air push each other:
//!   * A cell mostly filled by particles is an obstacle moving with them (the average velocity
//!     of the particles in it). The pressure solve then makes the air get out of the way of a
//!     falling block and fill in behind it, and flow around piles and walls that are still.
//!   * The air drags particles towards its own velocity, each material by its `air_drag`: smoke
//!     and steam go where the air goes, snow and ash drift, sand feels a stiff wind, rock and
//!     water barely notice. Particles inside a solid see air moving with them (their cell is an
//!     obstacle), so only surfaces feel the wind and a big block isn't blown about like dust.
//!   * Heat from fire (the fine flame grid, see flame.rs) lifts the air, so a fire draws a
//!     column of rising air that carries its smoke and sparks; in turn the air carries the
//!     flames with it, so wind bends them.
//! Tools put wind in (blow air along the drag) or a blast (push air outward from a point).

use glam::Vec2;
use rayon::prelude::*;

/// World units per air cell.
pub const CELL: f32 = 2.0;
/// Pressure-solve iterations per frame (red-black Gauss-Seidel with over-relaxation, which
/// converges far faster than as many Jacobi sweeps), and the over-relaxation factor.
const PRESSURE_ITERS: usize = 14;
const SOR: f32 = 1.7;
/// Upward push on the air per degree of heat in it (world units/s^2 per deg C).
const BUOYANCY: f32 = 0.2;
/// Speed limit (world units/s).
const MAX_SPEED: f32 = 250.0;
/// How fast still air calms down (per second): the air isn't perfectly slippery.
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
    pub vx: Vec<f32>,
    pub vy: Vec<f32>,
    /// Pressure from the last solve (for the air view).
    pub p: Vec<f32>,
    /// Heat in the air (deg C above ambient), from the flame grid, for buoyancy.
    pub heat: Vec<f32>,
    /// Obstacle cells, and the velocity they move with.
    pub solid: Vec<bool>,
    pub solid_v: Vec<Vec2>,
    scratch: [Vec<f32>; 3],
}

impl Air {
    pub fn new(width: f32, height: f32) -> Self {
        let nx = (width / CELL).ceil() as usize + 1;
        let ny = (height / CELL).ceil() as usize + 1;
        let n = nx * ny;
        Self {
            nx,
            ny,
            vx: vec![0.0; n],
            vy: vec![0.0; n],
            p: vec![0.0; n],
            heat: vec![0.0; n],
            solid: vec![false; n],
            solid_v: vec![Vec2::ZERO; n],
            scratch: std::array::from_fn(|_| vec![0.0; n]),
        }
    }

    pub fn clear(&mut self) {
        for v in [&mut self.vx, &mut self.vy, &mut self.p, &mut self.heat] {
            v.iter_mut().for_each(|x| *x = 0.0);
        }
    }

    /// Fractional cell coordinates of a world point (cell centres at integers).
    #[inline]
    fn coords(p: Vec2) -> (f32, f32) {
        (p.x / CELL - 0.5, p.y / CELL - 0.5)
    }

    /// The air velocity at a world point (bilinear).
    pub fn velocity_at(&self, p: Vec2) -> Vec2 {
        let (x, y) = Self::coords(p);
        Vec2::new(bilinear(&self.vx, self.nx, self.ny, x, y), bilinear(&self.vy, self.nx, self.ny, x, y))
    }

    /// Mark the obstacles: `cover` is, per cell, how much of it particles fill (0..1) and the
    /// sum of their velocities weighted the same way.
    pub fn set_obstacles(&mut self, cover: &[(f32, Vec2)]) {
        for (k, &(f, v)) in cover.iter().enumerate() {
            self.solid[k] = f >= SOLID_FILL;
            self.solid_v[k] = if f > 0.0 { v / f } else { Vec2::ZERO };
        }
    }

    /// Blow: the air in a circle is pushed towards velocity `v` (strongest in the middle).
    pub fn blow(&mut self, c: Vec2, r: f32, v: Vec2) {
        self.each_in(c, r, |air, i, w| {
            air.vx[i] += (v.x - air.vx[i]) * w;
            air.vy[i] += (v.y - air.vy[i]) * w;
        });
    }

    /// Blast: push the air in a circle outward from its centre at up to `speed`.
    pub fn blast(&mut self, c: Vec2, r: f32, speed: f32) {
        let nx = self.nx;
        self.each_in(c, r, |air, i, w| {
            let p = Vec2::new(((i % nx) as f32 + 0.5) * CELL, ((i / nx) as f32 + 0.5) * CELL);
            let out = (p - c).normalize_or_zero() * speed * w;
            air.vx[i] += out.x;
            air.vy[i] += out.y;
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

    /// Whether anything is going on: moving air, heat, or a moving obstacle.
    pub fn is_calm(&self) -> bool {
        let still = |v: &[f32], eps: f32| v.par_iter().with_min_len(1024).all(|x| x.abs() < eps);
        // (Obstacles creeping slower than half a unit a second, like a liquid at rest, don't
        // stir the air enough to matter.)
        still(&self.vx, 0.05)
            && still(&self.vy, 0.05)
            && still(&self.heat, 0.5)
            && self.solid_v.par_iter().with_min_len(1024).all(|v| v.length_squared() < 0.25)
    }

    /// Advance the air by `dt` seconds.
    pub fn step(&mut self, dt: f32) {
        // Still air with nothing to stir it stays still: skip the work (a scene at rest).
        if self.is_calm() {
            self.vx.iter_mut().chain(self.vy.iter_mut()).chain(self.p.iter_mut()).for_each(|v| *v = 0.0);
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
        // Box walls: no flow through them.
        for x in 0..nx {
            self.vy[x] = self.vy[x].max(0.0);
            self.vy[(ny - 1) * nx + x] = self.vy[(ny - 1) * nx + x].min(0.0);
        }
        for y in 0..ny {
            self.vx[y * nx] = self.vx[y * nx].max(0.0);
            self.vx[y * nx + nx - 1] = self.vx[y * nx + nx - 1].min(0.0);
        }
    }

    fn advect(&mut self, dt: f32) {
        let (nx, ny) = (self.nx, self.ny);
        let s = dt / CELL;
        let (vx, vy, solid, solid_v) = (&self.vx, &self.vy, &self.solid, &self.solid_v);
        let [a, b, _] = &mut self.scratch;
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

    /// Make the air incompressible. Obstacle cells keep their own (particle) velocity, so a
    /// moving block pushes air ahead of it and draws air in behind it.
    fn project(&mut self) {
        let (nx, ny) = (self.nx, self.ny);
        let h = CELL;
        let solid = &self.solid;
        let (vx, vy) = (&self.vx, &self.vy);
        let [div, _, _] = &mut self.scratch;
        let at = |v: &[f32], i: usize| v[i];
        div.par_chunks_mut(nx).enumerate().with_min_len(ROWS).for_each(|(y, row)| {
            for x in 0..nx {
                let i = y * nx + x;
                row[x] = if solid[i] || x == 0 || y == 0 || x == nx - 1 || y == ny - 1 {
                    0.0
                } else {
                    (at(vx, i + 1) - at(vx, i - 1) + at(vy, i + nx) - at(vy, i - nx)) / (2.0 * h)
                };
            }
        });
        // Warm start from last frame's pressure (the air changes slowly). The box edge holds
        // pressure 0; obstacles let no air through (their side of the pressure is left out).
        let div = &*div;
        let p = crate::sim::SharedSlice::new(&mut self.p);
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
        let p = &self.p;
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
        for _ in 0..10 {
            a.step(1.0 / 60.0);
        }
        let ahead = a.velocity_at(Vec2::new(27.5 * CELL, 15.0 * CELL)).x;
        let far = a.velocity_at(Vec2::new(45.0 * CELL, 15.0 * CELL)).x;
        assert!(ahead > 10.0, "air just ahead moves with the block ({ahead})");
        assert!(ahead > far, "and more than far away ({far})");
    }

    #[test]
    fn still_air_stays_still_and_wind_dies_down() {
        let mut a = Air::new(100.0, 60.0);
        for _ in 0..60 {
            a.step(1.0 / 60.0);
        }
        assert!(a.vx.iter().chain(&a.vy).all(|v| v.abs() < 1e-4), "nothing stirs still air");
        a.blow(Vec2::new(50.0, 30.0), 10.0, Vec2::new(80.0, 0.0));
        assert!(a.velocity_at(Vec2::new(50.0, 30.0)).x > 40.0, "the wind tool blows");
        for _ in 0..600 {
            a.step(1.0 / 60.0);
        }
        let left: f32 = a.vx.iter().chain(&a.vy).map(|v| v.abs()).fold(0.0, f32::max);
        assert!(left < 5.0, "and the wind dies down ({left})");
    }

    #[test]
    fn a_blast_pushes_air_outward() {
        let mut a = Air::new(100.0, 60.0);
        a.blast(Vec2::new(50.0, 30.0), 12.0, 200.0);
        assert!(a.velocity_at(Vec2::new(56.0, 30.0)).x > 20.0);
        assert!(a.velocity_at(Vec2::new(44.0, 30.0)).x < -20.0);
        assert!(a.velocity_at(Vec2::new(50.0, 24.0)).y < -20.0);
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

impl crate::sim::World {
    /// Once per frame, before the substeps: the particles mark what blocks the air, the fire's
    /// heat lifts it, it steps, and each particle gets the air velocity it feels this frame
    /// and how hard it is pulled along (see `integrate`).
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
            let p = self.pos[i];
            let x = ((p.x / CELL).max(0.0) as usize).min(nx - 1);
            let y = ((p.y / CELL).max(0.0) as usize).min(ny - 1);
            let c = &mut cover[y * nx + x];
            c.0 += PARTICLE_FILL;
            c.1 += self.vel[i] * PARTICLE_FILL;
        }
        self.air.set_obstacles(&cover);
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
        wind.resize(n, (Vec2::ZERO, 0.0));
        let this = &*self;
        wind.par_iter_mut().enumerate().with_min_len(1024).for_each(|(i, w)| {
            let m: Material = this.mat[i];
            let props = m.props();
            let k = if m.is_gas() {
                props.drag
            } else if this.is_solid(i) {
                props.air_drag * PIECE_DRAG
            } else {
                props.air_drag
            };
            *w = (this.air.velocity_at(this.pos[i]), k);
        });
        self.wind = wind;
    }
}
