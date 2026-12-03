//! The air above the particles, as a grid: velocity, heat, visible flame and smoke.
//!
//! Fire is simulated the way it is in film and games, as a continuous field rather than as
//! particles. Each frame:
//!   1. Sources: burning fuel puts flame and heat into the cells above it; hot particles (lava)
//!      warm the air; smoke is added where things burn.
//!   2. Forces: hot air rises (buoyancy, smoke drags it down a little), and vorticity
//!      confinement adds back the small swirls that a coarse grid smears out, which is what
//!      makes flames lick and curl.
//!   3. Velocity is carried along by itself (semi-Lagrangian advection, Stam's "Stable
//!      Fluids"), then made incompressible by a pressure solve (Jacobi iterations), so air
//!      flows around obstacles instead of piling up. Cells covered by solids or liquids are
//!      obstacles: the air stops at them.
//!   4. Heat, flame and smoke are carried by the flow and fade: flame quickly (a flame is only
//!      as tall as it lives), heat a little slower, smoke slowest.
//! Particles read the air temperature back (see `World::air_heat`), so flames heat what they
//! wash over and fire climbs.

use glam::Vec2;
use rayon::prelude::*;

/// Grid cells per world unit (half-unit cells: a particle covers two by two).
pub const CELLS_PER_UNIT: f32 = 2.0;
/// Pressure-solve iterations per frame.
const PRESSURE_ITERS: usize = 30;
/// Upward acceleration of hot air per degree above ambient (world units/s^2 per deg C), and
/// how much smoke weighs it down.
const BUOYANCY: f32 = 0.22;
const SMOKE_WEIGHT: f32 = 15.0;
/// Strength of the swirl that vorticity confinement adds back.
const SWIRL: f32 = 3.0;
/// Fading rates (per second): flame, heat, smoke.
const FLAME_FADE: f32 = 2.2;
const HEAT_FADE: f32 = 1.4;
const SMOKE_FADE: f32 = 0.35;
/// Plasma's flame fades as fire's does: each bit's flame lives only long enough to be drawn
/// up into a pointed tongue.
const PLASMA_FADE: f32 = 2.2;
/// The most heat plasma puts into the air (deg C above ambient): a hot fire's, so its flames
/// rise faster than the plasma itself does and point up off it, rather than trailing.
const PLASMA_AIR_HEAT: f32 = 1500.0;
/// Air speed limit (world units/s), for stability.
const MAX_SPEED: f32 = 160.0;

pub struct Flame {
    pub nx: usize,
    pub ny: usize,
    /// Cell size in world units.
    pub cell: f32,
    vx: Vec<f32>,
    vy: Vec<f32>,
    /// Air temperature above ambient (deg C).
    pub heat: Vec<f32>,
    /// Visible flame (0..1).
    pub flame: Vec<f32>,
    /// Smoke (soot) density.
    pub smoke: Vec<f32>,
    /// Visible plasma flame (0..1): carried like the flame, drawn in plasma's colours.
    pub plasma: Vec<f32>,
    /// Cells the air can't enter (covered by a solid or liquid particle).
    pub solid: Vec<bool>,
    scratch: [Vec<f32>; 4],
    /// Whether anything is going on (a quiet field is skipped).
    pub active: bool,
    /// The busy box of the last step (see `busy_box`).
    last_box: Option<(usize, usize, usize, usize)>,
}

impl Flame {
    pub fn new(width: f32, height: f32) -> Self {
        let nx = (width * CELLS_PER_UNIT).ceil() as usize;
        let ny = (height * CELLS_PER_UNIT).ceil() as usize;
        let n = nx * ny;
        Self {
            nx,
            ny,
            cell: 1.0 / CELLS_PER_UNIT,
            vx: vec![0.0; n],
            vy: vec![0.0; n],
            heat: vec![0.0; n],
            flame: vec![0.0; n],
            smoke: vec![0.0; n],
            plasma: vec![0.0; n],
            solid: vec![false; n],
            scratch: std::array::from_fn(|_| vec![0.0; n]),
            active: false,
            last_box: None,
        }
    }

    pub fn clear(&mut self) {
        for v in [&mut self.vx, &mut self.vy, &mut self.heat, &mut self.flame, &mut self.smoke, &mut self.plasma] {
            v.iter_mut().for_each(|x| *x = 0.0);
        }
        self.active = false;
        self.last_box = None;
    }

    #[inline]
    fn idx(&self, x: usize, y: usize) -> usize {
        y * self.nx + x
    }

    /// The cell a world point is in (clamped to the grid).
    #[inline]
    pub fn cell_of(&self, p: Vec2) -> (usize, usize) {
        let x = ((p.x / self.cell) as isize).clamp(0, self.nx as isize - 1) as usize;
        let y = ((p.y / self.cell) as isize).clamp(0, self.ny as isize - 1) as usize;
        (x, y)
    }

    /// Feed a fire at `p`: the cells around it get at least `flame` flame and `heat` degrees of
    /// heat (a source holds its cells at the fire's temperature rather than adding up without
    /// bound), plus `smoke`. `r` is the radius in world units.
    pub fn feed(&mut self, p: Vec2, r: f32, flame: f32, heat: f32, smoke: f32) {
        let (cx, cy) = self.cell_of(p);
        let k = (r / self.cell).ceil() as isize;
        let r2 = (r / self.cell).powi(2);
        for dy in -k..=k {
            for dx in -k..=k {
                if ((dx * dx + dy * dy) as f32) > r2 {
                    continue;
                }
                let (x, y) = (cx as isize + dx, cy as isize + dy);
                if x < 0 || y < 0 || x >= self.nx as isize || y >= self.ny as isize {
                    continue;
                }
                let i = self.idx(x as usize, y as usize);
                self.flame[i] = self.flame[i].max(flame);
                self.heat[i] = self.heat[i].max(heat);
                self.smoke[i] += smoke;
            }
        }
        self.active = true;
    }

    /// Feed plasma's flame at `p` (radius `r`, world units), as a fire feeds its own: the
    /// cells there get at least `amount` plasma flame (softly less towards the edge), and the
    /// air is heated (up to `PLASMA_AIR_HEAT`) so it rises, drawing each into a tongue.
    pub fn feed_plasma(&mut self, p: Vec2, r: f32, amount: f32, heat: f32) {
        let (cx, cy) = self.cell_of(p);
        let k = (r / self.cell).ceil() as isize;
        let r2 = (r / self.cell).powi(2);
        let heat = heat.min(PLASMA_AIR_HEAT);
        for dy in -k..=k {
            for dx in -k..=k {
                if ((dx * dx + dy * dy) as f32) > r2 {
                    continue;
                }
                let (x, y) = (cx as isize + dx, cy as isize + dy);
                if x < 0 || y < 0 || x >= self.nx as isize || y >= self.ny as isize {
                    continue;
                }
                let i = self.idx(x as usize, y as usize);
                let soft = 1.0 - (dx * dx + dy * dy) as f32 / r2.max(1.0);
                self.plasma[i] = self.plasma[i].max(amount * soft);
                self.heat[i] = self.heat[i].max(heat * soft);
            }
        }
        self.active = true;
    }

    /// Warm the air at `p` towards `heat` degrees above ambient (no flame): hot lava, embers.
    pub fn warm(&mut self, p: Vec2, heat: f32) {
        let (x, y) = self.cell_of(p);
        let i = self.idx(x, y);
        if heat > self.heat[i] {
            self.heat[i] += (heat - self.heat[i]) * 0.25;
            self.active = true;
        }
    }

    /// Take up the wind (the coarse air, see air.rs) where the flames are: each cell holding
    /// heat, flame or smoke moves share `k` of the way towards `wind` at its centre. (Only
    /// those: nudging the empty air too would keep it moving, and the busy box would grow to
    /// cover every breeze in the world.)
    pub fn follow(&mut self, wind: impl Fn(Vec2) -> Vec2 + Sync, k: f32) {
        let Some((x0, x1, y0, y1)) = self.last_box else { return };
        let (nx, h) = (self.nx, self.cell);
        let (solid, heat, flame, smoke, plasma) = (&self.solid, &self.heat, &self.flame, &self.smoke, &self.plasma);
        self.vx.par_chunks_mut(nx).zip(self.vy.par_chunks_mut(nx)).enumerate().for_each(|(y, (rx, ry))| {
            if y <= y0 || y >= y1 {
                return;
            }
            for x in x0 + 1..x1 {
                let i = y * nx + x;
                if solid[i] || (heat[i] < 1.0 && flame[i] < 0.005 && smoke[i] < 0.002 && plasma[i] < 0.005) {
                    continue;
                }
                let w = wind(Vec2::new((x as f32 + 0.5) * h, (y as f32 + 0.5) * h));
                rx[x] += (w.x - rx[x]) * k;
                ry[x] += (w.y - ry[x]) * k;
            }
        });
    }

    /// The hottest air touching a particle at `p` (above ambient): its own spot and the air
    /// just around it. (A solid's own cells are walls to the air, so a flame flows round them
    /// and never into them: what heats a surface is the air beside it.)
    pub fn heat_around(&self, p: Vec2) -> f32 {
        Self::AROUND.iter().map(|&o| self.heat_at(p + o)).fold(0.0f32, f32::max)
    }

    /// The most flame (fire's or plasma's, 0..1) touching a particle at `p` (see `heat_around`).
    pub fn flame_around(&self, p: Vec2) -> f32 {
        Self::AROUND
            .iter()
            .map(|&o| {
                let q = (p + o) / self.cell - Vec2::splat(0.5);
                self.sample(&self.flame, q.x, q.y).max(self.sample(&self.plasma, q.x, q.y))
            })
            .fold(0.0f32, f32::max)
    }

    /// A particle's own spot, and a unit to each side of it.
    const AROUND: [Vec2; 5] = [Vec2::ZERO, Vec2::new(1.0, 0.0), Vec2::new(-1.0, 0.0), Vec2::new(0.0, 1.0), Vec2::new(0.0, -1.0)];

    /// Air temperature above ambient at a world point (bilinear).
    pub fn heat_at(&self, p: Vec2) -> f32 {
        self.sample(&self.heat, p.x / self.cell - 0.5, p.y / self.cell - 0.5)
    }

    /// Bilinear sample of a field at fractional cell coordinates (cell centres at integers).
    fn sample(&self, f: &[f32], x: f32, y: f32) -> f32 {
        let x = x.clamp(0.0, (self.nx - 1) as f32);
        let y = y.clamp(0.0, (self.ny - 1) as f32);
        let (x0, y0) = (x.floor() as usize, y.floor() as usize);
        let (x1, y1) = ((x0 + 1).min(self.nx - 1), (y0 + 1).min(self.ny - 1));
        let (tx, ty) = (x - x0 as f32, y - y0 as f32);
        let a = f[y0 * self.nx + x0] * (1.0 - tx) + f[y0 * self.nx + x1] * tx;
        let b = f[y1 * self.nx + x0] * (1.0 - tx) + f[y1 * self.nx + x1] * tx;
        a * (1.0 - ty) + b * ty
    }

    /// The box of cells where anything is going on (heat, flame, smoke or moving air), plus a
    /// margin for the air it will stir: (x0, x1, y0, y1), inclusive. Everything outside it is
    /// still, empty air, so the step only works inside it (a whole-world grid every frame cost
    /// a lava pool's worth of frame time even where nothing moved).
    fn busy_box(&self) -> Option<(usize, usize, usize, usize)> {
        const MARGIN: usize = 10;
        let nx = self.nx;
        let rows: Vec<Option<(usize, usize)>> = (0..self.ny)
            .into_par_iter()
            .map(|y| {
                let mut span: Option<(usize, usize)> = None;
                for x in 0..nx {
                    let i = y * nx + x;
                    let busy = self.heat[i] > 1.0
                        || self.flame[i] > 0.005
                        || self.smoke[i] > 0.002
                        || self.plasma[i] > 0.005
                        || self.vx[i].abs() + self.vy[i].abs() > 0.3;
                    if busy {
                        span = Some(span.map_or((x, x), |(a, _)| (a, x)));
                    }
                }
                span
            })
            .collect();
        let (mut x0, mut x1, mut y0, mut y1) = (usize::MAX, 0, usize::MAX, 0);
        for (y, r) in rows.iter().enumerate() {
            if let Some((a, b)) = r {
                x0 = x0.min(*a);
                x1 = x1.max(*b);
                y0 = y0.min(y);
                y1 = y1.max(y);
            }
        }
        (x0 != usize::MAX).then(|| {
            (x0.saturating_sub(MARGIN), (x1 + MARGIN).min(nx - 1), y0.saturating_sub(MARGIN), (y1 + MARGIN).min(self.ny - 1))
        })
    }

    /// Advance the air by `dt` seconds.
    pub fn step(&mut self, dt: f32) {
        if !self.active {
            return;
        }
        let Some(bx) = self.busy_box() else {
            self.clear();
            return;
        };
        self.last_box = Some(bx);
        let (x0, x1, y0, y1) = bx;
        let (nx, h) = (self.nx, self.cell);
        // Cells on the edge of the box (or the world) act as still walls.
        let edge = move |x: usize, y: usize| x <= x0 || y <= y0 || x >= x1 || y >= y1;

        // Forces: buoyancy (y is down, so hot air gets a negative push) and swirl.
        {
            let (heat, smoke, solid) = (&self.heat, &self.smoke, &self.solid);
            let (vx, vy) = (&self.vx, &self.vy);
            // Curl of the velocity, per cell.
            let curl = &mut self.scratch[0];
            curl.par_chunks_mut(nx).enumerate().for_each(|(y, row)| {
                if y < y0 || y > y1 {
                    return;
                }
                for x in x0..=x1 {
                    row[x] = if edge(x, y) {
                        0.0
                    } else {
                        let i = y * nx + x;
                        ((vy[i + 1] - vy[i - 1]) - (vx[i + nx] - vx[i - nx])) / (2.0 * h)
                    };
                }
            });
            let curl = &self.scratch[0];
            let (vx, vy) = (&mut self.vx, &mut self.vy);
            vx.par_chunks_mut(nx).zip(vy.par_chunks_mut(nx)).enumerate().for_each(|(y, (rx, ry))| {
                if y < y0 || y > y1 {
                    return;
                }
                for x in x0..=x1 {
                    let i = y * nx + x;
                    if solid[i] || edge(x, y) {
                        rx[x] = 0.0;
                        ry[x] = 0.0;
                        continue;
                    }
                    ry[x] -= (BUOYANCY * heat[i] - SMOKE_WEIGHT * smoke[i]) * dt;
                    // Vorticity confinement: push along N x w, N pointing up the |curl|
                    // gradient, to keep small eddies alive.
                    let gx = (curl[i + 1].abs() - curl[i - 1].abs()) / (2.0 * h);
                    let gy = (curl[i + nx].abs() - curl[i - nx].abs()) / (2.0 * h);
                    let len = (gx * gx + gy * gy).sqrt() + 1e-5;
                    let (nxv, nyv) = (gx / len, gy / len);
                    let w = curl[i];
                    rx[x] += SWIRL * h * (nyv * w) * dt;
                    ry[x] += SWIRL * h * (-nxv * w) * dt;
                }
            });
        }

        // Carry the velocity along itself, then make it incompressible.
        self.advect_velocity(dt, bx);
        self.project(bx);

        // Carry heat, flame, smoke and plasma along, and let them fade.
        let fade = [(-HEAT_FADE * dt).exp(), (-FLAME_FADE * dt).exp(), (-SMOKE_FADE * dt).exp(), (-PLASMA_FADE * dt).exp()];
        for (k, f) in [0usize, 1, 2, 3].into_iter().zip(fade) {
            let src = match k {
                0 => std::mem::take(&mut self.heat),
                1 => std::mem::take(&mut self.flame),
                2 => std::mem::take(&mut self.smoke),
                _ => std::mem::take(&mut self.plasma),
            };
            let mut out = std::mem::take(&mut self.scratch[1]);
            self.advect_scalar(&src, &mut out, dt, f, bx);
            self.scratch[1] = src;
            match k {
                0 => self.heat = out,
                1 => self.flame = out,
                2 => self.smoke = out,
                _ => self.plasma = out,
            }
        }
    }

    /// Semi-Lagrangian: each cell takes the value found by tracing its velocity back a step.
    /// Only inside the busy box; outside it the air is still.
    fn advect_velocity(&mut self, dt: f32, (x0, x1, y0, y1): (usize, usize, usize, usize)) {
        let (nx, ny, h) = (self.nx, self.ny, self.cell);
        let s = dt / h;
        let edge = move |x: usize, y: usize| x <= x0 || y <= y0 || x >= x1 || y >= y1;
        let (vx, vy, solid) = (&self.vx, &self.vy, &self.solid);
        let [a, b, ..] = &mut self.scratch;
        a.par_chunks_mut(nx).zip(b.par_chunks_mut(nx)).enumerate().for_each(|(y, (ra, rb))| {
            ra.fill(0.0);
            rb.fill(0.0);
            if y < y0 || y > y1 {
                return;
            }
            for x in x0..=x1 {
                let i = y * nx + x;
                if solid[i] || edge(x, y) {
                    continue;
                }
                let px = x as f32 - vx[i] * s;
                let py = y as f32 - vy[i] * s;
                let (u, v) = (bilinear(vx, nx, ny, px, py), bilinear(vy, nx, ny, px, py));
                // Speed limit, for stability.
                let l = (u * u + v * v).sqrt();
                let k = if l > MAX_SPEED { MAX_SPEED / l } else { 1.0 };
                ra[x] = u * k;
                rb[x] = v * k;
            }
        });
        std::mem::swap(&mut self.vx, &mut self.scratch[0]);
        std::mem::swap(&mut self.vy, &mut self.scratch[1]);
    }

    fn advect_scalar(&self, src: &[f32], out: &mut [f32], dt: f32, fade: f32, (x0, x1, y0, y1): (usize, usize, usize, usize)) {
        let (nx, ny, h) = (self.nx, self.ny, self.cell);
        let s = dt / h;
        let (vx, vy, solid) = (&self.vx, &self.vy, &self.solid);
        out.par_chunks_mut(nx).enumerate().for_each(|(y, row)| {
            row.fill(0.0);
            if y < y0 || y > y1 {
                return;
            }
            for x in x0..=x1 {
                let i = y * nx + x;
                // Heat and smoke don't sit inside obstacles.
                if solid[i] {
                    continue;
                }
                let px = x as f32 - vx[i] * s;
                let py = y as f32 - vy[i] * s;
                row[x] = bilinear(src, nx, ny, px, py) * fade;
            }
        });
    }

    /// Pressure projection: remove the divergence of the velocity, so air neither piles up nor
    /// vanishes, with obstacle cells and the box's edge as walls.
    fn project(&mut self, (x0, x1, y0, y1): (usize, usize, usize, usize)) {
        let (nx, h) = (self.nx, self.cell);
        let edge = move |x: usize, y: usize| x <= x0 || y <= y0 || x >= x1 || y >= y1;
        let solid = &self.solid;
        let (vx, vy) = (&self.vx, &self.vy);
        let [div, p, q, _] = &mut self.scratch;
        div.par_chunks_mut(nx).enumerate().for_each(|(y, row)| {
            if y < y0 || y > y1 {
                return;
            }
            for x in x0..=x1 {
                let i = y * nx + x;
                row[x] = if solid[i] || edge(x, y) {
                    0.0
                } else {
                    (vx[i + 1] - vx[i - 1] + vy[i + nx] - vy[i - nx]) / (2.0 * h)
                };
            }
        });
        p.par_iter_mut().for_each(|v| *v = 0.0);
        q.par_iter_mut().for_each(|v| *v = 0.0);
        for _ in 0..PRESSURE_ITERS {
            q.par_chunks_mut(nx).enumerate().for_each(|(y, row)| {
                if y < y0 || y > y1 {
                    return;
                }
                for x in x0..=x1 {
                    let i = y * nx + x;
                    if solid[i] || edge(x, y) {
                        row[x] = 0.0;
                        continue;
                    }
                    // A wall neighbour mirrors this cell's pressure (no flow through it).
                    let pc = p[i];
                    let side = |j: usize| if solid[j] { pc } else { p[j] };
                    row[x] = (side(i - 1) + side(i + 1) + side(i - nx) + side(i + nx) - div[i] * h * h) * 0.25;
                }
            });
            std::mem::swap(p, q);
        }
        let p = &self.scratch[1];
        let (vx, vy) = (&mut self.vx, &mut self.vy);
        vx.par_chunks_mut(nx).zip(vy.par_chunks_mut(nx)).enumerate().for_each(|(y, (rx, ry))| {
            if y <= y0 || y >= y1 {
                return;
            }
            for x in x0 + 1..x1 {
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
    fn hot_air_rises_and_flame_fades() {
        let mut f = Flame::new(40.0, 40.0);
        let src = Vec2::new(20.0, 35.0);
        for _ in 0..30 {
            f.feed(src, 2.0, 1.0, 800.0, 0.0);
            f.step(1.0 / 60.0);
        }
        // The flame has risen above its source.
        let above = f.sample(&f.flame, 20.0 * CELLS_PER_UNIT, 29.0 * CELLS_PER_UNIT);
        let below = f.sample(&f.flame, 20.0 * CELLS_PER_UNIT, 39.0 * CELLS_PER_UNIT);
        assert!(above > 0.05, "flame rose (above {above})");
        assert!(above > below, "more flame above the source than below ({above} vs {below})");
        // Without fuel it dies away.
        for _ in 0..240 {
            f.step(1.0 / 60.0);
        }
        assert!(f.flame.iter().all(|&v| v < 0.01));
    }

    #[test]
    fn obstacles_block_the_air() {
        let mut f = Flame::new(40.0, 40.0);
        // A lid over the source.
        for x in 0..f.nx {
            let y = (25.0 * CELLS_PER_UNIT) as usize;
            let i = f.idx(x, y);
            f.solid[i] = true;
        }
        for _ in 0..60 {
            f.feed(Vec2::new(20.0, 35.0), 2.0, 1.0, 800.0, 0.0);
            f.step(1.0 / 60.0);
        }
        let over = f.heat_at(Vec2::new(20.0, 15.0));
        assert!(over < 5.0, "no heat got through the lid ({over})");
    }
}
