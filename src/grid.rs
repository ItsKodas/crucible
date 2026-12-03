//! Uniform spatial grid for neighbour queries, rebuilt with a counting sort.

use glam::Vec2;
use rayon::prelude::*;

/// Number of cell colours for the parallel Gauss-Seidel contact pass.
pub const COLORS: usize = 6;

pub struct Grid {
    inv_x: f32,
    inv_y: f32,
    pub nx: usize,
    pub ny: usize,
    /// The world wraps round (see `Edges::Loop`): the cells tile it exactly, a multiple of 3
    /// across and 2 down so the colouring holds across the join, and neighbours wrap too.
    pub wrap: bool,
    /// `cell_start[c]..cell_start[c + 1]` indexes into `sorted` for cell `c`.
    cell_start: Vec<u32>,
    cursor: Vec<u32>,
    /// Particle indices ordered by cell.
    pub sorted: Vec<u32>,
    cell_of: Vec<u32>,
    /// Colour (0..COLORS) of every cell.
    cell_color: Vec<u8>,
    /// Occupied cells grouped by colour, refreshed on every `build`.
    colors: Vec<Vec<u32>>,
}

impl Grid {
    pub fn new(width: f32, height: f32, cell: f32) -> Self {
        Self::with_wrap(width, height, cell, false)
    }

    /// A grid for a world that wraps round (or not). Wrapping, the cells are stretched a
    /// little so a whole number of them (3n across, 2n down) fills the world exactly.
    pub fn with_wrap(width: f32, height: f32, cell: f32, wrap: bool) -> Self {
        let (nx, ny) = if wrap {
            let nx = (((width / cell).floor() as usize) / 3 * 3).max(3);
            let ny = (((height / cell).floor() as usize) / 2 * 2).max(2);
            (nx, ny)
        } else {
            ((width / cell).ceil() as usize + 1, (height / cell).ceil() as usize + 1)
        };
        let (inv_x, inv_y) = if wrap { (nx as f32 / width, ny as f32 / height) } else { (1.0 / cell, 1.0 / cell) };
        // 3 colours across, 2 down: same-colour cells are 3 apart in x and 2 apart in y.
        let cell_color = (0..nx * ny).map(|c| (((c / nx) % 2) * 3 + (c % nx) % 3) as u8).collect();
        Self {
            cell_color,
            colors: vec![Vec::new(); COLORS],
            inv_x,
            inv_y,
            nx,
            ny,
            wrap,
            cell_start: vec![0; nx * ny + 1],
            cursor: vec![0; nx * ny],
            sorted: Vec::new(),
            cell_of: Vec::new(),
        }
    }

    #[inline]
    fn coords(&self, p: Vec2) -> (usize, usize) {
        let (nx, ny) = (self.nx as isize, self.ny as isize);
        let (x, y) = ((p.x * self.inv_x).floor() as isize, (p.y * self.inv_y).floor() as isize);
        if self.wrap {
            (x.rem_euclid(nx) as usize, y.rem_euclid(ny) as usize)
        } else {
            (x.clamp(0, nx - 1) as usize, y.clamp(0, ny - 1) as usize)
        }
    }

    /// How many cells `b` is from `a` along one axis of `n` cells (the short way round, when
    /// wrapping).
    #[inline]
    pub fn step_between(&self, a: usize, b: usize, n: usize) -> isize {
        let d = b as isize - a as isize;
        if self.wrap {
            let n = n as isize;
            if d > n / 2 { d - n } else if d < -n / 2 { d + n } else { d }
        } else {
            d
        }
    }

    pub fn build(&mut self, pos: &[Vec2]) {
        let n = pos.len();
        self.cell_of.resize(n, 0);
        self.sorted.resize(n, 0);

        let nx = self.nx;
        let this = &*self;
        let cells: Vec<u32> = pos
            .par_iter()
            .with_min_len(1024)
            .map(|p| {
                let (cx, cy) = this.coords(*p);
                (cy * nx + cx) as u32
            })
            .collect();
        self.cell_of = cells;

        self.cell_start.fill(0);
        for &c in &self.cell_of {
            self.cell_start[c as usize + 1] += 1;
        }
        for c in 0..self.nx * self.ny {
            self.cell_start[c + 1] += self.cell_start[c];
        }
        self.cursor.copy_from_slice(&self.cell_start[..self.nx * self.ny]);
        for (i, &c) in self.cell_of.iter().enumerate() {
            let slot = &mut self.cursor[c as usize];
            self.sorted[*slot as usize] = i as u32;
            *slot += 1;
        }

        for list in &mut self.colors {
            list.clear();
        }
        for c in 0..self.nx * self.ny {
            if self.cell_start[c + 1] > self.cell_start[c] {
                self.colors[self.cell_color[c] as usize].push(c as u32);
            }
        }
    }

    /// Occupied cells of one colour.
    pub fn cells_of_color(&self, color: usize) -> &[u32] {
        &self.colors[color]
    }

    #[inline]
    pub fn cell_xy(&self, cell: usize) -> (usize, usize) {
        (cell % self.nx, cell / self.nx)
    }

    /// Cell a particle was in at the last `build`.
    #[inline]
    pub fn cell_of(&self, i: usize) -> usize {
        self.cell_of[i] as usize
    }

    #[inline]
    pub fn particles_in(&self, cell: usize) -> &[u32] {
        &self.sorted[self.cell_start[cell] as usize..self.cell_start[cell + 1] as usize]
    }

    /// Call after the particle arrays have been permuted into `sorted` order.
    pub fn mark_identity(&mut self) {
        for (k, s) in self.sorted.iter_mut().enumerate() {
            *s = k as u32;
        }
    }

    /// Visit every particle in the 3x3 block of cells around `p`.
    #[inline]
    pub fn for_each_near(&self, p: Vec2, mut f: impl FnMut(usize)) {
        let (cx, cy) = self.coords(p);
        if self.wrap {
            let (nx, ny) = (self.nx, self.ny);
            for dy in [ny - 1, 0, 1] {
                let row = ((cy + dy) % ny) * nx;
                for dx in [nx - 1, 0, 1] {
                    let c = row + (cx + dx) % nx;
                    for &j in self.particles_in(c) {
                        f(j as usize);
                    }
                }
            }
            return;
        }
        let x0 = cx.saturating_sub(1);
        let x1 = (cx + 1).min(self.nx - 1);
        let y0 = cy.saturating_sub(1);
        let y1 = (cy + 1).min(self.ny - 1);
        for gy in y0..=y1 {
            // Cells in a row are contiguous, so one range covers the whole row.
            let row = gy * self.nx;
            let start = self.cell_start[row + x0] as usize;
            let end = self.cell_start[row + x1 + 1] as usize;
            for &j in &self.sorted[start..end] {
                f(j as usize);
            }
        }
    }
}
