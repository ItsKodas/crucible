//! Uniform spatial grid for neighbour queries, rebuilt with a counting sort.

use glam::Vec2;
use rayon::prelude::*;

/// Number of cell colours for the parallel Gauss-Seidel contact pass.
pub const COLORS: usize = 6;

pub struct Grid {
    inv_cell: f32,
    pub nx: usize,
    pub ny: usize,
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
        let nx = (width / cell).ceil() as usize + 1;
        let ny = (height / cell).ceil() as usize + 1;
        // 3 colours across, 2 down: same-colour cells are 3 apart in x and 2 apart in y.
        let cell_color = (0..nx * ny).map(|c| (((c / nx) % 2) * 3 + (c % nx) % 3) as u8).collect();
        Self {
            cell_color,
            colors: vec![Vec::new(); COLORS],
            inv_cell: 1.0 / cell,
            nx,
            ny,
            cell_start: vec![0; nx * ny + 1],
            cursor: vec![0; nx * ny],
            sorted: Vec::new(),
            cell_of: Vec::new(),
        }
    }

    #[inline]
    fn coords(&self, p: Vec2) -> (usize, usize) {
        let cx = ((p.x * self.inv_cell) as isize).clamp(0, self.nx as isize - 1) as usize;
        let cy = ((p.y * self.inv_cell) as isize).clamp(0, self.ny as isize - 1) as usize;
        (cx, cy)
    }

    pub fn build(&mut self, pos: &[Vec2]) {
        let n = pos.len();
        self.cell_of.resize(n, 0);
        self.sorted.resize(n, 0);

        let (inv, nx, ny) = (self.inv_cell, self.nx as isize, self.ny as isize);
        self.cell_of
            .par_iter_mut()
            .zip(pos.par_iter())
            .with_min_len(1024)
            .for_each(|(c, p)| {
                let cx = ((p.x * inv) as isize).clamp(0, nx - 1);
                let cy = ((p.y * inv) as isize).clamp(0, ny - 1);
                *c = (cy * nx + cx) as u32;
            });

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
