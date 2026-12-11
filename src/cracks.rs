//! Cracks drawn as lines. A crack in the simulation is a band of broken joins
//! (`World::crack_pairs`), often a few particles wide; each particle along it stands for the
//! middle of its broken joins, and those points are joined up into a tree running along the
//! band (the shortest that links them all), its short side twigs pruned, so what's left is
//! the crack's line and its real branches. That is cut down to the points where it really
//! turns (so the particle grid's zig-zag goes, and it reads as straight runs meeting at sharp
//! kinks, as a crack in plaster does) and drawn as tapering strokes: a soft shadow, a dark core (pale
//! in glass and ice) and a faint lip catching the light. Wide where the crack has opened, a
//! hairline where it has only just broken, narrowing to a point at its tips. The constants are
//! the knobs.

use crate::sim::{DIAMETER, Material, World};
use glam::Vec2;
use macroquad::prelude::{Color, draw_circle, draw_triangle, vec2};

/// Where a stretch of crack ends: at a particle on the crack (standing for the middle of its
/// broken joins).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum End {
    Particle(u32),
}

/// A stretch of crack, between two particles on it.
#[derive(Clone, Copy, Debug)]
pub struct Edge {
    pub ends: [End; 2],
    pub at: [Vec2; 2],
    /// How far the crack has opened here: 0 just broken, 1 about to part.
    pub open: f32,
    pub mat: Material,
}

// --- The knobs ---

/// Core width (in particle diameters) of a crack that has only just broken, and of one about
/// to part.
pub const HAIRLINE: f32 = 0.07;
pub const OPENED: f32 = 0.3;
/// Over how far (diameters) a crack narrows to its tip, and how narrow it gets (a share).
pub const TAPER: f32 = 3.0;
pub const TIP: f32 = 0.25;
/// Straightening passes before the kinks are found (each point eased toward the middle of
/// its neighbours): more, the particle-sized wiggles fade but the kinks soften too.
pub const STRAIGHTEN: usize = 1;
/// How far (diameters) the crack may wander from a straight run before that's a kink: more,
/// longer straight runs and fewer, bigger kinks; less, a more jagged line.
pub const KINK: f32 = 0.9;
/// Smoothing passes (corner cutting) after: 0 keeps the kinks sharp; more, rounder corners.
pub const SMOOTHING: usize = 0;
/// A crack this short (diameters) with tips at both ends is a stray break: drawn this faint.
pub const STRAY: f32 = 2.5;
pub const STRAY_FAINT: f32 = 0.35;
/// The soft shadow round a dark crack (times its width) and how dark; the lit lip on its far
/// side (times its width) and how bright.
pub const SHADOW_WIDTH: f32 = 2.6;
pub const SHADOW: f32 = 0.18;
pub const LIP_WIDTH: f32 = 0.5;
pub const LIP: f32 = 0.22;
/// Side twigs off a crack shorter than this (diameters) are pruned away (scattered damage
/// beside it): longer ones are its branches.
pub const PRUNE: f32 = 3.0;
/// Thinnest a crack is drawn (pixels).
pub const MIN_PIXELS: f32 = 1.0;

/// A crack to draw: points along it, the width (world units) at each, its material, and how
/// strongly it shows.
pub struct Path {
    pub pts: Vec<Vec2>,
    pub width: Vec<f32>,
    pub mat: Material,
    pub strength: f32,
}

/// Link edges into chains: runs of edges through ends shared by exactly two. Each chain is
/// its edges in order, each with whether it is walked backwards; plus how many edges meet at
/// each of the chain's two ends.
pub fn chains(edges: &[Edge]) -> Vec<(Vec<(usize, bool)>, [usize; 2])> {
    use std::collections::HashMap;
    let mut at: HashMap<End, Vec<usize>> = HashMap::new();
    for (k, e) in edges.iter().enumerate() {
        for end in e.ends {
            at.entry(end).or_default().push(k);
        }
    }
    let degree = |end: &End| at.get(end).map_or(0, |v| v.len());
    let mut used = vec![false; edges.len()];
    let mut out = Vec::new();
    // Walk from `from` along edge `k` until a branch, a tip, or back where it began.
    let walk = |from: End, k: usize, used: &mut Vec<bool>| {
        let mut chain = Vec::new();
        let (mut here, mut k) = (from, k);
        loop {
            used[k] = true;
            let back = edges[k].ends[1] == here;
            chain.push((k, back));
            let next = edges[k].ends[if back { 0 } else { 1 }];
            if degree(&next) != 2 || next == from {
                return (chain, [degree(&from), degree(&next)]);
            }
            let Some(&k2) = at[&next].iter().find(|&&k2| k2 != k && !used[k2]) else {
                return (chain, [degree(&from), degree(&next)]);
            };
            here = next;
            k = k2;
        }
    };
    // From every branch and tip first, then what's left (closed loops).
    let mut starts: Vec<End> = at.keys().copied().filter(|e| degree(e) != 2).collect();
    starts.sort_by_key(|e| format!("{e:?}"));
    for from in starts {
        for &k in &at[&from] {
            if !used[k] {
                out.push(walk(from, k, &mut used));
            }
        }
    }
    for k in 0..edges.len() {
        if !used[k] {
            out.push(walk(edges[k].ends[0], k, &mut used));
        }
    }
    out
}

/// The crack's tree over the particles on cracks: (stretches of it, as edges between them).
fn tree(world: &World) -> Vec<Edge> {
    let pairs = world.crack_pairs();
    if pairs.is_empty() {
        return Vec::new();
    }
    let sp = world.space();
    let n = world.len();
    // Each particle on a crack: the middle of its broken joins, how open they are.
    let mut node = vec![u32::MAX; n];
    let mut at: Vec<Vec2> = Vec::new();
    let mut count: Vec<f32> = Vec::new();
    let mut open: Vec<f32> = Vec::new();
    let mut who: Vec<usize> = Vec::new();
    for &(i, j, o, split) in &pairs {
        let (i, j) = (i as usize, j as usize);
        let d = sp.d(world.pos[j] - world.pos[i]);
        for (p, mid) in [(i, world.pos[i] + d * 0.5), (j, world.pos[j] - d * 0.5)] {
            if node[p] == u32::MAX {
                node[p] = at.len() as u32;
                at.push(Vec2::ZERO);
                count.push(0.0);
                open.push(0.0);
                who.push(p);
            }
            let k = node[p] as usize;
            // (Relative to the particle, so a looped world's seam doesn't pull it across.)
            at[k] += sp.d(mid - world.pos[p]);
            count[k] += 1.0;
            open[k] = open[k].max(if split { o.max(0.5) } else { o });
        }
    }
    for k in 0..at.len() {
        at[k] = world.pos[who[k]] + at[k] / count[k];
    }
    // Links between touching particles on cracks, shortest first, kept if they join two
    // parts not yet joined (Kruskal's): the shortest tree through them all.
    let reach2 = (1.3 * DIAMETER).powi(2);
    let mut links: Vec<(f32, u32, u32)> = Vec::new();
    for (k, &i) in who.iter().enumerate() {
        for &j in &world.neighbors[i * crate::sim::MAX_NEIGHBORS..i * crate::sim::MAX_NEIGHBORS + world.neighbor_count[i] as usize] {
            let j = j as usize;
            if j >= n || node[j] == u32::MAX || node[j] as usize <= k || world.mat[j] != world.mat[i] {
                continue;
            }
            if sp.d(world.pos[j] - world.pos[i]).length_squared() > reach2 {
                continue;
            }
            let d = sp.d(at[node[j] as usize] - at[k]).length_squared();
            links.push((d, k as u32, node[j]));
        }
    }
    links.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut parent: Vec<u32> = (0..at.len() as u32).collect();
    fn root(p: &mut [u32], mut x: u32) -> u32 {
        while p[x as usize] != x {
            p[x as usize] = p[p[x as usize] as usize];
            x = p[x as usize];
        }
        x
    }
    let mut adj: Vec<Vec<u32>> = vec![Vec::new(); at.len()];
    for &(_, a, b) in &links {
        let (ra, rb) = (root(&mut parent, a), root(&mut parent, b));
        if ra != rb {
            parent[ra as usize] = rb;
            adj[a as usize].push(b);
            adj[b as usize].push(a);
        }
    }
    // Prune twigs: from each tip, back to where it branches; if that's shorter than `PRUNE`,
    // it goes. (Twice: pruning can leave a new short twig.)
    let mut gone = vec![false; at.len()];
    for _ in 0..2 {
        let deg = |adj: &Vec<Vec<u32>>, gone: &Vec<bool>, k: usize| adj[k].iter().filter(|&&j| !gone[j as usize]).count();
        let tips: Vec<usize> = (0..at.len()).filter(|&k| !gone[k] && deg(&adj, &gone, k) == 1).collect();
        for tip in tips {
            if gone[tip] || deg(&adj, &gone, tip) != 1 {
                continue;
            }
            let mut twig = vec![tip];
            let (mut prev, mut here, mut len) = (usize::MAX, tip, 0.0);
            let branch = loop {
                let Some(&next) = adj[here].iter().find(|&&j| !gone[j as usize] && j as usize != prev) else { break false };
                let next = next as usize;
                len += sp.d(at[next] - at[here]).length();
                if deg(&adj, &gone, next) >= 3 {
                    break true;
                }
                if deg(&adj, &gone, next) == 1 || len >= PRUNE * DIAMETER {
                    break false;
                }
                twig.push(next);
                prev = here;
                here = next;
            };
            if branch && len < PRUNE * DIAMETER {
                for k in twig {
                    gone[k] = true;
                }
            }
        }
    }
    let mut out = Vec::new();
    for a in 0..at.len() {
        if gone[a] {
            continue;
        }
        for &b in &adj[a] {
            let b = b as usize;
            if b > a && !gone[b] {
                let pb = at[a] + sp.d(at[b] - at[a]);
                out.push(Edge { ends: [End::Particle(a as u32), End::Particle(b as u32)], at: [at[a], pb], open: (open[a] + open[b]) * 0.5, mat: world.mat[who[a]] });
            }
        }
    }
    out
}

/// The world's cracks as paths to draw.
pub fn paths(world: &World) -> Vec<Path> {
    let edges = tree(world);
    if edges.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    for (chain, deg) in chains(&edges) {
        // Points along it (each edge's far end after the first's near end), and each point's
        // width from the edges beside it.
        let (k0, b0) = chain[0];
        let mut pts = vec![edges[k0].at[if b0 { 1 } else { 0 }]];
        let mut open = vec![edges[k0].open];
        for (n, &(k, back)) in chain.iter().enumerate() {
            pts.push(edges[k].at[if back { 0 } else { 1 }]);
            let next = chain.get(n + 1).map_or(edges[k].open, |&(k2, _)| edges[k2].open);
            open.push((edges[k].open + next) * 0.5);
            if n == 0 {
                open[0] = edges[k].open;
            }
        }
        // (A jump: the crack crosses a looped world's seam; leave it.)
        if pts.windows(2).any(|w| w[0].distance_squared(w[1]) > (2.0 * DIAMETER).powi(2)) {
            continue;
        }
        let mut width: Vec<f32> = open.iter().map(|&o| DIAMETER * (HAIRLINE + (OPENED - HAIRLINE) * o)).collect();
        for _ in 0..STRAIGHTEN {
            pts = straighten(&pts);
        }
        (pts, width) = kinks(&pts, &width, KINK * DIAMETER);
        for _ in 0..SMOOTHING {
            (pts, width) = smooth(&pts, &width);
        }
        // Narrowing to a point at a tip (an end only this crack reaches).
        let len: f32 = pts.windows(2).map(|w| w[0].distance(w[1])).sum();
        let taper_at = |w: &mut [f32], pts: &[Vec2]| {
            let mut s = 0.0;
            for i in 0..w.len() {
                if i > 0 {
                    s += pts[i].distance(pts[i - 1]);
                }
                let f = (s / (TAPER * DIAMETER)).min(1.0);
                w[i] *= TIP + (1.0 - TIP) * f;
            }
        };
        if deg[0] == 1 {
            taper_at(&mut width, &pts);
        }
        if deg[1] == 1 {
            pts.reverse();
            width.reverse();
            taper_at(&mut width, &pts);
        }
        let stray = deg[0] == 1 && deg[1] == 1 && len < STRAY * DIAMETER;
        out.push(Path { pts, width, mat: edges[k0].mat, strength: if stray { STRAY_FAINT } else { 1.0 } });
    }
    out
}

/// One pass of easing each point (not the ends) toward the middle of its neighbours.
fn straighten(pts: &[Vec2]) -> Vec<Vec2> {
    let mut out = pts.to_vec();
    for i in 1..pts.len().saturating_sub(1) {
        out[i] = pts[i] * 0.5 + (pts[i - 1] + pts[i + 1]) * 0.25;
    }
    out
}

/// Keep only the points where the line really turns: the ends, and (Ramer-Douglas-Peucker)
/// whichever point strays furthest from the straight run between them, if more than `tol`,
/// then the same on each side of it.
fn kinks(pts: &[Vec2], width: &[f32], tol: f32) -> (Vec<Vec2>, Vec<f32>) {
    if pts.len() < 3 {
        return (pts.to_vec(), width.to_vec());
    }
    let mut keep = vec![false; pts.len()];
    keep[0] = true;
    keep[pts.len() - 1] = true;
    let mut todo = vec![(0usize, pts.len() - 1)];
    while let Some((a, b)) = todo.pop() {
        let (pa, pb) = (pts[a], pts[b]);
        let d = pb - pa;
        let len = d.length();
        let (mut far, mut at) = (0.0f32, 0);
        for i in a + 1..b {
            let off = if len > 1e-6 { (d.perp_dot(pts[i] - pa) / len).abs() } else { pts[i].distance(pa) };
            if off > far {
                far = off;
                at = i;
            }
        }
        if far > tol {
            keep[at] = true;
            todo.push((a, at));
            todo.push((at, b));
        }
    }
    let p: Vec<Vec2> = (0..pts.len()).filter(|&i| keep[i]).map(|i| pts[i]).collect();
    let w: Vec<f32> = (0..pts.len()).filter(|&i| keep[i]).map(|i| width[i]).collect();
    (p, w)
}

/// One pass of corner cutting (Chaikin's), keeping the ends where they are.
fn smooth(pts: &[Vec2], width: &[f32]) -> (Vec<Vec2>, Vec<f32>) {
    if pts.len() < 3 {
        return (pts.to_vec(), width.to_vec());
    }
    let mut p = vec![pts[0]];
    let mut w = vec![width[0]];
    for i in 0..pts.len() - 1 {
        let (a, b) = (pts[i], pts[i + 1]);
        let (wa, wb) = (width[i], width[i + 1]);
        if i > 0 {
            p.push(a * 0.75 + b * 0.25);
            w.push(wa * 0.75 + wb * 0.25);
        }
        if i + 2 < pts.len() {
            p.push(a * 0.25 + b * 0.75);
            w.push(wa * 0.25 + wb * 0.75);
        }
    }
    p.push(pts[pts.len() - 1]);
    w.push(width[width.len() - 1]);
    (p, w)
}

/// A crack's colour: a dark seam in stone, brick and wood; pale in glass and ice (cracked
/// glass and ice scatter light); and whether it is dark (dark ones get a shadow and a lip).
fn ink(m: Material) -> (Color, bool) {
    match m {
        Material::Glass => (Color::new(0.95, 1.0, 0.98, 0.9), false),
        Material::Ice | Material::PressedIce => (Color::new(0.90, 0.96, 1.0, 0.85), false),
        Material::Wood => (Color::new(0.12, 0.07, 0.03, 0.9), true),
        Material::Brick | Material::Mortar => (Color::new(0.10, 0.06, 0.05, 0.85), true),
        _ => (Color::new(0.07, 0.065, 0.06, 0.9), true),
    }
}

/// Draw the world's cracks, at `scale` pixels a unit from `(ox, oy)`.
pub fn draw(world: &World, ox: f32, oy: f32, scale: f32) {
    let paths = paths(world);
    if paths.is_empty() {
        return;
    }
    let screen = |p: Vec2| vec2(ox + p.x * scale, oy + p.y * scale);
    // Layers, each for every crack, so one crack's shadow doesn't lie over another's core.
    for layer in 0..3 {
        for path in &paths {
            let (col, dark) = ink(path.mat);
            if !dark && layer != 2 {
                continue;
            }
            let (mul, shift, a) = match layer {
                0 => (SHADOW_WIDTH, 0.0, SHADOW),
                1 => (LIP_WIDTH, 1.0, LIP),
                _ => (1.0, 0.0, col.a),
            };
            let c = match layer {
                0 => Color::new(0.0, 0.0, 0.0, a * path.strength),
                1 => Color::new(1.0, 0.96, 0.9, a * path.strength),
                _ => Color::new(col.r, col.g, col.b, a * path.strength),
            };
            let pts: Vec<Vec2> = path.pts.iter().map(|&p| screen(p)).collect();
            let w: Vec<f32> = path.width.iter().map(|&w| (w * scale).max(MIN_PIXELS)).collect();
            stroke(&pts, &w, mul, shift, c);
        }
    }
}

/// A tapering stroke through `pts`, `w * mul` wide at each; `shift` moves it sideways by that
/// many of its widths (plus the core's half) toward the lower right, away from the light (the
/// far wall of a groove lit from the upper left).
fn stroke(pts: &[Vec2], w: &[f32], mul: f32, shift: f32, c: Color) {
    let away = vec2(0.6, 0.8);
    let side = |i: usize| {
        let d = if i + 1 < pts.len() { pts[i + 1] - pts[i] } else { pts[i] - pts[i - 1] };
        let n = d.perp().normalize_or_zero();
        if n.dot(away) < 0.0 { -n } else { n }
    };
    let off = |i: usize| side(i) * shift * (w[i] * 0.5 + w[i] * mul * 0.5);
    for i in 0..pts.len().saturating_sub(1) {
        let (a, b) = (pts[i] + off(i), pts[i + 1] + off(i + 1));
        let n = (b - a).perp().normalize_or_zero();
        let (ha, hb) = (w[i] * mul * 0.5, w[i + 1] * mul * 0.5);
        draw_triangle(a + n * ha, a - n * ha, b + n * hb, c);
        draw_triangle(a - n * ha, b - n * hb, b + n * hb, c);
        // (Round joins where it bends, if wide enough to see.)
        if i > 0 && ha > 1.0 && c.a > 0.5 {
            draw_circle(a.x, a.y, ha, c);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn edge(a: End, b: End) -> Edge {
        Edge { ends: [a, b], at: [Vec2::ZERO, Vec2::ONE], open: 0.0, mat: Material::Stone }
    }
    fn t(k: u32) -> End {
        End::Particle(k)
    }

    #[test]
    fn a_run_of_edges_is_one_chain() {
        // A-B, C-B (stored backwards), C-D.
        let edges = [edge(t(0), t(1)), edge(t(2), t(1)), edge(t(2), t(3))];
        let c = chains(&edges);
        assert_eq!(c.len(), 1);
        assert_eq!(c[0].0.len(), 3);
        assert_eq!(c[0].1, [1, 1], "tips at both ends");
    }

    #[test]
    fn a_branch_splits_into_three() {
        let edges = [edge(t(0), t(1)), edge(t(1), t(2)), edge(t(2), t(3)), edge(t(2), t(4)), edge(t(4), t(5))];
        let c = chains(&edges);
        assert_eq!(c.len(), 3);
        assert_eq!(c.iter().map(|x| x.0.len()).sum::<usize>(), 5, "every edge once");
        assert!(c.iter().all(|x| x.1.contains(&3)), "each meets the branch");
    }

    #[test]
    fn a_loop_is_walked_once() {
        let edges = [edge(t(0), t(1)), edge(t(1), t(2)), edge(t(2), t(0))];
        let c = chains(&edges);
        assert_eq!(c.len(), 1);
        assert_eq!(c[0].0.len(), 3);
    }

    #[test]
    fn small_wiggles_go_and_real_kinks_stay() {
        // A grid zig-zag along x, then a sharp turn up.
        let pts = [
            Vec2::new(0.0, 0.0),
            Vec2::new(1.0, 0.2),
            Vec2::new(2.0, -0.2),
            Vec2::new(3.0, 0.2),
            Vec2::new(4.0, 0.0),
            Vec2::new(4.2, 1.0),
            Vec2::new(3.8, 2.0),
            Vec2::new(4.0, 3.0),
        ];
        let (p, w) = kinks(&pts, &[1.0; 8], 0.45);
        assert_eq!(p, vec![Vec2::new(0.0, 0.0), Vec2::new(4.0, 0.0), Vec2::new(4.0, 3.0)]);
        assert_eq!(w.len(), 3);
    }

    #[test]
    fn smoothing_keeps_the_ends() {
        let pts = [Vec2::ZERO, Vec2::new(1.0, 1.0), Vec2::new(2.0, 0.0)];
        let (p, w) = smooth(&pts, &[1.0, 1.0, 1.0]);
        assert_eq!(p.first(), Some(&Vec2::ZERO));
        assert_eq!(p.last(), Some(&Vec2::new(2.0, 0.0)));
        assert_eq!(p.len(), w.len());
        assert_eq!(p.len(), 4);
    }
}
