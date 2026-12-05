//! Solids drawn sharp: a mesh of triangles between the particles that are still joined (rigid
//! bonds, metal links between neighbours, walls side by side), its outline pushed out by about
//! a particle's radius and roughened by material. A crack or tear is a real gap with the jagged
//! edge of the break, with teeth that jut out of it (what tore is remembered: `World::torn`);
//! a fresh face is straight and clean. Particles of these materials joined to nothing are
//! pointed shards (metal, glass, wood, ice) or angular chips of rubble (stone). (Liquids,
//! powders, gases and soft things stay blobs; see render.rs.)
//!
//! Each vertex carries a value (1 inside, falling to `RIM` at the outer edge, so the shaders'
//! edge lighting makes a narrow bevel) and the particle it belongs to (for its tone, wear or
//! charring).

use crate::sim::{DIAMETER, Material, World};
use glam::Vec2;

/// How rough a meshed material's outline is (a share of the radius each outline point is
/// pushed out more or less by); None: not meshed.
pub fn roughness(m: Material) -> Option<f32> {
    use Material::*;
    match m {
        Stone => Some(0.6),
        Brick | Mortar => Some(0.05),
        Wood => Some(0.25),
        Ice => Some(0.25),
        Wall => Some(0.12),
        Iron | Steel | Copper | Tin | Bronze => Some(0.1),
        Glass => Some(0.0),
        Ceramic => Some(0.03),
        Coal => Some(0.4),
        _ => None,
    }
}

/// How far a break in a meshed material juts out in teeth (a share of `OUT`, at most about
/// this times 1.5), and whether its loose bits are pointed shards (else rubble chips): metal
/// tears, glass shatters, wood splinters.
fn teeth(m: Material) -> (f32, bool) {
    use Material::*;
    match m {
        Glass => (1.8, true),
        Ceramic => (1.6, true),
        Wood => (1.5, true),
        Iron | Steel | Copper | Tin | Bronze => (1.3, true),
        Ice => (1.0, true),
        Stone | Brick | Mortar => (0.7, false),
        Coal => (1.1, false),
        _ => (0.0, false),
    }
}

/// The value at the outer edge of the outline (inside it is 1).
const RIM: f32 = 0.5;
/// How far the outline stands out from the outermost particles' centres (diameters).
const OUT: f32 = 0.55;
/// Walls side by side closer than this are joined (diameters).
const WALL_JOIN: f32 = 1.15;
/// Joined particles further apart than this aren't drawn joined (a bond about to go).
const STRETCH: f32 = 1.6;
/// Below this roughness a material's outline notches are filled (a fresh face is flat).
const SMOOTH: f32 = 0.3;
/// Two outline particles this close across a notch close it (diameters; rows are 1.73 apart).
const NOTCH: f32 = 1.8;
/// How big the facets of a rough outline are (world units).
const FACET: f32 = 3.0;
/// A break's outline sits this much further in (of `OUT`), its teeth standing out of it.
const BREAK_IN: f32 = 0.6;
/// A loose bit with another of its kind this close (diameters) is in a heap (see `build`).
const CROWD: f32 = 1.3;
/// Neighbours kept per particle.
const MAX_ADJ: usize = 8;

/// One corner of a triangle: where, its value, and its particle.
#[derive(Clone, Copy)]
pub struct Corner {
    pub at: Vec2,
    pub value: f32,
    pub particle: u32,
}

/// An edge on the outside of a solid: its ends (and where, unwrapped), which way is out, and
/// whether a filled notch has covered it.
struct Outside {
    a: usize,
    b: usize,
    at_a: Vec2,
    at_b: Vec2,
    normal: Vec2,
    filled: bool,
}

pub struct SolidMesh {
    /// Per particle: drawn by the mesh (so not as a blob; loose bits in a heap are blobs).
    pub meshed: Vec<bool>,
    /// Triangles (three corners each), by material (`Material as usize`; mortar's are with
    /// brick's, see `Material::family`).
    pub tris: Vec<Vec<Corner>>,
}

impl SolidMesh {
    pub fn of(&self, m: Material) -> &[Corner] {
        &self.tris[m as usize]
    }
}

/// Neighbours touching this close are a crack that hasn't opened (diameters).
const CRACK_TOUCH: f32 = 1.15;

/// Below this damage both sides of a crack count as a clean break: drawn joined, with a line.
pub const CLEAN_CRACK: f32 = 0.55;

/// The unopened cracks in breakable solids: pairs of particles in pieces touching but not
/// bonded, and each particle's damage (the share of its touching neighbours it has lost its
/// bond to). A clean crack face has lost about 2 of 6; crumbled debris most of them.
pub fn cracks(world: &World) -> (Vec<(usize, usize)>, Vec<f32>) {
    let n = world.len();
    if world.neighbor_count.len() != n || world.neighbors.len() < n * crate::sim::MAX_NEIGHBORS || world.bodies.body_of.len() != n || world.bonds.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let in_piece = |i: usize| world.mat[i].is_bondable() && world.bodies.body_of[i] != u32::MAX;
    let mut bonded = std::collections::HashSet::new();
    for (a, b, _) in world.bond_loads() {
        bonded.insert((a.min(b), a.max(b)));
    }
    let touch2 = (CRACK_TOUCH * DIAMETER).powi(2);
    let mut out = Vec::new();
    let (mut touching, mut lost) = (vec![0u32; n], vec![0u32; n]);
    for i in 0..n {
        if !in_piece(i) {
            continue;
        }
        let list = &world.neighbors[i * crate::sim::MAX_NEIGHBORS..i * crate::sim::MAX_NEIGHBORS + world.neighbor_count[i] as usize];
        for &j in list {
            let j = j as usize;
            if j <= i || j >= n || !in_piece(j) || !world.mat[i].joins(world.mat[j]) {
                continue;
            }
            if world.pos[i].distance_squared(world.pos[j]) < touch2 {
                touching[i] += 1;
                touching[j] += 1;
                if !bonded.contains(&(i, j)) {
                    lost[i] += 1;
                    lost[j] += 1;
                    out.push((i, j));
                }
            }
        }
    }
    let damage = touching.iter().zip(&lost).map(|(&t, &l)| if t == 0 { 0.0 } else { l as f32 / t as f32 }).collect();
    (out, damage)
}

/// Build the mesh. `snow` marks ice drawn as snow (not meshed).
pub fn build(world: &World, snow: &[bool]) -> SolidMesh {
    let n = world.len();
    let sp = world.space();
    let mut tris: Vec<Vec<Corner>> = vec![Vec::new(); Material::ALL.len()];
    let meshable: Vec<bool> = (0..n).map(|i| roughness(world.mat[i]).is_some() && !(world.mat[i] == Material::Ice && snow.get(i).copied().unwrap_or(false))).collect();
    let mut meshed = meshable.clone();
    if !meshable.iter().any(|&b| b) {
        return SolidMesh { meshed, tris };
    }

    // Who is joined to whom.
    let mut adj = vec![u32::MAX; n * MAX_ADJ];
    let mut cnt = vec![0u8; n];
    let stretch2 = (STRETCH * DIAMETER).powi(2);
    let mut join = |a: usize, b: usize| {
        if a == b || a >= n || b >= n || !meshable[a] || !meshable[b] || !world.mat[a].joins(world.mat[b]) {
            return;
        }
        if sp.d(world.pos[b] - world.pos[a]).length_squared() > stretch2 {
            return;
        }
        if adj[a * MAX_ADJ..a * MAX_ADJ + cnt[a] as usize].contains(&(b as u32)) {
            return;
        }
        if (cnt[a] as usize) < MAX_ADJ && (cnt[b] as usize) < MAX_ADJ {
            adj[a * MAX_ADJ + cnt[a] as usize] = b as u32;
            cnt[a] += 1;
            adj[b * MAX_ADJ + cnt[b] as usize] = a as u32;
            cnt[b] += 1;
        }
    };
    for (a, b, _) in world.bond_loads() {
        join(a, b);
    }
    for (a, b, _) in world.metal_link_loads() {
        join(a, b);
    }
    // A crack that hasn't opened (its two sides still touching) is drawn solid across, with
    // one clean line along it on top (see `cracks`), not as a ragged gap.
    let (pairs, damage) = cracks(world);
    for (a, b) in pairs {
        // Crumbled debris keeps its gaps.
        if damage[a].max(damage[b]) < CLEAN_CRACK {
            join(a, b);
        }
    }
    // Walls side by side (a little hash grid of them).
    let walls: Vec<usize> = (0..n).filter(|&i| world.mat[i] == Material::Wall).collect();
    if !walls.is_empty() {
        let cell = WALL_JOIN * DIAMETER;
        let key = |p: Vec2| ((p.x / cell).floor() as i32, (p.y / cell).floor() as i32);
        let mut grid: std::collections::HashMap<(i32, i32), Vec<usize>> = std::collections::HashMap::new();
        for &i in &walls {
            grid.entry(key(world.pos[i])).or_default().push(i);
        }
        let r2 = cell * cell;
        for &i in &walls {
            let (cx, cy) = key(world.pos[i]);
            for dy in -1..=1 {
                for dx in -1..=1 {
                    if let Some(list) = grid.get(&(cx + dx, cy + dy)) {
                        for &j in list {
                            if j > i && (world.pos[j] - world.pos[i]).length_squared() < r2 {
                                join(i, j);
                            }
                        }
                    }
                }
            }
        }
    }
    let nb = |i: usize| &adj[i * MAX_ADJ..i * MAX_ADJ + cnt[i] as usize];

    // How far each particle's outline stands out: its material's roughness, by a noise over
    // where it sits in its piece (so neighbours stand out alike, in facets a few particles
    // across, that go wherever the piece goes), plus a little of its own tone.
    let out = |i: usize| {
        let r = roughness(world.mat[i]).unwrap_or(0.0);
        let rest = world.rest.get(i).copied().unwrap_or(world.pos[i]);
        let x = 0.75 * value_noise(rest / FACET) + 0.25 * world.tint[i];
        OUT * DIAMETER * (1.0 + r * (x * 2.0 - 1.0))
    };
    let corner = |at: Vec2, value: f32, i: usize| Corner { at, value, particle: i as u32 };
    // On a break (torn off something, see `World::snapped`).
    let torn = |i: usize| world.torn.contains(&world.ids[i]);
    let id = |i: usize| world.ids[i];

    let mut outside: Vec<Outside> = Vec::new();
    for i in 0..n {
        if !meshable[i] {
            continue;
        }
        let m = world.mat[i].family() as usize;
        let pi = world.pos[i];
        if cnt[i] == 0 {
            // Loose bits in a heap (touching others of their kind) are drawn soft and merged
            // into the heap, as before; only a bit on its own is a hard shard or chip.
            let crowd2 = (CROWD * DIAMETER).powi(2);
            let heaped = world.neighbor_count.len() == n
                && world.neighbors[i * crate::sim::MAX_NEIGHBORS..i * crate::sim::MAX_NEIGHBORS + world.neighbor_count[i] as usize]
                    .iter()
                    .any(|&j| (j as usize) < n && world.mat[j as usize].joins(world.mat[i]) && sp.d(world.pos[j as usize] - pi).length_squared() < crowd2);
            if heaped {
                meshed[i] = false;
                continue;
            }
            let turn = world.tint[i] * std::f32::consts::TAU;
            // A shard (metal, glass, wood, ice): three or four points of different lengths. A
            // chip of rubble (stone): five, more even. Turned by its tone.
            let (points, spread) = if teeth(world.mat[i]).1 {
                (if hash(id(i) as i32, 7) < 0.5 { 3 } else { 4 }, 1.0)
            } else {
                (5, 0.45)
            };
            let at: Vec<Vec2> = (0..points)
                .map(|k| {
                    let a = turn + (k as f32 + 0.35 * (hash(id(i) as i32, k) - 0.5)) * std::f32::consts::TAU / points as f32;
                    pi + Vec2::from_angle(a) * out(i) * (1.1 - 0.5 * spread + spread * hash(id(i) as i32, k + 11))
                })
                .collect();
            for k in 0..at.len() {
                tris[m].extend([corner(pi, 1.0, i), corner(at[k], RIM, i), corner(at[(k + 1) % at.len()], RIM, i)]);
            }
            continue;
        }
        for &j in nb(i) {
            let j = j as usize;
            if j < i {
                continue;
            }
            let pj = pi + sp.d(world.pos[j] - pi);
            // The particles joined to both: the triangles on this edge.
            let common: Vec<usize> = nb(i).iter().map(|&k| k as usize).filter(|&k| nb(j).contains(&(k as u32))).collect();
            for &k in &common {
                if k > j {
                    let pk = pi + sp.d(world.pos[k] - pi);
                    tris[m].extend([corner(pi, 1.0, i), corner(pj, 1.0, j), corner(pk, 1.0, k)]);
                }
            }
            if common.len() >= 2 {
                continue;
            }
            // An outside edge: pushed out away from its triangle (both ways if it has none).
            let along = pj - pi;
            let len = along.length();
            if len < 1e-4 {
                continue;
            }
            let normal = along.perp() / len;
            let sides: &[f32] = match common.first() {
                Some(&k) => {
                    let pk = pi + sp.d(world.pos[k] - pi);
                    if normal.dot(pk - pi) > 0.0 { &[-1.0] } else { &[1.0] }
                }
                None => &[1.0, -1.0],
            };
            for &s in sides {
                outside.push(Outside { a: i, b: j, at_a: pi, at_b: pj, normal: normal * s, filled: false });
            }
        }
    }

    // Smooth materials: the notches a face of particles packed in rows leaves (every other
    // row sits half a particle in) are filled, so a fresh face is flat. Stone and wood keep
    // theirs: they are rough.
    let mut by_vertex: std::collections::HashMap<usize, Vec<usize>> = std::collections::HashMap::new();
    for (e, o) in outside.iter().enumerate() {
        // (Not on a break: that stays jagged.)
        if roughness(world.mat[o.a]).unwrap_or(1.0) < SMOOTH && !torn(o.a) && !torn(o.b) {
            by_vertex.entry(o.a).or_default().push(e);
            by_vertex.entry(o.b).or_default().push(e);
        }
    }
    let notch2 = (NOTCH * DIAMETER).powi(2);
    let mut vertices: Vec<usize> = by_vertex.keys().copied().collect();
    vertices.sort_unstable();
    for v in vertices {
        let list = by_vertex[&v].clone();
        let pv = world.pos[v];
        for x in 0..list.len() {
            for y in x + 1..list.len() {
                let (e1, e2) = (list[x], list[y]);
                if outside[e1].filled || outside[e2].filled {
                    continue;
                }
                let other = |o: &Outside| if o.a == v { o.b } else { o.a };
                let (a, c) = (other(&outside[e1]), other(&outside[e2]));
                if a == c {
                    continue;
                }
                let (ra, rc) = (sp.d(world.pos[a] - pv), sp.d(world.pos[c] - pv));
                let mid = (ra + rc) * 0.5;
                if (rc - ra).length_squared() > notch2 || mid.dot(outside[e1].normal) <= 0.0 || mid.dot(outside[e2].normal) <= 0.0 {
                    continue;
                }
                let m = world.mat[v].family() as usize;
                let (pa, pc) = (pv + ra, pv + rc);
                tris[m].extend([corner(pv, 1.0, v), corner(pa, 1.0, a), corner(pc, 1.0, c)]);
                outside[e1].filled = true;
                outside[e2].filled = true;
                let normal = (pc - pa).perp().normalize_or_zero();
                let normal = if normal.dot(pa - pv) < 0.0 { -normal } else { normal };
                outside.push(Outside { a, b: c, at_a: pa, at_b: pc, normal, filled: false });
            }
        }
    }

    // The outline: each outside edge pushed out, and a small fan at each of its corners so it
    // closes round them. An edge on a break is pulled in a little and grows a tooth instead:
    // a sharp point of its own length and lean (fixed for that pair of particles).
    let on_break = |i: usize| if torn(i) { BREAK_IN } else { 1.0 };
    let mut edge_out = vec![false; n];
    for o in &outside {
        if o.filled {
            continue;
        }
        let m = world.mat[o.a].family() as usize;
        let (oa, ob) = (o.at_a + o.normal * out(o.a) * on_break(o.a), o.at_b + o.normal * out(o.b) * on_break(o.b));
        tris[m].extend([corner(o.at_a, 1.0, o.a), corner(o.at_b, 1.0, o.b), corner(ob, RIM, o.b)]);
        tris[m].extend([corner(o.at_a, 1.0, o.a), corner(ob, RIM, o.b), corner(oa, RIM, o.a)]);
        let jut = teeth(world.mat[o.a]).0;
        if jut > 0.0 && (torn(o.a) || torn(o.b)) {
            let (lo, hi) = (id(o.a).min(id(o.b)) as i32, id(o.a).max(id(o.b)) as i32);
            let (long, lean) = (hash(lo, hi), hash(hi, lo));
            let along = o.at_b - o.at_a;
            let tip = (oa + ob) * 0.5 + o.normal * (OUT * DIAMETER * jut * (0.25 + 1.25 * long)) + along * ((lean - 0.5) * 0.9);
            tris[m].extend([corner(oa, RIM, o.a), corner(ob, RIM, o.b), corner(tip, RIM, o.a)]);
        }
        edge_out[o.a] = true;
        edge_out[o.b] = true;
    }
    for i in 0..n {
        if !edge_out[i] {
            continue;
        }
        let m = world.mat[i].family() as usize;
        let (pi, r) = (world.pos[i], out(i) * on_break(i));
        const SEGS: usize = 8;
        for k in 0..SEGS {
            let a0 = Vec2::from_angle(k as f32 * std::f32::consts::TAU / SEGS as f32) * r;
            let a1 = Vec2::from_angle((k + 1) as f32 * std::f32::consts::TAU / SEGS as f32) * r;
            tris[m].extend([corner(pi, 1.0, i), corner(pi + a0, RIM, i), corner(pi + a1, RIM, i)]);
        }
    }
    SolidMesh { meshed, tris }
}

/// A fixed random number in 0..1 for a pair of integers.
fn hash(x: i32, y: i32) -> f32 {
    let mut h = (x as u32).wrapping_mul(0x8da6_b343) ^ (y as u32).wrapping_mul(0xd816_3841);
    h ^= h >> 13;
    h = h.wrapping_mul(0x85eb_ca6b);
    h ^= h >> 16;
    (h & 0xffff) as f32 / 65535.0
}

/// Smooth value noise in 0..1 over the plane, a cell per unit.
fn value_noise(p: Vec2) -> f32 {
    let (fx, fy) = (p.x.floor(), p.y.floor());
    let (x, y) = (fx as i32, fy as i32);
    let (tx, ty) = (p.x - fx, p.y - fy);
    let (sx, sy) = (tx * tx * (3.0 - 2.0 * tx), ty * ty * (3.0 - 2.0 * ty));
    let top = hash(x, y) + (hash(x + 1, y) - hash(x, y)) * sx;
    let bottom = hash(x, y + 1) + (hash(x + 1, y + 1) - hash(x, y + 1)) * sx;
    top + (bottom - top) * sy
}
