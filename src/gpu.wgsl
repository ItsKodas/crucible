// Crucible's GPU engine: every particle in parallel. Liquids hold their density (position-based
// fluids), and everything else is pushed apart where it overlaps, with friction (Jacobi: each
// particle sums every push on it and takes the average, so all can run at once). World units
// are particle widths; y is down.

struct Params {
    n: u32,
    gw: u32,
    gh: u32,
    cap: u32,
    world: vec2f,
    dt: f32,
    h: f32,
    gravity: vec2f,
    radial: f32,
    rho0: f32,
    eps: f32,
    vmax: f32,
    poly6_k: f32,
    spiky_k: f32,
    tension_k: f32,
    tension_r6: f32,
    tension_scale: f32,
    friction_scale: f32,
    nlinks: u32,
    // How fast pushing an overlap apart may launch a solid, and a liquid (past how fast they
    // were already going that way).
    sep_solid: f32,
    sep_liquid: f32,
    // Settling: substeps a grain must stay slow and held up before it settles, and how hard
    // (a share of gravity's pull) it must be held up to count.
    settle_after: f32,
    support: f32,
    // Metal's links come grouped so no two in a group share a particle (`colors` groups,
    // starting at `color_start`), and are solved this many rounds a substep.
    colors: u32,
    link_passes: u32,
    // Rigid pieces (stone), each a run of `members` (`ranges`), moved as one.
    nbodies: u32,
    // A rigid piece only strains (and can crack) while hitting something faster than this.
    crack_speed: f32,
    // Loose grains (sand, rubble): how fast pushing them apart may launch them, and how much
    // of the speed they hit with they may bounce back with (they soak up a fall, not spring).
    sep_grain: f32,
    grain_bounce: f32,
    // The wave paddle's face (the left wall) at the frame's start and end, and the substeps
    // it moves across (0 and 0: no paddle).
    wave_from: f32,
    wave_to: f32,
    subs: u32,
    // How fast a springy solid's (rubber's) own links may launch it, past how fast it was
    // already going that way (its bounce).
    sep_spring: f32,
    // Metal's pieces: their runs in `ranges`, after the rigid pieces', start here.
    metal_from: u32,
    // The world's edges: 0 walls, 1 none (what leaves is gone), 2 loop (leave one side, come
    // back on the other).
    edges: u32,
    _e0: u32,
    _e1: u32,
    _e2: u32,
};

// One material: how it moves. kind: 0 off, 1 liquid, 2 solid grains, 3 fixed.
struct Mat {
    inv_mass: f32,
    gravity_scale: f32,
    mu_s: f32,
    mu_k: f32,
    kind: u32,
    visc: f32,
    tension: f32,
    // Linked solids (metal): how hard a link pulls back, and how far it stretches before it
    // gives (takes on its new length).
    link_k: f32,
    give: f32,
    // Grains slower than this (units/s), resting on others, settle: they stay put.
    sleep: f32,
    // Putty (melted rubber): the share of a link's stretch or squash it gives way to a substep.
    creep: f32,
    // Springy links (rubber): solved only in this many of the link rounds each substep (0: all
    // of them), so a squash isn't all put right at once, and springs back over a few substeps.
    spring_rounds: f32,
    // Superfluid helium: how hard (units/s^2) its film creeps along the solids it touches, away
    // from where it is deep (up its cup's walls, over the rim and down the outside), and the
    // fastest that film runs (units/s). 0: an ordinary liquid.
    cling: f32,
    film_speed: f32,
    _m0: f32,
    _m1: f32,
};

// One entry of a metal bit's cluster: a bit it is tied to, where that bit's own entry for this
// one is, and where the bit sits in this cluster's own frame.

// A link between two particles, at rest `rest` apart, pulling back with `k` (below zero: a
// rope's or cloth's, which only pulls; slack, it doesn't push).
struct Link {
    a: u32,
    b: u32,
    rest: f32,
    k: f32,
};

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read_write> pos: array<vec2f>;
@group(0) @binding(2) var<storage, read_write> vel: array<vec2f>;
@group(0) @binding(3) var<storage, read_write> pred: array<vec2f>;
@group(0) @binding(4) var<storage, read_write> lam: array<f32>;
@group(0) @binding(5) var<storage, read_write> delta: array<vec2f>;
@group(0) @binding(6) var<storage, read_write> cnt: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read_write> items: array<u32>;
@group(0) @binding(8) var<storage, read> mat: array<u32>;
@group(0) @binding(9) var<storage, read> mats: array<Mat>;
@group(0) @binding(10) var<storage, read_write> links: array<Link>;
// How far everything outside its piece (contacts, the floor, water) pushed each particle of a
// rigid piece this frame, summed: the CPU's stress solve works out the cracks from it.
@group(0) @binding(11) var<storage, read_write> push: array<vec2f>;
// Where each group of links starts in `links` (see `colors`).
@group(0) @binding(12) var<storage, read> color_start: array<u32>;
// How many substeps each grain has stayed slow and held up (see `finish`).
@group(0) @binding(13) var<storage, read_write> still: array<u32>;
@group(0) @binding(14) var<storage, read> members: array<u32>;
@group(0) @binding(15) var<storage, read> ranges: array<vec2u>;
// Where each particle of a rigid piece sits in its piece's rest shape.
@group(0) @binding(16) var<storage, read_write> rest: array<vec2f>;
// Each liquid particle's viscosity (per substep): lava's thickens as it cools.
@group(0) @binding(17) var<storage, read> pvisc: array<f32>;
// Metal's clusters (see `fit_cluster`): where each metal bit's entries start in `ment` (its
// cluster: the metal it is tied to), the entries, and each cluster's fit this round.
@group(0) @binding(18) var<storage, read> moff: array<u32>;
@group(0) @binding(19) var<storage, read> ment: array<u32>;
@group(0) @binding(20) var<storage, read_write> mfit: array<vec4f>;
// What each particle's contacts did this frame (summed over the main contact passes, cleared
// as the frame starts): x the work of sliding against friction, z the work of being squashed
// (overlap times how fast it closed), each times its mass. The CPU turns them into heat (see
// pressure.rs). (y and w unused.)
@group(0) @binding(21) var<storage, read_write> work: array<vec4f>;

const DIAMETER: f32 = 1.0;
const RADIUS: f32 = 0.5;

// The rigid piece particle `i` is in (its index + 1), or 0 if none: packed above the material.
fn body(i: u32) -> u32 {
    return mat[i] >> 8u;
}

// In a looped world: the shortest way from one point to another (round the join or not), and
// a point brought back inside the world.
fn wrapd(d: vec2f) -> vec2f {
    if (P.edges != 2u) {
        return d;
    }
    return d - P.world * round(d / P.world);
}

fn wrap_pos(p: vec2f) -> vec2f {
    if (P.edges != 2u) {
        return p;
    }
    return p - P.world * floor(p / P.world);
}

// The grid cell `dx`, `dy` from cell `c` (round the join in a looped world), or -1 past the
// world's edge.
fn near_cell(c: vec2i, dx: i32, dy: i32) -> i32 {
    var n = c + vec2i(dx, dy);
    let g = vec2i(i32(P.gw), i32(P.gh));
    if (P.edges == 2u) {
        n = (n % g + g) % g;
    } else if (n.x < 0 || n.y < 0 || n.x >= g.x || n.y >= g.y) {
        return -1;
    }
    return n.y * g.x + n.x;
}

fn cell_of(p: vec2f) -> vec2i {
    // (Looped, the cells fit the world exactly, each at least `h` across, so the cells either
    // side of the join are each other's neighbours.)
    if (P.edges == 2u) {
        let c = vec2i(floor(wrap_pos(p) / (P.world / vec2f(f32(P.gw), f32(P.gh)))));
        return clamp(c, vec2i(0, 0), vec2i(i32(P.gw) - 1, i32(P.gh) - 1));
    }
    let c = vec2i(floor(p / P.h));
    return clamp(c, vec2i(0, 0), vec2i(i32(P.gw) - 1, i32(P.gh) - 1));
}

// The left wall: where the wave paddle is this substep (the count of substeps done is kept
// just past the grid's cell counts; `commit` adds one), or the world's edge.
fn wall() -> f32 {
    if (P.wave_from <= 0.0 && P.wave_to <= 0.0) {
        return 0.0;
    }
    let k = f32(atomicLoad(&cnt[P.gw * P.gh]));
    return mix(P.wave_from, P.wave_to, min((k + 1.0) / f32(max(P.subs, 1u)), 1.0));
}

fn keep_in(p: vec2f) -> vec2f {
    // (No edge, nothing holds it in; looped, it is brought round once a substep, in `finish`.)
    if (P.edges != 0u) {
        return p;
    }
    return clamp(p, vec2f(RADIUS + wall(), RADIUS), P.world - vec2f(RADIUS, RADIUS));
}

fn poly6(r2: f32) -> f32 {
    let h2 = P.h * P.h;
    if (r2 >= h2) {
        return 0.0;
    }
    let x = h2 - r2;
    return P.poly6_k * x * x * x;
}

fn spiky(r: f32) -> f32 {
    if (r >= P.h) {
        return 0.0;
    }
    let x = P.h - r;
    return -P.spiky_k * x * x;
}

// A liquid's weight in the density solve and against solids (a gas counts as water).
fn liquid_w(m: Mat) -> f32 {
    if (m.kind == 3u) {
        return 0.0;
    }
    return m.inv_mass;
}

fn gravity_at(p: vec2f) -> vec2f {
    if (P.radial > 0.5) {
        let to = P.world * 0.5 - p;
        let d = length(to);
        if (d < 1e-4) {
            return vec2f(0.0, 0.0);
        }
        return to / d * length(P.gravity) * min(d / 4.0, 1.0);
    }
    return P.gravity;
}

@compute @workgroup_size(256)
fn clear(@builtin(global_invocation_id) id: vec3u) {
    let c = id.x;
    if (c >= P.gw * P.gh) {
        return;
    }
    atomicStore(&cnt[c], 0u);
}

@compute @workgroup_size(256)
fn predict(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if (i >= P.n) {
        return;
    }
    let m = mats[mat[i] & 255u];
    if (m.kind == 3u || m.kind == 0u) {
        vel[i] = vec2f(0.0, 0.0);
        pred[i] = pos[i];
        return;
    }
    var v = vel[i] + gravity_at(pos[i]) * (m.gravity_scale * P.dt);
    let s = length(v);
    if (s > P.vmax) {
        v *= P.vmax / s;
    }
    vel[i] = v;
    pred[i] = keep_in(pos[i] + v * P.dt);
}

@compute @workgroup_size(256)
fn bin(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if (i >= P.n) {
        return;
    }
    let c = cell_of(pred[i]);
    let ci = u32(c.y) * P.gw + u32(c.x);
    let slot = atomicAdd(&cnt[ci], 1u);
    if (slot < P.cap) {
        items[ci * P.cap + slot] = i;
    }
}

@compute @workgroup_size(256)
fn lambda(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if (i >= P.n) {
        return;
    }
    let mi = mats[mat[i] & 255u];
    if (mi.kind != 1u) {
        lam[i] = 0.0;
        return;
    }
    let p = pred[i];
    let c = cell_of(p);
    let h2 = P.h * P.h;
    var rho = poly6(0.0);
    var grad_i = vec2f(0.0, 0.0);
    var sum_g2 = 0.0;
    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            let cn = near_cell(c, dx, dy);
            if (cn < 0) {
                continue;
            }
            let ci = u32(cn);
            let count = min(atomicLoad(&cnt[ci]), P.cap);
            for (var k = 0u; k < count; k++) {
                let j = items[ci * P.cap + k];
                if (j == i) {
                    continue;
                }
                let mj = mats[mat[j] & 255u];
                if (mj.kind == 0u) {
                    continue;
                }
                let d = wrapd(p - pred[j]);
                let r2 = dot(d, d);
                if (r2 < h2) {
                    rho += poly6(r2);
                    let r = sqrt(r2);
                    if (r > 1e-5) {
                        let g = d / r * (spiky(r) / P.rho0);
                        grad_i += g;
                        sum_g2 += liquid_w(mj) * dot(g, g);
                    }
                }
            }
        }
    }
    // Only pushes: a free surface doesn't clump.
    let C = max(rho / P.rho0 - 1.0, 0.0);
    sum_g2 += liquid_w(mi) * dot(grad_i, grad_i);
    lam[i] = -C / (sum_g2 + P.eps);
}

// The liquid's pressure, on liquid and on what is in it (into `delta`).
@compute @workgroup_size(256)
fn solve(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if (i >= P.n) {
        return;
    }
    delta[i] = vec2f(0.0, 0.0);
    let mi = mats[mat[i] & 255u];
    if (mi.kind == 3u || mi.kind == 0u) {
        return;
    }
    let p = pred[i];
    let c = cell_of(p);
    let h2 = P.h * P.h;
    let li = lam[i];
    let i_liquid = mi.kind == 1u;
    var dp = vec2f(0.0, 0.0);
    var any_liquid = i_liquid;
    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            let cn = near_cell(c, dx, dy);
            if (cn < 0) {
                continue;
            }
            let ci = u32(cn);
            let count = min(atomicLoad(&cnt[ci]), P.cap);
            for (var k = 0u; k < count; k++) {
                let j = items[ci * P.cap + k];
                if (j == i) {
                    continue;
                }
                let mj = mats[mat[j] & 255u];
                // (A solid feels only the liquid around it.)
                if (mj.kind == 0u || (!i_liquid && mj.kind != 1u)) {
                    continue;
                }
                let d = wrapd(p - pred[j]);
                let r2 = dot(d, d);
                if (r2 >= h2 || r2 < 1e-12) {
                    continue;
                }
                let r = sqrt(r2);
                dp += d / r * ((li + lam[j]) * spiky(r));
                any_liquid = true;
            }
        }
    }
    if (any_liquid) {
        var dl = dp * (liquid_w(mi) / P.rho0);
        let l = length(dl);
        if (l > 0.5) {
            dl *= 0.5 / l;
        }
        delta[i] = dl;
    }
}

const TOUCH_OMEGA: f32 = 2.0;
/// How close water and loose grains may come (a share of a width; see `touch`).
const POROUS_CONTACT: f32 = 0.8;
/// Water pressed by sand is lifted this share of its push straight up, so sand settling into
/// water pushes the water up out of its way (rather than trapping it under, or in, the sand).
const SAND_LIFT: f32 = 0.6;
/// How much of their friction grains keep under water.
const WET_FRICTION: f32 = 0.4;

// Overlaps pushed apart (except liquid against liquid: its density does that), with friction
// between solids; each particle's pushes averaged (into `delta`).
@compute @workgroup_size(256)
fn touch(@builtin(global_invocation_id) id: vec3u) {
    touch_at(id.x, false);
}



// The extra contact passes (see `CONTACT_PASSES`): solids only, liquids left as they are.
@compute @workgroup_size(256)
fn touch_solids(@builtin(global_invocation_id) id: vec3u) {
    touch_at(id.x, true);
}

fn touch_at(i: u32, solids_only: bool) {
    if (i >= P.n) {
        return;
    }
    delta[i] = vec2f(0.0, 0.0);
    let mi = mats[mat[i] & 255u];
    if (mi.kind == 3u || mi.kind == 0u || (solids_only && mi.kind == 1u)) {
        return;
    }
    let p = pred[i];
    let moved_i = p - pos[i];
    let c = cell_of(p);
    let i_liquid = mi.kind == 1u;
    var dp = vec2f(0.0, 0.0);
    var touches = 0.0;
    var wet = false;
    var slid = 0.0;
    var squashed = 0.0;
    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            let cn = near_cell(c, dx, dy);
            if (cn < 0) {
                continue;
            }
            let ci = u32(cn);
            let count = min(atomicLoad(&cnt[ci]), P.cap);
            for (var k = 0u; k < count; k++) {
                let j = items[ci * P.cap + k];
                if (j == i) {
                    continue;
                }
                let mj = mats[mat[j] & 255u];
                let j_liquid = mj.kind == 1u;
                // (Bits of one rigid piece don't push each other: the piece holds its shape.)
                if (mj.kind == 0u || (i_liquid && j_liquid) || (body(i) != 0u && body(i) == body(j))) {
                    continue;
                }
                let d = wrapd(p - pred[j]);
                let r2 = dot(d, d);
                if (j_liquid && r2 < 2.25 * DIAMETER * DIAMETER) {
                    wet = true;
                }
                // (Water and loose grains touch closer than a width: sand isn't watertight, and
                // water seeps up through the gaps between its grains rather than being trapped
                // under a layer of it. Stone and steel stay watertight.)
                let loose_j = mj.kind == 2u && body(j) == 0u && mj.link_k == 0.0;
                let loose_i = mi.kind == 2u && body(i) == 0u && mi.link_k == 0.0;
                let porous = (i_liquid && loose_j) || (j_liquid && loose_i);
                let reach = select(DIAMETER, POROUS_CONTACT, porous);
                if (r2 >= reach * reach || r2 < 1e-12) {
                    continue;
                }
                let r = sqrt(r2);
                let n = d / r;
                var wi = mi.inv_mass;
                var wj = mj.inv_mass;
                if (i_liquid || j_liquid) {
                    wi = liquid_w(mi);
                    wj = liquid_w(mj);
                }
                if (mj.kind == 3u) {
                    wj = 0.0;
                }
                let share = wi / max(wi + wj, 1e-9);
                let pen = reach - r;
                var push = n * (pen * share);
                // (How fast this pair closed this substep: being squashed, not just resting.)
                let closing = max(-dot(moved_i - (pred[j] - pos[j]), n), 0.0);
                squashed += pen * closing;
                // (Water pressed by sand is also lifted, so it rises out of the sand's way.)
                if (porous && i_liquid) {
                    let g = gravity_at(p);
                    let gl = length(g);
                    if (gl > 1e-6) {
                        push += -g / gl * (pen * share * SAND_LIFT);
                    }
                }
                // Friction: the pair's sideways slip this substep, held while it is small
                // against how hard they press, else slowed.
                if (!i_liquid && !j_liquid) {
                    let slip = moved_i - (pred[j] - pos[j]);
                    let side = slip - n * dot(slip, n);
                    let s = length(side);
                    // (Underwater grains slide far more easily: the water's pressure in the gaps
                    // between them holds them a little apart, rather than squeezing them into
                    // lumps that hold their shape. `lam` marks a solid wet.)
                    let wet = select(1.0, WET_FRICTION, lam[i] > 0.5 || (mj.kind != 1u && lam[j] > 0.5));
                    let mu_s = min(mi.mu_s, mj.mu_s) * P.friction_scale * wet;
                    let mu_k = min(mi.mu_k, mj.mu_k) * P.friction_scale * wet;
                    if (s > 1e-9) {
                        if (s <= mu_s * pen) {
                            push -= side * share;
                        } else {
                            push -= side * (min(mu_k * pen / s, 1.0) * share);
                            // (Sliding against friction: pressed together, times how far.)
                            slid += mu_k * pen * s;
                        }
                    }
                }
                dp += push;
                touches += 1.0;
            }
        }
    }
    // Averaged over everything it touches, then overrelaxed (a plain average is too timid: a
    // heap's weight squashed the grains at its bottom into each other).
    if (touches > 0.0) {
        delta[i] = dp * min(TOUCH_OMEGA / touches, 1.0);
    }
    if (!solids_only && (slid > 0.0 || squashed > 0.0)) {
        let mass = 1.0 / max(mi.inv_mass, 1e-6);
        work[i] += vec4f(slid * mass, 0.0, squashed * mass, 0.0);
    }
    // (Whether it touches liquid, for settling: `lam` is the liquid's own, unused for a solid
    // until the next pass sets it back to zero.)
    if (!i_liquid) {
        lam[i] = select(0.0, 1.0, wet);
    }
}

@compute @workgroup_size(256)
fn apply(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if (i >= P.n) {
        return;
    }
    let m = mats[mat[i] & 255u];
    if (m.kind == 3u || m.kind == 0u) {
        return;
    }
    let p = pred[i] + delta[i];
    var q = keep_in(p);
    // The world's walls grip grains: pressed against one, they don't slide along it.
    if (m.kind == 2u && any(q != p)) {
        let grip = min(m.mu_s * P.friction_scale * 2.0, 1.0);
        if (q.y != p.y) {
            q.x = mix(q.x, pos[i].x, grip);
        }
        if (q.x != p.x) {
            q.y = mix(q.y, pos[i].y, grip);
        }
    }
    pred[i] = q;
}

@compute @workgroup_size(256)
fn finish(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if (i >= P.n) {
        return;
    }
    let m = mats[mat[i] & 255u];
    if (m.kind == 3u || m.kind == 0u) {
        return;
    }
    // The velocity is how far it moved, except that the solver's pushes may add at most a
    // little speed in the direction they pushed (past what it already had that way): pushing a
    // deep overlap apart moves things, but doesn't launch them.
    let before = vel[i];
    var v = (pred[i] - pos[i]) / P.dt;
    let push = v - before;
    let pl = length(push);
    if (pl > 1e-6) {
        let d = push / pl;
        var extra = P.sep_solid;
        var bounce = 0.0;
        if (m.kind == 1u) {
            extra = P.sep_liquid;
        } else if (m.spring_rounds > 0.0) {
            extra = P.sep_spring;
        } else if (m.link_k == 0.0 && body(i) == 0u) {
            extra = P.sep_grain;
            bounce = P.grain_bounce * max(-dot(before, d), 0.0);
        }
        let allowed = max(dot(before, d), 0.0) + extra + bounce;
        let along = dot(v, d);
        if (along > allowed) {
            v -= d * (along - allowed);
        }
    }
    let s = length(v);
    if (s > P.vmax) {
        v *= P.vmax / s;
    }
    // Settling (as on the CPU): a grain held up against gravity (the solver pushed it back
    // up by a good share of gravity's pull this substep) and barely moving, for long enough
    // that anything starting to topple has got going, stays put; so the solver's tiny
    // corrections can't add up into a pile creeping flat. Linked solids (metal) don't.
    // (Grains touching water never settle: underwater sand has to keep sinking and slumping,
    // pushing the water out, and the water holding it up isn't a floor.)
    // (Metal too: bent metal holds stresses its links can't all meet, and the passes'
    // tug-of-war over them, with friction, walked it slowly across the floor at rest.)
    if (m.kind == 2u && m.sleep > 0.0 && body(i) == 0u && lam[i] == 0.0 && moff[i + 1u] == moff[i]) {
        let g = gravity_at(pos[i]) * m.gravity_scale;
        let gl = length(g);
        let free = pos[i] + before * P.dt;
        let held = gl > 1e-6 && dot(pred[i] - free, -g / gl) >= P.support * gl * P.dt * P.dt;
        if ((held || gl <= 1e-6) && length(v) < m.sleep) {
            still[i] = still[i] + 1u;
        } else {
            still[i] = 0u;
        }
        if (f32(still[i]) >= P.settle_after) {
            vel[i] = vec2f(0.0, 0.0);
            pred[i] = pos[i];
            return;
        }
    }
    vel[i] = v;
    pos[i] = wrap_pos(pred[i]);
    pred[i] = pos[i];
}

// Liquids: XSPH viscosity (velocity eased towards the neighbours') and surface tension as
// cohesion (Akinci et al. 2013), into `delta` as the new velocity.
@compute @workgroup_size(256)
fn viscosity(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if (i >= P.n) {
        return;
    }
    let vi = vel[i];
    delta[i] = vi;
    let mi_id = mat[i] & 255u;
    let mi = mats[mi_id];
    if (mi.kind != 1u) {
        return;
    }
    let p = pos[i];
    let c = cell_of(p);
    let h2 = P.h * P.h;
    var sum = vec2f(0.0, 0.0);
    var wsum = 0.0;
    var pull = vec2f(0.0, 0.0);
    // (Superfluid: which way the solids it touches are, and which way its own kind is deep.)
    var wall = vec2f(0.0, 0.0);
    var wall_w = 0.0;
    var deep = vec2f(0.0, 0.0);
    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            let cn = near_cell(c, dx, dy);
            if (cn < 0) {
                continue;
            }
            let ci = u32(cn);
            let count = min(atomicLoad(&cnt[ci]), P.cap);
            for (var k = 0u; k < count; k++) {
                let j = items[ci * P.cap + k];
                if (j == i) {
                    continue;
                }
                if ((mat[j] & 255u) != mi_id) {
                    if (mi.cling > 0.0 && mats[mat[j] & 255u].kind >= 2u) {
                        let d = wrapd(pos[j] - p);
                        let r2 = dot(d, d);
                        if (r2 < h2 && r2 > 1e-8) {
                            let ww = 1.0 - sqrt(r2) / P.h;
                            wall += d / sqrt(r2) * ww;
                            wall_w += ww;
                        }
                    }
                    continue;
                }
                let d = wrapd(pos[j] - p);
                let r2 = dot(d, d);
                if (r2 >= h2) {
                    continue;
                }
                let l = sqrt(r2);
                let w = 1.0 - l / P.h;
                sum += (vel[j] - vi) * w;
                wsum += w;
                deep += d * w;
                if (l > 1e-6) {
                    let a = (P.h - l) * (P.h - l) * (P.h - l);
                    let b = l * l * l;
                    var kk = a * b;
                    if (2.0 * l <= P.h) {
                        kk = 2.0 * a * b - P.tension_r6;
                    }
                    pull += d / l * (kk * P.tension_k);
                }
            }
        }
    }
    var v = vi;
    if (wsum > 0.0) {
        v += sum * (pvisc[i] / wsum);
    }
    v += pull * (mi.tension * P.tension_scale);
    // Superfluid helium touching a solid creeps along it, away from where it is deep: held to
    // the wall, it runs up out of the pool, over the rim and down the outside (never faster
    // than its film runs). Away from any solid it is just a liquid with no viscosity.
    // (Only where the solid is clearly to one side: in a crack, with solid all round, which
    // way is "along" is noise, and pushing that way shook it loose and flung it.)
    if (mi.cling > 0.0 && wall_w > 0.0 && length(wall) > 0.4 * wall_w) {
        let n = normalize(wall);
        var along = -deep - n * dot(-deep, n);
        let sliding = v - n * dot(v, n);
        if (dot(along, along) > 1e-6 && length(sliding) < mi.film_speed) {
            v += normalize(along) * (mi.cling * P.dt);
        }
        // (Held to the wall, against what pulls it off: as strong as gravity.)
        v += n * (length(gravity_at(p)) * P.dt);
    }
    delta[i] = v;
}

@compute @workgroup_size(256)
fn commit(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if (i == 0u) {
        atomicAdd(&cnt[P.gw * P.gh], 1u);
    }
    if (i >= P.n) {
        return;
    }
    vel[i] = delta[i];
}

// --- Rigid pieces (stone) ---

var<workgroup> sums: array<vec4f, 256>;

// Adds up `sums` across the group (into sums[0]).
fn total(t: u32) {
    workgroupBarrier();
    for (var half = 128u; half > 0u; half >>= 1u) {
        if (t < half) {
            sums[t] += sums[t + half];
        }
        workgroupBarrier();
    }
}

// One rigid piece per group of threads: its centre and turn now (fitting its rest shape to
// where its bits have been pushed), and every bit put back into that shape. `record`: also
// add up how far the outside pushed each bit this substep (once a substep, after the first
// contact pass, as the CPU's one pass does).
fn fit_shape(b: u32, t: u32, record: bool) {
    let r = ranges[b];
    let count = f32(r.y - r.x);
    // (Measured from its first bit: a piece across a looped world's join stays whole.)
    let anchor = pred[members[r.x]];
    var s = vec4f(0.0, 0.0, 0.0, 0.0);
    for (var k = r.x + t; k < r.y; k += 256u) {
        let i = members[k];
        s += vec4f(wrapd(pred[i] - anchor), rest[i]);
    }
    sums[t] = s;
    total(t);
    let c = anchor + sums[0].xy / count;
    let rc = sums[0].zw / count;
    workgroupBarrier();
    s = vec4f(0.0, 0.0, 0.0, 0.0);
    for (var k = r.x + t; k < r.y; k += 256u) {
        let i = members[k];
        let p = wrapd(pred[i] - c);
        let q = rest[i] - rc;
        s += vec4f(p.x * q.x, p.x * q.y, p.y * q.x, p.y * q.y);
    }
    sums[t] = s;
    total(t);
    let a = sums[0];
    let angle = atan2(a.z - a.y, a.x + a.w);
    let cs = cos(angle);
    let sn = sin(angle);
    for (var k = r.x + t; k < r.y; k += 256u) {
        let i = members[k];
        if (record) {
            // (Where it would be with nothing in the way: where it was, at its speed.)
            push[i] += pred[i] - (pos[i] + vel[i] * P.dt);
        }
        let q = rest[i] - rc;
        let goal = c + vec2f(cs * q.x - sn * q.y, sn * q.x + cs * q.y);
        pred[i] += wrapd(goal - pred[i]);
    }
}

@compute @workgroup_size(256)
fn shapes(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
    fit_shape(wg.x, t, false);
}

@compute @workgroup_size(256)
fn shapes_record(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
    fit_shape(wg.x, t, true);
}

// After a substep, each rigid piece's bits share one motion: the piece's average velocity
// and its spin (which takes out the jitter fitting its shape leaves, and the bounce pushing it
// out of what it hit would give each bit on its own).
@compute @workgroup_size(256)
fn rigid_vel(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
    let r = ranges[wg.x];
    let count = f32(r.y - r.x);
    let anchor = pos[members[r.x]];
    var s = vec4f(0.0, 0.0, 0.0, 0.0);
    for (var k = r.x + t; k < r.y; k += 256u) {
        let i = members[k];
        s += vec4f(wrapd(pos[i] - anchor), vel[i]);
    }
    sums[t] = s;
    total(t);
    let c = anchor + sums[0].xy / count;
    let v = sums[0].zw / count;
    workgroupBarrier();
    s = vec4f(0.0, 0.0, 0.0, 0.0);
    for (var k = r.x + t; k < r.y; k += 256u) {
        let i = members[k];
        let q = wrapd(pos[i] - c);
        let u = vel[i] - v;
        s += vec4f(q.x * u.y - q.y * u.x, dot(q, q), 0.0, 0.0);
    }
    sums[t] = s;
    total(t);
    let spin = sums[0].x / max(sums[0].y, 1e-6);
    for (var k = r.x + t; k < r.y; k += 256u) {
        let i = members[k];
        let q = wrapd(pos[i] - c);
        vel[i] = v + vec2f(-q.y, q.x) * spin;
    }
}

// --- Links (string, fabric, rubber) ---

const LINK_THREADS: u32 = 1024u;

// All of a substep's link work in one go, by one group of threads that wait for each other
// between steps (no handing back to the CPU between them). First each link strained past its
// give takes on (most of) its new length: the metal bends and stays bent. Then, round after
// round, the links are pulled back to length group by group: links in a group share no
// particle, so each is solved whole at once, and each group sees the last's corrections (as
// the CPU solves them, one after another: stiff, as metal is).
// Pieces bigger than this (particles) don't move when a link tied to them pulls: they hold
// it like a wall (they are far heavier than any rope or rubber).
const PIECE_MOVE_MAX: u32 = 256u;

// A link's ends: how much of a correction each takes (its share by mass; an end in a piece
// carries the whole piece's mass and moves the whole piece, so a rope can hold a weight up).
fn end_weight(i: u32) -> f32 {
    let m = mats[mat[i] & 255u];
    if (m.kind == 3u) {
        return 0.0;
    }
    let b = body(i);
    if (b == 0u) {
        return m.inv_mass;
    }
    let r = ranges[b - 1u];
    // (A big piece, a floor say, holds like a wall: moving every bit of it, link by link,
    // round after round, stalled the whole GPU.)
    if (r.y - r.x > PIECE_MOVE_MAX) {
        return 0.0;
    }
    return m.inv_mass / f32(r.y - r.x);
}

fn move_end(i: u32, by: vec2f) {
    let b = body(i);
    if (b == 0u) {
        pred[i] += by;
        return;
    }
    let r = ranges[b - 1u];
    if (r.y - r.x > PIECE_MOVE_MAX) {
        return;
    }
    for (var k = r.x; k < r.y; k++) {
        pred[members[k]] += by;
    }
}

// Putty gives way to where it is held, once a substep (never shorter than particles touch).
fn creep_links(t: u32) {
    for (var k = t; k < P.nlinks; k += LINK_THREADS) {
        let l = links[k];
        if (l.rest <= 0.0) {
            continue;
        }
        let c = max(mats[mat[l.a] & 255u].creep, mats[mat[l.b] & 255u].creep);
        if (c > 0.0) {
            let len = length(wrapd(pred[l.b] - pred[l.a]));
            links[k].rest = max(l.rest + (len - l.rest) * c, 0.9 * DIAMETER);
        }
    }
}

@compute @workgroup_size(1024)
fn links_all(@builtin(local_invocation_index) t: u32) {
    creep_links(t);
    storageBarrier();
    workgroupBarrier();
    for (var round = 0u; round < P.link_passes; round++) {
        for (var cc = 0u; cc < P.colors; cc++) {
            // (Groups in turn, back to front every other pass: always the same way round, the
            // order's own lean added up where the links can't all be met, as in bent metal,
            // and dragged it steadily sideways.)
            let c = select(cc, P.colors - 1u - cc, (round & 1u) == 1u);
            for (var k = color_start[c] + t; k < color_start[c + 1u]; k += LINK_THREADS) {
                let l = links[k];
                // (Links inside a metal piece: its shape holds it.)
                if (l.rest <= 0.0 || (body(l.a) != 0u && body(l.a) == body(l.b))) {
                    continue;
                }
                let rounds = max(mats[mat[l.a] & 255u].spring_rounds, mats[mat[l.b] & 255u].spring_rounds);
                if (rounds > 0.0 && f32(round) >= rounds) {
                    continue;
                }
                let wa = end_weight(l.a);
                let wb = end_weight(l.b);
                if (wa + wb <= 0.0) {
                    continue;
                }
                let d = wrapd(pred[l.b] - pred[l.a]);
                let len = length(d);
                if (len < 1e-6 || (l.k < 0.0 && len <= l.rest)) {
                    continue;
                }
                let fix = d * ((len - l.rest) / len * abs(l.k) / (wa + wb));
                move_end(l.a, fix * wa);
                move_end(l.b, -fix * wb);
            }
            storageBarrier();
            workgroupBarrier();
        }
    }
}

// --- Metal ---
//
// Metal keeps a rest shape (`rest`, in its own frame): where each bit would sit with nothing
// pushing on it. Two things pull it back to that shape. Its whole piece is fitted to where its
// bits are now (its middle, and how far it has turned), and every bit is drawn a share of the
// way (`METAL_HOLD`) to where the fit puts it: what keeps a long beam up. And each bit with the
// metal it is tied to makes a small cluster, fitted the same way, each bit drawn to the average
// of where each cluster it is in would put it (`METAL_PULL`): what keeps a dent or a bend
// smooth, the bits around a pushed one going with it. Pushed further from the fit than its
// metal's yield, a bit's rest place takes the rest of the way (once a substep): the metal dents
// and bends and stays so. Bits of one metal piece still push each other apart (they aren't one
// rigid piece): squashed one way, metal spreads the other, and doesn't pack into itself. Heat
// (`pvisc`, for metal: how much of its strength it keeps) makes it softer and quicker to give.

// Shares of the way to their goals metal bits are drawn each round (times their stiffness and
// how strong their heat leaves them): to the whole piece's fit, and to their clusters'.
override METAL_HOLD: f32 = 0.5;
override METAL_PULL: f32 = 1.0;
// How far (in yield strains of a width) a bit must be pushed from its piece's fit to dent it,
// and the share of what's past that its rest place takes.
override METAL_YIELD: f32 = 0.5;
override METAL_FLOW: f32 = 1.0;

fn turn(v: vec2f, c: f32, s: f32) -> vec2f {
    return vec2f(c * v.x - s * v.y, s * v.x + c * v.y);
}

fn fit_metal(b: u32, t: u32, take: bool) {
    let r = ranges[P.metal_from + b];
    let count = f32(r.y - r.x);
    // (Measured from its first bit: a piece across a looped world's join stays whole.)
    let anchor = pred[members[r.x]];
    var s = vec4f(0.0, 0.0, 0.0, 0.0);
    for (var k = r.x + t; k < r.y; k += 256u) {
        let i = members[k];
        s += vec4f(wrapd(pred[i] - anchor), rest[i]);
    }
    sums[t] = s;
    total(t);
    let c = anchor + sums[0].xy / count;
    let rc = sums[0].zw / count;
    workgroupBarrier();
    s = vec4f(0.0, 0.0, 0.0, 0.0);
    for (var k = r.x + t; k < r.y; k += 256u) {
        let i = members[k];
        let p = wrapd(pred[i] - c);
        let q = rest[i] - rc;
        s += vec4f(p.x * q.x, p.x * q.y, p.y * q.x, p.y * q.y);
    }
    sums[t] = s;
    total(t);
    let a = sums[0];
    let angle = atan2(a.z - a.y, a.x + a.w);
    let cs = cos(angle);
    let sn = sin(angle);
    for (var k = r.x + t; k < r.y; k += 256u) {
        let i = members[k];
        let m = mats[mat[i] & 255u];
        let d = wrapd(pred[i] - (c + turn(rest[i] - rc, cs, sn)));
        // (The dent shows from the next pass on: pulled now by all of `d`, the piece's bits'
        // pulls still add up to nothing.)
        if (take) {
            let y = m.give * METAL_YIELD * DIAMETER * pvisc[i];
            let dl = length(d);
            if (dl > y) {
                rest[i] += turn(d * ((1.0 - y / dl) * METAL_FLOW), cs, -sn);
            }
        }
        pred[i] -= d * min(METAL_HOLD * m.link_k * pvisc[i], 1.0);
    }
}

@compute @workgroup_size(256)
fn metal_shape(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
    fit_metal(wg.x, t, false);
}

@compute @workgroup_size(256)
fn metal_shape_take(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
    fit_metal(wg.x, t, true);
}

// A bit's cluster: its middle now (`c`) and in the rest shape (`rc`, from the bit), and its turn.
@compute @workgroup_size(256)
fn metal_fit(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if (i >= P.n) {
        return;
    }
    let s0 = moff[i];
    let s1 = moff[i + 1u];
    if (s0 == s1) {
        return;
    }
    let count = f32(s1 - s0 + 1u);
    var c = vec2f(0.0, 0.0);
    var rc = vec2f(0.0, 0.0);
    for (var k = s0; k < s1; k++) {
        let j = ment[k];
        c += wrapd(pred[j] - pred[i]);
        rc += rest[j] - rest[i];
    }
    c = pred[i] + c / count;
    rc /= count;
    var p = pred[i] - c;
    var q = -rc;
    var a = vec4f(p.x * q.x, p.x * q.y, p.y * q.x, p.y * q.y);
    for (var k = s0; k < s1; k++) {
        let j = ment[k];
        p = wrapd(pred[j] - c);
        q = rest[j] - rest[i] - rc;
        a += vec4f(p.x * q.x, p.x * q.y, p.y * q.x, p.y * q.y);
    }
    let angle = atan2(a.z - a.y, a.x + a.w);
    mfit[2u * i] = vec4f(c, rc);
    mfit[2u * i + 1u] = vec4f(cos(angle), sin(angle), 0.0, 0.0);
}

@compute @workgroup_size(256)
fn metal_goal(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if (i >= P.n) {
        return;
    }
    let s0 = moff[i];
    let s1 = moff[i + 1u];
    if (s0 == s1) {
        return;
    }
    // Where each cluster it is in (its own too, where it sits at 0) would put it, each
    // weighted by one over the cluster's size: each cluster's pulls then add up to nothing, so
    // a piece isn't shoved along by its own shape (taking each bit's plain average, edge bits
    // in fewer clusters than the rest, slid a dented piece steadily sideways).
    let p = pred[i];
    var f = mfit[2u * i];
    var r = mfit[2u * i + 1u];
    var shift = wrapd(f.xy + turn(-f.zw, r.x, r.y) - p) / f32(s1 - s0 + 1u);
    for (var k = s0; k < s1; k++) {
        let j = ment[k];
        f = mfit[2u * j];
        r = mfit[2u * j + 1u];
        shift += wrapd(f.xy + turn(rest[i] - rest[j] - f.zw, r.x, r.y) - p) / f32(moff[j + 1u] - moff[j] + 1u);
    }
    let m = mats[mat[i] & 255u];
    pred[i] += shift * min(METAL_PULL * m.link_k * pvisc[i], 1.0);
}
