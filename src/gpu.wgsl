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
    _pad3: f32,
    _pad4: f32,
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
    _pad1: f32,
    _pad2: f32,
};

// A link between two particles, at rest `rest` apart (made `made` apart).
struct Link {
    a: u32,
    b: u32,
    rest: f32,
    made: f32,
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

const DIAMETER: f32 = 1.0;
const RADIUS: f32 = 0.5;

// The rigid piece particle `i` is in (its index + 1), or 0 if none: packed above the material.
fn body(i: u32) -> u32 {
    return mat[i] >> 8u;
}

fn cell_of(p: vec2f) -> vec2i {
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
            let nc = c + vec2i(dx, dy);
            if (nc.x < 0 || nc.y < 0 || nc.x >= i32(P.gw) || nc.y >= i32(P.gh)) {
                continue;
            }
            let ci = u32(nc.y) * P.gw + u32(nc.x);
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
                let d = p - pred[j];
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
            let nc = c + vec2i(dx, dy);
            if (nc.x < 0 || nc.y < 0 || nc.x >= i32(P.gw) || nc.y >= i32(P.gh)) {
                continue;
            }
            let ci = u32(nc.y) * P.gw + u32(nc.x);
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
                let d = p - pred[j];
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
    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            let nc = c + vec2i(dx, dy);
            if (nc.x < 0 || nc.y < 0 || nc.x >= i32(P.gw) || nc.y >= i32(P.gh)) {
                continue;
            }
            let ci = u32(nc.y) * P.gw + u32(nc.x);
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
                let d = p - pred[j];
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
    if (m.kind == 2u && m.sleep > 0.0 && body(i) == 0u && lam[i] == 0.0) {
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
    pos[i] = pred[i];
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
    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            let nc = c + vec2i(dx, dy);
            if (nc.x < 0 || nc.y < 0 || nc.x >= i32(P.gw) || nc.y >= i32(P.gh)) {
                continue;
            }
            let ci = u32(nc.y) * P.gw + u32(nc.x);
            let count = min(atomicLoad(&cnt[ci]), P.cap);
            for (var k = 0u; k < count; k++) {
                let j = items[ci * P.cap + k];
                if (j == i || (mat[j] & 255u) != mi_id) {
                    continue;
                }
                let d = pos[j] - p;
                let r2 = dot(d, d);
                if (r2 >= h2) {
                    continue;
                }
                let l = sqrt(r2);
                let w = 1.0 - l / P.h;
                sum += (vel[j] - vi) * w;
                wsum += w;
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
// How far (in yield strains of a width) a metal bit must be pushed out of shape to dent.
const BEND: f32 = 1.0;

fn fit_shape(b: u32, t: u32, record: bool) {
    let r = ranges[b];
    let count = f32(r.y - r.x);
    var s = vec4f(0.0, 0.0, 0.0, 0.0);
    for (var k = r.x + t; k < r.y; k += 256u) {
        let i = members[k];
        s += vec4f(pred[i], rest[i]);
    }
    sums[t] = s;
    total(t);
    let c = sums[0].xy / count;
    let rc = sums[0].zw / count;
    workgroupBarrier();
    s = vec4f(0.0, 0.0, 0.0, 0.0);
    for (var k = r.x + t; k < r.y; k += 256u) {
        let i = members[k];
        let p = pred[i] - c;
        let q = rest[i] - rc;
        s += vec4f(p.x * q.x, p.x * q.y, p.y * q.x, p.y * q.y);
    }
    sums[t] = s;
    total(t);
    let a = sums[0];
    let angle = atan2(a.z - a.y, a.x + a.w);
    let cs = cos(angle);
    let sn = sin(angle);
    let metal = mats[mat[members[r.x]] & 255u].link_k > 0.0;
    for (var k = r.x + t; k < r.y; k += 256u) {
        let i = members[k];
        if (record) {
            // (Where it would be with nothing in the way: where it was, at its speed.)
            push[i] += pred[i] - (pos[i] + vel[i] * P.dt);
        }
        let q = rest[i] - rc;
        var goal = c + vec2f(cs * q.x - sn * q.y, sn * q.x + cs * q.y);
        // Metal pushed out of shape past its yield takes the dent: its rest position follows
        // (once a substep), so it stays bent.
        if (record && metal) {
            let d = pred[i] - goal;
            let dl = length(d);
            let y = mats[mat[i] & 255u].give * DIAMETER * BEND;
            if (dl > y) {
                let flow = d * (1.0 - y / dl);
                rest[i] += vec2f(cs * flow.x + sn * flow.y, -sn * flow.x + cs * flow.y);
                goal += flow;
            }
        }
        pred[i] = goal;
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
    var s = vec4f(0.0, 0.0, 0.0, 0.0);
    for (var k = r.x + t; k < r.y; k += 256u) {
        let i = members[k];
        s += vec4f(pos[i], vel[i]);
    }
    sums[t] = s;
    total(t);
    let c = sums[0].xy / count;
    let v = sums[0].zw / count;
    workgroupBarrier();
    s = vec4f(0.0, 0.0, 0.0, 0.0);
    for (var k = r.x + t; k < r.y; k += 256u) {
        let i = members[k];
        let q = pos[i] - c;
        let u = vel[i] - v;
        s += vec4f(q.x * u.y - q.y * u.x, dot(q, q), 0.0, 0.0);
    }
    sums[t] = s;
    total(t);
    let spin = sums[0].x / max(sums[0].y, 1e-6);
    for (var k = r.x + t; k < r.y; k += 256u) {
        let i = members[k];
        let q = pos[i] - c;
        vel[i] = v + vec2f(-q.y, q.x) * spin;
    }
}

// --- Links (metal) ---

const LINK_THREADS: u32 = 1024u;

// All of a substep's link work in one go, by one group of threads that wait for each other
// between steps (no handing back to the CPU between them). First each link strained past its
// give takes on (most of) its new length: the metal bends and stays bent. Then, round after
// round, the links are pulled back to length group by group: links in a group share no
// particle, so each is solved whole at once, and each group sees the last's corrections (as
// the CPU solves them, one after another: stiff, as metal is).
// Link passes before metal takes its set each substep (see `take_set`).
const SET_AFTER: u32 = 2u;
// The GPU's metal against its yield strain (its passes make it stiffer than the CPU's).
const GIVE_SCALE: f32 = 0.5;

// A link still bent or stretched past its yield takes a set (its rest length follows), once a
// substep, after the first `SET_AFTER` link passes: by then the springy part of a knock (a
// landing's motion, which the passes take up) is gone, and what's left is strain the metal
// couldn't hold. (Before any passes, landings crushed links to half and drew them out threefold
// in a frame, and a dropped slab's bottom shredded; after all of them, the metal never dented.)
fn take_set(t: u32) {
    for (var k = t; k < P.nlinks; k += LINK_THREADS) {
        let l = links[k];
        if (l.rest <= 0.0 || body(l.a) != 0u) {
            continue;
        }
        let m = mats[mat[l.a] & 255u];
        let len = length(pred[l.b] - pred[l.a]);
        if (len < 1e-6) {
            continue;
        }
        let strain = (len - l.rest) / l.rest;
        let give = m.give * GIVE_SCALE;
        if (abs(strain) > give) {
            links[k].rest = max(l.rest + (len - l.rest) * (1.0 - give / abs(strain)), 0.95 * DIAMETER);
        }
    }
}

@compute @workgroup_size(1024)
fn links_all(@builtin(local_invocation_index) t: u32) {
    for (var round = 0u; round < P.link_passes; round++) {
        for (var cc = 0u; cc < P.colors; cc++) {
            // (Groups in turn, back to front every other pass: always the same way round, the
            // order's own lean added up where the links can't all be met, as in bent metal,
            // and dragged it steadily sideways.)
            let c = select(cc, P.colors - 1u - cc, (round & 1u) == 1u);
            for (var k = color_start[c] + t; k < color_start[c + 1u]; k += LINK_THREADS) {
                let l = links[k];
                if (l.rest <= 0.0 || body(l.a) != 0u) {
                    continue;
                }
                let ma = mats[mat[l.a] & 255u];
                let mb = mats[mat[l.b] & 255u];
                var wa = ma.inv_mass;
                var wb = mb.inv_mass;
                if (ma.kind == 3u) {
                    wa = 0.0;
                }
                if (mb.kind == 3u) {
                    wb = 0.0;
                }
                if (wa + wb <= 0.0) {
                    continue;
                }
                let pa = pred[l.a];
                let pb = pred[l.b];
                let d = pb - pa;
                let len = length(d);
                if (len < 1e-6) {
                    continue;
                }
                let fix = d * ((len - l.rest) / len * ma.link_k / (wa + wb));
                pred[l.a] = pa + fix * wa;
                pred[l.b] = pb - fix * wb;
            }
            storageBarrier();
            workgroupBarrier();
        }
        if (round + 1u == SET_AFTER) {
            take_set(t);
            storageBarrier();
            workgroupBarrier();
        }
    }
}
