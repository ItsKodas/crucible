// Crucible's GPU engine: MLS-MPM (Hu et al. 2018). Each substep every particle spreads its
// mass and momentum (with the push of its own stress) over the grid cells around it, the grid
// works out one velocity per cell, and every particle reads back how to move. Particles never
// push each other directly, so nothing squashes into anything or bounces off it.
//
// Two grids: one for liquids, one for solids (grains, stone, steel), so sand and water each
// move as themselves; where both are in a cell, they can't move into each other (sand sinking
// pushes the water aside) but slide past freely.
//
// World units are particle widths; y is down. The grids' sums use fixed-point integer atomics
// (WGSL has no float atomics).

struct Params {
    n: u32,
    gw: u32,
    gh: u32,
    radial: u32,
    world: vec2f,
    dt: f32,
    dx: f32,
    gravity: vec2f,
    p_vol: f32,
    vmax: f32,
    wall_friction: f32,
    // Particle shifting (see `g2p`): how strongly, and a cell's mass at rest per unit of a
    // particle's mass (how many particles fill a cell).
    shift: f32,
    fill: f32,
    // Water in sand: how fast it is pushed out where they overfill a cell, and the drag
    // between them where they share one (per second).
    seep: f32,
    drag: f32,
    cohesion: f32,
    _p4: f32,
    _p5: f32,
};

// How each material moves. model: 0 off, 1 liquid, 2 grains (sand: piles and slides), 3 brittle
// (stone: stiff, cracks into rubble under tension), 4 ductile (steel: stiff, bends and stays
// bent, tears when drawn out), 5 fixed.
struct Mat {
    mass: f32,
    model: u32,
    mu: f32,
    lambda: f32,
    // Grains: how steeply they pile (Drucker-Prager's alpha). Ductile: strain it gives at.
    // Brittle: stretch it cracks at.
    a: f32,
    // Ductile: how much it can give before it tears.
    b: f32,
    gravity_scale: f32,
    friction: f32,
};

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read_write> pos: array<vec2f>;
@group(0) @binding(2) var<storage, read_write> vel: array<vec2f>;
// Per particle: affine velocity C, deformation F (both column-major), and state: J (liquids),
// broken (1) or not, how much it has given, strain as a share of breaking.
@group(0) @binding(3) var<storage, read_write> aff: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> def: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> st: array<vec4f>;
@group(0) @binding(6) var<storage, read> mat: array<u32>;
@group(0) @binding(7) var<storage, read> mats: array<Mat>;
// Per cell (`CELL_INTS` of them): liquid mass, momentum x, y; solid mass, momentum x, y; the
// space liquid and solids take up; and how much of the solid mass is grains (fixed point).
@group(0) @binding(8) var<storage, read_write> grid: array<atomic<i32>>;
// Per cell, after the update: liquid velocity, solid velocity.
@group(0) @binding(9) var<storage, read_write> gvel: array<vec4f>;

const FIX: f32 = 10000.0;
const CELL_INTS: u32 = 9u;

fn m2(v: vec4f) -> mat2x2f {
    return mat2x2f(v.xy, v.zw);
}

fn v4(m: mat2x2f) -> vec4f {
    return vec4f(m[0], m[1]);
}

fn rot(a: f32) -> mat2x2f {
    let c = cos(a);
    let s = sin(a);
    return mat2x2f(vec2f(c, s), vec2f(-s, c));
}

// The rotation part of F (2D polar decomposition).
fn polar(f: mat2x2f) -> mat2x2f {
    return rot(atan2(f[0].y - f[1].x, f[0].x + f[1].y));
}

// F = U diag(s) V^T: the rotation, then the symmetric rest split into its axes.
struct Svd {
    u: mat2x2f,
    s: vec2f,
    v: mat2x2f,
};

fn svd(f: mat2x2f) -> Svd {
    let r = polar(f);
    let sym = transpose(r) * f;
    let a = sym[0].x;
    let b = 0.5 * (sym[1].x + sym[0].y);
    let d = sym[1].y;
    let ang = 0.5 * atan2(2.0 * b, a - d);
    let v = rot(ang);
    let mid = 0.5 * (a + d);
    let half = sqrt(0.25 * (a - d) * (a - d) + b * b);
    var out: Svd;
    out.u = r * v;
    out.s = vec2f(mid + half, mid - half);
    out.v = v;
    return out;
}

fn diag(s: vec2f) -> mat2x2f {
    return mat2x2f(vec2f(s.x, 0.0), vec2f(0.0, s.y));
}

fn cell_index(c: vec2i) -> u32 {
    return u32(c.y) * P.gw + u32(c.x);
}

fn inside(c: vec2i) -> bool {
    return c.x >= 0 && c.y >= 0 && c.x < i32(P.gw) && c.y < i32(P.gh);
}

fn weights(fx: vec2f) -> array<vec2f, 3> {
    return array<vec2f, 3>(0.5 * (1.5 - fx) * (1.5 - fx), 0.75 - (fx - 1.0) * (fx - 1.0), 0.5 * (fx - 0.5) * (fx - 0.5));
}

@compute @workgroup_size(256)
fn clear(@builtin(global_invocation_id) id: vec3u) {
    let c = id.x;
    if (c >= P.gw * P.gh) {
        return;
    }
    for (var k = 0u; k < CELL_INTS; k++) {
        atomicStore(&grid[c * CELL_INTS + k], 0);
    }
}

// The stress a particle pushes with (Kirchhoff stress, P F^T).
fn stress(i: u32, m: Mat) -> mat2x2f {
    if (m.model == 1u) {
        // A liquid: pressure from how squeezed it is (none from being stretched: it parts).
        let j = st[i].x;
        let p = m.lambda * min(j - 1.0, 0.0) * j;
        return diag(vec2f(p, p));
    }
    let f = m2(def[i]);
    let j = determinant(f);
    let r = polar(f);
    // Fixed-corotated elasticity.
    return 2.0 * m.mu * (f - r) * transpose(f) + diag(vec2f(1.0, 1.0)) * (m.lambda * (j - 1.0) * j);
}

@compute @workgroup_size(256)
fn p2g(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if (i >= P.n) {
        return;
    }
    let m = mats[mat[i]];
    if (m.model == 0u || m.model == 5u) {
        return;
    }
    let inv_dx = 1.0 / P.dx;
    let x = pos[i] * inv_dx;
    let base = vec2i(floor(x - 0.5));
    let fx = x - vec2f(base);
    let w = weights(fx);
    // Its stress and its affine velocity field together (MLS-MPM).
    let a = stress(i, m) * (-P.dt * P.p_vol * 4.0 * inv_dx * inv_dx) + m2(aff[i]) * m.mass;
    let mv = vel[i] * m.mass;
    let phase = select(3u, 0u, m.model == 1u);
    let grains = m.model == 2u || st[i].y > 0.5;
    for (var gx = 0; gx < 3; gx++) {
        for (var gy = 0; gy < 3; gy++) {
            let c = base + vec2i(gx, gy);
            if (!inside(c)) {
                continue;
            }
            let dpos = (vec2f(f32(gx), f32(gy)) - fx) * P.dx;
            let weight = w[gx].x * w[gy].y;
            let mom = weight * (mv + a * dpos);
            let cell = cell_index(c) * CELL_INTS;
            let k = cell + phase;
            atomicAdd(&grid[k], i32(round(weight * m.mass * FIX)));
            atomicAdd(&grid[k + 1u], i32(round(mom.x * FIX)));
            atomicAdd(&grid[k + 2u], i32(round(mom.y * FIX)));
            atomicAdd(&grid[cell + 6u + select(1u, 0u, phase == 0u)], i32(round(weight * P.p_vol * FIX)));
            if (grains) {
                atomicAdd(&grid[cell + 8u], i32(round(weight * m.mass * FIX)));
            }
        }
    }
}

fn mass_at(c: vec2i, phase: u32) -> f32 {
    if (!inside(c)) {
        return 0.0;
    }
    return f32(atomicLoad(&grid[cell_index(c) * CELL_INTS + phase])) / FIX;
}

// Against the world's walls: nothing moves out through them; solids also grip them.
fn walls(c: vec2i, v_in: vec2f, friction: f32) -> vec2f {
    var v = v_in;
    let edge = 2;
    if (c.x < edge && v.x < 0.0) {
        let vn = -v.x;
        v.x = 0.0;
        v.y *= max(0.0, 1.0 - friction * vn / max(abs(v.y), 1e-6));
    }
    if (c.x >= i32(P.gw) - edge - 1 && v.x > 0.0) {
        let vn = v.x;
        v.x = 0.0;
        v.y *= max(0.0, 1.0 - friction * vn / max(abs(v.y), 1e-6));
    }
    if (c.y < edge && v.y < 0.0) {
        let vn = -v.y;
        v.y = 0.0;
        v.x *= max(0.0, 1.0 - friction * vn / max(abs(v.x), 1e-6));
    }
    if (c.y >= i32(P.gh) - edge - 1 && v.y > 0.0) {
        let vn = v.y;
        v.y = 0.0;
        v.x *= max(0.0, 1.0 - friction * vn / max(abs(v.x), 1e-6));
    }
    return v;
}

@compute @workgroup_size(256)
fn update(@builtin(global_invocation_id) id: vec3u) {
    let ci = id.x;
    if (ci >= P.gw * P.gh) {
        return;
    }
    let c = vec2i(i32(ci % P.gw), i32(ci / P.gw));
    let k0 = ci * CELL_INTS;
    let ml = f32(atomicLoad(&grid[k0])) / FIX;
    let ms = f32(atomicLoad(&grid[k0 + 3u])) / FIX;
    var vl = vec2f(0.0, 0.0);
    var vs = vec2f(0.0, 0.0);
    if (ml > 1e-6) {
        vl = vec2f(f32(atomicLoad(&grid[k0 + 1u])), f32(atomicLoad(&grid[k0 + 2u]))) / FIX / ml;
    }
    if (ms > 1e-6) {
        vs = vec2f(f32(atomicLoad(&grid[k0 + 4u])), f32(atomicLoad(&grid[k0 + 5u]))) / FIX / ms;
    }
    let grain_share = f32(atomicLoad(&grid[k0 + 8u])) / FIX / max(ms, 1e-6);
    if (ml > 1e-6 && ms > 1e-6 && grain_share > 0.5) {
        // Liquid in grains (water in sand): sand isn't watertight. Where the two together
        // fill more than the cell, the lighter liquid is pushed up out of it and the grains
        // settle down through it (buoyancy); and where they share a cell their speeds are
        // drawn together (drag: the water seeps through slowly). Momentum is kept.
        let total = ml + ms;
        let over = (f32(atomicLoad(&grid[k0 + 6u])) + f32(atomicLoad(&grid[k0 + 7u]))) / FIX / (P.dx * P.dx) - 1.0;
        let gl = length(P.gravity);
        if (over > 0.0 && gl > 1e-6) {
            let down = P.gravity / gl;
            let push = P.seep * over;
            vl -= down * (push * ms / total);
            vs += down * (push * ml / total);
        }
        let rel = vs - vl;
        let k = 1.0 - exp(-P.drag * P.dt);
        vs -= rel * (k * ml / total);
        vl += rel * (k * ms / total);
    } else if (ml > 1e-6 && ms > 1e-6) {
        // Liquid against a solid (stone, steel): they can't move into each other (along the
        // solid's surface, facing out of it), and slide past freely. Momentum is kept.
        let grad = vec2f(mass_at(c + vec2i(1, 0), 3u) - mass_at(c - vec2i(1, 0), 3u), mass_at(c + vec2i(0, 1), 3u) - mass_at(c - vec2i(0, 1), 3u));
        let gl = length(grad);
        if (gl > 1e-6) {
            let n = -grad / gl;
            let closing = dot(vs - vl, n);
            if (closing > 0.0) {
                let total = ml + ms;
                vs -= n * (closing * ml / total);
                vl += n * (closing * ms / total);
            }
        }
    }
    gvel[ci] = vec4f(walls(c, vl, 0.0), walls(c, vs, P.wall_friction));
}

fn gravity_at(p: vec2f) -> vec2f {
    if (P.radial != 0u) {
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
fn g2p(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if (i >= P.n) {
        return;
    }
    let m = mats[mat[i]];
    if (m.model == 0u || m.model == 5u) {
        vel[i] = vec2f(0.0, 0.0);
        return;
    }
    let inv_dx = 1.0 / P.dx;
    let x = pos[i] * inv_dx;
    let base = vec2i(floor(x - 0.5));
    let fx = x - vec2f(base);
    let w = weights(fx);
    let solid = m.model != 1u;
    var v = vec2f(0.0, 0.0);
    var b = mat2x2f(vec2f(0.0, 0.0), vec2f(0.0, 0.0));
    // (And how the mass of its own kind lies around it: for shifting, below.)
    let dw = array<vec2f, 3>(fx - 1.5, -2.0 * (fx - 1.0), fx - 0.5);
    let phase = select(0u, 3u, solid);
    var here = 0.0;
    var slope = vec2f(0.0, 0.0);
    for (var gx = 0; gx < 3; gx++) {
        for (var gy = 0; gy < 3; gy++) {
            let c = base + vec2i(gx, gy);
            if (!inside(c)) {
                continue;
            }
            let dpos = (vec2f(f32(gx), f32(gy)) - fx) * P.dx;
            let weight = w[gx].x * w[gy].y;
            let g = gvel[cell_index(c)];
            let gv = select(g.xy, g.zw, solid);
            v += weight * gv;
            b += (4.0 * inv_dx * inv_dx * weight) * mat2x2f(gv * dpos.x, gv * dpos.y);
            let cm = f32(atomicLoad(&grid[cell_index(c) * CELL_INTS + phase])) / FIX;
            here += weight * cm;
            slope += cm * vec2f(dw[gx].x * w[gy].y, w[gx].x * dw[gy].y) * inv_dx;
        }
    }
    // Gravity on the particle (each by its own share).
    v += gravity_at(pos[i]) * (m.gravity_scale * P.dt);
    let s = length(v);
    if (s > P.vmax) {
        v *= P.vmax / s;
    }
    vel[i] = v;
    aff[i] = v4(b);
    // Particle shifting: a liquid or loose grain inside its material (not at a free surface,
    // which would spread) is nudged from where its kind is crowded towards where it is
    // sparse. Only its position: no speed comes of it. Without it, particles bunch up and
    // leave holes (MPM keeps the volume, not their spacing).
    var shift = vec2f(0.0, 0.0);
    let loose = m.model == 2u || st[i].y > 0.5;
    let rest = P.fill * m.mass;
    if (loose && here > 0.85 * rest) {
        shift = -P.shift * P.dx * P.dx * slope / rest;
        let l = length(shift);
        let most = 0.04 * P.dx;
        if (l > most) {
            shift *= most / l;
        }
    }
    pos[i] = clamp(pos[i] + v * P.dt + shift, vec2f(P.dx, P.dx), P.world - vec2f(P.dx, P.dx));

    var state = st[i];
    if (m.model == 1u) {
        // How squeezed it is: followed along with the flow, and eased towards how much liquid
        // is actually around it (the grid's). Followed alone it drifts, and particles bunched
        // up in some places while leaving holes in others; measured alone, it shook apart.
        let followed = state.x * (1.0 + P.dt * (b[0].x + b[1].y));
        let measured = rest / max(here, 1e-3);
        state.x = clamp(mix(followed, measured, P.shift), 0.6, 1.4);
        st[i] = state;
        return;
    }
    // Solids: deformation follows the flow, then each material's own limits.
    var f = (diag(vec2f(1.0, 1.0)) + P.dt * b) * m2(def[i]);
    let broken = state.y > 0.5;
    if (m.model == 2u || broken) {
        // Grains (and anything broken into rubble): no pull at all, and sliding once pressed
        // past the angle they pile at (Drucker-Prager, after Klar et al. 2016).
        let d = svd(f);
        let e = log(max(abs(d.s), vec2f(1e-4, 1e-4)));
        let tr = e.x + e.y;
        let dev = e - vec2f(0.5 * tr, 0.5 * tr);
        let dn = length(dev);
        var e2 = e;
        if (tr >= P.cohesion) {
            // Pulled apart past what its little stickiness holds: it lets go.
            e2 = e * (P.cohesion / max(tr, 1e-6));
        } else if (tr >= 0.0) {
            // (A little stretch it holds, like damp sand: a small spread doesn't open a gap.)
            e2 = e;
        } else {
            let give = dn + (m.lambda + m.mu) / m.mu * tr * m.a;
            if (give > 0.0 && dn > 1e-8) {
                e2 = e - give * dev / dn;
            }
        }
        f = d.u * diag(exp(e2)) * transpose(d.v);
    } else if (m.model == 4u) {
        // Ductile: strained past its give, it takes on the new shape (it bends and stays
        // bent); past its ductility, it tears and is a loose bit from then on.
        let d = svd(f);
        let e = log(max(abs(d.s), vec2f(1e-4, 1e-4)));
        let tr = e.x + e.y;
        let dev = e - vec2f(0.5 * tr, 0.5 * tr);
        let dn = length(dev);
        if (dn > m.a) {
            state.z += dn - m.a;
            let e2 = vec2f(0.5 * tr, 0.5 * tr) + dev * (m.a / dn);
            f = d.u * diag(exp(e2)) * transpose(d.v);
            if (state.z > m.b) {
                state.y = 1.0;
            }
        }
        state.w = dn / m.a;
    } else if (m.model == 3u) {
        // Brittle: stretched past what it holds along any axis, it cracks, and is rubble
        // from then on.
        let d = svd(f);
        let stretch = max(abs(d.s.x), abs(d.s.y)) - 1.0;
        state.w = max(stretch, 0.0) / m.a;
        if (stretch > m.a) {
            state.y = 1.0;
        }
    }
    def[i] = v4(f);
    st[i] = state;
}
