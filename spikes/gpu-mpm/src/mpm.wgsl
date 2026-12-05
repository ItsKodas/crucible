// MLS-MPM water (Hu et al. 2018, "A Moving Least Squares Material Point Method"), every
// particle and every grid cell in parallel. Units: grid cells; y is up. The grid's sums use
// fixed-point integer atomics (WGSL has no float atomics).

struct Params {
    n: u32,
    gw: u32,
    gh: u32,
    _p0: u32,
    dt: f32,
    gravity: f32,
    stiffness: f32,
    p_vol: f32,
    p_mass: f32,
    mouse_x: f32,
    mouse_y: f32,
    mouse_r: f32,
    mouse_k: f32,
    vmax: f32,
    _p1: f32,
    _p2: f32,
};

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read_write> pos: array<vec2f>;
@group(0) @binding(2) var<storage, read_write> vel: array<vec2f>;
// The affine velocity field around each particle (APIC), column-major 2x2.
@group(0) @binding(3) var<storage, read_write> aff: array<vec4f>;
// How much each particle's volume has changed (1: at rest).
@group(0) @binding(4) var<storage, read_write> vol: array<f32>;
// Per cell: mass, momentum x, momentum y (fixed point).
@group(0) @binding(5) var<storage, read_write> grid: array<atomic<i32>>;
// Per cell, after the grid update: velocity.
@group(0) @binding(6) var<storage, read_write> gvel: array<vec2f>;

const FIX: f32 = 100000.0;

@compute @workgroup_size(256)
fn clear(@builtin(global_invocation_id) id: vec3u) {
    let c = id.x;
    if (c >= P.gw * P.gh) {
        return;
    }
    atomicStore(&grid[c * 3u], 0);
    atomicStore(&grid[c * 3u + 1u], 0);
    atomicStore(&grid[c * 3u + 2u], 0);
}

fn weights(fx: vec2f) -> array<vec2f, 3> {
    return array<vec2f, 3>(
        0.5 * (1.5 - fx) * (1.5 - fx),
        0.75 - (fx - 1.0) * (fx - 1.0),
        0.5 * (fx - 0.5) * (fx - 0.5),
    );
}

// Particles to grid: each spreads its mass and momentum (with the water's pressure, as an
// affine push) over the 3x3 cells around it.
@compute @workgroup_size(256)
fn p2g(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if (i >= P.n) {
        return;
    }
    let x = pos[i];
    let base = vec2i(floor(x - 0.5));
    let fx = x - vec2f(base);
    let w = weights(fx);
    // Pressure from how compressed it is (a stiff, weakly compressible liquid).
    let stress = -P.dt * 4.0 * P.stiffness * P.p_vol * (vol[i] - 1.0);
    let c = aff[i];
    let a = mat2x2f(vec2f(c.x + stress / P.p_mass, c.y), vec2f(c.z, c.w + stress / P.p_mass));
    let mv = vel[i];
    for (var gx = 0; gx < 3; gx++) {
        for (var gy = 0; gy < 3; gy++) {
            let cell = base + vec2i(gx, gy);
            if (cell.x < 0 || cell.y < 0 || cell.x >= i32(P.gw) || cell.y >= i32(P.gh)) {
                continue;
            }
            let dpos = vec2f(f32(gx), f32(gy)) - fx;
            let weight = w[gx].x * w[gy].y;
            let m = weight * P.p_mass;
            let mom = m * (mv + a * dpos);
            let k = (u32(cell.y) * P.gw + u32(cell.x)) * 3u;
            atomicAdd(&grid[k], i32(round(m * FIX)));
            atomicAdd(&grid[k + 1u], i32(round(mom.x * FIX)));
            atomicAdd(&grid[k + 2u], i32(round(mom.y * FIX)));
        }
    }
}

// The grid: momentum to velocity, gravity, the mouse, and the walls (nothing moves out
// through them).
@compute @workgroup_size(256)
fn update(@builtin(global_invocation_id) id: vec3u) {
    let c = id.x;
    if (c >= P.gw * P.gh) {
        return;
    }
    let m = f32(atomicLoad(&grid[c * 3u])) / FIX;
    if (m <= 1e-6) {
        gvel[c] = vec2f(0.0, 0.0);
        return;
    }
    var v = vec2f(f32(atomicLoad(&grid[c * 3u + 1u])), f32(atomicLoad(&grid[c * 3u + 2u]))) / FIX / m;
    v.y -= P.gravity * P.dt;
    let cx = c % P.gw;
    let cy = c / P.gw;
    if (P.mouse_k != 0.0) {
        let d = vec2f(f32(cx), f32(cy)) - vec2f(P.mouse_x, P.mouse_y);
        let l = length(d);
        if (l < P.mouse_r && l > 1e-3) {
            v += d / l * (P.mouse_k * (1.0 - l / P.mouse_r) * P.dt);
        }
    }
    if (cx < 3u && v.x < 0.0) {
        v.x = 0.0;
    }
    if (cx > P.gw - 4u && v.x > 0.0) {
        v.x = 0.0;
    }
    if (cy < 3u && v.y < 0.0) {
        v.y = 0.0;
    }
    if (cy > P.gh - 4u && v.y > 0.0) {
        v.y = 0.0;
    }
    gvel[c] = v;
}

// Grid to particles: each reads back its velocity and affine field from the cells around it,
// moves, and its volume changes as the flow spreads or squeezes it.
@compute @workgroup_size(256)
fn g2p(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if (i >= P.n) {
        return;
    }
    let x = pos[i];
    let base = vec2i(floor(x - 0.5));
    let fx = x - vec2f(base);
    let w = weights(fx);
    var v = vec2f(0.0, 0.0);
    var b = mat2x2f(vec2f(0.0, 0.0), vec2f(0.0, 0.0));
    for (var gx = 0; gx < 3; gx++) {
        for (var gy = 0; gy < 3; gy++) {
            let cell = base + vec2i(gx, gy);
            if (cell.x < 0 || cell.y < 0 || cell.x >= i32(P.gw) || cell.y >= i32(P.gh)) {
                continue;
            }
            let dpos = vec2f(f32(gx), f32(gy)) - fx;
            let weight = w[gx].x * w[gy].y;
            let gv = gvel[u32(cell.y) * P.gw + u32(cell.x)];
            v += weight * gv;
            b += 4.0 * weight * mat2x2f(gv * dpos.x, gv * dpos.y);
        }
    }
    let s = length(v);
    if (s > P.vmax) {
        v *= P.vmax / s;
    }
    vel[i] = v;
    aff[i] = vec4f(b[0], b[1]);
    vol[i] = clamp(vol[i] * (1.0 + P.dt * (b[0].x + b[1].y)), 0.5, 1.5);
    pos[i] = clamp(x + v * P.dt, vec2f(2.0, 2.0), vec2f(f32(P.gw) - 3.0, f32(P.gh) - 3.0));
}
