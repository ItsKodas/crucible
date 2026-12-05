// Position-based fluids (Macklin & Mueller 2013), every particle in parallel. World units are
// particle spacings; y is up.

struct Params {
    n: u32,
    gw: u32,
    gh: u32,
    cap: u32,
    world: vec2f,
    dt: f32,
    h: f32,
    rho0: f32,
    eps: f32,
    gravity: f32,
    visc: f32,
    mouse: vec2f,
    mouse_r: f32,
    mouse_k: f32,
    vmax: f32,
    poly6_k: f32,
    spiky_k: f32,
    _pad: f32,
};

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read_write> pos: array<vec2f>;
@group(0) @binding(2) var<storage, read_write> vel: array<vec2f>;
@group(0) @binding(3) var<storage, read_write> pred: array<vec2f>;
@group(0) @binding(4) var<storage, read_write> lam: array<f32>;
@group(0) @binding(5) var<storage, read_write> delta: array<vec2f>;
@group(0) @binding(6) var<storage, read_write> cnt: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read_write> items: array<u32>;

const WG: u32 = 256u;

fn cell_of(p: vec2f) -> vec2i {
    let c = vec2i(floor(p / P.h));
    return clamp(c, vec2i(0, 0), vec2i(i32(P.gw) - 1, i32(P.gh) - 1));
}

fn keep_in(p: vec2f) -> vec2f {
    return clamp(p, vec2f(0.5, 0.5), P.world - vec2f(0.5, 0.5));
}

fn poly6(r2: f32) -> f32 {
    let h2 = P.h * P.h;
    if (r2 >= h2) {
        return 0.0;
    }
    let x = h2 - r2;
    return P.poly6_k * x * x * x;
}

// The spiky kernel's gradient along the unit vector from j to i (negative: it falls off).
fn spiky(r: f32) -> f32 {
    if (r >= P.h) {
        return 0.0;
    }
    let x = P.h - r;
    return -P.spiky_k * x * x;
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
    var v = vel[i];
    v.y -= P.gravity * P.dt;
    // The mouse stirs: pushes water away (or pulls it in) within its radius.
    if (P.mouse_k != 0.0) {
        let d = pos[i] - P.mouse;
        let l = length(d);
        if (l < P.mouse_r && l > 1e-3) {
            v += d / l * (P.mouse_k * (1.0 - l / P.mouse_r) * P.dt);
        }
    }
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
    let p = pred[i];
    let c = cell_of(p);
    let h2 = P.h * P.h;
    var rho = 0.0;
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
                let d = p - pred[j];
                let r2 = dot(d, d);
                if (r2 < h2) {
                    rho += poly6(r2);
                    if (j != i) {
                        let r = sqrt(r2);
                        if (r > 1e-5) {
                            let g = d / r * (spiky(r) / P.rho0);
                            grad_i += g;
                            sum_g2 += dot(g, g);
                        }
                    }
                }
            }
        }
    }
    // Only pushes (as in Crucible): a free surface doesn't clump.
    let C = max(rho / P.rho0 - 1.0, 0.0);
    sum_g2 += dot(grad_i, grad_i);
    lam[i] = -C / (sum_g2 + P.eps);
}

@compute @workgroup_size(256)
fn solve(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if (i >= P.n) {
        return;
    }
    let p = pred[i];
    let c = cell_of(p);
    let h2 = P.h * P.h;
    let li = lam[i];
    var dp = vec2f(0.0, 0.0);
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
                let d = p - pred[j];
                let r2 = dot(d, d);
                if (r2 < h2 && r2 > 1e-10) {
                    let r = sqrt(r2);
                    dp += d / r * ((li + lam[j]) * spiky(r));
                }
            }
        }
    }
    dp /= P.rho0;
    let l = length(dp);
    if (l > 0.5) {
        dp *= 0.5 / l;
    }
    delta[i] = dp;
}

@compute @workgroup_size(256)
fn apply(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if (i >= P.n) {
        return;
    }
    pred[i] = keep_in(pred[i] + delta[i]);
}

@compute @workgroup_size(256)
fn finish(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if (i >= P.n) {
        return;
    }
    var v = (pred[i] - pos[i]) / P.dt;
    let s = length(v);
    if (s > P.vmax) {
        v *= P.vmax / s;
    }
    vel[i] = v;
    pos[i] = pred[i];
}

// XSPH viscosity: each particle's velocity eased towards its neighbours' (into `delta`).
@compute @workgroup_size(256)
fn viscosity(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if (i >= P.n) {
        return;
    }
    let p = pos[i];
    let vi = vel[i];
    let c = cell_of(p);
    let h2 = P.h * P.h;
    var sum = vec2f(0.0, 0.0);
    var wsum = 0.0;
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
                let d = p - pos[j];
                let r2 = dot(d, d);
                if (j != i && r2 < h2) {
                    let w = 1.0 - sqrt(r2) / P.h;
                    sum += (vel[j] - vi) * w;
                    wsum += w;
                }
            }
        }
    }
    var v = vi;
    if (wsum > 0.0) {
        v += sum * (P.visc / wsum);
    }
    delta[i] = v;
}

@compute @workgroup_size(256)
fn commit(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if (i >= P.n) {
        return;
    }
    vel[i] = delta[i];
}
