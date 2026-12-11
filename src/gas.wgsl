// The air: a grid over the world (a particle wide a cell) that gases, fire and plasma live in,
// as amounts carried along by the air's flow. Each frame: what the particles put in (`source`),
// the air's spin measured (`spin`), its forces (hot air rises, spin is kept up, it cools, fire
// burns down into smoke), everything carried along the flow (`carry`), then the flow made
// incompressible (`spread`, `settle_*`, `even_out`: the air can't pile up or thin out except
// where something expands into it). Cells the particles fill are walls to it, moving with them.
//
// The air can be squeezed: each cell keeps its pressure (`gb.w`, over the air's density: in
// speed squared) from frame to frame. Air crowding into a cell raises it, and what expands
// there (boiling, a blast, a pump) adds air; pressure pushes the air from high to low, so a
// sealed space holds its pressure and the open air passes it on as a wave (at `sound`). Each
// frame solves the new pressure and flow together (implicitly, so it's stable at any speed).
// y is down.

struct GasParams {
    gx: u32,
    gy: u32,
    reset: u32,
    // Walls leak air: how open to the air outside a solid side is (1: as open air, so pressure
    // and waves pass out through it; 0: airtight, they reflect).
    leak: f32,
    cell: f32,
    dt: f32,
    ambient: f32,
    radial: f32,
    gravity: vec2f,
    world: vec2f,
    buoy: f32,
    vort: f32,
    cool: f32,
    drag: f32,
    fire_life: f32,
    fire_smoke: f32,
    fire_heat: f32,
    smoke_life: f32,
    plasma_life: f32,
    plasma_heat: f32,
    touch: f32,
    max_speed: f32,
    // Each amount scaled by this as it starts (keeps what condenses back true in all: carrying
    // amounts along the flow gains or loses a little each step).
    fix_a: vec4f,
    fix_b: vec4f,
    // Steam's own lift (moist air is lighter), and how much colder the air is a unit higher.
    lift: f32,
    lapse: f32,
    // The speed of sound (units a second), and how fast pressure fades away (per second).
    sound: f32,
    fade: f32,
    // Near the world's edges (`edge` cells in) pressure fades this much faster: the world is
    // open to the air outside, so waves pass out rather than echo round.
    edge_fade: f32,
    edge: f32,
    // How much the air in a filled cell moves with what fills it (1: fully; 0: held still).
    follow: f32,
    // 1: the world loops round (what leaves one side comes in the other), so the air does too;
    // 2: it has no edge (open to the air outside, so waves pass out); 0: walls.
    looped: f32,
    fix_c: vec4f,
    fix_d: vec4f,
    // How light each gas in `gd` makes its air (as `lift` for steam; less than 0: heavier,
    // it sinks).
    lift_d: vec4f,
    // The same for `ge` (metal vapours).
    fix_e: vec4f,
    lift_e: vec4f,
    // The same for `gf` (chlorine).
    fix_f: vec4f,
    lift_f: vec4f,
};

@group(0) @binding(0) var<uniform> G: GasParams;
// The flow, and its next value while it is carried along.
@group(0) @binding(1) var<storage, read_write> vel: array<vec2f>;
@group(0) @binding(2) var<storage, read_write> vel2: array<vec2f>;
// Amounts: steam, smoke, fire, plasma.
@group(0) @binding(3) var<storage, read_write> ga: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> ga2: array<vec4f>;
// Temperature (deg C), rock vapour, glass vapour, pressure.
@group(0) @binding(5) var<storage, read_write> gb: array<vec4f>;
@group(0) @binding(6) var<storage, read_write> gb2: array<vec4f>;
// What the particles fill: whether (1), how they move (x, y) and how hot they are.
@group(0) @binding(7) var<storage, read> solid: array<vec4f>;
// What the particles put in this frame: amounts as `ga`; heat (temperature times weight),
// rock vapour, glass vapour, weight; push (x, y) and expansion (cells of room).
// What goes into each field this frame: six per cell, a to f (see `src_of`).
@group(0) @binding(8) var<storage, read> src: array<vec4f>;
// Chlorine, three unused.
@group(0) @binding(9) var<storage, read_write> gf: array<vec4f>;
@group(0) @binding(10) var<storage, read> srcv: array<vec4f>;
@group(0) @binding(11) var<storage, read_write> curl: array<f32>;
@group(0) @binding(12) var<storage, read_write> div: array<f32>;
@group(0) @binding(13) var<storage, read_write> pa: array<f32>;
@group(0) @binding(14) var<storage, read_write> pb: array<f32>;
// More amounts: ceramic vapour, wax vapour, oil vapour, unused; and what goes in of them.
@group(0) @binding(15) var<storage, read_write> gc: array<vec4f>;
@group(0) @binding(16) var<storage, read_write> gc2: array<vec4f>;
@group(0) @binding(17) var<storage, read_write> gf2: array<vec4f>;
// Amounts: oxygen, hydrogen, carbon dioxide, (unused).
@group(0) @binding(18) var<storage, read_write> gd: array<vec4f>;
@group(0) @binding(19) var<storage, read_write> gd2: array<vec4f>;
// Iron, steel, copper, tin vapour.
@group(0) @binding(21) var<storage, read_write> ge: array<vec4f>;
@group(0) @binding(22) var<storage, read_write> ge2: array<vec4f>;

// What goes into field `f` (0: a ... 5: f) of cell `i` this frame.
fn src_of(i: u32, f: u32) -> vec4f {
    return src[i * 6u + f];
}

// How much air a cell holds, against what's put in it, for mixing temperatures.
const AIR_MASS: f32 = 0.25;

fn looped() -> bool {
    return G.looped > 0.5 && G.looped < 1.5;
}

fn open_edge() -> bool {
    return G.looped > 1.5;
}

fn idx(x: i32, y: i32) -> u32 {
    if (looped()) {
        let w = i32(G.gx);
        let h = i32(G.gy);
        return u32(((y % h) + h) % h) * G.gx + u32(((x % w) + w) % w);
    }
    return u32(y) * G.gx + u32(x);
}

// (In a looped world every cell has neighbours all round: past one edge is the other.)
fn inside(x: i32, y: i32) -> bool {
    return looped() || (x >= 0 && y >= 0 && x < i32(G.gx) && y < i32(G.gy));
}

fn is_solid(x: i32, y: i32) -> bool {
    return solid[idx(x, y)].x > 0.5;
}

// The flow at a neighbouring cell as the solve sees it: a filled cell's moves with what fills
// it, past the world's edge nothing moves.
fn flow_at(x: i32, y: i32) -> vec2f {
    if (!inside(x, y)) {
        return vec2f(0.0, 0.0);
    }
    let s = solid[idx(x, y)];
    if (s.x > 0.5) {
        return s.yz;
    }
    return vel[idx(x, y)];
}

// The room's temperature at `p`: colder higher up (over the floor; not on a planet).
fn ambient_at(p: vec2f) -> f32 {
    if (G.radial > 0.5 || length(G.gravity) < 1e-6) {
        return G.ambient;
    }
    return max(G.ambient - G.lapse * max(G.world.y - p.y, 0.0), G.ambient - 120.0);
}

fn up_at(p: vec2f) -> vec2f {
    if (G.radial > 0.5) {
        let to = G.world * 0.5 - p;
        let d = length(to);
        if (d < 1e-4) {
            return vec2f(0.0, 0.0);
        }
        return -to / d;
    }
    let g = length(G.gravity);
    if (g < 1e-6) {
        return vec2f(0.0, 0.0);
    }
    return -G.gravity / g;
}

fn cell_xy(i: u32) -> vec2i {
    return vec2i(i32(i % G.gx), i32(i / G.gx));
}

@compute @workgroup_size(256)
fn source(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if (i >= G.gx * G.gy) {
        return;
    }
    if (G.reset != 0u) {
        vel[i] = vec2f(0.0, 0.0);
        ga[i] = vec4f(0.0, 0.0, 0.0, 0.0);
        gb[i] = vec4f(G.ambient, 0.0, 0.0, 0.0);
        pa[i] = 0.0;
        pb[i] = 0.0;
        gc[i] = vec4f(0.0, 0.0, 0.0, 0.0);
        gd[i] = vec4f(0.0, 0.0, 0.0, 0.0);
        ge[i] = vec4f(0.0, 0.0, 0.0, 0.0);
        gf[i] = vec4f(0.0, 0.0, 0.0, 0.0);
    }
    gc[i] = max(gc[i] * G.fix_c + src_of(i, 2u), vec4f(0.0, 0.0, 0.0, 0.0));
    gd[i] = max(gd[i] * G.fix_d + src_of(i, 3u), vec4f(0.0, 0.0, 0.0, 0.0));
    ge[i] = max(ge[i] * G.fix_e + src_of(i, 4u), vec4f(0.0, 0.0, 0.0, 0.0));
    gf[i] = max(gf[i] * G.fix_f + src_of(i, 5u), vec4f(0.0, 0.0, 0.0, 0.0));
    let sa = src_of(i, 0u);
    let sb = src_of(i, 1u);
    ga[i] = max(ga[i] * G.fix_a + sa, vec4f(0.0, 0.0, 0.0, 0.0));
    var b = gb[i];
    b.y = max(b.y * G.fix_b.y + sb.y, 0.0);
    b.z = max(b.z * G.fix_b.z + sb.z, 0.0);
    if (sb.w > 0.0) {
        b.x = (b.x * AIR_MASS + sb.x) / (AIR_MASS + sb.w);
    }
    gb[i] = b;
    vel[i] += srcv[i].xy;
    let s = solid[i];
    if (s.x > 0.5) {
        vel[i] = s.yz * G.follow;
    }
}

@compute @workgroup_size(256)
fn spin(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if (i >= G.gx * G.gy) {
        return;
    }
    let c = cell_xy(i);
    let r = flow_at(c.x + 1, c.y);
    let l = flow_at(c.x - 1, c.y);
    let d = flow_at(c.x, c.y + 1);
    let u = flow_at(c.x, c.y - 1);
    curl[i] = ((r.y - l.y) - (d.x - u.x)) * 0.5 / G.cell;
}

fn spin_at(x: i32, y: i32, here: f32) -> f32 {
    if (!inside(x, y)) {
        return here;
    }
    return abs(curl[idx(x, y)]);
}

@compute @workgroup_size(256)
fn forces(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if (i >= G.gx * G.gy) {
        return;
    }
    let c = cell_xy(i);
    var a = ga[i];
    var b = gb[i];
    let dt = G.dt;
    // Fire burns down, leaving smoke, and keeps its air hot while it does; plasma the same,
    // hotter and quicker; smoke thins out.
    let burn = a.z * (1.0 - exp(-dt / max(G.fire_life, 1e-3)));
    a.z -= burn;
    a.y += burn * G.fire_smoke;
    a.w *= exp(-dt / max(G.plasma_life, 1e-3));
    a.y *= exp(-dt / max(G.smoke_life, 1e-3));
    b.x = max(b.x, G.ambient + G.fire_heat * min(a.z * 1.5, 1.0));
    b.x = max(b.x, G.ambient + G.plasma_heat * min(a.w * 1.5, 1.0));
    // The air cools towards the room's temperature (colder higher up), and takes on the heat
    // of what it touches.
    let p = (vec2f(c) + 0.5) * G.cell;
    let env = ambient_at(p);
    b.x += (env - b.x) * (1.0 - exp(-G.cool * dt));
    if (!is_solid(c.x, c.y)) {
        var touching = 0.0;
        var warm = 0.0;
        var offs = array<vec2i, 4>(vec2i(1, 0), vec2i(-1, 0), vec2i(0, 1), vec2i(0, -1));
        for (var k = 0; k < 4; k++) {
            let o = offs[k];
            let n = c + o;
            if (inside(n.x, n.y) && is_solid(n.x, n.y)) {
                touching += 1.0;
                warm += solid[idx(n.x, n.y)].w;
            }
        }
        if (touching > 0.0) {
            b.x += (warm / touching - b.x) * (1.0 - exp(-G.touch * touching * dt));
        }
    }
    // (Air caught inside what fills a cell, bubbles, is as hot as that is.)
    if (is_solid(c.x, c.y)) {
        b.x = solid[i].w;
    }
    ga[i] = a;
    gb[i] = b;
    if (is_solid(c.x, c.y)) {
        return;
    }
    var v = vel[i];
    // Hot air rises (by how much lighter it is than the air around: its rise over the room's
    // absolute temperature), and steamy air too.
    let g = length(G.gravity);
    let light = (b.x - env) / (env + 273.15) + G.lift * min(a.x, 1.0) + dot(G.lift_d, min(gd[i], vec4f(1.0))) + dot(G.lift_e, min(ge[i], vec4f(1.0))) + dot(G.lift_f, min(gf[i], vec4f(1.0)));
    v += up_at(p) * (g * G.buoy * light * dt);
    // Spin kept up (vorticity confinement): the small curls that the grid's blur would smooth
    // away are pushed round again, so smoke and flames curl.
    let w = curl[i];
    let here = abs(w);
    let grad = vec2f(spin_at(c.x + 1, c.y, here) - spin_at(c.x - 1, c.y, here), spin_at(c.x, c.y + 1, here) - spin_at(c.x, c.y - 1, here)) * 0.5;
    let gl = length(grad);
    if (gl > 1e-6) {
        let nrm = grad / gl;
        v += vec2f(nrm.y * w, -nrm.x * w) * (G.vort * G.cell * dt);
    }
    v *= exp(-G.drag * dt);
    vel[i] = v;
}

// The pressure to solve for (in `div`): what the cell holds (faded), less what flows out of it
// and plus what expands into it, over the speed of sound squared.

// Bilinear sample of the fields at a point (in cells, centres at .5).
fn corner(x: i32, y: i32) -> u32 {
    if (looped()) {
        return idx(x, y);
    }
    return idx(clamp(x, 0, i32(G.gx) - 1), clamp(y, 0, i32(G.gy) - 1));
}

@compute @workgroup_size(256)
fn carry(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if (i >= G.gx * G.gy) {
        return;
    }
    let c = cell_xy(i);
    if (is_solid(c.x, c.y)) {
        vel2[i] = solid[i].yz;
        ga2[i] = ga[i];
        gb2[i] = gb[i];
        gc2[i] = gc[i];
        gd2[i] = gd[i];
        ge2[i] = ge[i];
        gf2[i] = gf[i];
        return;
    }
    // Back along the flow (midpoint), to where what arrives here was a step ago.
    let here = vec2f(c) + 0.5;
    let v0 = vel[i] / G.cell;
    let mid = here - v0 * (0.5 * G.dt);
    let mc = vec2i(floor(mid - 0.5));
    let vm = vel[corner(mc.x, mc.y)] / G.cell;
    var back = here - vm * G.dt;
    if (!looped()) {
        back = clamp(back, vec2f(0.5, 0.5), vec2f(f32(G.gx) - 0.5, f32(G.gy) - 0.5));
    }
    let q = back - 0.5;
    let x0 = i32(floor(q.x));
    let y0 = i32(floor(q.y));
    let f = q - vec2f(f32(x0), f32(y0));
    let i00 = corner(x0, y0);
    let i10 = corner(x0 + 1, y0);
    let i01 = corner(x0, y0 + 1);
    let i11 = corner(x0 + 1, y0 + 1);
    let w00 = (1.0 - f.x) * (1.0 - f.y);
    let w10 = f.x * (1.0 - f.y);
    let w01 = (1.0 - f.x) * f.y;
    let w11 = f.x * f.y;
    var v = vel[i00] * w00 + vel[i10] * w10 + vel[i01] * w01 + vel[i11] * w11;
    let s = length(v);
    if (s > G.max_speed) {
        v *= G.max_speed / s;
    }
    vel2[i] = v;
    ga2[i] = ga[i00] * w00 + ga[i10] * w10 + ga[i01] * w01 + ga[i11] * w11;
    gb2[i] = gb[i00] * w00 + gb[i10] * w10 + gb[i01] * w01 + gb[i11] * w11;
    // (Pressure isn't carried along: the flow is slow beside the speed of sound, and carrying
    // it back along the flow doesn't keep its total, so a sealed space would leak.)
    gb2[i].w = gb[i].w;
    gc2[i] = gc[i00] * w00 + gc[i10] * w10 + gc[i01] * w01 + gc[i11] * w11;
    gd2[i] = gd[i00] * w00 + gd[i10] * w10 + gd[i01] * w01 + gd[i11] * w11;
    ge2[i] = ge[i00] * w00 + ge[i10] * w10 + ge[i01] * w01 + ge[i11] * w11;
    gf2[i] = gf[i00] * w00 + gf[i10] * w10 + gf[i01] * w01 + gf[i11] * w11;
}

// The flow beside a cell for its outflow: past a wall or the world's edge, the mirror of the
// cell's own (so no air crosses that face: none is made or lost there). Walls count as still
// here even when moving: particles jiggle (a water surface, settling sand), and taking that as
// walls slamming into the air would squeeze up pressure from nothing, which would shove them
// harder still.
fn ghost_flow(x: i32, y: i32, here: vec2f) -> vec2f {
    // (Past an edge that lets air through, the flow carries straight on across it, so wind
    // can blow in at one side and out at the other; part open, partly so.)
    if (!inside(x, y)) {
        let through = select(G.leak, 1.0, open_edge());
        return here * (2.0 * through - 1.0);
    }
    if (is_solid(x, y)) {
        return -here;
    }
    return vel[idx(x, y)];
}

@compute @workgroup_size(256)
fn spread(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if (i >= G.gx * G.gy) {
        return;
    }
    let c = cell_xy(i);
    if (is_solid(c.x, c.y)) {
        div[i] = 0.0;
        pa[i] = 0.0;
        return;
    }
    let vh = vel[i];
    let r = ghost_flow(c.x + 1, c.y, vh);
    let l = ghost_flow(c.x - 1, c.y, vh);
    let d = ghost_flow(c.x, c.y + 1, vh);
    let u = ghost_flow(c.x, c.y - 1, vh);
    let out = ((r.x - l.x) + (d.y - u.y)) * 0.5 / G.cell;
    let c2 = G.sound * G.sound;
    let from_edge = f32(min(min(c.x, i32(G.gx) - 1 - c.x), min(c.y, i32(G.gy) - 1 - c.y)));
    // (A looped world has no edge to the air outside.)
    let near = select(clamp(1.0 - from_edge / max(G.edge, 1.0), 0.0, 1.0), 0.0, looped());
    let held = gb[i].w * exp(-(G.fade + G.edge_fade * near) * G.dt);
    div[i] = held - G.dt * c2 * out + c2 * srcv[i].z;
    // (Starting from it: each pass keeps the total, so none of what came in is lost however
    // few passes there are; they spread it out.)
    pa[i] = div[i];
}

// One Jacobi pass of (1 + 4k) p - k (sum of the four beside) = div, k = (dt c / cell)^2; walls
// and the world's edge reflect (they take the cell's own pressure). A side open to the air
// outside (a leaky wall, a world with no edge) lets air out through it at the speed a wave
// carries it (pressure over c), which is what lets a wave pass on out rather than reflect:
// dt c / cell of the cell's pressure, in place of that side's k.
fn settle(i: u32, from_a: bool) {
    let c = cell_xy(i);
    if (is_solid(c.x, c.y)) {
        if (from_a) { pb[i] = 0.0; } else { pa[i] = 0.0; }
        return;
    }
    var here = 0.0;
    if (from_a) { here = pa[i]; } else { here = pb[i]; }
    var sum = 0.0;
    var open = 0.0;
    var offs = array<vec2i, 4>(vec2i(1, 0), vec2i(-1, 0), vec2i(0, 1), vec2i(0, -1));
    for (var k = 0; k < 4; k++) {
        let o = offs[k];
        let n = c + o;
        if (!inside(n.x, n.y)) {
            if (open_edge()) {
                open += 1.0;
            } else {
                // (The world's walls: with leaky walls, they leak as any other wall does.)
                open += G.leak;
                sum += here * (1.0 - G.leak);
            }
        } else if (is_solid(n.x, n.y)) {
            // (A leaky side: part open, part wall. Only solids marked 2 leak: not the Wall
            // material, liquids or powders.)
            let leak = select(0.0, G.leak, solid[idx(n.x, n.y)].x > 1.5);
            open += leak;
            sum += here * (1.0 - leak);
        } else if (from_a) {
            sum += pa[idx(n.x, n.y)];
        } else {
            sum += pb[idx(n.x, n.y)];
        }
    }
    let a = G.dt * G.sound / G.cell;
    let k = a * a;
    let c2 = G.sound * G.sound;
    // (No less than no air at all.)
    let next = max((div[i] + k * sum) / (1.0 + (4.0 - open) * k + open * a), -c2);
    if (from_a) { pb[i] = next; } else { pa[i] = next; }
}

@compute @workgroup_size(256)
fn settle_ab(@builtin(global_invocation_id) id: vec3u) {
    if (id.x < G.gx * G.gy) {
        settle(id.x, true);
    }
}

@compute @workgroup_size(256)
fn settle_ba(@builtin(global_invocation_id) id: vec3u) {
    if (id.x < G.gx * G.gy) {
        settle(id.x, false);
    }
}

fn p_at(x: i32, y: i32, here: f32) -> f32 {
    if (!inside(x, y) || is_solid(x, y)) {
        return here;
    }
    return pa[idx(x, y)];
}

// The flow pushed from high pressure to low, and the pressure kept for the next frame.
@compute @workgroup_size(256)
fn even_out(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if (i >= G.gx * G.gy) {
        return;
    }
    let c = cell_xy(i);
    if (is_solid(c.x, c.y)) {
        // (A filled cell holds the pressure beside it, so the flow carrying pressure past a
        // wall doesn't bring in nothing from it.)
        var sum = 0.0;
        var open = 0.0;
        var offs = array<vec2i, 4>(vec2i(1, 0), vec2i(-1, 0), vec2i(0, 1), vec2i(0, -1));
        for (var k = 0; k < 4; k++) {
            let n = c + offs[k];
            if (inside(n.x, n.y) && !is_solid(n.x, n.y)) {
                sum += pa[idx(n.x, n.y)];
                open += 1.0;
            }
        }
        gb[i].w = select(0.0, sum / max(open, 1.0), open > 0.0);
        return;
    }
    let here = pa[i];
    let g = vec2f(p_at(c.x + 1, c.y, here) - p_at(c.x - 1, c.y, here), p_at(c.x, c.y + 1, here) - p_at(c.x, c.y - 1, here)) * 0.5 / G.cell;
    vel[i] -= g * G.dt;
    gb[i].w = here;
}
