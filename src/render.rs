//! Smooth renderer.
//!
//! Everything is drawn as continuous bodies ("metaballs"): every particle is stamped as a
//! soft blob into an offscreen field texture (red = water, green = wall, blue = sand, alpha =
//! water foam), so touching particles' blobs add up and merge. Full-screen shaders then cut
//! the field at a threshold, which gives one smooth surface, and shade it: water gets darker
//! with depth, a bright surface rim, foam where it moves fast and some transparency; walls
//! become textured stone with lit bevelled edges; sand becomes one gritty mass. The sand's
//! grit comes from a second buffer where each grain stamps its own rotated speckle, so the
//! texture moves with the sand instead of sliding over it.

use crate::sim::{DIAMETER, Material, World};
use macroquad::miniquad::{BlendFactor, BlendState, BlendValue, Equation, PipelineParams};
use macroquad::prelude::*;
use macroquad::material::Material as Shader;

/// Splat size as a multiple of the particle diameter. Bigger blobs merge more.
const WATER_SPLAT: f32 = 2.6;
const WALL_SPLAT: f32 = 3.0;
const SAND_SPLAT: f32 = 3.0;
/// Spray: a loose particle (water, sand, ash...) with few others near it isn't drawn as part of
/// the body (as a blob, it read as a big drop, and a few together as froth): it is drawn as a
/// fine fleck, streaked the way it's flying. All spray with `SPRAY_ALONE` or fewer others within
/// a couple of diameters, none by `SPRAY_JOINED` (a body of water's surface has a dozen or
/// more), part of each between. (Env SPRAY_ALONE, SPRAY_JOINED.)
const SPRAY_ALONE: f32 = 3.0;
const SPRAY_JOINED: f32 = 9.0;
/// A spray fleck: how thick (diameters), and how long a streak it leaves (seconds of its
/// flight; at least a dot). (Env SPRAY_WIDTH, SPRAY_STREAK.)
const SPRAY_WIDTH: f32 = 0.45;
const SPRAY_STREAK: f32 = 0.025;
/// Field strength of one splat at its centre. The shaders cut the field at `T` (0.35), so a
/// lone droplet still shows as a small drop, while a body of water saturates.
const SPLAT_INTENSITY: f32 = 0.5;
/// Size of each sand grain's speckle stamp in the detail buffer, as a multiple of the
/// diameter. Big enough that neighbouring stamps overlap and leave no gaps.
const DETAIL_SIZE: f32 = 1.8;

const VERTEX: &str = r#"#version 100
attribute vec3 position;
attribute vec2 texcoord;
attribute vec4 color0;
varying highp vec2 uv;
varying lowp vec4 color;
uniform mat4 Model;
uniform mat4 Projection;
void main() {
    gl_Position = Projection * Model * vec4(position, 1);
    color = color0 / 255.0;
    uv = texcoord;
}
"#;

/// Plain colour, for drawing lines additively (plasma's sparks): light added, scaled by alpha.
const ADD_FRAG: &str = r#"#version 100
precision mediump float;
varying lowp vec4 color;
void main() {
    gl_FragColor = vec4(color.rgb * color.a, 1.0);
}
"#;

/// Additive stamp: the blob texture times the per-particle channel colour.
const SPLAT_FRAG: &str = r#"#version 100
precision mediump float;
varying highp vec2 uv;
varying lowp vec4 color;
uniform sampler2D Texture;
void main() {
    gl_FragColor = color * texture2D(Texture, uv).r;
}
"#;

/// Sand speckle stamp: the speckle texture times the grain's colour (normal blending).
const DETAIL_FRAG: &str = r#"#version 100
precision mediump float;
varying highp vec2 uv;
varying lowp vec4 color;
uniform sampler2D Texture;
void main() {
    gl_FragColor = color * texture2D(Texture, uv);
}
"#;

/// Shared by both composite shaders: field sampling, gradients, world position, noise.
const COMMON: &str = r#"#version 100
precision highp float;
varying highp vec2 uv;
varying lowp vec4 color;
uniform sampler2D Texture;
uniform vec2 texel;   // one field pixel, in texture coordinates
uniform vec2 world;   // world size in world units
uniform float up;     // +1 if world "up" is +v in the texture, -1 if it is -v
uniform float time;

const float T = 0.35;

// Sine-free hash (Dave Hoskins). The usual fract(sin(...)) hash loses precision on some
// GPUs at world-sized coordinates, which showed up as visible blocks.
float hash(vec2 p) {
    vec3 q = fract(vec3(p.xyx) * 0.1031);
    q += dot(q, q.yzx + 33.33);
    return fract((q.x + q.y) * q.z);
}
float vnoise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float a = hash(i);
    float b = hash(i + vec2(1.0, 0.0));
    float c = hash(i + vec2(0.0, 1.0));
    float d = hash(i + vec2(1.0, 1.0));
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}
// World position, y down.
vec2 world_pos() { return vec2(uv.x, up > 0.0 ? 1.0 - uv.y : uv.y) * world; }
// Field gradient in world orientation (x right, y down); it points into the body.
vec2 gradient(int channel) {
    vec4 gx = texture2D(Texture, uv + vec2(texel.x, 0.0)) - texture2D(Texture, uv - vec2(texel.x, 0.0));
    vec4 gy = texture2D(Texture, uv + vec2(0.0, texel.y)) - texture2D(Texture, uv - vec2(0.0, texel.y));
    if (channel == 0) return vec2(gx.r, -up * gy.r);
    if (channel == 1) return vec2(gx.g, -up * gy.g);
    return vec2(gx.b, -up * gy.b);
}
"#;

const WATER_FRAG: &str = r#"
// Water body field. Sand inside water counts as filled, so grains sitting in water don't
// punch bubble-like holes (with their own surface rims) into it. Outside water (w = 0)
// sand adds nothing.
float wet(vec4 f) { return f.r + min(f.b, 2.0 * f.r); }

// The water field averaged over a small disc (SMOOTH world units across, about a particle and
// a half): the surface is cut from this, so it runs smooth instead of showing every particle
// along it as a bump, and the rim along it has no streaks between particles. (Small enough
// that a lone drop still shows.)
const float SMOOTH = 1.2;
float smooth_wet() {
    vec2 r = vec2(SMOOTH) / world;
    float s = wet(texture2D(Texture, uv)) * 4.0;
    for (int k = 0; k < 8; k++) {
        float a = float(k) * 0.785398;
        vec2 o = vec2(cos(a), sin(a));
        vec2 o2 = vec2(cos(a + 0.392699), sin(a + 0.392699));
        s += wet(texture2D(Texture, uv + o * r * 0.5)) * 2.0;
        s += wet(texture2D(Texture, uv + o2 * r));
    }
    return s / 28.0;
}

void main() {
    vec4 f = texture2D(Texture, uv);
    float w = smooth_wet();
    float body = smoothstep(T - 0.04, T + 0.04, w);
    if (body <= 0.001) discard;

    // How deep below the surface: march upwards through the field.
    float depth = 0.0;
    for (int k = 1; k <= 16; k++) {
        vec2 q = uv + vec2(0.0, up * texel.y * 3.5 * float(k));
        depth += smoothstep(T - 0.1, T + 0.1, wet(texture2D(Texture, q)));
    }
    depth /= 16.0;

    vec3 shallow = vec3(0.20, 0.58, 0.92);
    vec3 deep = vec3(0.02, 0.13, 0.38);
    vec3 col = mix(shallow, deep, depth);

    // Surface: a bright rim along the edge of the body, lit from above.
    vec2 g = gradient(0);
    float gl = length(g);
    vec2 n = gl > 1e-5 ? -g / gl : vec2(0.0, -1.0);
    float rim = 1.0 - smoothstep(T, T + 0.22, w);
    float lit = max(dot(n, normalize(vec2(-0.35, -1.0))), 0.0);
    col += vec3(0.55, 0.82, 1.0) * rim * (0.3 + 0.7 * lit);

    // Gentle moving caustic shimmer inside the body.
    vec2 wp = world_pos();
    float shimmer = vnoise(wp * 0.35 + vec2(time * 0.6, time * 0.25)) * vnoise(wp * 0.7 - vec2(time * 0.4, 0.0));
    col += vec3(0.10, 0.16, 0.20) * shimmer * (1.0 - depth);

    // Foam where the water moves fast.
    float foam = clamp(f.a / max(wet(f), 0.001), 0.0, 1.0);
    col = mix(col, vec3(0.93, 0.97, 1.0), foam * 0.85);

    float alpha = mix(0.6, 0.94, depth);
    alpha = max(alpha, max(rim * 0.9, foam));
    gl_FragColor = vec4(col, alpha * body);
}
"#;

/// Sand as one joined mass with a gritty texture. The grit comes from the detail buffer,
/// where every grain stamped its own rotated speckle pattern, so it moves with the sand.
const SAND_FRAG: &str = r#"
uniform sampler2D Detail;

void main() {
    vec4 f = texture2D(Texture, uv);
    float s = f.b;

    // Detail buffer: red = speckle, green = the grain's overall tone, both weighted by
    // coverage in alpha.
    vec4 d = texture2D(Detail, uv);
    float grain = d.a > 0.02 ? clamp(d.r / d.a, 0.0, 1.0) : 0.5;
    float broad = d.a > 0.02 ? clamp(d.g / d.a, 0.0, 1.0) : 0.5;

    // Grainy outline: jitter the cut-off with the speckle, so the edge moves with the sand.
    float edge_t = T + (grain - 0.5) * 0.22;
    float body = smoothstep(edge_t - 0.03, edge_t + 0.03, s);
    if (body <= 0.001) discard;

    // How far below the pile's surface (march upwards through the field).
    float depth = 0.0;
    for (int k = 1; k <= 8; k++) {
        vec2 q = uv + vec2(0.0, up * texel.y * 3.0 * float(k));
        depth += smoothstep(T - 0.1, T + 0.1, texture2D(Texture, q).b);
    }
    depth /= 8.0;

    // Grit: each grain's own tone, then its speckle (mostly mid-tones, some dark mineral
    // specks and bright quartz glints, baked into the speckle stamp).
    vec3 col = mix(vec3(0.66, 0.50, 0.30), vec3(0.93, 0.80, 0.56), 0.35 + 0.45 * broad);
    col *= mix(0.55, 1.3, grain);

    // Light from above: a sunlit surface, shade deeper in the pile and on the underside.
    vec2 g = gradient(2);
    float gl = length(g);
    float rim = 1.0 - smoothstep(T, T + 0.3, s);
    float lit = gl > 1e-5 ? dot(-g / gl, normalize(vec2(-0.45, -1.0))) : 0.0;
    col *= 1.0 - 0.22 * depth;
    col *= 1.0 + 0.28 * max(lit, 0.0) * rim;
    col *= 1.0 - 0.3 * max(-lit, 0.0) * rim;
    gl_FragColor = vec4(min(col, vec3(1.0)), body);
}
"#;

const STONE_FRAG: &str = r#"
void main() {
    vec4 f = texture2D(Texture, uv);
    float k = f.g;
    float body = smoothstep(T - 0.04, T + 0.04, k);
    if (body <= 0.001) discard;

    vec2 wp = world_pos();
    float n = vnoise(wp * 0.6) * 0.5 + vnoise(wp * 2.2) * 0.3 + vnoise(wp * 7.0) * 0.2;
    vec3 col = mix(vec3(0.27, 0.28, 0.31), vec3(0.50, 0.51, 0.55), n);

    // Bevel: edges facing the top-left catch the light, the others fall into shadow.
    vec2 g = gradient(1);
    float gl = length(g);
    float edge = 1.0 - smoothstep(T, T + 0.45, k);
    float lit = gl > 1e-5 ? dot(-g / gl, normalize(vec2(-1.0, -1.0))) : 0.0;
    col *= 1.0 + 0.45 * lit * edge;
    col *= 0.8 + 0.2 * smoothstep(T, 1.0, k);
    gl_FragColor = vec4(col, body);
}
"#;

/// Ice: translucent pale blue with bright, lit edges. Reads the second field (red = ice).
const ICE_FRAG: &str = r#"
void main() {
    vec4 f = texture2D(Texture, uv);
    float k = f.r;
    float body = smoothstep(T - 0.03, T + 0.03, k);
    if (body <= 0.001) discard;
    vec2 g = gradient(0);
    float gl = length(g);
    float rim = 1.0 - smoothstep(T, T + 0.35, k);
    float lit = gl > 1e-5 ? dot(-g / gl, normalize(vec2(-0.5, -1.0))) : 0.0;
    float inner = smoothstep(T, 1.0, k);
    vec3 col = mix(vec3(0.80, 0.93, 1.0), vec3(0.50, 0.74, 0.90), inner);
    col += vec3(0.85, 0.95, 1.0) * rim * (0.25 + 0.55 * max(lit, 0.0));
    col *= 1.0 - 0.2 * max(-lit, 0.0) * rim;
    float alpha = mix(0.78, 0.97, rim);
    gl_FragColor = vec4(min(col, vec3(1.0)), alpha * body);
}
"#;

/// Snow (loose ice and tiny chunks): matte bright white with powdery grit, bluish shade deeper
/// in a drift, a rough edge and the odd sparkle. Third field: red = snow. The grit comes from
/// the detail buffer, where every snow particle stamps its own speckle, so it moves with the
/// flakes.
const SNOW_FRAG: &str = r#"
uniform sampler2D Detail;

void main() {
    vec4 f = texture2D(Texture, uv);
    float s = f.r;
    vec4 d = texture2D(Detail, uv);
    float grain = d.a > 0.02 ? clamp(d.r / d.a, 0.0, 1.0) : 0.5;
    float edge_t = T + (grain - 0.5) * 0.22;
    float body = smoothstep(edge_t - 0.03, edge_t + 0.03, s);
    if (body <= 0.001) discard;

    float depth = 0.0;
    for (int k = 1; k <= 8; k++) {
        vec2 q = uv + vec2(0.0, up * texel.y * 3.0 * float(k));
        depth += smoothstep(T - 0.1, T + 0.1, texture2D(Texture, q).r);
    }
    depth /= 8.0;

    vec2 g = gradient(0);
    float gl = length(g);
    float rim = 1.0 - smoothstep(T, T + 0.35, s);
    float lit = gl > 1e-5 ? dot(-g / gl, normalize(vec2(-0.45, -1.0))) : 0.0;
    vec3 col = vec3(0.94, 0.97, 1.0) * mix(0.88, 1.03, grain);
    col = mix(col, vec3(0.72, 0.82, 0.95), depth * 0.35);
    col *= 1.0 + 0.1 * max(lit, 0.0) * rim;
    col *= 1.0 - 0.25 * max(-lit, 0.0) * rim;
    if (grain > 0.94) col = vec3(1.0);
    gl_FragColor = vec4(min(col, vec3(1.0)), body);
}
"#;

/// Lava: glowing where hot, darkening to a crust at the surface and as it cools. Second
/// field: green = lava, alpha = heat glow. The swirls come from the third field's green
/// channel, where each lava particle stamped its own random tone, so they flow with the lava.
const LAVA_FRAG: &str = r#"
uniform sampler2D Extra;
uniform sampler2D Glassy;

void main() {
    vec4 f = texture2D(Texture, uv);
    float l = f.g;
    float body = smoothstep(T - 0.04, T + 0.04, l);
    if (body <= 0.001) discard;
    float hot = clamp(f.a / max(l, 0.001), 0.0, 1.0);
    float flow = clamp(texture2D(Extra, uv).g / max(l, 0.001), 0.0, 1.0);
    flow = smoothstep(0.2, 0.8, flow);
    float rim = 1.0 - smoothstep(T, T + 0.3, l);
    float heat = clamp(hot * (0.55 + 0.5 * flow) - rim * 0.35, 0.0, 1.0);
    vec3 col = mix(vec3(0.16, 0.05, 0.03), vec3(0.85, 0.20, 0.03), smoothstep(0.0, 0.45, heat));
    col = mix(col, vec3(1.0, 0.72, 0.22), smoothstep(0.45, 0.85, heat));
    col = mix(col, vec3(1.0, 0.97, 0.75), smoothstep(0.85, 1.0, heat));
    // Molten glass (fourth field, blue): brighter, more golden, and slightly see-through.
    float glass = clamp(texture2D(Glassy, uv).b / max(l, 0.001), 0.0, 1.0);
    vec3 gcol = mix(vec3(0.75, 0.32, 0.06), vec3(1.0, 0.80, 0.30), smoothstep(0.0, 0.6, heat));
    gcol = mix(gcol, vec3(1.0, 0.97, 0.80), smoothstep(0.6, 1.0, heat));
    col = mix(col, gcol, glass);
    gl_FragColor = vec4(col, body * mix(1.0, 0.85, glass));
}
"#;

/// Stone that moves (rock bodies and rubble): grey-brown rock whose grain comes from the
/// detail buffer, so the texture travels with the stone, unlike the fixed pattern of walls.
/// Fourth field: red = stone.
const ROCK_FRAG: &str = r#"
uniform sampler2D Detail;

void main() {
    vec4 f = texture2D(Texture, uv);
    float k = f.r;
    float body = smoothstep(T - 0.04, T + 0.04, k);
    if (body <= 0.001) discard;
    vec4 d = texture2D(Detail, uv);
    float grain = d.a > 0.02 ? clamp(d.r / d.a, 0.0, 1.0) : 0.5;
    float broad = d.a > 0.02 ? clamp(d.g / d.a, 0.0, 1.0) : 0.5;
    // (Pale sandy grey-brown, like its gravel, a shade darker so loose bits still show.)
    vec3 col = mix(vec3(0.46, 0.44, 0.40), vec3(0.70, 0.67, 0.61), 0.3 + 0.5 * broad);
    col *= mix(0.75, 1.2, grain);
    vec2 g = gradient(0);
    float gl = length(g);
    float edge = 1.0 - smoothstep(T, T + 0.45, k);
    float lit = gl > 1e-5 ? dot(-g / gl, normalize(vec2(-1.0, -1.0))) : 0.0;
    col *= 1.0 + 0.4 * lit * edge;
    gl_FragColor = vec4(min(col, vec3(1.0)), body);
}
"#;

/// Glass: clear with a faint green tint, bright edges and a soft sheen, so what is behind it
/// shows through. Fourth field: green = glass.
const GLASS_FRAG: &str = r#"
void main() {
    vec4 f = texture2D(Texture, uv);
    float k = f.g;
    float body = smoothstep(T - 0.03, T + 0.03, k);
    if (body <= 0.001) discard;
    vec2 g = gradient(1);
    float gl = length(g);
    float rim = 1.0 - smoothstep(T, T + 0.3, k);
    float lit = gl > 1e-5 ? dot(-g / gl, normalize(vec2(-0.5, -1.0))) : 0.0;
    vec2 wp = world_pos();
    float sheen = vnoise(wp * 0.15 + vec2(wp.y * 0.05, 0.0)) * 0.12;
    vec3 col = vec3(0.62, 0.82, 0.78);
    col += vec3(0.9, 1.0, 0.95) * (rim * (0.35 + 0.5 * max(lit, 0.0)) + sheen);
    float alpha = mix(0.5, 0.92, rim) + sheen;
    gl_FragColor = vec4(min(col, vec3(1.0)), clamp(alpha, 0.0, 1.0) * body);
}
"#;

/// Wood: warm brown with a grain that moves with it (detail buffer), darkening to charcoal as
/// it burns. Fifth field: red = wood, alpha = how charred (weighted).
const WOOD_FRAG: &str = r#"
uniform sampler2D Detail;

void main() {
    vec4 f = texture2D(Texture, uv);
    float k = f.r;
    float body = smoothstep(T - 0.04, T + 0.04, k);
    if (body <= 0.001) discard;
    vec4 d = texture2D(Detail, uv);
    float grain = d.a > 0.02 ? clamp(d.r / d.a, 0.0, 1.0) : 0.5;
    float broad = d.a > 0.02 ? clamp(d.g / d.a, 0.0, 1.0) : 0.5;
    float charred = clamp(f.a / max(k, 0.001), 0.0, 1.0);
    vec3 col = mix(vec3(0.42, 0.25, 0.12), vec3(0.66, 0.45, 0.25), 0.3 + 0.5 * broad);
    col *= mix(0.8, 1.15, grain);
    col = mix(col, vec3(0.07, 0.05, 0.04), smoothstep(0.05, 0.8, charred));
    vec2 g = gradient(0);
    float gl = length(g);
    float edge = 1.0 - smoothstep(T, T + 0.45, k);
    float lit = gl > 1e-5 ? dot(-g / gl, normalize(vec2(-1.0, -1.0))) : 0.0;
    col *= 1.0 + 0.35 * lit * edge;
    gl_FragColor = vec4(min(col, vec3(1.0)), body);
}
"#;

/// Oil: dark amber, a little see-through, with a glossy edge. Fifth field: green = oil.
const OIL_FRAG: &str = r#"
void main() {
    vec4 f = texture2D(Texture, uv);
    float k = f.g;
    float body = smoothstep(T - 0.04, T + 0.04, k);
    if (body <= 0.001) discard;
    vec2 g = gradient(1);
    float gl = length(g);
    float rim = 1.0 - smoothstep(T, T + 0.25, k);
    float lit = gl > 1e-5 ? dot(-g / gl, normalize(vec2(-0.4, -1.0))) : 0.0;
    vec3 col = mix(vec3(0.30, 0.20, 0.06), vec3(0.12, 0.07, 0.02), smoothstep(T, 1.0, k));
    col += vec3(0.85, 0.70, 0.35) * rim * max(lit, 0.0) * 0.8;
    gl_FragColor = vec4(min(col, vec3(1.0)), body * 0.92);
}
"#;

/// Ash: a pale grey powder with a fine grit (detail buffer). Fifth field: blue = ash.
const ASH_FRAG: &str = r#"
uniform sampler2D Detail;

void main() {
    vec4 f = texture2D(Texture, uv);
    float s = f.b;
    vec4 d = texture2D(Detail, uv);
    float grain = d.a > 0.02 ? clamp(d.r / d.a, 0.0, 1.0) : 0.5;
    float edge_t = T + (grain - 0.5) * 0.25;
    float body = smoothstep(edge_t - 0.03, edge_t + 0.03, s);
    if (body <= 0.001) discard;
    vec3 col = vec3(0.60, 0.59, 0.57) * mix(0.8, 1.15, grain);
    gl_FragColor = vec4(col, body);
}
"#;

/// The newer materials, one pass each (see `GENERIC`): the field's red is where the material
/// is, `base` its colour, and `kind` how it looks: 0 metal (brushed, with a bright bevel), 1
/// rubber (matte), 2 fabric (a woven check), 3 string (fibrous), 4 wax (creamy, a little
/// see-through), 5 powder (gritty), 6 molten metal (glossy, with highlights drifting over it;
/// its heat glow comes from the glow pass), 7 clone, 8 void, 9 brick, 11 ceramic, 12 vapour (and the
/// everyday gases, faintly), 13 a clear liquid, 14 battery, 15 lamp, 16 laser, 17 molten wax, 18 molten rubber,
/// 19 frost (frozen gases), 20 coal.
const GENERIC_FRAG: &str = r#"
uniform vec3 base;
uniform float kind;

uniform sampler2D Detail;

void main() {
    vec4 f = texture2D(Texture, uv);
    float k = f.r;
    // (Vapour is a soft haze.)
    float body = kind > 11.5 && kind < 12.5 ? smoothstep(T - 0.25, T + 0.3, k) : smoothstep(T - 0.04, T + 0.04, k);
    if (body <= 0.001) discard;
    vec2 wp = world_pos();
    // The texture each particle stamped (it moves with the material); 0.5 where none did.
    vec4 d = texture2D(Detail, uv);
    float grain = d.a > 0.02 ? clamp(d.r / d.a, 0.0, 1.0) : 0.5;
    vec2 g = gradient(0);
    float gl = length(g);
    float lit = gl > 1e-5 ? dot(-g / gl, normalize(vec2(-1.0, -1.0))) : 0.0;
    float edge = 1.0 - smoothstep(T, T + 0.45, k);
    vec3 col = base;
    float a = body;
    if (kind < 0.5) {
        col *= 0.82 + 0.34 * grain;
        col *= 1.0 + 0.6 * lit * edge;
        col += vec3(0.3) * pow(max(lit, 0.0), 4.0) * edge;
    } else if (kind < 1.5) {
        col *= 1.0 + 0.25 * lit * edge;
    } else if (kind < 2.5) {
        col *= 0.8 + 0.3 * grain;
        col *= 1.0 + 0.2 * lit * edge;
    } else if (kind < 3.5) {
        col *= 0.88 + 0.24 * vnoise(wp * 4.0);
    } else if (kind < 4.5) {
        col *= 0.95 + 0.08 * smoothstep(T, 1.0, k);
        col *= 1.0 + 0.15 * lit * edge;
        a *= 0.93;
    } else if (kind < 5.5) {
        col *= 0.74 + 0.5 * grain;
    } else if (kind < 6.5) {
        float n = vnoise(vec2(wp.x * 0.4 + time * 0.6, wp.y * 0.4));
        col *= 0.9 + 0.2 * n;
        col += vec3(0.35) * pow(max(lit, 0.0), 3.0) * edge;
    } else if (kind > 19.5) {
        // Coal: near black, its facets catching the light in a dull glassy sheen (still,
        // unlike frost's twinkle), with a bevel where it was broken.
        col *= 0.75 + 0.5 * grain;
        col *= 1.0 + 0.5 * lit * edge;
        col += vec3(0.16, 0.16, 0.18) * smoothstep(0.78, 0.95, grain);
        col += vec3(0.18) * pow(max(lit, 0.0), 5.0) * edge;
    } else if (kind > 18.5) {
        // Frost (solid oxygen and hydrogen, dry ice): pale crystals, faceted by each
        // particle's own speckle, with glints that twinkle where the light catches a facet.
        col *= 0.88 + 0.22 * grain;
        col *= 1.0 + 0.35 * lit * edge;
        float glint = smoothstep(0.86, 0.98, grain) * (0.5 + 0.5 * sin(time * 5.0 + grain * 60.0));
        col += vec3(0.45) * glint;
        a *= 0.92;
    } else if (kind > 17.5) {
        // Molten rubber: shiny black goo, slowly churning, glossy highlights on its surface.
        float churn = vnoise(wp * 0.5 + vec2(time * 0.25, time * 0.15));
        col *= 0.8 + 0.4 * churn;
        col += vec3(0.32) * pow(max(lit, 0.0), 6.0) * edge;
        col += vec3(0.06) * smoothstep(0.7, 0.95, churn);
    } else if (kind > 16.5) {
        // Molten wax: a warm, glossy, see-through liquid, flowing.
        float flow = vnoise(vec2(wp.x * 0.6, wp.y * 0.4 - time * 0.8));
        col = mix(col * 1.05, vec3(1.0, 0.93, 0.72), 0.15 + 0.1 * flow);
        col += vec3(0.3) * pow(max(lit, 0.0), 5.0) * edge;
        a *= 0.8;
    } else if (kind > 15.5) {
        // Laser: a dark casing with a red lens glowing in the middle.
        float inner = smoothstep(T + 0.15, T + 0.5, k);
        col = mix(vec3(0.16, 0.17, 0.2), base * (1.1 + 0.2 * sin(time * 6.0)), inner);
        col *= 1.0 + 0.4 * lit * edge;
    } else if (kind > 14.5) {
        // Lamp: lit up, a warm glow brightest inside.
        float inner = smoothstep(T, T + 0.5, k);
        col = mix(base * 0.8, vec3(1.0, 0.99, 0.92), inner);
    } else if (kind > 13.5) {
        // Battery: a dark casing banded with its colour, terminals bright at the edge.
        float band = smoothstep(0.4, 0.5, abs(fract(wp.x * 0.25) - 0.5) * 2.0);
        float inner = smoothstep(T + 0.1, T + 0.4, k);
        col = mix(vec3(0.20, 0.21, 0.24), base, inner * band);
        col *= 1.0 + 0.4 * lit * edge;
    } else if (kind > 12.5) {
        // A clear, cold liquid (liquid oxygen, hydrogen): glossy and see-through.
        col *= 1.0 + 0.45 * lit * edge;
        col += vec3(0.25) * pow(max(lit, 0.0), 5.0) * edge;
        a *= 0.75;
    } else if (kind > 11.5) {
        // Gas and vapour: a see-through haze of its colour, puffy with the shades its particles
        // stamped (green: each one's tone), so the puffs drift with the gas itself; thickest
        // where the gas is densest.
        float puff = clamp(f.g / max(k, 1e-3), 0.0, 1.0);
        float thick = smoothstep(T - 0.25, T + 0.9, k);
        col *= 0.8 + 0.35 * puff;
        a *= (0.2 + 0.35 * puff) * (0.55 + 0.45 * thick);
    } else if (kind > 10.5) {
        // Ceramic: smooth and glazed, a faint speckle and a glossy highlight at the edge.
        col *= 0.95 + 0.1 * grain;
        col *= 1.0 + 0.3 * lit * edge;
        col += vec3(0.3) * pow(max(lit, 0.0), 6.0) * edge;
    } else if (kind > 8.5) {
        // Brick: each brick its own shade (its stamped tone), grey mortar between them (green:
        // how much of what is here is mortar), a bevel at the edge.
        float mortar = smoothstep(0.55, 0.85, f.g / max(k, 1e-3));
        col *= 0.8 + 0.45 * grain;
        col = mix(col, vec3(0.52, 0.50, 0.46) * (0.9 + 0.2 * vnoise(wp * 3.0)), mortar);
        col *= 1.0 + 0.5 * lit * edge;
    } else {
        // Clone (7) / void (8): metal with a moving hatch of its colour, flowing out of a clone
        // and into a void (like the pumps).
        float dir = kind < 7.5 ? 1.0 : -1.0;
        float hatch = smoothstep(0.35, 0.5, abs(fract((wp.x + wp.y) * 0.25 - dir * time * 1.5) - 0.5));
        float inner = smoothstep(T + 0.1, T + 0.4, k);
        col = mix(vec3(0.42, 0.44, 0.48), base, inner * (0.55 + 0.45 * hatch));
        col *= 1.0 + 0.4 * lit * edge;
    }
    gl_FragColor = vec4(min(col, vec3(1.0)), a);
}
"#;

/// The materials drawn by `GENERIC_FRAG`: (material, look, blob size).
const GENERIC: [(Material, f32, f32); 59] = [
    (Material::String, 3.0, 1.8),
    (Material::Fabric, 2.0, 2.6),
    (Material::Rubber, 1.0, 3.0),
    (Material::Wax, 4.0, 3.0),
    (Material::MoltenWax, 17.0, 2.8),
    (Material::Iron, 0.0, 3.0),
    (Material::Steel, 0.0, 3.0),
    (Material::Copper, 0.0, 3.0),
    (Material::Tin, 0.0, 3.0),
    (Material::Bronze, 0.0, 3.0),
    (Material::MoltenIron, 6.0, 2.8),
    (Material::MoltenSteel, 6.0, 2.8),
    (Material::MoltenCopper, 6.0, 2.8),
    (Material::MoltenTin, 6.0, 2.8),
    (Material::MoltenBronze, 6.0, 2.8),
    (Material::Rust, 5.0, 2.6),
    (Material::MoltenRubber, 18.0, 2.9),
    (Material::Clone, 7.0, 3.0),
    (Material::Void, 8.0, 3.0),
    (Material::Brick, 9.0, 3.0),
    (Material::Ceramic, 11.0, 3.0),
    (Material::MoltenCeramic, 6.0, 2.8),
    (Material::FrozenOil, 4.0, 3.0),
    (Material::GlassVapour, 12.0, 4.5),
    (Material::RockVapour, 12.0, 4.5),
    (Material::IronVapour, 12.0, 4.5),
    (Material::SteelVapour, 12.0, 4.5),
    (Material::CopperVapour, 12.0, 4.5),
    (Material::TinVapour, 12.0, 4.5),
    (Material::BronzeVapour, 12.0, 4.5),
    (Material::WaxVapour, 12.0, 4.5),
    (Material::OilVapour, 12.0, 4.5),
    (Material::CeramicVapour, 12.0, 4.5),
    (Material::Oxygen, 12.0, 4.5),
    (Material::LiquidOxygen, 13.0, 2.8),
    (Material::SolidOxygen, 19.0, 3.0),
    (Material::Hydrogen, 12.0, 4.5),
    (Material::LiquidHydrogen, 13.0, 2.8),
    (Material::SolidHydrogen, 19.0, 3.0),
    (Material::Coal, 20.0, 3.0),
    (Material::CoalDust, 5.0, 2.6),
    (Material::CarbonVapour, 12.0, 4.5),
    (Material::DryIce, 19.0, 3.0),
    (Material::CarbonDioxide, 12.0, 4.5),
    (Material::Battery, 14.0, 3.0),
    (Material::Lamp, 15.0, 3.0),
    (Material::Laser, 16.0, 3.0),
    (Material::Helium, 12.0, 4.5),
    (Material::LiquidHelium, 13.0, 2.8),
    (Material::SuperfluidHelium, 13.0, 2.8),
    (Material::SolidHelium, 19.0, 3.0),
    (Material::Acid, 13.0, 2.8),
    (Material::Lye, 13.0, 2.8),
    (Material::SaltWater, 13.0, 2.8),
    (Material::Salt, 5.0, 2.6),
    (Material::Sodium, 0.0, 3.0),
    (Material::MoltenSodium, 6.0, 2.8),
    (Material::Chlorine, 12.0, 4.5),
    (Material::PressedIce, 19.0, 3.0),
];

/// Gunpowder, TNT and the pumps. Sixth field: red = gunpowder, green = TNT, blue = pump or
/// vacuum, alpha = how much of that is a pump (the rest is a vacuum).
const BLAST_FRAG: &str = r#"
uniform sampler2D Detail;

vec2 grad(int c) {
    vec4 gx = texture2D(Texture, uv + vec2(texel.x, 0.0)) - texture2D(Texture, uv - vec2(texel.x, 0.0));
    vec4 gy = texture2D(Texture, uv + vec2(0.0, texel.y)) - texture2D(Texture, uv - vec2(0.0, texel.y));
    if (c == 0) return vec2(gx.r, -up * gy.r);
    if (c == 1) return vec2(gx.g, -up * gy.g);
    return vec2(gx.b, -up * gy.b);
}

float lit(vec2 g) {
    float gl = length(g);
    return gl > 1e-5 ? dot(-g / gl, normalize(vec2(-1.0, -1.0))) : 0.0;
}

void main() {
    vec4 f = texture2D(Texture, uv);
    vec2 wp = world_pos();
    // Pick whichever is strongest here.
    float k = max(f.r, max(f.g, f.b));
    float body = smoothstep(T - 0.04, T + 0.04, k);
    if (body <= 0.001) discard;
    float edge = 1.0 - smoothstep(T, T + 0.45, k);
    vec3 col;
    if (f.r >= f.g && f.r >= f.b) {
        // Gunpowder: near-black grit with a faint grey sparkle.
        vec4 d = texture2D(Detail, uv);
        float grain = d.a > 0.02 ? clamp(d.r / d.a, 0.0, 1.0) : 0.5;
        col = vec3(0.16, 0.155, 0.15) * mix(0.7, 1.45, grain);
        col *= 1.0 + 0.25 * lit(grad(0)) * edge;
    } else if (f.g >= f.b) {
        // TNT: a red block with a pale bevel, its grain stamped per particle (it moves with it).
        vec4 d = texture2D(Detail, uv);
        float grain = d.a > 0.02 ? clamp(d.r / d.a, 0.0, 1.0) : 0.5;
        col = vec3(0.72, 0.13, 0.10) * mix(0.82, 1.1, grain);
        col *= 1.0 + 0.45 * lit(grad(1)) * edge;
    } else {
        // Pump / vacuum: metal with a moving hatch, red flowing out or blue flowing in.
        float pump = clamp(f.a / max(f.b, 1e-3), 0.0, 1.0);
        vec3 tint = mix(vec3(0.25, 0.45, 0.85), vec3(0.85, 0.32, 0.25), pump);
        float dir = pump > 0.5 ? 1.0 : -1.0;
        float hatch = smoothstep(0.35, 0.5, abs(fract((wp.x + wp.y) * 0.25 - dir * time * 1.5) - 0.5));
        float inner = smoothstep(T + 0.1, T + 0.4, k);
        col = mix(vec3(0.42, 0.44, 0.48), tint, inner * (0.55 + 0.45 * hatch));
        col *= 1.0 + 0.4 * lit(grad(2)) * edge;
    }
    gl_FragColor = vec4(min(col, vec3(1.0)), body);
}
"#;

/// Fire, from the air field (see flame.rs): red = flame, green = smoke, blue = air heat, alpha
/// = plasma's flame (the same flicker, coloured violet to white-blue). The
/// field is already one continuous, swirling flame; this adds fine flicker that rises through
/// it and colours it by how much flame there is: a white-yellow core, yellow, orange, then a
/// see-through deep red at the tips, with a warm glow from the hot air around it. Drawn
/// additively.
const FLAME_FRAG: &str = r#"
void main() {
    vec4 f = texture2D(Texture, uv);
    float d = f.r;
    float heat = f.b;
    // (Plasma's flame, softened over its neighbours so it is smooth.)
    vec2 o = texel * 0.75;
    float pl = f.a * 0.25
        + (texture2D(Texture, uv + vec2(o.x, 0.0)).a + texture2D(Texture, uv - vec2(o.x, 0.0)).a
         + texture2D(Texture, uv + vec2(0.0, o.y)).a + texture2D(Texture, uv - vec2(0.0, o.y)).a) * 0.125
        + (texture2D(Texture, uv + o).a + texture2D(Texture, uv - o).a
         + texture2D(Texture, uv + vec2(o.x, -o.y)).a + texture2D(Texture, uv + vec2(-o.x, o.y)).a) * 0.0625;
    if (d < 0.003 && heat < 0.01 && pl < 0.003) discard;
    vec2 wp = world_pos();
    float n = vnoise(vec2(wp.x * 0.6, wp.y * 0.35 + time * 6.0)) * 0.6
            + vnoise(vec2(wp.x * 1.6, wp.y * 1.0 + time * 11.0)) * 0.4;
    float v = clamp(d * (0.7 + 0.6 * n) * 1.5, 0.0, 1.6);
    vec3 col = vec3(0.55, 0.06, 0.02) * smoothstep(0.0, 0.2, v);
    col = mix(col, vec3(1.0, 0.40, 0.06), smoothstep(0.15, 0.5, v));
    col = mix(col, vec3(1.0, 0.75, 0.22), smoothstep(0.5, 0.95, v));
    col = mix(col, vec3(1.0, 0.96, 0.82), smoothstep(0.95, 1.4, v));
    float a = smoothstep(0.0, 0.35, v);
    // Plasma's flame: the same flicker, from a see-through deep violet at its tips through
    // violet and lavender to a blue-white core.
    float pv = clamp(pl * (0.7 + 0.6 * n) * 1.5, 0.0, 1.6);
    vec3 pc = vec3(0.30, 0.04, 0.55) * smoothstep(0.0, 0.2, pv);
    pc = mix(pc, vec3(0.62, 0.25, 1.0), smoothstep(0.15, 0.5, pv));
    pc = mix(pc, vec3(0.80, 0.62, 1.0), smoothstep(0.5, 0.95, pv));
    pc = mix(pc, vec3(0.95, 0.78, 1.0), smoothstep(0.95, 1.4, pv));
    float pa = smoothstep(0.0, 0.35, pv);
    // The hot air glows warm, or violet around plasma.
    vec3 tint = mix(vec3(1.0, 0.42, 0.10), vec3(0.55, 0.30, 1.0), smoothstep(0.0, 0.02, pl));
    vec3 glow = tint * smoothstep(0.05, 0.9, heat) * 0.18;
    gl_FragColor = vec4(col * a + pc * pa + glow, 1.0);
}
"#;

/// Plasma's body (drawn additively, under its flame): a bright violet glow, brightest where
/// it is thickest, with soft wavy bands of light flowing through it (ridged noise, gently
/// warped). Red = how much plasma is here. Its flame comes from the air (see `FLAME_FRAG`).
const PLASMA_FRAG: &str = r#"
float ridge(vec2 p) { return 1.0 - abs(vnoise(p) * 2.0 - 1.0); }

void main() {
    float d = texture2D(Texture, uv).r;
    if (d < 0.01) discard;
    vec2 wp = world_pos();
    vec2 warp = vec2(vnoise(wp * 0.3 + vec2(time * 0.9, 0.0)), vnoise(wp * 0.3 + vec2(0.0, -time * 1.1))) * 2.2;
    vec2 q = wp * 0.5 + warp;
    float w1 = pow(ridge(q + vec2(0.0, -time * 1.8)), 5.0);
    float w2 = pow(ridge(q * 1.7 + vec2(time * 1.3, time * 0.6)), 7.0);
    float waves = w1 + 0.6 * w2;
    float n = vnoise(vec2(wp.x * 0.5, wp.y * 0.5 - time * 2.0));
    float body = smoothstep(0.0, 0.5, d) * (0.7 + 0.3 * n);
    float core = smoothstep(0.35, 1.0, min(d, 1.0)) * 0.7;
    vec3 col = vec3(0.26, 0.07, 0.52) * body;
    col += vec3(0.40, 0.18, 0.70) * core * (0.6 + 0.4 * n);
    col += vec3(0.80, 0.72, 1.0) * waves * smoothstep(0.1, 0.55, d) * 0.55;
    // (Dimmed, so its flame's tongues show through it.)
    gl_FragColor = vec4(col * 0.65, 1.0);
}
"#;

/// Light (see light.rs): every photon was stamped into a field of its own as a soft streak of
/// its colour, added up. Here that is blurred a little and drawn as added light, brighter
/// where more of it overlaps (and whiter, where every colour does), so a beam is one glowing
/// band and a prism's rainbow a smooth fan of colour.
const LIGHT_FRAG: &str = r#"
void main() {
    // The beam itself: a tight blur.
    vec3 core = vec3(0.0);
    float total = 0.0;
    for (int i = -2; i <= 2; i++) {
        for (int j = -2; j <= 2; j++) {
            float w = exp(-0.35 * float(i * i + j * j));
            core += texture2D(Texture, uv + vec2(float(i), float(j)) * texel * 2.0).rgb * w;
            total += w;
        }
    }
    core /= total;
    // Its glow: light gathered from a wide ring round it (bloom).
    vec3 halo = vec3(0.0);
    for (int k = 0; k < 16; k++) {
        float a = float(k) * 0.3927;
        vec2 d = vec2(cos(a), sin(a));
        halo += texture2D(Texture, uv + d * texel * 7.0).rgb;
        halo += texture2D(Texture, uv + d * texel * 15.0).rgb * 0.6;
    }
    halo /= 25.6;
    vec3 acc = core * 1.2 + halo * 1.1;
    if (acc.r + acc.g + acc.b < 0.003) discard;
    // A shimmer running along the rays.
    vec2 wp = world_pos();
    float shimmer = 0.88 + 0.24 * vnoise(wp * 0.35 + vec2(time * 2.5, -time * 1.7));
    // Bright light goes white at its heart; the glow keeps its colour.
    vec3 col = 1.0 - exp(-acc * 4.0 * shimmer);
    col += vec3(1.0) * smoothstep(0.35, 1.2, core.r + core.g + core.b) * 0.25;
    gl_FragColor = vec4(col, 1.0);
}
"#;

/// Smoke in the air field (green): a soft dark haze that drifts and thins.
/// The GPU engine's air: red = steam, green = rock vapour, blue = glass vapour. Steam is a soft
/// white haze in slow-moving puffs; the vapours glow, rock's orange and glass's a paler gold.
const GAS_FRAG: &str = r#"
void main() {
    vec4 f = texture2D(Texture, uv);
    float steam = f.r;
    float vap = f.g + f.b;
    if (steam < 0.004 && vap < 0.004) discard;
    vec2 wp = world_pos();
    float puff = vnoise(wp * 0.12 + vec2(0.0, time * 0.25)) * 0.6 + vnoise(wp * 0.31 - vec2(time * 0.15, 0.0)) * 0.4;
    // Hot steam is clear vapour, faint; cooled it turns to cloud, thick and white, with puffy
    // edges (a cloud hangs at about a sixth of a drop's worth in each cell before it rains, so
    // it is full white well before that). (Thin steam still shows: a wisp spread over many
    // cells is little in each.)
    float full = mix(0.45, 0.18, f.a);
    float body = pow(smoothstep(0.003, full, steam), mix(0.6, 0.8, f.a));
    float edge = smoothstep(0.25, 0.75, body + (puff - 0.5) * 0.6 * f.a);
    float haze = body * (0.3 + 0.35 * puff);
    float a_s = mix(haze * 0.8, max(haze, min(edge * (0.75 + 0.25 * puff), 0.95)), f.a);
    float a_v = smoothstep(0.01, 0.6, vap) * (0.45 + 0.35 * puff);
    vec3 vc = mix(vec3(1.0, 0.42, 0.10), vec3(1.0, 0.86, 0.45), f.b / max(vap, 0.001));
    float a = max(a_s, a_v);
    vec3 sc = mix(vec3(0.82, 0.85, 0.90), vec3(0.97, 0.98, 1.0) * (0.86 + 0.14 * puff), f.a);
    vec3 col = (sc * a_s + vc * a_v) / max(a_s + a_v, 0.001);
    gl_FragColor = vec4(col, a);
}
"#;

/// Oxygen, hydrogen and carbon dioxide in the air (GPU engine; red, green, blue = how much of
/// each). Oxygen and hydrogen are clear in life, so here only a faint tint shows where they
/// are: oxygen pale blue, hydrogen a pale shimmer; carbon dioxide a low white haze (it is cold
/// off dry ice, and fogs). Helium (alpha): a faint pink shimmer.
const AIR_TINT_FRAG: &str = r#"
void main() {
    vec4 f = texture2D(Texture, uv);
    if (f.r + f.g + f.b + f.a < 0.01) discard;
    vec2 wp = world_pos();
    float puff = vnoise(wp * 0.14 + vec2(0.0, time * 0.2)) * 0.6 + vnoise(wp * 0.33 - vec2(time * 0.12, 0.0)) * 0.4;
    float ao = smoothstep(0.02, 0.8, f.r) * 0.22;
    float ah = smoothstep(0.02, 0.8, f.g) * 0.12 * (0.6 + 0.8 * puff);
    float ac = smoothstep(0.02, 0.7, f.b) * (0.25 + 0.3 * puff);
    float ae = smoothstep(0.02, 0.8, f.a) * 0.12 * (0.6 + 0.8 * puff);
    float a = max(max(ao, ah), max(ac, ae));
    vec3 col = (vec3(0.55, 0.75, 1.0) * ao + vec3(0.95, 0.92, 1.0) * ah + vec3(0.86, 0.88, 0.90) * ac + vec3(1.0, 0.84, 0.92) * ae) / max(ao + ah + ac + ae, 0.001);
    gl_FragColor = vec4(col, a);
}
"#;

/// Chlorine in the air (red = how much): a yellow-green haze, pooling low.
const CHLORINE_FRAG: &str = r#"
void main() {
    float c = texture2D(Texture, uv).r;
    float a = smoothstep(0.02, 0.7, c);
    if (a <= 0.003) discard;
    vec2 wp = world_pos();
    float puff = vnoise(wp * 0.14 + vec2(time * 0.1, 0.0)) * 0.6 + vnoise(wp * 0.31 - vec2(0.0, time * 0.08)) * 0.4;
    gl_FragColor = vec4(vec3(0.72, 0.85, 0.28) * (0.85 + 0.3 * puff), a * (0.35 + 0.3 * puff));
}
"#;

const AIR_SMOKE_FRAG: &str = r#"
void main() {
    float s = texture2D(Texture, uv).g;
    float a = smoothstep(0.01, 0.6, s);
    if (a <= 0.003) discard;
    vec2 wp = world_pos();
    float puff = vnoise(wp * 0.15 + vec2(0.0, time * 0.3)) * 0.5 + 0.5;
    gl_FragColor = vec4(vec3(0.14, 0.14, 0.15) * (0.85 + 0.3 * puff), a * 0.55 * (0.7 + 0.3 * puff));
}
"#;
/// Smoke: dark, soft, see-through puffs that thin as they age. Third field: alpha = smoke.
const SMOKE_FRAG: &str = r#"
void main() {
    float s = texture2D(Texture, uv).a;
    float a = smoothstep(0.0, 0.3, s);
    if (a <= 0.003) discard;
    vec2 wp = world_pos();
    float puff = vnoise(wp * 0.12 + vec2(0.0, time * 0.3)) * 0.6 + vnoise(wp * 0.3 - vec2(time * 0.2, 0.0)) * 0.4;
    gl_FragColor = vec4(vec3(0.15, 0.15, 0.16) * (0.85 + 0.3 * puff), a * (0.25 + 0.35 * puff));
}
"#;

/// Steam: soft, translucent white. Second field: blue = steam. Puffs come from the third
/// field's blue channel (each steam particle's own tone), so they drift with the steam.
const STEAM_FRAG: &str = r#"
uniform sampler2D Extra;

void main() {
    float s = texture2D(Texture, uv).b;
    float a = smoothstep(0.03, 0.5, s);
    if (a <= 0.001) discard;
    float puff = clamp(texture2D(Extra, uv).b / max(s, 0.001), 0.0, 1.0);
    gl_FragColor = vec4(vec3(0.88, 0.90, 0.93), a * (0.22 + 0.4 * puff));
}
"#;

/// Heat glow: an additive orange halo around anything hot. Second field: alpha = glow.
const GLOW_FRAG: &str = r#"
void main() {
    float g = clamp(texture2D(Texture, uv).a, 0.0, 1.0);
    if (g < 0.01) discard;
    vec3 c = mix(vec3(0.9, 0.2, 0.02), vec3(1.0, 0.75, 0.3), g);
    gl_FragColor = vec4(c * g * 0.55, 1.0);
}
"#;

/// Splat sizes for the second, third and fourth fields (multiples of the diameter).
const SNOW_SPLAT: f32 = 2.4;
/// Loose bits of meshed solids in a heap are still blobs (see mesh.rs).
const ICE_SPLAT: f32 = 2.6;
const ROCK_SPLAT: f32 = 2.7;
const GLASS_SPLAT: f32 = 2.6;
const WOOD_SPLAT: f32 = 2.7;
const LAVA_SPLAT: f32 = 2.8;
const STEAM_SPLAT: f32 = 5.5;

const OIL_SPLAT: f32 = 2.6;
const ASH_SPLAT: f32 = 2.6;
const SMOKE_SPLAT: f32 = 10.0;
/// Plasma's body is a wide, soft glow.
const PLASMA_SPLAT: f32 = 6.0;
/// The glow halo is much wider than the particle.
const GLOW_SPLAT: f32 = 5.0;

/// How strongly a particle glows at temperature `t` (deg C): from dull red heat at ~500 to
/// white heat at 2500, so lava about to set (1100-1300) is a deep orange.
fn glow(t: f32) -> f32 {
    ((t - 500.0) / 2000.0).clamp(0.0, 1.0)
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Style {
    /// The plain look (shaders or pixels, see `Renderer::pixel`), no readout over it.
    Smooth,
    /// Every particle coloured by its temperature.
    Heat,
    /// The normal look with every ice bond drawn on top, coloured by its load.
    Stress,
    /// The normal look with the wind drawn over it as streaks (see air.rs).
    Air,
    /// The normal look, dimmed, with sound spreading out over it as rings (see sound.rs).
    Sound,
    /// The normal look, dimmed, with how everything moves drawn over it: brighter the faster,
    /// streaked along the way it goes, so currents and swirls stand out.
    Flow,
}

pub struct Renderer {
    splat: Texture2D,
    speckle: Texture2D,
    /// Long streaks that wood stamps along its grain.
    grain: Texture2D,
    splat_mat: Shader,
    detail_mat: Shader,
    water_mat: Shader,
    stone_mat: Shader,
    sand_mat: Shader,
    ice_mat: Shader,
    snow_mat: Shader,
    lava_mat: Shader,
    rock_mat: Shader,
    glass_mat: Shader,
    wood_mat: Shader,
    oil_mat: Shader,
    ash_mat: Shader,
    blast_mat: Shader,
    generic_mat: Shader,
    fire_mat: Shader,
    plasma_mat: Shader,
    spark_mat: Shader,
    air_smoke_mat: Shader,
    chlorine_mat: Shader,
    /// The GPU engine's air: steam and vapours (see `draw_gas`).
    gas_mat: Shader,
    air_tint_mat: Shader,
    smoke_mat: Shader,
    steam_mat: Shader,
    glow_mat: Shader,
    field: Option<(RenderTarget, u32, u32)>,
    /// Second field: red = ice, green = lava, blue = steam, alpha = heat glow.
    field2: Option<(RenderTarget, u32, u32)>,
    /// Third field: red = snow, green/blue = lava/steam particle tones (weighted).
    field3: Option<(RenderTarget, u32, u32)>,
    /// Fourth field: red = stone, green = glass, blue = molten glass (weighted like lava).
    field4: Option<(RenderTarget, u32, u32)>,
    /// Fifth field: red = wood, green = oil, blue = ash, alpha = how charred the wood is.
    field5: Option<(RenderTarget, u32, u32)>,
    /// Sixth field: red = gunpowder, green = TNT, blue = pumps, alpha = pump (not vacuum).
    field6: Option<(RenderTarget, u32, u32)>,
    /// Scratch field for the newer materials, one at a time (see `GENERIC`).
    field7: Option<(RenderTarget, u32, u32)>,
    /// Light (photons), added up before it is blurred (see `LIGHT_FRAG`).
    light_field: Option<(RenderTarget, u32, u32)>,
    light_mat: Shader,
    /// Fire field: red = flame, green = flame weighted by its heat.
    /// The air field uploaded as a texture each frame (red flame, green smoke, blue heat).
    air_tex: Option<(Texture2D, Image)>,
    /// The GPU engine's air as two pictures: fire, smoke, heat, plasma; steam and vapours.
    gas_tex: Option<(Texture2D, Image, Texture2D, Image, Texture2D, Image, Texture2D, Image)>,
    detail: Option<(RenderTarget, u32, u32)>,
    pub style: Style,
    /// The look under any readout: shaded (false), or a flat square per particle (true).
    pub pixel: bool,
    /// The flow view's patches: across, down, each one's velocity (eased over frames), and
    /// its fixed noise.
    flow: (usize, usize, Vec<Vec2>, Vec<f32>),
    /// The flow view's tracers, carried along by it, and the dice that place new ones.
    tracers: Vec<Tracer>,
    dice: u32,
    /// How fast the world's time runs against the clock (0 while paused), so the flow view's
    /// tracers move with it. Set by the app each frame.
    pub flow_pace: f32,
    /// The pixel view's picture (a pixel a particle) and the texture it goes up in.
    pixels: Option<(Texture2D, Image)>,
}

/// Reuse a render target of the right size, or make a new one.
/// Draw a solid's mesh (see mesh.rs) into the field being drawn, each corner coloured by
/// `colour(particle, value)`.
fn draw_corners(corners: &[crate::mesh::Corner], colour: impl Fn(usize, f32) -> Color) {
    // (In pieces small enough for one of macroquad's draw batches.)
    for chunk in corners.chunks(3 * 1500) {
        let vertices: Vec<Vertex> = chunk.iter().map(|c| Vertex::new(c.at.x, c.at.y, 0.0, 0.0, 0.0, colour(c.particle as usize, c.value))).collect();
        let indices: Vec<u16> = (0..vertices.len() as u16).collect();
        draw_mesh(&Mesh { vertices, indices, texture: None });
    }
}

fn ensure_target(slot: &mut Option<(RenderTarget, u32, u32)>, w: u32, h: u32) -> RenderTarget {
    match slot {
        Some((rt, sw, sh)) if *sw == w && *sh == h => rt.clone(),
        _ => {
            let rt = render_target(w, h);
            rt.texture.set_filter(FilterMode::Linear);
            *slot = Some((rt.clone(), w, h));
            rt
        }
    }
}

fn blob_texture() -> Texture2D {
    const S: u16 = 64;
    let mut img = Image::gen_image_color(S, S, Color::new(0.0, 0.0, 0.0, 0.0));
    for y in 0..S {
        for x in 0..S {
            let u = (x as f32 + 0.5) / S as f32 * 2.0 - 1.0;
            let v = (y as f32 + 0.5) / S as f32 * 2.0 - 1.0;
            let r2 = (u * u + v * v).min(1.0);
            let k = (1.0 - r2) * (1.0 - r2);
            img.set_pixel(x as u32, y as u32, Color::new(k, k, k, k));
        }
    }
    let t = Texture2D::from_image(&img);
    t.set_filter(FilterMode::Linear);
    t
}

/// A small soft disc of random speckle that each sand grain stamps into the detail buffer:
/// red = speckle brightness (mostly mid-tones, some dark mineral specks, a few bright quartz
/// glints), green = 1 so the stamp's colour can carry the grain's overall tone, alpha = a soft
/// round coverage. About one texel per screen pixel at normal zoom, so the grit stays crisp.
fn speckle_texture() -> Texture2D {
    const S: u16 = 12;
    let mut img = Image::gen_image_color(S, S, Color::new(0.0, 0.0, 0.0, 0.0));
    let mut rng: u32 = 0x9E37_79B9;
    let mut rand = || {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        rng as f32 / u32::MAX as f32
    };
    for y in 0..S {
        for x in 0..S {
            let u = (x as f32 + 0.5) / S as f32 * 2.0 - 1.0;
            let v = (y as f32 + 0.5) / S as f32 * 2.0 - 1.0;
            let r = (u * u + v * v).sqrt();
            let cover = (1.0 - ((r - 0.55) / 0.45).clamp(0.0, 1.0)).powi(2);
            let roll = rand();
            let tone = if roll < 0.08 {
                0.12
            } else if roll > 0.96 {
                0.97
            } else {
                0.38 + 0.26 * rand()
            };
            img.set_pixel(x as u32, y as u32, Color::new(tone, 1.0, 1.0, cover));
        }
    }
    let t = Texture2D::from_image(&img);
    t.set_filter(FilterMode::Linear);
    t
}

/// Wood grain: a soft-edged strip of long streaks (red = tone, mostly mid with dark and light
/// lines running its length, green = 1 for the stamp's tint, alpha = coverage).
fn grain_texture() -> Texture2D {
    const W: u16 = 24;
    const H: u16 = 10;
    let mut img = Image::gen_image_color(W, H, Color::new(0.0, 0.0, 0.0, 0.0));
    let mut rng: u32 = 0x85EB_CA6B;
    let mut rand = || {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        rng as f32 / u32::MAX as f32
    };
    // One tone per row (a line of grain), varying gently along it.
    let rows: Vec<f32> = (0..H)
        .map(|_| {
            let r = rand();
            if r < 0.25 {
                0.2
            } else if r > 0.85 {
                0.85
            } else {
                0.45 + 0.2 * rand()
            }
        })
        .collect();
    for y in 0..H {
        for x in 0..W {
            let u = (x as f32 + 0.5) / W as f32 * 2.0 - 1.0;
            let v = (y as f32 + 0.5) / H as f32 * 2.0 - 1.0;
            let cover = ((1.0 - u * u).max(0.0) * (1.0 - v * v).max(0.0)).sqrt();
            let tone = (rows[y as usize] + (rand() - 0.5) * 0.08).clamp(0.0, 1.0);
            img.set_pixel(x as u32, y as u32, Color::new(tone, 1.0, 1.0, cover));
        }
    }
    let t = Texture2D::from_image(&img);
    t.set_filter(FilterMode::Linear);
    t
}

fn material(
    fragment: &str,
    blend: PipelineParams,
    uniforms: Vec<UniformDesc>,
    textures: &[&str],
) -> Shader {
    load_material(ShaderSource::Glsl { vertex: VERTEX, fragment }, MaterialParams {
        pipeline_params: blend,
        uniforms,
        textures: textures.iter().map(|t| t.to_string()).collect(),
    })
    .unwrap_or_else(|e| panic!("shader failed to compile: {e:?}"))
}

impl Renderer {
    pub fn new() -> Self {
        let additive = PipelineParams {
            color_blend: Some(BlendState::new(Equation::Add, BlendFactor::One, BlendFactor::One)),
            alpha_blend: Some(BlendState::new(Equation::Add, BlendFactor::One, BlendFactor::One)),
            ..Default::default()
        };
        let over = PipelineParams {
            color_blend: Some(BlendState::new(
                Equation::Add,
                BlendFactor::Value(BlendValue::SourceAlpha),
                BlendFactor::OneMinusValue(BlendValue::SourceAlpha),
            )),
            alpha_blend: Some(BlendState::new(Equation::Add, BlendFactor::Zero, BlendFactor::One)),
            ..Default::default()
        };
        let uniforms = || {
            vec![
                UniformDesc::new("texel", UniformType::Float2),
                UniformDesc::new("world", UniformType::Float2),
                UniformDesc::new("up", UniformType::Float1),
                UniformDesc::new("time", UniformType::Float1),
            ]
        };
        // Stamps that overlap keep a coverage-weighted colour (premultiplied by alpha), so
        // the shader can divide by alpha to recover the stamped values.
        let stamp = PipelineParams {
            color_blend: Some(BlendState::new(
                Equation::Add,
                BlendFactor::Value(BlendValue::SourceAlpha),
                BlendFactor::OneMinusValue(BlendValue::SourceAlpha),
            )),
            alpha_blend: Some(BlendState::new(
                Equation::Add,
                BlendFactor::One,
                BlendFactor::OneMinusValue(BlendValue::SourceAlpha),
            )),
            ..Default::default()
        };
        // Glow adds light on top of everything.
        let glow_blend = PipelineParams {
            color_blend: Some(BlendState::new(Equation::Add, BlendFactor::One, BlendFactor::One)),
            alpha_blend: Some(BlendState::new(Equation::Add, BlendFactor::Zero, BlendFactor::One)),
            ..Default::default()
        };
        Self {
            splat: blob_texture(),
            speckle: speckle_texture(),
            grain: grain_texture(),
            splat_mat: material(SPLAT_FRAG, additive, vec![], &[]),
            detail_mat: material(DETAIL_FRAG, stamp, vec![], &[]),
            water_mat: material(&format!("{COMMON}{WATER_FRAG}"), over, uniforms(), &[]),
            stone_mat: material(&format!("{COMMON}{STONE_FRAG}"), over, uniforms(), &[]),
            sand_mat: material(&format!("{COMMON}{SAND_FRAG}"), over, uniforms(), &["Detail"]),
            ice_mat: material(&format!("{COMMON}{ICE_FRAG}"), over, uniforms(), &[]),
            snow_mat: material(&format!("{COMMON}{SNOW_FRAG}"), over, uniforms(), &["Detail"]),
            lava_mat: material(&format!("{COMMON}{LAVA_FRAG}"), over, uniforms(), &["Extra", "Glassy"]),
            rock_mat: material(&format!("{COMMON}{ROCK_FRAG}"), over, uniforms(), &["Detail"]),
            glass_mat: material(&format!("{COMMON}{GLASS_FRAG}"), over, uniforms(), &[]),
            wood_mat: material(&format!("{COMMON}{WOOD_FRAG}"), over, uniforms(), &["Detail"]),
            oil_mat: material(&format!("{COMMON}{OIL_FRAG}"), over, uniforms(), &[]),
            ash_mat: material(&format!("{COMMON}{ASH_FRAG}"), over, uniforms(), &["Detail"]),
            blast_mat: material(&format!("{COMMON}{BLAST_FRAG}"), over, uniforms(), &["Detail"]),
            generic_mat: material(
                &format!("{COMMON}{GENERIC_FRAG}"),
                over,
                {
                    let mut u = uniforms();
                    u.push(UniformDesc::new("base", UniformType::Float3));
                    u.push(UniformDesc::new("kind", UniformType::Float1));
                    u
                },
                &["Detail"],
            ),
            fire_mat: material(&format!("{COMMON}{FLAME_FRAG}"), glow_blend, uniforms(), &[]),
            plasma_mat: material(&format!("{COMMON}{PLASMA_FRAG}"), glow_blend, uniforms(), &[]),
            spark_mat: material(ADD_FRAG, glow_blend, vec![], &[]),
            light_mat: material(&format!("{COMMON}{LIGHT_FRAG}"), glow_blend, uniforms(), &[]),
            air_smoke_mat: material(&format!("{COMMON}{AIR_SMOKE_FRAG}"), over, uniforms(), &[]),
            chlorine_mat: material(&format!("{COMMON}{CHLORINE_FRAG}"), over, uniforms(), &[]),
            gas_mat: material(&format!("{COMMON}{GAS_FRAG}"), over, uniforms(), &[]),
            air_tint_mat: material(&format!("{COMMON}{AIR_TINT_FRAG}"), over, uniforms(), &[]),
            smoke_mat: material(&format!("{COMMON}{SMOKE_FRAG}"), over, uniforms(), &[]),
            steam_mat: material(&format!("{COMMON}{STEAM_FRAG}"), over, uniforms(), &["Extra"]),
            glow_mat: material(&format!("{COMMON}{GLOW_FRAG}"), glow_blend, uniforms(), &[]),
            field: None,
            field2: None,
            field3: None,
            field4: None,
            field5: None,
            field6: None,
            field7: None,
            light_field: None,
            air_tex: None,
            gas_tex: None,
            detail: None,
            style: Style::Smooth,
            pixel: false,
            flow: (0, 0, Vec::new(), Vec::new()),
            tracers: Vec::new(),
            dice: 0x1234_5678,
            flow_pace: 1.0,
            pixels: None,
        }
    }

    /// Draw the world into the rectangle at (ox, oy), `scale` screen pixels per world unit.
    pub fn draw(&mut self, world: &World, ox: f32, oy: f32, scale: f32) {
        match self.style {
            Style::Heat => draw_squares(world, ox, oy, scale, |_| true, true),
            Style::Smooth => self.draw_look(world, ox, oy, scale),
            Style::Stress => {
                self.draw_look(world, ox, oy, scale);
                draw_stress(world, ox, oy, scale);
            }
            Style::Air => {
                self.draw_look(world, ox, oy, scale);
                draw_wind(world, ox, oy, scale);
            }
            Style::Sound => {
                self.draw_look(world, ox, oy, scale);
                draw_sound(world, ox, oy, scale);
            }
            Style::Flow => {
                self.draw_look(world, ox, oy, scale);
                self.draw_flow(world, ox, oy, scale);
            }
        }
    }

    /// The world in the look picked: shaded, or a flat square per particle.
    fn draw_look(&mut self, world: &World, ox: f32, oy: f32, scale: f32) {
        if self.pixel {
            self.draw_pixels(world, ox, oy, scale);
            self.draw_gas(world, ox, oy, scale);
        } else {
            self.draw_smooth(world, ox, oy, scale);
        }
    }

    /// Draw the air field: upload it as a texture (red flame, green smoke, blue heat), then
    /// draw its smoke as a haze and its flame additively on top.
    fn draw_air(&mut self, world: &World, ox: f32, oy: f32, scale: f32) {
        let f = &world.flame;
        if !f.active {
            return;
        }
        let (nx, ny) = (f.nx as u16, f.ny as u16);
        let stale = !matches!(&self.air_tex, Some((_, img)) if img.width == nx && img.height == ny);
        if stale {
            let img = Image::gen_image_color(nx, ny, Color::new(0.0, 0.0, 0.0, 0.0));
            let tex = Texture2D::from_image(&img);
            tex.set_filter(FilterMode::Linear);
            self.air_tex = Some((tex, img));
        }
        let (tex, img) = self.air_tex.as_mut().unwrap();
        let to_byte = |v: f32| (v.clamp(0.0, 1.0) * 255.0) as u8;
        for (k, px) in img.bytes.chunks_exact_mut(4).enumerate() {
            px[0] = to_byte(f.flame[k]);
            px[1] = to_byte(f.smoke[k]);
            px[2] = to_byte(f.heat[k] / 900.0);
            px[3] = to_byte(f.plasma[k]);
        }
        tex.update(img);
        let dest = DrawTextureParams {
            dest_size: Some(vec2(world.width * scale, world.height * scale)),
            ..Default::default()
        };
        for m in [&self.air_smoke_mat, &self.fire_mat] {
            m.set_uniform("texel", vec2(1.0 / nx as f32, 1.0 / ny as f32));
            m.set_uniform("world", vec2(world.width, world.height));
            // An uploaded texture isn't flipped like the render targets are.
            m.set_uniform("up", -1.0f32);
            m.set_uniform("time", get_time() as f32);
            gl_use_material(m);
            draw_texture_ex(tex, ox, oy, WHITE, dest.clone());
            gl_use_default_material();
        }
    }

    /// The pixel view, the look of the pixel engine (and of Powder Toy): the world as a grid of
    /// square pixels a particle across, each the colour of the particle in it with a small
    /// shade of its own (so a material is a speckle that moves with it). Gaps between
    /// particles that are mostly surrounded are filled, so a body of water or stone is solid.
    /// Water darkens with depth below its surface, has a lighter lip along the top and lightens
    /// where it moves fast; a bubble in it is a pale dot; sand under water is darker (wet).
    fn draw_pixels(&mut self, world: &World, ox: f32, oy: f32, scale: f32) {
        let cell = DIAMETER;
        let (nx, ny) = ((world.width / cell).ceil().max(1.0) as usize, (world.height / cell).ceil().max(1.0) as usize);
        let at = |x: usize, y: usize| y * nx + x;
        // Which particle is in each pixel (+1; 0 = none).
        let mut who = vec![0u32; nx * ny];
        for i in 0..world.len() {
            let p = world.pos[i];
            if p.x < 0.0 || p.y < 0.0 {
                continue;
            }
            let (x, y) = ((p.x / cell) as usize, (p.y / cell) as usize);
            if x < nx && y < ny {
                who[at(x, y)] = i as u32 + 1;
            }
        }
        // Fill gaps: an empty pixel with most of its 8 neighbours filled takes on the material
        // most of them are (its shade from one of those).
        let mut filled = who.clone();
        for y in 1..ny.saturating_sub(1) {
            for x in 1..nx.saturating_sub(1) {
                if who[at(x, y)] != 0 {
                    continue;
                }
                let mut around = [0u32; 8];
                let mut n = 0;
                for (dx, dy) in [(-1i32, -1i32), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)] {
                    let j = who[at((x as i32 + dx) as usize, (y as i32 + dy) as usize)];
                    if j != 0 {
                        around[n] = j;
                        n += 1;
                    }
                }
                if n < PIXEL_FILL {
                    continue;
                }
                // The material most of them are.
                let mut best = (0, around[0]);
                for a in 0..n {
                    let m = world.mat[around[a] as usize - 1];
                    let count = around[..n].iter().filter(|&&j| world.mat[j as usize - 1] == m).count();
                    if count > best.0 {
                        best = (count, around[a]);
                    }
                }
                filled[at(x, y)] = best.1;
            }
        }
        let stale = !matches!(&self.pixels, Some((_, img)) if img.width as usize == nx && img.height as usize == ny);
        if stale {
            let img = Image::gen_image_color(nx as u16, ny as u16, Color::new(0.0, 0.0, 0.0, 0.0));
            let tex = Texture2D::from_image(&img);
            tex.set_filter(FilterMode::Nearest);
            self.pixels = Some((tex, img));
        }
        let (tex, img) = self.pixels.as_mut().unwrap();
        let mat_at = |x: i32, y: i32| -> Option<Material> {
            if x < 0 || y < 0 || x as usize >= nx || y as usize >= ny {
                return None;
            }
            let j = filled[at(x as usize, y as usize)];
            (j != 0).then(|| world.mat[j as usize - 1])
        };
        let water = |x: i32, y: i32| mat_at(x, y) == Some(Material::Water);
        // Down each column, so water knows how deep below its surface it is.
        for x in 0..nx {
            let mut depth = 0.0f32;
            let mut air_run = 0;
            for y in 0..ny {
                let k = at(x, y);
                let j = filled[k];
                let (xi, yi) = (x as i32, y as i32);
                let mut col: Option<[f32; 3]> = None;
                if j != 0 {
                    let i = j as usize - 1;
                    let m = world.mat[i];
                    // (Each particle's own small shade.)
                    let n = (world.tint[i] - 0.5) * PIXEL_SHADE;
                    air_run = 0;
                    col = Some(match m {
                        Material::Water => {
                            depth += 1.0;
                            let deep = 1.0 - 0.4 * (depth / PIXEL_DEEP).min(1.0);
                            let lip = if depth < 1.5 { 0.1 } else { 0.0 };
                            let base = [0.12 * deep + lip, 0.36 * deep + lip, 0.80 * deep + lip];
                            let foam = (world.vel[i].length() / PIXEL_FOAM_SPEED).min(1.0) * 0.7;
                            let white = [0.85, 0.93, 1.0];
                            [0, 1, 2].map(|c| base[c] + (white[c] - base[c]) * foam + n)
                        }
                        Material::Sand => {
                            let wet = if water(xi, yi - 1) { 0.75 } else { 1.0 };
                            [(0.80 + n * 3.0) * wet, (0.66 + n * 3.0) * wet, (0.42 + n * 3.0) * wet]
                        }
                        Material::Wall => {
                            depth = 0.0;
                            [0.33 + n, 0.32 + n, 0.30 + n]
                        }
                        _ => {
                            depth = 0.0;
                            crate::scene::color(m, world.tint[i], world.vel[i].length(), world.temp[i])
                        }
                    });
                } else {
                    // A bubble (a pixel or two of air in water, water just above and below)
                    // doesn't end the water: it shows as a pale dot and the depth carries on.
                    air_run += 1;
                    if depth > 0.0 && air_run <= 2 && water(xi, yi - air_run as i32) && (water(xi, yi + 1) || water(xi, yi + 2)) {
                        let deep = 1.0 - 0.4 * (depth / PIXEL_DEEP).min(1.0);
                        let base = [0.12 * deep, 0.36 * deep, 0.80 * deep];
                        let pale = [0.70, 0.85, 1.0];
                        col = Some([0, 1, 2].map(|c| base[c] + (pale[c] - base[c]) * 0.45));
                    } else {
                        depth = 0.0;
                    }
                }
                let px = &mut img.bytes[k * 4..k * 4 + 4];
                match col {
                    Some(c) => {
                        for q in 0..3 {
                            px[q] = (c[q].clamp(0.0, 1.0) * 255.0) as u8;
                        }
                        px[3] = 255;
                    }
                    None => px.copy_from_slice(&[0, 0, 0, 0]),
                }
            }
        }
        tex.update(img);
        draw_texture_ex(tex, ox, oy, WHITE, DrawTextureParams {
            dest_size: Some(vec2(nx as f32 * cell * scale, ny as f32 * cell * scale)),
            ..Default::default()
        });
    }

    /// The flow view: what the water's foam does, for everything and turned up. Each small
    /// patch of the world (a particle across) gets its particles' velocity, eased over frames;
    /// it is drawn brighter the faster it moves (so a whirl shows as a bright ring round a still
    /// middle), and grained with streaks drawn out along the way it moves (fixed noise averaged
    /// along the flow both ways), so currents and swirls show their shape.
    fn draw_flow(&mut self, world: &World, ox: f32, oy: f32, scale: f32) {
        draw_rectangle(ox, oy, world.width * scale, world.height * scale, Color::new(0.02, 0.03, 0.06, FLOW_DIM));
        let cell = DIAMETER;
        let (nx, ny) = ((world.width / cell).ceil().max(1.0) as usize, (world.height / cell).ceil().max(1.0) as usize);
        let at = |x: usize, y: usize| y * nx + x;
        let mut sum = vec![Vec2::ZERO; nx * ny];
        let mut count = vec![0u32; nx * ny];
        for i in 0..world.len() {
            let p = world.pos[i];
            let (x, y) = ((p.x / cell) as usize, (p.y / cell) as usize);
            if x < nx && y < ny {
                sum[at(x, y)] += world.vel[i];
                count[at(x, y)] += 1;
            }
        }
        let (fx, fy, field, noise) = &mut self.flow;
        if (*fx, *fy) != (nx, ny) {
            *field = vec![Vec2::ZERO; nx * ny];
            // (A fixed hash a patch: white noise for the streaks to be drawn from.)
            *noise = (0..nx * ny)
                .map(|k| {
                    let mut h = (k as u32).wrapping_mul(0x9E37_79B9) ^ 0x85EB_CA6B;
                    h ^= h >> 15;
                    h = h.wrapping_mul(0x2C1B_3C6D);
                    h ^= h >> 12;
                    (h & 0xFFFF) as f32 / 65535.0
                })
                .collect();
            (*fx, *fy) = (nx, ny);
        }
        // Each patch's velocity: the particles in it and round it (3 by 3), eased over frames.
        let mut full = vec![0.0f32; nx * ny];
        for y in 0..ny {
            for x in 0..nx {
                let (mut v, mut c) = (Vec2::ZERO, 0u32);
                for yy in y.saturating_sub(1)..(y + 2).min(ny) {
                    for xx in x.saturating_sub(1)..(x + 2).min(nx) {
                        v += sum[at(xx, yy)];
                        c += count[at(xx, yy)];
                    }
                }
                let k = at(x, y);
                full[k] = (c as f32 / 6.0).min(1.0);
                field[k] = if c > 0 { field[k] + (v / c as f32 - field[k]) * FLOW_EASE } else { Vec2::ZERO };
            }
        }
        let steps = (FLOW_STREAK / (cell * 0.6)).ceil() as usize;
        // The noise, blended smoothly between its points, `FLOW_GRAIN_SIZE` patches apart (one
        // point a patch would draw the streaks as single pixels: grainy).
        let grain_at = |p: Vec2| {
            let q = p / FLOW_GRAIN_SIZE;
            let (x0, y0) = (q.x.floor(), q.y.floor());
            let (fx, fy) = (q.x - x0, q.y - y0);
            let (sx, sy) = (fx * fx * (3.0 - 2.0 * fx), fy * fy * (3.0 - 2.0 * fy));
            let n = |x: f32, y: f32| noise[at((x.max(0.0) as usize).min(nx - 1), (y.max(0.0) as usize).min(ny - 1))];
            let top = n(x0, y0) + (n(x0 + 1.0, y0) - n(x0, y0)) * sx;
            let bottom = n(x0, y0 + 1.0) + (n(x0 + 1.0, y0 + 1.0) - n(x0, y0 + 1.0)) * sx;
            top + (bottom - top) * sy
        };
        let mut img = Image::gen_image_color(nx as u16, ny as u16, Color::new(0.0, 0.0, 0.0, 0.0));
        for y in 0..ny {
            for x in 0..nx {
                let k = at(x, y);
                if full[k] <= 0.0 || field[k] == Vec2::ZERO {
                    continue;
                }
                // The streaks: the noise averaged along the flow, forwards and back.
                let start = Vec2::new(x as f32 + 0.5, y as f32 + 0.5);
                let (mut acc, mut n) = (grain_at(start), 1.0f32);
                for dir in [1.0f32, -1.0] {
                    let mut p = Vec2::new(x as f32 + 0.5, y as f32 + 0.5);
                    for _ in 0..steps {
                        let (cx, cy) = (p.x as usize, p.y as usize);
                        if p.x < 0.0 || p.y < 0.0 || cx >= nx || cy >= ny {
                            break;
                        }
                        let v = field[at(cx, cy)];
                        let l = v.length();
                        if l < 1e-3 {
                            break;
                        }
                        p += v / l * 0.6 * dir;
                        let (qx, qy) = (p.x as usize, p.y as usize);
                        if p.x < 0.0 || p.y < 0.0 || qx >= nx || qy >= ny {
                            break;
                        }
                        acc += grain_at(p);
                        n += 1.0;
                    }
                }
                let grain = (0.5 + (acc / n - 0.5) * FLOW_CONTRAST * n.sqrt() / 4.0).clamp(0.0, 1.0);
                let speed = field[k].length();
                let t = speed / (speed + FLOW_SPEED);
                let lit = t * (1.0 - FLOW_GRAIN + FLOW_GRAIN * grain * 2.0).min(1.4);
                let c = [0.05 + 0.9 * lit, 0.1 + 0.88 * lit, 0.22 + 0.78 * lit];
                let px = &mut img.bytes[k * 4..k * 4 + 4];
                for j in 0..3 {
                    px[j] = (c[j].clamp(0.0, 1.0) * 255.0) as u8;
                }
                px[3] = ((full[k] * (0.35 + 0.65 * t)).clamp(0.0, 1.0) * 255.0) as u8;
            }
        }
        let tex = Texture2D::from_image(&img);
        tex.set_filter(FilterMode::Linear);
        draw_texture_ex(&tex, ox, oy, WHITE, DrawTextureParams {
            dest_size: Some(vec2(nx as f32 * cell * scale, ny as f32 * cell * scale)),
            ..Default::default()
        });
        self.draw_tracers(world, ox, oy, scale, cell);
    }

    /// The flow view's tracers: specks dropped at random where things move, carried along by the
    /// flow at its own speed, each trailing a fading tail of where it has just been, so which
    /// way everything goes shows as motion (a whirl's tracers go round). A tracer lives
    /// `FLOW_LIFE` seconds or until it drifts out of what moves, then starts again elsewhere.
    fn draw_tracers(&mut self, world: &World, ox: f32, oy: f32, scale: f32, cell: f32) {
        let (nx, ny, field) = (self.flow.0, self.flow.1, &self.flow.2);
        let at = |p: Vec2| -> Vec2 {
            // (Velocity blended between the patches' centres.)
            let q = p / cell - Vec2::splat(0.5);
            let (x0, y0) = (q.x.floor(), q.y.floor());
            let (fx, fy) = (q.x - x0, q.y - y0);
            let v = |x: f32, y: f32| {
                if x < 0.0 || y < 0.0 || x as usize >= nx || y as usize >= ny {
                    Vec2::ZERO
                } else {
                    field[y as usize * nx + x as usize]
                }
            };
            let top = v(x0, y0).lerp(v(x0 + 1.0, y0), fx);
            let bottom = v(x0, y0 + 1.0).lerp(v(x0 + 1.0, y0 + 1.0), fx);
            top.lerp(bottom, fy)
        };
        // How many: one for every `FLOW_TRACER_EVERY` patches that move.
        let moving = field.iter().filter(|v| v.length_squared() > FLOW_MIN * FLOW_MIN).count();
        let wanted = moving / FLOW_TRACER_EVERY;
        let dt = get_frame_time().min(0.05) * self.flow_pace;
        let roll = |dice: &mut u32| {
            *dice ^= *dice << 13;
            *dice ^= *dice >> 17;
            *dice ^= *dice << 5;
            *dice as f32 / u32::MAX as f32
        };
        let mut dice = self.dice;
        self.tracers.truncate(wanted);
        while self.tracers.len() < wanted {
            self.tracers.push(Tracer { trail: [Vec2::ZERO; TRAIL], len: 0, age: f32::MAX, life: 0.0 });
        }
        for t in &mut self.tracers {
            let head = t.trail[0];
            let dead = t.len == 0 || t.age > t.life || at(head).length() < FLOW_MIN;
            if dead {
                // A new start: a few tries at a random spot that moves.
                for _ in 0..8 {
                    let p = Vec2::new(roll(&mut dice) * world.width, roll(&mut dice) * world.height);
                    if at(p).length() >= FLOW_MIN {
                        t.trail[0] = p;
                        t.len = 1;
                        t.age = 0.0;
                        t.life = FLOW_LIFE * (0.5 + roll(&mut dice));
                        break;
                    }
                }
                continue;
            }
            if dt <= 0.0 {
                continue;
            }
            // Midpoint step along the flow.
            let mid = head + at(head) * dt * 0.5;
            let next = head + at(mid) * dt;
            t.trail.copy_within(0..TRAIL - 1, 1);
            t.trail[0] = next;
            t.len = (t.len + 1).min(TRAIL);
            t.age += dt;
        }
        self.dice = dice;
        for t in &self.tracers {
            if t.len < 2 {
                continue;
            }
            let speed = at(t.trail[0]).length();
            let bright = speed / (speed + FLOW_SPEED);
            // Fade in as it starts and out as it ends, and along its tail.
            let life = (t.age / 0.2).min(1.0).min(((t.life - t.age) / 0.3).clamp(0.0, 1.0));
            for k in 0..t.len - 1 {
                let (a, b) = (t.trail[k], t.trail[k + 1]);
                let fade = 1.0 - k as f32 / (t.len - 1) as f32;
                let alpha = (0.25 + 0.75 * bright) * fade * life;
                draw_line(ox + a.x * scale, oy + a.y * scale, ox + b.x * scale, oy + b.y * scale, FLOW_TRACER_WIDTH, Color::new(0.9, 0.97, 1.0, alpha));
            }
        }
    }

    /// The GPU engine's air (see gas.rs): steam as a soft white haze and rock and glass vapour
    /// as a glowing one (`GAS_FRAG`), smoke and fire and plasma as the old air's were
    /// (`AIR_SMOKE_FRAG`, `FLAME_FRAG`), each from a picture of the grid, a pixel a cell.
    fn draw_gas(&mut self, world: &World, ox: f32, oy: f32, scale: f32) {
        let g = &world.gas;
        if !g.active || g.len() == 0 {
            return;
        }
        let (nx, ny) = (g.nx as u16, g.ny as u16);
        let stale = !matches!(&self.gas_tex, Some((_, a, _, _, _, _, _, _)) if a.width == nx && a.height == ny);
        if stale {
            let make = || {
                let img = Image::gen_image_color(nx, ny, Color::new(0.0, 0.0, 0.0, 0.0));
                let tex = Texture2D::from_image(&img);
                tex.set_filter(FilterMode::Linear);
                (tex, img)
            };
            let (ta, ia) = make();
            let (tb, ib) = make();
            let (tc, ic) = make();
            let (td, id) = make();
            self.gas_tex = Some((ta, ia, tb, ib, tc, ic, td, id));
        }
        let (ta, ia, tb, ib, tc, ic, td, id) = self.gas_tex.as_mut().unwrap();
        let to_byte = |v: f32| (v.clamp(0.0, 1.0) * 255.0) as u8;
        let ambient = world.params.ambient;
        for k in 0..g.len() {
            // (Not over the particles: what gas is in their cells is on its way out.)
            let (a, b, c, d, e) = if g.buried(k) { ([0.0; 4], [ambient, 0.0, 0.0, 0.0], [0.0; 4], [0.0; 4], [0.0; 4]) } else { (g.a[k], g.b[k], g.c[k], g.d[k], g.e[k]) };
            let chlorine = if g.buried(k) { 0.0 } else { g.f[k][0] };
            id.bytes[k * 4..k * 4 + 4].copy_from_slice(&[to_byte(chlorine), 0, 0, 0]);
            // (Ceramic and metal vapours glow with the rock vapour; wax and oil vapour are a
            // pale haze, drawn with the steam.)
            let metal = c[3] + e.iter().sum::<f32>();
            let (a, b) = ([a[0] + c[1] + c[2], a[1], a[2], a[3]], [b[0], b[1] + c[0] + metal, b[2], b[3]]);
            // How cloudy its steam is: cooled below boiling it's fine drops (white cloud); hot,
            // clear vapour.
            let cloud = ((100.0 - b[0]) / 30.0).clamp(0.0, 1.0);
            ia.bytes[k * 4..k * 4 + 4].copy_from_slice(&[to_byte(a[2]), to_byte(a[1]), to_byte((b[0] - ambient) / 900.0), to_byte(a[3])]);
            ib.bytes[k * 4..k * 4 + 4].copy_from_slice(&[to_byte(a[0]), to_byte(b[1]), to_byte(b[2]), to_byte(cloud)]);
            ic.bytes[k * 4..k * 4 + 4].copy_from_slice(&[to_byte(d[0]), to_byte(d[1]), to_byte(d[2]), to_byte(d[3])]);
        }
        ta.update(ia);
        tb.update(ib);
        tc.update(ic);
        td.update(id);
        let dest = DrawTextureParams { dest_size: Some(vec2(g.nx as f32 * crate::gas::CELL * scale, g.ny as f32 * crate::gas::CELL * scale)), ..Default::default() };
        for (m, tex) in [(&self.air_tint_mat, &*tc), (&self.chlorine_mat, &*td), (&self.gas_mat, &*tb), (&self.air_smoke_mat, &*ta), (&self.fire_mat, &*ta)] {
            m.set_uniform("texel", vec2(1.0 / nx as f32, 1.0 / ny as f32));
            m.set_uniform("world", vec2(world.width, world.height));
            m.set_uniform("up", -1.0f32);
            m.set_uniform("time", get_time() as f32);
            gl_use_material(m);
            draw_texture_ex(tex, ox, oy, WHITE, dest.clone());
            gl_use_default_material();
        }
    }

    fn draw_smooth(&mut self, world: &World, ox: f32, oy: f32, scale: f32) {
        let fw = (world.width * scale).round().max(1.0) as u32;
        let fh = (world.height * scale).round().max(1.0) as u32;
        let rt = ensure_target(&mut self.field, fw, fh);
        let detail = ensure_target(&mut self.detail, fw, fh);
        let world_cam = |target: &RenderTarget| {
            let mut cam = Camera2D::from_display_rect(Rect::new(0.0, 0.0, world.width, world.height));
            cam.render_target = Some(target.clone());
            cam
        };

        // 1. Stamp every particle into the fields as a soft blob, in world coordinates:
        //    field 1 = water, wall, sand (+ water foam); field 2 = ice, lava, steam (+ glow).
        set_camera(&world_cam(&rt));
        clear_background(Color::new(0.0, 0.0, 0.0, 0.0));
        gl_use_material(&self.splat_mat);
        // In a looped world a particle near an edge is also drawn where it shows on the far
        // side, so nothing looks cut off at the join.
        let looped = world.params.edges == crate::sim::Edges::Loop;
        let (ww, wh) = (world.width, world.height);
        let images = move |p: Vec2, reach: f32| -> ([Vec2; 4], usize) {
            let mut out = [p; 4];
            if !looped {
                return (out, 1);
            }
            let dx = if p.x < reach { ww } else if p.x > ww - reach { -ww } else { 0.0 };
            let dy = if p.y < reach { wh } else if p.y > wh - reach { -wh } else { 0.0 };
            let mut n = 1;
            if dx != 0.0 {
                out[n] = p + vec2(dx, 0.0);
                n += 1;
            }
            if dy != 0.0 {
                out[n] = p + vec2(0.0, dy);
                n += 1;
            }
            if dx != 0.0 && dy != 0.0 {
                out[n] = p + vec2(dx, dy);
                n += 1;
            }
            (out, n)
        };
        let stamp = |size: f32, color: Color, p: Vec2| {
            let s = size * DIAMETER;
            let (at, n) = images(p, s * 0.5);
            for q in &at[..n] {
                draw_texture_ex(&self.splat, q.x - s * 0.5, q.y - s * 0.5, color, DrawTextureParams {
                    dest_size: Some(vec2(s, s)),
                    ..Default::default()
                });
            }
        };
        let k = SPLAT_INTENSITY;
        let spray = spray_of(world);
        // (A loose particle's stamp: less of it the more it's spray, none when it's all spray.)
        let fleck = |size: f32, i: usize| size * (1.0 - spray[i]);
        // Whether a water particle is mostly among grains (sand): most of what it touches is.
        let in_sand = |i: usize| {
            let n = world.len();
            if world.neighbor_count.len() != n || world.neighbors.len() < n * crate::sim::MAX_NEIGHBORS {
                return false;
            }
            let list = &world.neighbors[i * crate::sim::MAX_NEIGHBORS..i * crate::sim::MAX_NEIGHBORS + world.neighbor_count[i] as usize];
            let (mut sand, mut all) = (0, 0);
            for &j in list {
                let j = j as usize;
                if j < n && world.pos[j].distance(world.pos[i]) < 1.5 {
                    all += 1;
                    if world.mat[j] == Material::Sand {
                        sand += 1;
                    }
                }
            }
            all > 0 && sand * 2 >= all
        };
        // Loose ice (single particles and tiny chunks) is drawn as snow, solid bodies as ice.
        let snow = world.snow_mask();
        // Solids (walls, stone, glass, ice, wood, metal) are drawn sharp, as a mesh over what is
        // still joined, not as blobs (see mesh.rs).
        let solid = crate::mesh::build(world, &snow);
        for i in 0..world.len() {
            let p = vec2(world.pos[i].x, world.pos[i].y);
            match world.mat[i] {
                Material::Wall if !solid.meshed[i] => stamp(WALL_SPLAT, Color::new(0.0, k, 0.0, 0.0), p),
                Material::Water => {
                    let foam = (world.vel[i].length() / 160.0).clamp(0.0, 1.0);
                    // (A drop of water caught among grains is drawn small: drawn full size, a
                    // few of them looked like a pocket of water inside the sand.)
                    let size = if in_sand(i) { WATER_SPLAT * 0.45 } else { fleck(WATER_SPLAT, i) };
                    stamp(size, Color::new(k, 0.0, 0.0, k * foam * foam), p);
                }
                Material::Sand => stamp(fleck(SAND_SPLAT, i), Color::new(0.0, 0.0, k, 0.0), p),
                // Glass grit turns sandy as it wears (see `wear_loose`).
                Material::Glass => {
                    let w = world.wear(i);
                    if w > 0.0 {
                        stamp(fleck(SAND_SPLAT, i), Color::new(0.0, 0.0, k * w, 0.0), p);
                    }
                }
                _ => {}
            }
        }
        draw_corners(solid.of(Material::Wall), |_, v| Color::new(0.0, v, 0.0, 0.0));
        gl_use_default_material();

        let rt2 = ensure_target(&mut self.field2, fw, fh);
        set_camera(&world_cam(&rt2));
        clear_background(Color::new(0.0, 0.0, 0.0, 0.0));
        gl_use_material(&self.splat_mat);
        for i in 0..world.len() {
            let p = vec2(world.pos[i].x, world.pos[i].y);
            let hot = glow(world.temp[i]);
            match world.mat[i] {
                Material::Ice if !snow[i] && !solid.meshed[i] => stamp(ICE_SPLAT, Color::new(k, 0.0, 0.0, 0.0), p),
                Material::Lava | Material::MoltenGlass => stamp(fleck(LAVA_SPLAT, i), Color::new(0.0, k, 0.0, k * hot), p),
                Material::Steam => stamp(STEAM_SPLAT, Color::new(0.0, 0.0, 0.6 * k, 0.0), p),
                _ => {}
            }
            // (Plasma glows its own colour, as a flame in the air: see `FLAME_FRAG`.)
            if hot > 0.0 && world.mat[i] != Material::Plasma {
                stamp(GLOW_SPLAT, Color::new(0.0, 0.0, 0.0, 0.35 * k * hot), p);
            }
        }
        draw_corners(solid.of(Material::Ice), |_, v| Color::new(v, 0.0, 0.0, 0.0));
        gl_use_default_material();

        let rt3 = ensure_target(&mut self.field3, fw, fh);
        set_camera(&world_cam(&rt3));
        clear_background(Color::new(0.0, 0.0, 0.0, 0.0));
        gl_use_material(&self.splat_mat);
        for i in 0..world.len() {
            let p = vec2(world.pos[i].x, world.pos[i].y);
            let t = world.tint[i];
            match world.mat[i] {
                _ if snow[i] => stamp(fleck(SNOW_SPLAT, i), Color::new(k, 0.0, 0.0, 0.0), p),
                // Each lava and steam particle's own tone, for textures that move with them.
                Material::Lava | Material::MoltenGlass => stamp(fleck(LAVA_SPLAT, i), Color::new(0.0, k * t, 0.0, 0.0), p),
                Material::Steam => stamp(STEAM_SPLAT, Color::new(0.0, 0.0, 0.6 * k * t, 0.0), p),
                // Smoke thins out as it ages (its age is kept in `progress`).
                Material::Smoke => {
                    let age = world.progress.get(i).copied().unwrap_or(0.0).clamp(0.0, 1.0);
                    stamp(SMOKE_SPLAT, Color::new(0.0, 0.0, 0.0, 0.5 * k * (1.0 - age)), p)
                }
                _ => {}
            }
        }
        gl_use_default_material();

        let rt4 = ensure_target(&mut self.field4, fw, fh);
        set_camera(&world_cam(&rt4));
        clear_background(Color::new(0.0, 0.0, 0.0, 0.0));
        gl_use_material(&self.splat_mat);
        for i in 0..world.len() {
            let p = vec2(world.pos[i].x, world.pos[i].y);
            match world.mat[i] {
                Material::MoltenGlass => stamp(fleck(LAVA_SPLAT, i), Color::new(0.0, 0.0, k, 0.0), p),
                // (Rubble, loose stone, is drawn on top as separate pebbles: see `draw_rubble`.)
                Material::Stone if !solid.meshed[i] && world.is_solid(i) => stamp(ROCK_SPLAT, Color::new(k, 0.0, 0.0, 0.0), p),
                Material::Glass if !solid.meshed[i] => stamp(GLASS_SPLAT, Color::new(0.0, k * (1.0 - world.wear(i)), 0.0, 0.0), p),
                _ => {}
            }
        }
        draw_corners(solid.of(Material::Stone), |_, v| Color::new(v, 0.0, 0.0, 0.0));
        draw_corners(solid.of(Material::Glass), |i, v| Color::new(0.0, v * (1.0 - world.wear(i)), 0.0, 0.0));
        gl_use_default_material();

        let rt5 = ensure_target(&mut self.field5, fw, fh);
        set_camera(&world_cam(&rt5));
        clear_background(Color::new(0.0, 0.0, 0.0, 0.0));
        gl_use_material(&self.splat_mat);
        for i in 0..world.len() {
            let p = vec2(world.pos[i].x, world.pos[i].y);
            match world.mat[i] {
                Material::Wood if !solid.meshed[i] => {
                    let charred = world.progress.get(i).copied().unwrap_or(0.0).clamp(0.0, 1.0);
                    stamp(WOOD_SPLAT, Color::new(k, 0.0, 0.0, k * charred), p)
                }
                Material::Oil => stamp(fleck(OIL_SPLAT, i), Color::new(0.0, k, 0.0, 0.0), p),
                Material::Ash => stamp(fleck(ASH_SPLAT, i), Color::new(0.0, 0.0, k, 0.0), p),
                _ => {}
            }
        }
        draw_corners(solid.of(Material::Wood), |i, v| {
            let charred = world.progress.get(i).copied().unwrap_or(0.0).clamp(0.0, 1.0);
            Color::new(v, 0.0, 0.0, v * charred)
        });
        gl_use_default_material();

        let rt6 = ensure_target(&mut self.field6, fw, fh);
        set_camera(&world_cam(&rt6));
        clear_background(Color::new(0.0, 0.0, 0.0, 0.0));
        gl_use_material(&self.splat_mat);
        for i in 0..world.len() {
            let p = vec2(world.pos[i].x, world.pos[i].y);
            match world.mat[i] {
                Material::Gunpowder => stamp(fleck(ASH_SPLAT, i), Color::new(k, 0.0, 0.0, 0.0), p),
                Material::Tnt => stamp(WALL_SPLAT, Color::new(0.0, k, 0.0, 0.0), p),
                Material::Pump => stamp(WALL_SPLAT, Color::new(0.0, 0.0, k, k), p),
                Material::Vacuum => stamp(WALL_SPLAT, Color::new(0.0, 0.0, k, 0.0), p),
                _ => {}
            }
        }
        gl_use_default_material();

        // 2. Every sand grain and snow particle stamps its own randomly rotated speckle into the
        //    detail buffer, tinted by its tone, so the texture travels with the grains.
        set_camera(&world_cam(&detail));
        clear_background(Color::new(0.0, 0.0, 0.0, 0.0));
        gl_use_material(&self.detail_mat);
        let ds = DETAIL_SIZE * DIAMETER;
        // Wood stamps long streaks along its grain instead, so the grain shows and turns with it.
        let grain = if world.mat.contains(&Material::Wood) { world.grain_dirs() } else { Vec::new() };
        for i in 0..world.len() {
            if world.mat[i] == Material::Wood {
                let p = world.pos[i];
                let t = world.tint[i];
                let g = grain.get(i).copied().unwrap_or(Vec2::ZERO);
                let angle = if g == Vec2::ZERO { 0.0 } else { g.y.atan2(g.x) };
                let (gw, gh) = (ds * 2.2, ds * 0.9);
                let (at, n) = images(vec2(p.x, p.y), gw * 0.5);
                for q in &at[..n] {
                    draw_texture_ex(&self.grain, q.x - gw * 0.5, q.y - gh * 0.5, Color::new(1.0, 0.15 + 0.85 * t, 1.0, 1.0), DrawTextureParams {
                        dest_size: Some(vec2(gw, gh)),
                        rotation: angle,
                        ..Default::default()
                    });
                }
                continue;
            }
            let sandy = world.mat[i] == Material::Glass && world.wear(i) > 0.0;
            if !matches!(
                world.mat[i],
                Material::Sand
                    | Material::Stone
                    | Material::Ash
                    | Material::Gunpowder
                    | Material::Tnt
                    | Material::Rust
                    | Material::Fabric
                    | Material::Wax
                    | Material::Iron
                    | Material::Steel
                    | Material::Copper
                    | Material::Tin
                    | Material::Bronze
                    | Material::Brick
                    | Material::Mortar
                    | Material::Coal
                    | Material::CoalDust
                    | Material::Ceramic
                    | Material::FrozenOil
                    | Material::DryIce
                    | Material::SolidOxygen
                    | Material::SolidHydrogen
            ) && !snow[i]
                && !sandy
            {
                continue;
            }
            let p = world.pos[i];
            let t = world.tint[i];
            let (at, n) = images(vec2(p.x, p.y), ds * 0.5);
            for q in &at[..n] {
                draw_texture_ex(&self.speckle, q.x - ds * 0.5, q.y - ds * 0.5, Color::new(1.0, 0.15 + 0.85 * t, 1.0, 1.0), DrawTextureParams {
                    dest_size: Some(vec2(ds, ds)),
                    rotation: t * std::f32::consts::TAU * 7.0,
                    ..Default::default()
                });
            }
        }
        gl_use_default_material();
        set_default_camera();

        // 3. Back to front: stone, sand, snow, ice, lava, translucent water, steam, then glow.
        let dest = DrawTextureParams {
            dest_size: Some(vec2(world.width * scale, world.height * scale)),
            flip_y: true,
            ..Default::default()
        };
        let set_uniforms = |m: &Shader| {
            m.set_uniform("texel", vec2(1.0 / fw as f32, 1.0 / fh as f32));
            m.set_uniform("world", vec2(world.width, world.height));
            m.set_uniform("up", 1.0f32);
            m.set_uniform("time", get_time() as f32);
        };
        let composite = |m: &Shader, field: &RenderTarget| {
            set_uniforms(m);
            gl_use_material(m);
            draw_texture_ex(&field.texture, ox, oy, WHITE, dest.clone());
            gl_use_default_material();
        };

        composite(&self.stone_mat, &rt);
        self.sand_mat.set_texture("Detail", detail.texture.clone());
        composite(&self.sand_mat, &rt);
        self.rock_mat.set_texture("Detail", detail.texture.clone());
        composite(&self.rock_mat, &rt4);
        self.ash_mat.set_texture("Detail", detail.texture.clone());
        composite(&self.ash_mat, &rt5);
        self.wood_mat.set_texture("Detail", detail.texture.clone());
        composite(&self.wood_mat, &rt5);
        self.blast_mat.set_texture("Detail", detail.texture.clone());
        composite(&self.blast_mat, &rt6);
        // The newer materials, one pass each, through a scratch field.
        let rt7 = ensure_target(&mut self.field7, fw, fh);
        for &(m, kind, size) in GENERIC.iter() {
            // (Brick's pass draws mortar too.)
            if !world.mat.iter().any(|&x| x.family() == m) {
                continue;
            }
            set_camera(&world_cam(&rt7));
            clear_background(Color::new(0.0, 0.0, 0.0, 0.0));
            gl_use_material(&self.splat_mat);
            for i in 0..world.len() {
                if world.mat[i].family() == m && !solid.meshed[i] {
                    // (Green: brick's mortar, or a gas particle's own tone, for its puffs.)
                    let mortar = if world.mat[i] == Material::Mortar {
                        k
                    } else if world.mat[i].is_gas() {
                        k * world.tint[i]
                    } else {
                        0.0
                    };
                    stamp(size, Color::new(k, mortar, 0.0, 0.0), vec2(world.pos[i].x, world.pos[i].y));
                }
            }
            // (Brick: green marks its mortar.)
            draw_corners(solid.of(m), |i, v| {
                let mortar = world.mat[i] == Material::Mortar;
                Color::new(v, if mortar { v } else { 0.0 }, 0.0, 0.0)
            });
            gl_use_default_material();
            set_default_camera();
            let [mut r, mut g, mut b] = crate::scene::color(m, 0.5, 0.0, m.spawn_temp());
            if (5.5..6.5).contains(&kind) {
                // Molten metal: towards a white-hot orange, by how hot it melts (tin, melting
                // at a low heat, stays silvery).
                let t = glow(m.spawn_temp()).sqrt();
                r += (1.0 - r) * t;
                g += (0.72 - g) * t;
                b += (0.38 - b) * t;
            }
            self.generic_mat.set_uniform("base", vec3(r, g, b));
            self.generic_mat.set_uniform("kind", kind);
            self.generic_mat.set_texture("Detail", detail.texture.clone());
            composite(&self.generic_mat, &rt7);
        }
        // String as a cord along its links.
        if world.mat.contains(&Material::String) {
            let [r, g, b] = crate::scene::color(Material::String, 0.3, 0.0, 20.0);
            let col = Color::new(r * 0.85, g * 0.85, b * 0.85, 1.0);
            for (a, b) in world.link_segments() {
                if a.distance(b) < 2.0 * DIAMETER {
                    draw_line(ox + a.x * scale, oy + a.y * scale, ox + b.x * scale, oy + b.y * scale, (0.5 * DIAMETER * scale).max(1.0), col);
                }
            }
        }
        self.snow_mat.set_texture("Detail", detail.texture.clone());
        composite(&self.snow_mat, &rt3);
        composite(&self.ice_mat, &rt2);
        composite(&self.glass_mat, &rt4);
        self.lava_mat.set_texture("Extra", rt3.texture.clone());
        self.lava_mat.set_texture("Glassy", rt4.texture.clone());
        composite(&self.lava_mat, &rt2);
        composite(&self.water_mat, &rt);
        draw_spray(world, &spray, ox, oy, scale);
        // Oil floats on water, so it is drawn over it.
        composite(&self.oil_mat, &rt5);
        self.steam_mat.set_texture("Extra", rt3.texture.clone());
        composite(&self.steam_mat, &rt2);
        composite(&self.smoke_mat, &rt3);
        composite(&self.glow_mat, &rt2);
        // Plasma's body, through the scratch field (its flame is in the air, drawn next).
        if world.mat.contains(&Material::Plasma) {
            set_camera(&world_cam(&rt7));
            clear_background(Color::new(0.0, 0.0, 0.0, 0.0));
            gl_use_material(&self.splat_mat);
            for i in 0..world.len() {
                if world.mat[i] == Material::Plasma {
                    stamp(PLASMA_SPLAT, Color::new(k, 0.0, 0.0, 0.0), vec2(world.pos[i].x, world.pos[i].y));
                }
            }
            gl_use_default_material();
            set_default_camera();
            composite(&self.plasma_mat, &rt7);
        }
        // Light: each photon a soft streak along its way, added up into its own field, then
        // blurred into beams (see `LIGHT_FRAG`).
        let lamps = world.mat.contains(&Material::Lamp);
        if !world.photons.is_empty() || !world.glints.is_empty() || lamps || !world.rays.is_empty() {
            let rt_light = ensure_target(&mut self.light_field, fw, fh);
            set_camera(&world_cam(&rt_light));
            clear_background(Color::new(0.0, 0.0, 0.0, 0.0));
            gl_use_material(&self.splat_mat);
            let (len, width) = (11.0 * DIAMETER, 2.4 * DIAMETER);
            for ph in &world.photons {
                let [r, g, b] = crate::light::spectrum(ph.wave);
                let mid = ph.pos - ph.dir * (len * 0.4);
                draw_texture_ex(&self.splat, mid.x - len * 0.5, mid.y - width * 0.5, Color::new(r * 0.09, g * 0.09, b * 0.09, 1.0), DrawTextureParams {
                    dest_size: Some(vec2(len, width)),
                    rotation: ph.dir.y.atan2(ph.dir.x),
                    ..Default::default()
                });
            }
            // Laser beams: a soft band along each run.
            for r in &world.rays {
                let [cr, cg, cb] = crate::light::spectrum(r.wave);
                let d = r.b - r.a;
                let len = d.length();
                if len < 1e-3 {
                    continue;
                }
                let k = 0.5 * r.power.sqrt();
                let width = 2.2 * DIAMETER;
                let mid = (r.a + r.b) * 0.5;
                draw_texture_ex(&self.splat, mid.x - (len + width) * 0.5, mid.y - width * 0.5, Color::new(cr * k, cg * k, cb * k, 1.0), DrawTextureParams {
                    dest_size: Some(vec2(len + width, width)),
                    rotation: d.y.atan2(d.x),
                    ..Default::default()
                });
            }
            // Lamps glow: a warm aura round each.
            if lamps {
                let size = 7.0 * DIAMETER;
                for i in 0..world.len() {
                    if world.mat[i] == Material::Lamp {
                        let p = world.pos[i];
                        draw_texture_ex(&self.splat, p.x - size * 0.5, p.y - size * 0.5, Color::new(0.11, 0.1, 0.08, 1.0), DrawTextureParams {
                            dest_size: Some(vec2(size, size)),
                            ..Default::default()
                        });
                    }
                }
            }
            // Glints where light struck or bounced: a flare of its colour, fading.
            for g in &world.glints {
                let [r, gg, b] = crate::light::spectrum(g.wave);
                let fade = (1.0 - g.age / crate::light::GLINT_LIFE).clamp(0.0, 1.0);
                let size = (2.0 + 3.0 * g.age / crate::light::GLINT_LIFE) * DIAMETER;
                let k = 0.35 * fade;
                draw_texture_ex(&self.splat, g.pos.x - size * 0.5, g.pos.y - size * 0.5, Color::new(r * k, gg * k, b * k, 1.0), DrawTextureParams {
                    dest_size: Some(vec2(size, size)),
                    ..Default::default()
                });
            }
            gl_use_default_material();
            set_default_camera();
            composite(&self.light_mat, &rt_light);
        }
        self.draw_air(world, ox, oy, scale);
        self.draw_gas(world, ox, oy, scale);
        draw_embers(world, ox, oy, scale);
        gl_use_material(&self.spark_mat);
        draw_sparks(world, ox, oy, scale);
        draw_current(world, ox, oy, scale);
        gl_use_default_material();
    }
}

/// Plasma's sparks: short, jagged hot-pink zaps from one bit of plasma to another nearby (and
/// now and then out past its edge), struck afresh 20 times a second (more of them for more
/// plasma), each a hot-pink stroke with a bright line down its middle. Drawn as added light
/// (with `ADD_FRAG`), so they shine over the bright plasma rather than darken it.
fn draw_sparks(world: &World, ox: f32, oy: f32, scale: f32) {
    let plasma: Vec<usize> = (0..world.len()).filter(|&i| world.mat[i] == Material::Plasma).collect();
    if plasma.len() < 3 {
        return;
    }
    let tick = (get_time() * 20.0) as u64;
    let mut seed = tick.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (plasma.len() as u64).wrapping_mul(0xD1B5_4A32_D192_ED03) | 1;
    let mut rand = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 11) as f32 / (1u64 << 53) as f32
    };
    let pick = |r: f32| world.pos[plasma[((r * plasma.len() as f32) as usize).min(plasma.len() - 1)]];
    let to_screen = |p: Vec2| vec2(ox + p.x * scale, oy + p.y * scale);
    let sparks = (plasma.len() / 12).clamp(2, 16);
    for _ in 0..sparks {
        let a = pick(rand());
        // The farthest of a few tries still close enough to jump to (a third of them leap
        // out into the air instead).
        let mut b = a;
        if rand() < 0.33 {
            let (ang, len) = (rand() * std::f32::consts::TAU, (3.0 + 4.0 * rand()) * DIAMETER);
            b = a + Vec2::new(ang.cos(), ang.sin()) * len;
        }
        for _ in 0..if b == a { 5 } else { 0 } {
            let c = pick(rand());
            let d = c.distance(a);
            if d < 9.0 * DIAMETER && d > b.distance(a) {
                b = c;
            }
        }
        if b.distance(a) < 1.5 * DIAMETER {
            continue;
        }
        // Jagged: split each segment, kicking its middle sideways (less each time).
        let mut pts = vec![vec2(a.x, a.y), vec2(b.x, b.y)];
        let mut sway = 0.45 * b.distance(a);
        for _ in 0..3 {
            let mut next = Vec::with_capacity(pts.len() * 2);
            for w in pts.windows(2) {
                let (p, q) = (w[0], w[1]);
                next.push(p);
                next.push((p + q) * 0.5 + (q - p).perp().normalize_or_zero() * (rand() - 0.5) * sway);
            }
            next.push(*pts.last().unwrap());
            pts = next;
            sway *= 0.5;
        }
        let bright = 0.55 + 0.45 * rand();
        for w in pts.windows(2) {
            let (p, q) = (to_screen(w[0]), to_screen(w[1]));
            draw_line(p.x, p.y, q.x, q.y, (0.35 * DIAMETER * scale).max(2.0), Color::new(1.0, 0.15, 0.6, 0.75 * bright));
        }
        for w in pts.windows(2) {
            let (p, q) = (to_screen(w[0]), to_screen(w[1]));
            draw_line(p.x, p.y, q.x, q.y, (0.12 * DIAMETER * scale).max(1.0), Color::new(1.0, 0.7, 0.9, bright));
        }
    }
}

/// Electricity (see electric.rs): live conductors glow yellow-white, and arcs jumping a gap
/// are jagged blue-white lines. Drawn as added light.
fn draw_current(world: &World, ox: f32, oy: f32, scale: f32) {
    let to_screen = |p: Vec2| vec2(ox + p.x * scale, oy + p.y * scale);
    // Lightning: a flash over the world as it strikes, then the bolt, a violet-blue glow round
    // a white-hot core, fading.
    for b in &world.bolts {
        let fade = (1.0 - b.age / crate::electric::BOLT_SHOW).clamp(0.0, 1.0);
        if b.age < 0.1 {
            draw_rectangle(ox, oy, world.width * scale, world.height * scale, Color::new(0.55, 0.6, 0.75, 0.35 * (1.0 - b.age / 0.1)));
        }
        // (It flickers as it fades.)
        let flicker = if ((b.age * 40.0) as i32) % 3 == 1 { 0.45 } else { 1.0 };
        for w in b.pts.windows(2) {
            let (p, q) = (to_screen(w[0]), to_screen(w[1]));
            draw_line(p.x, p.y, q.x, q.y, (1.6 * DIAMETER * scale).max(5.0), Color::new(0.45, 0.4, 1.0, 0.35 * fade * flicker));
            draw_line(p.x, p.y, q.x, q.y, (0.35 * DIAMETER * scale).max(1.5), Color::new(0.95, 0.95, 1.0, fade * flicker));
        }
    }
    // Laser beams: a thin bright core along each run (their glow is in the light field).
    for r in &world.rays {
        let [cr, cg, cb] = crate::light::spectrum(r.wave);
        let (p, q) = (to_screen(r.a), to_screen(r.b));
        let k = r.power.sqrt().min(1.0);
        draw_line(p.x, p.y, q.x, q.y, (0.18 * DIAMETER * scale).max(1.0), Color::new(0.5 + 0.5 * cr, 0.5 + 0.5 * cg, 0.5 + 0.5 * cb, 0.9 * k));
    }
    // Conductors carrying current (the GPU engine's electricity, see power.rs).
    if !world.current.is_empty() {
        for i in 0..world.len() {
            let Some(&k) = world.ids.get(i).and_then(|id| world.current.get(id)) else { continue };
            let p = to_screen(world.pos[i]);
            draw_circle(p.x, p.y, 1.1 * DIAMETER * scale, Color::new(1.0, 0.7, 0.2, 0.16 * k));
            draw_circle(p.x, p.y, 0.32 * DIAMETER * scale, Color::new(1.0, 0.95, 0.75, 0.6 * k));
        }
    }
    draw_arcs(world, to_screen, scale);
    if world.sparks.is_empty() {
        return;
    }
    for i in 0..world.len() {
        let Some(s) = world.ids.get(i).and_then(|id| world.sparks.get(id)) else { continue };
        if s.life == 0 {
            continue;
        }
        let k = s.life as f32 / crate::electric::LIFE as f32;
        let p = to_screen(world.pos[i]);
        draw_circle(p.x, p.y, 1.1 * DIAMETER * scale, Color::new(1.0, 0.7, 0.2, 0.16 * k));
        draw_circle(p.x, p.y, 0.32 * DIAMETER * scale, Color::new(1.0, 0.95, 0.75, 0.6 * k));
    }
}

/// Arcs (sparks jumping a gap): jagged blue-white lines, from a seed that changes every
/// frame. Drawn as added light.
fn draw_arcs(world: &World, to_screen: impl Fn(Vec2) -> macroquad::math::Vec2, scale: f32) {
    let mut seed = (get_time() * 60.0) as u64 | 1;
    let mut rand = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 11) as f32 / (1u64 << 53) as f32
    };
    for a in &world.arcs {
        let mut pts = vec![a.a, a.b];
        let mut sway = 0.35 * a.a.distance(a.b);
        for _ in 0..3 {
            let mut next = Vec::with_capacity(pts.len() * 2);
            for w in pts.windows(2) {
                next.push(w[0]);
                next.push((w[0] + w[1]) * 0.5 + (w[1] - w[0]).perp().normalize_or_zero() * (rand() - 0.5) * sway);
            }
            next.push(*pts.last().unwrap());
            pts = next;
            sway *= 0.5;
        }
        for w in pts.windows(2) {
            let (p, q) = (to_screen(w[0]), to_screen(w[1]));
            draw_line(p.x, p.y, q.x, q.y, (0.5 * DIAMETER * scale).max(2.0), Color::new(0.45, 0.6, 1.0, 0.6));
            draw_line(p.x, p.y, q.x, q.y, (0.15 * DIAMETER * scale).max(1.0), Color::new(0.9, 0.95, 1.0, 1.0));
        }
    }
}

/// Sparks (fire particles) as short glowing streaks along their motion.
fn draw_embers(world: &World, ox: f32, oy: f32, scale: f32) {
    let width = (0.12 * DIAMETER * scale).max(1.0);
    for i in 0..world.len() {
        if world.mat[i] != Material::Fire {
            continue;
        }
        let p = world.pos[i];
        let tail = p - world.vel[i].clamp_length_max(60.0) * 0.03;
        let heat = ((world.temp[i] - 550.0) / 550.0).clamp(0.0, 1.0);
        let color = Color::new(1.0, 0.55 + 0.4 * heat, 0.2 + 0.4 * heat, 0.5 + 0.5 * heat);
        draw_line(ox + p.x * scale, oy + p.y * scale, ox + tail.x * scale, oy + tail.y * scale, width, color);
    }
}

/// Sound spreading out: the world dimmed, and every air cell its sound has reached right now
/// lit, cyan for knocks and cracks and orange for blasts, brighter for louder.
fn draw_sound(world: &World, ox: f32, oy: f32, scale: f32) {
    draw_rectangle(ox, oy, world.width * scale, world.height * scale, Color::new(0.0, 0.0, 0.0, 0.55));
    let (field, boom, nx, ny) = world.sound.wave_field();
    if field.iter().all(|&v| v < 0.005) {
        return;
    }
    // One texel per air cell, drawn stretched over the world with smoothing, so the rings are
    // soft lines rather than squares.
    let mut rgba = vec![0u8; nx * ny * 4];
    for i in 0..nx * ny {
        let a = (field[i].sqrt() * 0.9).min(0.85);
        let (r, g, b) = if boom[i] { (255, 160, 70) } else { (110, 225, 255) };
        rgba[i * 4..i * 4 + 4].copy_from_slice(&[r, g, b, (a * 255.0) as u8]);
    }
    let tex = Texture2D::from_rgba8(nx as u16, ny as u16, &rgba);
    tex.set_filter(FilterMode::Linear);
    draw_texture_ex(&tex, ox, oy, WHITE, DrawTextureParams { dest_size: Some(vec2(nx as f32 * crate::air::CELL * scale, ny as f32 * crate::air::CELL * scale)), ..Default::default() });
}

/// Every bond of a rigid solid (and every metal link between neighbours) as a line: red for
/// tension, blue for compression, brighter and thicker as it nears breaking (metal: as it
/// nears bending for good, or tearing).
fn draw_stress(world: &World, ox: f32, oy: f32, scale: f32) {
    draw_rectangle(ox, oy, world.width * scale, world.height * scale, Color::new(0.0, 0.0, 0.0, 0.65));
    for (a, b, load) in world.bond_loads().chain(world.metal_link_loads()) {
        // sqrt so that moderate loads already show clearly.
        let k = load.abs().min(1.0).sqrt();
        let (r, g, bl) = if load >= 0.0 { (1.0, 0.25 + 0.5 * (1.0 - k), 0.2) } else { (0.25, 0.55 + 0.3 * (1.0 - k), 1.0) };
        let (pa, pb) = (world.pos[a], world.pos[b]);
        // (A bond across the join of a looped world would be drawn right across it.)
        if pa.distance(pb) > 4.0 * DIAMETER {
            continue;
        }
        draw_line(
            ox + pa.x * scale,
            oy + pa.y * scale,
            ox + pb.x * scale,
            oy + pb.y * scale,
            1.0 + 2.0 * k,
            Color::new(r, g, bl, 0.2 + 0.8 * k),
        );
    }
}

/// One flat square per particle, for the materials `include` accepts: in material colours,
/// or with `heat`, coloured by temperature.
fn draw_squares(world: &World, ox: f32, oy: f32, scale: f32, include: impl Fn(Material) -> bool, heat: bool) {
    let size = DIAMETER * scale;
    for i in 0..world.len() {
        if !include(world.mat[i]) {
            continue;
        }
        let p = world.pos[i];
        let [r, g, b] = if heat {
            crate::scene::heat_color(crate::thermal::felt(world.mat[i], world.temp[i]))
        } else {
            crate::scene::color(world.mat[i], world.tint[i], world.vel[i].length(), world.temp[i])
        };
        draw_rectangle(
            ox + (p.x - DIAMETER * 0.5) * scale,
            oy + (p.y - DIAMETER * 0.5) * scale,
            size,
            size,
            Color::new(r, g, b, 1.0),
        );
    }
}

/// The air: pressure as a tint over each cell (red above the open air's, blue below), then
/// the wind as streaks, one per air cell (every other cell when they are small on screen),
/// pointing downwind, longer and brighter the faster the air there.
/// The Air view on the GPU engine: the air grid's pressure (warm above the open air's,
/// blue below; logarithmic, so a pump and a blast both show) and its wind as arrows.
fn draw_gas_air(world: &World, ox: f32, oy: f32, scale: f32) {
    let g = &world.gas;
    if g.len() == 0 {
        return;
    }
    let cell = crate::gas::CELL;
    let mut img = Image::gen_image_color(g.nx as u16, g.ny as u16, Color::new(0.0, 0.0, 0.0, 0.0));
    for (k, px) in img.bytes.chunks_exact_mut(4).enumerate() {
        let p = g.b[k][3];
        if g.solid[k][0] > 0.5 || p.abs() < AIR_VIEW_QUIET {
            continue;
        }
        let t = ((p.abs() / AIR_VIEW_QUIET).ln() / (AIR_VIEW_FULL / AIR_VIEW_QUIET).ln()).clamp(0.0, 1.0);
        let c = if p > 0.0 { [1.0, 0.25 + 0.55 * t * t, 0.15] } else { [0.25, 0.5, 1.0] };
        for i in 0..3 {
            px[i] = (c[i] * 255.0) as u8;
        }
        px[3] = ((0.1 + 0.5 * t) * 255.0) as u8;
    }
    let tex = Texture2D::from_image(&img);
    tex.set_filter(FilterMode::Linear);
    draw_texture_ex(&tex, ox, oy, WHITE, DrawTextureParams { dest_size: Some(vec2(g.nx as f32 * cell * scale, g.ny as f32 * cell * scale)), ..Default::default() });
    // Arrows about every 8 pixels.
    let every = ((8.0 / (cell * scale)).ceil() as usize).max(1);
    let reach = cell * every as f32 * 0.9;
    for y in (every / 2..g.ny).step_by(every) {
        for x in (every / 2..g.nx).step_by(every) {
            let k = y * g.nx + x;
            if g.solid[k][0] > 0.5 {
                continue;
            }
            let v = g.v[k];
            let speed = v.length();
            if speed < 1.5 {
                continue;
            }
            let p = Vec2::new((x as f32 + 0.5) * cell, (y as f32 + 0.5) * cell);
            let len = reach * (speed / (speed + 15.0)) * 1.5;
            let d = v / speed * len;
            let t = (speed / 80.0).clamp(0.0, 1.0);
            let col = Color::new(0.45 + 0.55 * t, 0.75 + 0.2 * t, 1.0, 0.35 + 0.6 * t);
            let (x0, y0) = (ox + (p.x - d.x * 0.5) * scale, oy + (p.y - d.y * 0.5) * scale);
            let (x1, y1) = (ox + (p.x + d.x * 0.5) * scale, oy + (p.y + d.y * 0.5) * scale);
            draw_line(x0, y0, x1, y1, 1.5, col);
            draw_circle(x1, y1, 1.5, col);
        }
    }
}

/// The Air view (GPU engine): pressure closer to the open air's than this isn't shown (the
/// wind's own stirring), and this much shows at full colour.
const AIR_VIEW_QUIET: f32 = 300.0;
const AIR_VIEW_FULL: f32 = 100000.0;

fn draw_wind(world: &World, ox: f32, oy: f32, scale: f32) {
    if crate::gpu::active() {
        draw_gas_air(world, ox, oy, scale);
        return;
    }
    let a = &world.air;
    let cell = crate::air::CELL;
    // Pressure as one smooth image, a pixel per cell. Logarithmic, so a gentle pump and a
    // blast both show.
    let (w, h) = (a.nx as u16, a.ny as u16);
    let mut img = Image::gen_image_color(w, h, Color::new(0.0, 0.0, 0.0, 0.0));
    for (i, px) in img.bytes.chunks_exact_mut(4).enumerate() {
        let p = a.p[i];
        if a.solid[i] || p.abs() < 30.0 {
            continue;
        }
        let t = ((p.abs() / 30.0).ln() / (50000.0f32 / 30.0).ln()).clamp(0.0, 1.0);
        let c = if p > 0.0 { [1.0, 0.25 + 0.55 * t * t, 0.15] } else { [0.25, 0.5, 1.0] };
        let alpha = 0.1 + 0.5 * t;
        for k in 0..3 {
            px[k] = (c[k] * 255.0) as u8;
        }
        px[3] = (alpha * 255.0) as u8;
    }
    let tex = Texture2D::from_image(&img);
    tex.set_filter(FilterMode::Linear);
    draw_texture_ex(&tex, ox, oy, WHITE, DrawTextureParams {
        dest_size: Some(vec2(a.nx as f32 * cell * scale, a.ny as f32 * cell * scale)),
        ..Default::default()
    });
    let every = if cell * scale < 12.0 { 2 } else { 1 };
    let reach = cell * every as f32 * 0.9;
    for y in (0..a.ny).step_by(every) {
        for x in (0..a.nx).step_by(every) {
            let i = y * a.nx + x;
            if a.solid[i] {
                continue;
            }
            let v = a.cell_velocity(i);
            let speed = v.length();
            if speed < 1.5 {
                continue;
            }
            let p = Vec2::new((x as f32 + 0.5) * cell, (y as f32 + 0.5) * cell);
            if p.x > world.width || p.y > world.height {
                continue;
            }
            // Length grows with speed but levels off, so a gale doesn't draw across the screen.
            let len = reach * (speed / (speed + 15.0)) * 1.5;
            let d = v / speed * len;
            let t = (speed / 80.0).clamp(0.0, 1.0);
            let col = Color::new(0.45 + 0.55 * t, 0.75 + 0.2 * t, 1.0, 0.35 + 0.6 * t);
            let (x0, y0) = (ox + (p.x - d.x * 0.5) * scale, oy + (p.y - d.y * 0.5) * scale);
            let (x1, y1) = (ox + (p.x + d.x * 0.5) * scale, oy + (p.y + d.y * 0.5) * scale);
            draw_line(x0, y0, x1, y1, 1.5, col);
            draw_circle(x1, y1, 1.5, col);
        }
    }
}

/// The flow view (see `Renderer::draw_flow`): the speed (units a second) at which a patch is
/// half as bright as it gets. Lower lights up gentle currents more; higher tells fast ones apart.
const FLOW_SPEED: f32 = 20.0;
/// How far (world units) each streak is drawn out along the flow, each way: longer shows a
/// current's shape further, shorter keeps small swirls sharp.
const FLOW_STREAK: f32 = 8.0;
/// How strongly the streaks show (higher = harder light and dark lines).
const FLOW_CONTRAST: f32 = 3.5;
/// How coarse the streaks' grain is, in patches (a particle across each): bigger gives fewer,
/// softer, wider streaks; 1 is as fine as it goes (and grainy).
const FLOW_GRAIN_SIZE: f32 = 2.0;
/// How much of the brightness is streaks rather than plain speed (0 = speed only, 1 = all streaks).
const FLOW_GRAIN: f32 = 0.6;
/// One flow tracer to every this many moving patches (lower = more tracers).
const FLOW_TRACER_EVERY: usize = 14;
/// How long a tracer lives (seconds, give or take half) before it starts again elsewhere.
const FLOW_LIFE: f32 = 1.5;
/// A tracer's line width, in screen pixels.
const FLOW_TRACER_WIDTH: f32 = 1.5;
/// Slower than this (units a second) a patch counts as still: no tracers there.
const FLOW_MIN: f32 = 2.0;
/// How many frames of path a tracer's tail shows (longer tails = longer lines).
const TRAIL: usize = 14;

/// A flow tracer: where it has been, newest first (`len` of them so far), and its age and
/// lifetime in seconds.
struct Tracer {
    trail: [Vec2; TRAIL],
    len: usize,
    age: f32,
    life: f32,
}

/// How much of each new frame's motion the view takes in (1 = no easing, jittery; lower is
/// steadier but lags).
const FLOW_EASE: f32 = 0.35;
/// How far the normal look underneath is darkened (0 = not at all, 1 = black).
const FLOW_DIM: f32 = 0.75;

/// The pixel view (see `Renderer::draw_pixels`): how much each particle's own shade varies
/// its colour (sand three times as much).
const PIXEL_SHADE: f32 = 0.05;
/// How deep (pixels) water gets before it's as dark as it goes.
const PIXEL_DEEP: f32 = 100.0;
/// How fast (units a second) water moves to be as foamy-light as it gets.
const PIXEL_FOAM_SPEED: f32 = 250.0;
/// An empty pixel with at least this many of its 8 neighbours filled is filled in (higher
/// leaves more gaps; 8 fills only pinholes).
const PIXEL_FILL: usize = 5;

/// Whether a material breaks into spray or dust when it flies loose (see `SPRAY_ALONE`).
fn sprays(m: Material) -> bool {
    matches!(m, Material::Water | Material::Sand | Material::Lava | Material::MoltenGlass | Material::Oil | Material::Ash | Material::Gunpowder)
}

/// How much each particle is spray (0: part of a body, 1: a loose fleck): by how many others
/// are within a couple of diameters (counted on a grid of cells two diameters across, over the
/// 3 x 3 cells round each). Snow, worn glass grit and the like count by what they're drawn as.
fn spray_of(world: &World) -> Vec<f32> {
    let cell = 2.0 * DIAMETER;
    let (nx, ny) = ((world.width / cell).ceil().max(1.0) as usize + 2, (world.height / cell).ceil().max(1.0) as usize + 2);
    let at = |p: Vec2| -> usize {
        // (One cell of margin all round, for things just past the edge.)
        let x = ((p.x / cell).floor() as i64 + 1).clamp(0, nx as i64 - 1) as usize;
        let y = ((p.y / cell).floor() as i64 + 1).clamp(0, ny as i64 - 1) as usize;
        y * nx + x
    };
    let mut count = vec![0u16; nx * ny];
    for &p in &world.pos {
        let k = at(vec2(p.x, p.y));
        count[k] = count[k].saturating_add(1);
    }
    let alone = crate::pressure::knob("SPRAY_ALONE", SPRAY_ALONE);
    let joined = crate::pressure::knob("SPRAY_JOINED", SPRAY_JOINED).max(alone + 1.0);
    (0..world.len())
        .map(|i| {
            if !sprays(world.mat[i]) {
                return 0.0;
            }
            let k = at(vec2(world.pos[i].x, world.pos[i].y));
            let (x, y) = (k % nx, k / nx);
            let mut n = 0u32;
            for yy in y.saturating_sub(1)..(y + 2).min(ny) {
                for xx in x.saturating_sub(1)..(x + 2).min(nx) {
                    n += count[yy * nx + xx] as u32;
                }
            }
            let others = n.saturating_sub(1) as f32;
            (1.0 - (others - alone) / (joined - alone)).clamp(0.0, 1.0)
        })
        .collect()
}

/// The spray: each loose fleck as a short streak back along its flight, thin, in its own
/// colour (water's paler, as foam and droplets catch the light), faded by how much it's spray.
/// Lone drops of water (rain, and spray thrown off waves): a thin see-through streak behind
/// each, fading out towards its tail. Width in diameters, how opaque its head is, and how far
/// back it reaches (seconds of its fall, at most `RAIN_MAX` diameters). Env vars RAIN_WIDTH,
/// RAIN_ALPHA, RAIN_STREAK override.
const RAIN_WIDTH: f32 = 0.22;
const RAIN_ALPHA: f32 = 0.55;
const RAIN_STREAK: f32 = 0.05;
const RAIN_MAX: f32 = 7.0;
/// How many pieces a streak's fade is drawn in.
const RAIN_STEPS: usize = 4;

struct Rain {
    width: f32,
    alpha: f32,
    streak: f32,
}

impl Rain {
    fn now(scale: f32) -> Self {
        Rain {
            width: (crate::pressure::knob("RAIN_WIDTH", RAIN_WIDTH) * DIAMETER * scale).max(1.0),
            alpha: crate::pressure::knob("RAIN_ALPHA", RAIN_ALPHA),
            streak: crate::pressure::knob("RAIN_STREAK", RAIN_STREAK),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_rain(p: Vec2, v: Vec2, s: f32, [r, g, b]: [f32; 3], rain: &Rain, ox: f32, oy: f32, scale: f32) {
    let back = v * rain.streak;
    let len = back.length().min(RAIN_MAX * DIAMETER);
    let a = rain.alpha * s;
    let (hx, hy) = (ox + p.x * scale, oy + p.y * scale);
    if len * scale < rain.width * 2.0 {
        let w = rain.width * 1.5;
        draw_rectangle(hx - w * 0.5, hy - w * 0.5, w, w, Color::new(r, g, b, a));
        return;
    }
    let dir = back / len.max(1e-6);
    // Head to tail, each piece fainter.
    for k in 0..RAIN_STEPS {
        let (t0, t1) = (k as f32 / RAIN_STEPS as f32, (k + 1) as f32 / RAIN_STEPS as f32);
        let p0 = p - dir * len * t0;
        let p1 = p - dir * len * t1;
        let fade = 1.0 - t0;
        draw_line(ox + p0.x * scale, oy + p0.y * scale, ox + p1.x * scale, oy + p1.y * scale, rain.width, Color::new(r, g, b, a * fade * fade));
    }
}

fn draw_spray(world: &World, spray: &[f32], ox: f32, oy: f32, scale: f32) {
    let width = (crate::pressure::knob("SPRAY_WIDTH", SPRAY_WIDTH) * DIAMETER * scale).max(1.0);
    let streak = crate::pressure::knob("SPRAY_STREAK", SPRAY_STREAK);
    let rain = Rain::now(scale);
    for i in 0..world.len() {
        let s = spray[i];
        if s <= 0.0 {
            continue;
        }
        let m = world.mat[i];
        let [mut r, mut g, mut b] = crate::scene::color(m, world.tint[i], 0.0, world.temp[i]);
        if m == Material::Water {
            r += (0.92 - r) * 0.6;
            g += (0.97 - g) * 0.6;
            b += (1.0 - b) * 0.6;
        }
        let p = world.pos[i];
        let v = world.vel[i];
        if m == Material::Water {
            draw_rain(p, v, s, [r, g, b], &rain, ox, oy, scale);
            continue;
        }
        // (At least a dot's length; at most a few diameters, however fast.)
        let back = v * streak;
        let len = back.length().clamp(0.0, 4.0 * DIAMETER);
        let back = if len > 0.0 { back.normalize() * len } else { back };
        let (x1, y1) = (ox + p.x * scale, oy + p.y * scale);
        let (x0, y0) = (x1 - back.x * scale, y1 - back.y * scale);
        let col = Color::new(r, g, b, 0.9 * s);
        if len * scale < width {
            draw_rectangle(x1 - width * 0.5, y1 - width * 0.5, width, width, col);
        } else {
            draw_line(x0, y0, x1, y1, width, col);
        }
    }
}
