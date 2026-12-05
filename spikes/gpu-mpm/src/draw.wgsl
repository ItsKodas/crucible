// Every particle as a small round dot, read straight from the simulation's buffers and
// coloured by how fast it moves (deep blue at rest, pale foam when fast).

struct View {
    scale: vec2f,
    offset: vec2f,
    radius: vec2f,
    _pad: vec2f,
};

@group(0) @binding(0) var<uniform> V: View;
@group(0) @binding(1) var<storage, read> pos: array<vec2f>;
@group(0) @binding(2) var<storage, read> vel: array<vec2f>;

struct Out {
    @builtin(position) clip: vec4f,
    @location(0) uv: vec2f,
    @location(1) speed: f32,
};

@vertex
fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> Out {
    var corners = array<vec2f, 6>(
        vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0),
        vec2f(-1.0, -1.0), vec2f(1.0, 1.0), vec2f(-1.0, 1.0),
    );
    let corner = corners[vi];
    let p = pos[ii] * V.scale + V.offset;
    var o: Out;
    o.clip = vec4f(p + corner * V.radius, 0.0, 1.0);
    o.uv = corner;
    o.speed = length(vel[ii]);
    return o;
}

@fragment
fn fs(i: Out) -> @location(0) vec4f {
    if (dot(i.uv, i.uv) > 1.0) {
        discard;
    }
    let t = clamp(i.speed / 60.0, 0.0, 1.0);
    let deep = vec3f(0.05, 0.22, 0.55);
    let foam = vec3f(0.75, 0.9, 1.0);
    let c = mix(deep, foam, t * t);
    return vec4f(c, 1.0);
}
