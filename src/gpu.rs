//! The GPU engine (stage 1): the simulation's motion runs on the graphics card, every particle
//! at once, for the materials ported so far (`on_gpu`: water, sand, steel and stone, for now
//! all moving as liquid or grains). The world's particles stay in `World` as before: each
//! frame they go up to the GPU, it runs the substeps, and their new positions and velocities
//! come back (for drawing, the tools and undo). What the GPU doesn't do yet (heat, sound,
//! air, the other materials and tools) is off while it runs; `--cpu` runs the old engine.

use crate::sim::{Material, World};
use glam::Vec2;
use std::sync::atomic::{AtomicBool, Ordering};

/// Substeps a frame, and solver passes each substep.
const SUBSTEPS: u32 = 8;
const ITERATIONS: u32 = 4;
/// Extra passes over the solids' contacts alone each substep, after those, while there are
/// solid pieces: a heavy stone resting on loose rubble squeezed it (bits pressed closer than a
/// width) with only the solver's four.
const CONTACT_PASSES: u32 = 4;
/// Passes over metal's links each substep: metal is stiff, and a long beam needs its
/// corrections carried right along it.
const LINK_ITERATIONS: u32 = 30;
/// Grid cell (the neighbour reach) and how many particles a cell holds.
const CELL: f32 = crate::sim::WATER_H;
const CAP: u32 = 24;
const WG: u32 = 256;
/// The CPU engine's substeps, that the viscosity per substep is tuned for.
const CPU_SUBSTEPS: f32 = 12.0;
/// How much of the CPU's push-apart speed a solid may get (several passes a substep push it,
/// where the CPU's one does: the whole would bounce things about).
const SEPARATION_SHARE: f32 = 0.15;
/// How fast pushing water apart may launch it (units/s, past what it already had that way).
/// The CPU allows 3, but here several passes a substep push it, and water landing on sand
/// stayed restless (at 10 too, and it hardly helped waves once viscosity was down); much
/// lower (0.5) and water couldn't get out of the way of sand sinking through it, and it soaks
/// the energy out of waves.
const LIQUID_SEPARATION: f32 = 3.0;
/// The share of each liquid's viscosity the GPU engine uses: it runs viscosity every substep,
/// and the full amount damped waves out within a second or two.
const VISCOSITY_SHARE: f32 = 0.3;
/// Loose grains: how fast pushing them apart may launch them (units/s), and the share of the
/// speed they hit with that they may bounce back with.
const GRAIN_SEPARATION: f32 = 0.5;
const GRAIN_BOUNCE: f32 = 0.0;


static ACTIVE: AtomicBool = AtomicBool::new(false);

/// Whether the GPU engine is running (so the UI offers only what it can do).
pub fn active() -> bool {
    ACTIVE.load(Ordering::Relaxed)
}

/// The materials the GPU engine does so far.
pub fn on_gpu(m: Material) -> bool {
    matches!(m, Material::Water | Material::Sand | Material::Steel | Material::Stone | Material::Gravel)
}

/// The GPU engine is (or is about to be) running: the UI offers only what it can do.
pub fn set_active(on: bool) {
    ACTIVE.store(on, Ordering::Relaxed);
}

/// Where the GPU's compiled programs are kept between runs.
fn cache_path() -> Option<std::path::PathBuf> {
    std::env::var_os("APPDATA").map(|a| std::path::PathBuf::from(a).join("Crucible").join("gpu-cache.bin"))
}

/// Whether `m` can be used now (everything, on the CPU engine).
pub fn usable(m: Material) -> bool {
    !active() || on_gpu(m)
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    n: u32,
    gw: u32,
    gh: u32,
    cap: u32,
    world: [f32; 2],
    dt: f32,
    h: f32,
    gravity: [f32; 2],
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
    sep_solid: f32,
    sep_liquid: f32,
    settle_after: f32,
    support: f32,
    colors: u32,
    link_passes: u32,
    nbodies: u32,
    crack_speed: f32,
    sep_grain: f32,
    grain_bounce: f32,
    // The wave paddle's face (the left wall) at the frame's start and end, and the substeps
    // it moves across (0 and 0: no paddle).
    wave_from: f32,
    wave_to: f32,
    subs: u32,
    _pad: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Mat {
    inv_mass: f32,
    gravity_scale: f32,
    mu_s: f32,
    mu_k: f32,
    kind: u32,
    visc: f32,
    tension: f32,
    link_k: f32,
    give: f32,
    sleep: f32,
    _pad: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GLink {
    a: u32,
    b: u32,
    rest: f32,
    made: f32,
}

/// The particle buffers, for up to `cap` particles and `link_cap` links.
struct Buffers {
    cap: usize,
    link_cap: usize,
    pos: wgpu::Buffer,
    vel: wgpu::Buffer,
    mat: wgpu::Buffer,
    links: wgpu::Buffer,
    push: wgpu::Buffer,
    adj: wgpu::Buffer,
    still: wgpu::Buffer,
    members: wgpu::Buffer,
    ranges: wgpu::Buffer,
    rest: wgpu::Buffer,
    read: wgpu::Buffer,
    group: wgpu::BindGroup,
}

pub struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    layout: wgpu::BindGroupLayout,
    passes: Vec<(&'static str, wgpu::ComputePipeline)>,
    params: wgpu::Buffer,
    mats: wgpu::Buffer,
    cells: wgpu::Buffer,
    items: wgpu::Buffer,
    grid: (u32, u32),
    bufs: Option<Buffers>,
    /// Metal's link count and the particle count last frame: when either changes (a tear, a
    /// join, metal painted or erased), metal pieces take their rest shape afresh from where
    /// they are.
    metal_seen: (usize, usize),
}

impl Gpu {
    /// The engine on the best graphics card there is, or None if there is none it can use.
    /// The engine for a world `width` x `height`, on the best graphics card there is (Vulkan
    /// first: it compiles the GPU's programs far faster than DirectX 12, and keeps them
    /// between runs), or None if there is none it can use. Takes a few seconds the first time.
    pub fn new(width: f32, height: f32) -> Option<Self> {
        let started = std::time::Instant::now();
        let forced = if std::env::var("GPU_DX12").is_ok() {
            Some(wgpu::Backends::DX12)
        } else if std::env::var("GPU_VK").is_ok() {
            Some(wgpu::Backends::VULKAN)
        } else {
            None
        };
        let tries = forced.map_or(vec![wgpu::Backends::VULKAN, wgpu::Backends::DX12], |b| vec![b]);
        tries.into_iter().find_map(|b| Self::on(b, width, height, started))
    }

    fn on(backends: wgpu::Backends, width: f32, height: f32, started: std::time::Instant) -> Option<Self> {
        // (Not OpenGL: macroquad draws with it, and wgpu's own OpenGL would take its context.)
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        desc.backends = backends;
        let instance = wgpu::Instance::new(desc);
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        }))
        .ok()?;
        let info = adapter.get_info();
        if std::env::var("GPU_TIME").is_ok() { eprintln!("  adapter: {:.2} s", started.elapsed().as_secs_f32()); }
        if info.device_type == wgpu::DeviceType::Cpu {
            return None;
        }
        let mut limits = wgpu::Limits::default();
        limits.max_storage_buffers_per_shader_stage = adapter.limits().max_storage_buffers_per_shader_stage.min(16);
        limits.max_compute_workgroup_size_x = 1024;
        limits.max_compute_invocations_per_workgroup = 1024;
        limits.max_storage_buffer_binding_size = adapter.limits().max_storage_buffer_binding_size;
        limits.max_buffer_size = adapter.limits().max_buffer_size;
        let cacheable = adapter.features().contains(wgpu::Features::PIPELINE_CACHE);
        let required_features = if cacheable { wgpu::Features::PIPELINE_CACHE } else { wgpu::Features::empty() };
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor { label: Some("crucible"), required_limits: limits, required_features, ..Default::default() })).ok()?;
        // The compiled programs from last time, if any (used only if they match this card and
        // driver).
        let cache_file = cache_path();
        let cache = cacheable.then(|| {
            let data = cache_file.as_ref().and_then(|p| std::fs::read(p).ok());
            // SAFETY: wgpu checks the data's header against this device, and with `fallback`
            // starts empty if it doesn't match.
            unsafe { device.create_pipeline_cache(&wgpu::PipelineCacheDescriptor { label: Some("crucible"), data: data.as_deref(), fallback: true }) }
        });
        if std::env::var("GPU_TIME").is_ok() { eprintln!("  device: {:.2} s", started.elapsed().as_secs_f32()); }
        eprintln!("GPU engine on {}", info.name);

        let entry = |binding: u32, ty: wgpu::BufferBindingType| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let mut entries = vec![entry(0, wgpu::BufferBindingType::Uniform)];
        entries.extend((1..=7).map(|b| entry(b, wgpu::BufferBindingType::Storage { read_only: false })));
        entries.extend((8..=9).map(|b| entry(b, wgpu::BufferBindingType::Storage { read_only: true })));
        entries.extend((10..=11).map(|b| entry(b, wgpu::BufferBindingType::Storage { read_only: false })));
        entries.push(entry(12, wgpu::BufferBindingType::Storage { read_only: true }));
        entries.push(entry(13, wgpu::BufferBindingType::Storage { read_only: false }));
        entries.extend((14..=15).map(|b| entry(b, wgpu::BufferBindingType::Storage { read_only: true })));
        // (Rest shapes: metal's dents are written back into them.)
        entries.push(entry(16, wgpu::BufferBindingType::Storage { read_only: false }));
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: None, entries: &entries });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("gpu"), source: wgpu::ShaderSource::Wgsl(include_str!("gpu.wgsl").into()) });
        if std::env::var("GPU_TIME").is_ok() { eprintln!("  module: {:.2} s", started.elapsed().as_secs_f32()); }
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(&layout)], ..Default::default() });
        // (Compiled side by side: one after another, the GPU's compiler took many seconds.)
        let names = ["clear", "predict", "bin", "lambda", "solve", "apply", "finish", "viscosity", "commit", "touch", "touch_solids", "links_all", "shapes", "shapes_record", "rigid_vel"];
        let passes: Vec<(&'static str, wgpu::ComputePipeline)> = std::thread::scope(|scope| {
            let jobs: Vec<_> = names
                .into_iter()
                .map(|name| {
                    let (device, pl, module, cache) = (&device, &pl, &module, cache.as_ref());
                    scope.spawn(move || {
                        let p = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                            label: Some(name),
                            layout: Some(pl),
                            module,
                            entry_point: Some(name),
                            compilation_options: Default::default(),
                            cache,
                        });
                        (name, p)
                    })
                })
                .collect();
            jobs.into_iter().map(|j| j.join().expect("pipeline")).collect()
        });

        let buffer = |size: u64, usage: wgpu::BufferUsages| device.create_buffer(&wgpu::BufferDescriptor { label: None, size: size.max(16), usage, mapped_at_creation: false });
        let params = buffer(std::mem::size_of::<Params>() as u64, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        let mats = buffer((Material::ALL.len() * std::mem::size_of::<Mat>()) as u64, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST);
        if let (Some(c), Some(p)) = (&cache, &cache_file) {
            if let Some(data) = c.get_data() {
                let _ = std::fs::create_dir_all(p.parent().unwrap_or(p));
                let _ = std::fs::write(p, data);
            }
        }
        eprintln!("GPU engine ({:?}) ready in {:.2} s", info.backend, started.elapsed().as_secs_f32());
        let (cells, items) = (buffer(16, wgpu::BufferUsages::STORAGE), buffer(16, wgpu::BufferUsages::STORAGE));
        let mut gpu = Self { device, queue, layout, passes, params, mats, cells, items, grid: (0, 0), bufs: None, metal_seen: (usize::MAX, 0) };
        gpu.set_size(width, height);
        Some(gpu)
    }

    /// Make the grid for a world `width` x `height` (a new density changes its size).
    pub fn set_size(&mut self, width: f32, height: f32) {
        let (gw, gh) = ((width / CELL).ceil() as u32 + 1, (height / CELL).ceil() as u32 + 1);
        if (gw, gh) == self.grid {
            return;
        }
        let mk = |size: u64| self.device.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        // (One more past the grid's counts: how many substeps of this frame are done, for the
        // wave paddle.)
        self.cells = mk((gw * gh + 1) as u64 * 4);
        self.items = mk((gw * gh * CAP) as u64 * 4);
        self.grid = (gw, gh);
        // (The particle buffers' binding names the grid's: made again on the next step.)
        self.bufs = None;
    }

    /// Room on the GPU for `n` particles and `nl` links (grown by half again when it runs out).
    fn room(&mut self, n: usize, nl: usize) {
        if self.bufs.as_ref().is_some_and(|b| b.cap >= n && b.link_cap >= nl) {
            return;
        }
        let cap = (n + n / 2).max(4096).max(self.bufs.as_ref().map_or(0, |b| b.cap));
        let link_cap = (nl + nl / 2).max(1024).max(self.bufs.as_ref().map_or(0, |b| b.link_cap));
        let d = &self.device;
        let mk = |size: usize, usage: wgpu::BufferUsages| d.create_buffer(&wgpu::BufferDescriptor { label: None, size: size as u64, usage, mapped_at_creation: false });
        let rw = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC;
        let pos = mk(cap * 8, rw);
        let vel = mk(cap * 8, rw);
        let pred = mk(cap * 8, rw);
        let lam = mk(cap * 4, rw);
        let delta = mk(cap * 8, rw);
        let mat = mk(cap * 4, rw);
        let links = mk(link_cap * 16, rw);
        let push = mk(cap * 8, rw);
        let adj = mk(link_cap * 2 * 4, rw);
        let still = mk(cap * 4, rw);
        let members = mk(cap * 4, rw);
        let ranges = mk(cap * 8, rw);
        let rest = mk(cap * 8, rw);
        // (Read back: positions and velocities, the links, settling counts and outside pushes.)
        let read = mk(cap * (8 + 8 + 4 + 8 + 8) + link_cap * 16, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
        fn e(binding: u32, b: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
            wgpu::BindGroupEntry { binding, resource: b.as_entire_binding() }
        }
        let group = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.layout,
            entries: &[
                e(0, &self.params),
                e(1, &pos),
                e(2, &vel),
                e(3, &pred),
                e(4, &lam),
                e(5, &delta),
                e(6, &self.cells),
                e(7, &self.items),
                e(8, &mat),
                e(9, &self.mats),
                e(10, &links),
                e(11, &push),
                e(12, &adj),
                e(13, &still),
                e(14, &members),
                e(15, &ranges),
                e(16, &rest),
            ],
        });
        self.bufs = Some(Buffers { cap, link_cap, pos, vel, mat, links, push, adj, still, members, ranges, rest, read, group });
    }

    /// One frame of `dt` seconds: up to the GPU, the substeps, and back.
    pub fn step(&mut self, world: &mut World, dt: f32) {
        let t = std::time::Instant::now();
        world.gpu_begin(dt);
        let n = world.len();
        if n == 0 {
            return;
        }
        // (`GPU_SUB` / `GPU_ITER`: other substeps and passes, for tuning.)
        let substeps = std::env::var("GPU_SUB").ok().and_then(|v| v.parse().ok()).unwrap_or(SUBSTEPS);
        let contact_passes = std::env::var("GPU_CONTACT").ok().and_then(|v| v.parse().ok()).unwrap_or(CONTACT_PASSES);
        let iterations = std::env::var("GPU_ITER").ok().and_then(|v| v.parse().ok()).unwrap_or(ITERATIONS);
        let h = dt / substeps as f32;
        // The wave paddle: where it is as the frame starts and where it will be as it ends.
        let (wave_from, wave_to) = match world.wave.as_mut() {
            Some(w) => {
                let a = w.x();
                w.advance(dt);
                (a, w.x())
            }
            None => (0.0, 0.0),
        };
        let p = &world.params;
        let (rho0, grad_sum) = world.gpu_rest();
        let r = CELL;
        let gravity = match p.gravity_mode {
            crate::sim::GravityMode::Off => Vec2::ZERO,
            _ => p.gravity,
        };
        let params = Params {
            n: n as u32,
            gw: self.grid.0,
            gh: self.grid.1,
            cap: CAP,
            world: [world.width, world.height],
            dt: h,
            h: r,
            gravity: gravity.into(),
            radial: if p.gravity_mode == crate::sim::GravityMode::Radial { 1.0 } else { 0.0 },
            rho0,
            eps: p.water_softness * grad_sum,
            vmax: p.max_step * crate::sim::DIAMETER / h,
            poly6_k: 4.0 / (std::f32::consts::PI * r.powi(8)),
            spiky_k: 30.0 / (std::f32::consts::PI * r.powi(5)),
            tension_k: 32.0 / (std::f32::consts::PI * r.powi(9)),
            tension_r6: r.powi(6) / 64.0,
            tension_scale: p.surface_tension * h,
            friction_scale: p.friction_scale,
            nlinks: 0,
            sep_solid: p.max_separation_speed * SEPARATION_SHARE,
            sep_liquid: p.liquid_separation_speed.min(LIQUID_SEPARATION),
            settle_after: (p.sleep_delay / h).ceil(),
            support: p.support_fraction,
            colors: 0,
            link_passes: LINK_ITERATIONS,
            nbodies: 0,
            crack_speed: 0.0,
            sep_grain: GRAIN_SEPARATION,
            grain_bounce: GRAIN_BOUNCE,
            wave_from,
            wave_to,
            subs: substeps,
            _pad: [0.0; 2],
        };
        // Viscosity is eased in per substep: the same blend over a frame as the CPU's.
        let mats: Vec<Mat> = Material::ALL
            .iter()
            .map(|&m| {
                let pr = m.props();
                let kind = if !on_gpu(m) {
                    0
                } else if m.is_fluid() {
                    1
                } else if pr.inv_mass == 0.0 {
                    3
                } else {
                    2
                };
                let (mu_s, mu_k) = if m.is_bondable() { pr.loose_mu } else { (pr.mu_static, pr.mu_kinetic) };
                let c = (crate::sim::water_viscosity(m) * world.params.viscosity_scale * VISCOSITY_SHARE).clamp(0.0, 1.0);
                let visc = 1.0 - (1.0 - c).powf(CPU_SUBSTEPS / substeps as f32);
                let (link_k, give) = match pr.link {
                    Some(l) => (l.stiffness, l.plastic.map_or(f32::INFINITY, |p| p.yield_strain)),
                    None => (0.0, f32::INFINITY),
                };
                Mat { inv_mass: pr.inv_mass, gravity_scale: pr.gravity_scale, mu_s, mu_k, kind, visc, tension: pr.tension, link_k, give, sleep: if pr.link.is_some_and(|l| l.plastic.is_some()) { pr.loose_sleep } else { pr.sleep_speed } * world.params.sleep_scale, _pad: [0.0; 2] }
            })
            .collect();
        let ids: Vec<u32> = world.mat.iter().map(|&m| m as u32).collect();
        // Metal's links, and each particle's links (packed: where its run starts, then the
        // runs).
        let metal = |m: Material| m.props().link.is_some_and(|l| l.plastic.is_some());
        let mut which = Vec::new();
        let mut glinks = Vec::new();
        for (k, l) in world.links.iter().enumerate() {
            if l.rest >= 0.0 && (l.a as usize) < n && (l.b as usize) < n && metal(world.mat[l.a as usize]) && on_gpu(world.mat[l.a as usize]) {
                which.push(k);
                glinks.push(GLink { a: l.a, b: l.b, rest: l.rest, made: l.made });
            }
        }
        // Group the links so no two in a group share a particle (greedily: each takes the
        // first group neither end is in yet), then sort them group by group.
        let mut used = vec![0u64; n];
        let mut color = Vec::with_capacity(glinks.len());
        for l in &glinks {
            let taken = used[l.a as usize] | used[l.b as usize];
            let c = (!taken).trailing_zeros().min(63);
            used[l.a as usize] |= 1 << c;
            used[l.b as usize] |= 1 << c;
            color.push(c);
        }
        let colors = color.iter().copied().max().map_or(0, |c| c + 1) as usize;
        let mut order: Vec<usize> = (0..glinks.len()).collect();
        order.sort_by_key(|&k| color[k]);
        let glinks: Vec<GLink> = order.iter().map(|&k| glinks[k]).collect();
        let which: Vec<usize> = order.iter().map(|&k| which[k]).collect();
        let mut color_start = vec![0u32; colors + 1];
        for &c in &color {
            color_start[c as usize + 1] += 1;
        }
        for c in 0..colors {
            color_start[c + 1] += color_start[c];
        }
        let nl = glinks.len();
        // How many links each particle has (for settling: linked solids don't).
        let mut adj_start = vec![0u32; n + 1];
        for l in &glinks {
            adj_start[l.a as usize + 1] += 1;
            adj_start[l.b as usize + 1] += 1;
        }
        for i in 0..n {
            adj_start[i + 1] += adj_start[i];
        }
        // Rigid pieces (big enough to be solid; smaller bits are loose rubble, moving as
        // grains): their members, and each particle's piece packed above its material.
        let mut ids = ids;
        let mut members: Vec<u32> = Vec::new();
        let mut ranges: Vec<[u32; 2]> = Vec::new();
        let bodies = &world.bodies;
        for &(s, e) in &bodies.ranges {
            if e - s < crate::rigid::MIN_SOLID {
                continue;
            }
            let first = bodies.members[s as usize] as usize;
            if !on_gpu(world.mat[first]) {
                continue;
            }
            let start = members.len() as u32;
            for &i in &bodies.members[s as usize..e as usize] {
                ids[i as usize] |= (ranges.len() as u32 + 1) << 8;
                members.push(i);
            }
            ranges.push([start, members.len() as u32]);
        }
        let nstone = ranges.len();
        world.rest.resize(n, Vec2::ZERO);
        // Metal pieces (particles joined by links) are shape-matched like stone: rigid, but a
        // bit pushed out of shape past the metal's yield takes the dent (its rest position
        // follows; see `fit_shape`), and links drawn out past its ductility tear (`tear`).
        // (Solved as a web of links on the GPU, the links and the contacts fought: metal
        // drifted, spun and shredded.)
        {
            let piece = world.metal_pieces();
            let fresh = self.metal_seen != (nl, n);
            self.metal_seen = (nl, n);
            let mut groups: std::collections::HashMap<u32, Vec<u32>> = std::collections::HashMap::new();
            for i in 0..n {
                if adj_start[i + 1] > adj_start[i] {
                    groups.entry(piece[i]).or_default().push(i as u32);
                }
            }
            let mut groups: Vec<Vec<u32>> = groups.into_values().filter(|g| g.len() as u32 >= crate::rigid::MIN_SOLID).collect();
            groups.sort_by_key(|g| g[0]);
            // Metal can't be crushed into less room: bits of a piece whose rest positions have
            // been dented closer than a width are pushed apart again in the rest shape, so a
            // squashed part spreads out sideways (a bulge) instead of packing into itself.
            if !fresh && world.neighbor_count.len() == n && world.neighbors.len() >= n * crate::sim::MAX_NEIGHBORS {
                let mut piece_of = vec![u32::MAX; n];
                for (k, g) in groups.iter().enumerate() {
                    for &i in g {
                        piece_of[i as usize] = k as u32;
                    }
                }
                let room = 0.97 * crate::sim::DIAMETER;
                for _ in 0..4 {
                    for i in 0..n {
                        if piece_of[i] == u32::MAX {
                            continue;
                        }
                        let m = crate::sim::MAX_NEIGHBORS;
                        for k in 0..world.neighbor_count[i] as usize {
                            let j = world.neighbors[i * m + k] as usize;
                            if j <= i || j >= n || piece_of[j] != piece_of[i] {
                                continue;
                            }
                            let d = world.rest[j] - world.rest[i];
                            let l = d.length();
                            if l < room && l > 1e-6 {
                                let f = d / l * ((room - l) * 0.5);
                                world.rest[i] -= f;
                                world.rest[j] += f;
                            }
                        }
                    }
                }
            }
            for g in groups {
                let start = members.len() as u32;
                for &i in &g {
                    ids[i as usize] = (ids[i as usize] & 255) | ((ranges.len() as u32 + 1) << 8);
                    members.push(i);
                    if fresh {
                        world.rest[i as usize] = world.pos[i as usize];
                    }
                }
                ranges.push([start, members.len() as u32]);
            }
        }
        let nbodies = ranges.len();
        let params = Params { nlinks: nl as u32, colors: colors as u32, nbodies: nbodies as u32, ..params };
        self.room(n, nl);
        let b = self.bufs.as_ref().unwrap();
        if nl > 0 {
            self.queue.write_buffer(&b.links, 0, bytemuck::cast_slice(&glinks));
            self.queue.write_buffer(&b.adj, 0, bytemuck::cast_slice(&color_start));
        }
        self.queue.write_buffer(&b.mat, 0, bytemuck::cast_slice(&ids));
        if nbodies > 0 {
            self.queue.write_buffer(&b.members, 0, bytemuck::cast_slice(&members));
            self.queue.write_buffer(&b.ranges, 0, bytemuck::cast_slice(&ranges));
            self.queue.write_buffer(&b.rest, 0, bytemuck::cast_slice(&world.rest));
        }
        self.queue.write_buffer(&b.push, 0, bytemuck::cast_slice(&vec![Vec2::ZERO; n]));
        // (How everything was moving as the frame began, for the stress solve.)
        let v0 = world.vel.clone();
        self.queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&params));
        self.queue.write_buffer(&self.mats, 0, bytemuck::cast_slice(&mats));
        self.queue.write_buffer(&b.pos, 0, bytemuck::cast_slice(&world.pos));
        self.queue.write_buffer(&b.vel, 0, bytemuck::cast_slice(&world.vel));
        let still: Vec<u32> = (0..n).map(|i| world.still.get(i).copied().unwrap_or(0) as u32).collect();
        self.queue.write_buffer(&b.still, 0, bytemuck::cast_slice(&still));

        let t_enc = std::time::Instant::now();
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        enc.clear_buffer(&self.cells, (self.grid.0 * self.grid.1) as u64 * 4, Some(4));
        {
            let groups = |count: u32| count.div_ceil(WG);
            let (np, nc) = (groups(n as u32), groups(self.grid.0 * self.grid.1));
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            cp.set_bind_group(0, &b.group, &[]);
            let pass = |name: &str| &self.passes.iter().find(|p| p.0 == name).unwrap().1;
            let mut run = |name: &str, g: u32| {
                cp.set_pipeline(pass(name));
                cp.dispatch_workgroups(g, 1, 1);
            };
            for _ in 0..substeps {
                run("predict", np);
                run("clear", nc);
                run("bin", np);
                for it in 0..iterations {
                    run("lambda", np);
                    run("solve", np);
                    run("apply", np);
                    run("touch", np);
                    run("apply", np);
                    if nbodies > 0 {
                        run(if it == 0 { "shapes_record" } else { "shapes" }, nbodies as u32);
                    }
                }
                // (Only with solid pieces about: what they squeeze, and the passes cost a
                // couple of milliseconds a frame.)
                for _ in 0..if nbodies > 0 { contact_passes } else { 0 } {
                    run("touch_solids", np);
                    run("apply", np);
                    run("shapes", nbodies as u32);
                }
                if nl > 0 {
                    run("links_all", 1);
                }
                run("finish", np);
                if nbodies > 0 {
                    run("rigid_vel", nbodies as u32);
                }
                run("viscosity", np);
                run("commit", np);
            }
        }
        let bytes = (n * 8) as u64;
        let link_bytes = (nl * 16) as u64;
        enc.copy_buffer_to_buffer(&b.pos, 0, &b.read, 0, bytes);
        enc.copy_buffer_to_buffer(&b.vel, 0, &b.read, bytes, bytes);
        if nl > 0 {
            enc.copy_buffer_to_buffer(&b.links, 0, &b.read, bytes * 2, link_bytes);
        }
        let still_bytes = (n * 4) as u64;
        enc.copy_buffer_to_buffer(&b.still, 0, &b.read, bytes * 2 + link_bytes, still_bytes);
        enc.copy_buffer_to_buffer(&b.push, 0, &b.read, bytes * 2 + link_bytes + still_bytes, bytes);
        // (And the rest shapes: metal's dents.)
        if nbodies > 0 {
            enc.copy_buffer_to_buffer(&b.rest, 0, &b.read, bytes * 3 + link_bytes + still_bytes, bytes);
        }
        let enc_ms = t_enc.elapsed().as_secs_f32() * 1000.0;
        let t_gpu = std::time::Instant::now();
        self.queue.submit([enc.finish()]);

        // Back: positions, velocities, and how long each link now is at rest.
        let slice = b.read.slice(..bytes * 4 + link_bytes + still_bytes);
        let push: Vec<Vec2>;
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        if std::env::var("GPU_TIME").is_ok() { eprintln!("encode {enc_ms:.2} ms, submit+wait {:.2} ms", t_gpu.elapsed().as_secs_f32() * 1000.0); }
        {
            let data = slice.get_mapped_range().expect("read back");
            let all: &[Vec2] = bytemuck::cast_slice(&data[..(bytes * 2) as usize]);
            world.pos.copy_from_slice(&all[..n]);
            world.vel.copy_from_slice(&all[n..2 * n]);
            let back: &[GLink] = bytemuck::cast_slice(&data[(bytes * 2) as usize..(bytes * 2 + link_bytes) as usize]);
            for (l, &k) in back.iter().zip(&which) {
                world.links[k].rest = l.rest;
            }
            let held: &[u32] = bytemuck::cast_slice(&data[(bytes * 2 + link_bytes) as usize..(bytes * 2 + link_bytes + still_bytes) as usize]);
            world.still.resize(n, 0);
            for (s, &h) in world.still.iter_mut().zip(held) {
                *s = h.min(u16::MAX as u32) as u16;
            }
            let at = (bytes * 2 + link_bytes + still_bytes) as usize;
            push = data[at..at + bytes as usize].chunks_exact(8).map(|c| Vec2::new(f32::from_le_bytes(c[0..4].try_into().unwrap()), f32::from_le_bytes(c[4..8].try_into().unwrap()))).collect();
            if nbodies > nstone {
                let rest: &[Vec2] = bytemuck::cast_slice(&data[at + bytes as usize..at + 2 * bytes as usize]);
                world.rest.copy_from_slice(&rest[..n]);
            }
        }
        b.read.unmap();
        tear(world, &which, &adj_start);
        world.gpu_end(t.elapsed().as_secs_f32() * 1000.0);
        if nstone > 0 {
            world.gpu_crack(dt, h, &push, &v0);
        }
    }
}

/// What the CPU decides once a frame: metal links drawn out past their metal's ductility, or
/// pulled plainly apart, tear (a link drawn out only tears if neither end is left with no
/// links: a neck parts, no grain is stripped bare).
fn tear(world: &mut World, which: &[usize], adj_start: &[u32]) {
    let links_at = |i: usize| adj_start[i + 1] - adj_start[i];
    let mut torn = false;
    let debug = std::env::var("STEEL_DEBUG").is_ok();
    let (mut n_wide, mut n_drawn, mut n_all, mut r_sum, mut r_max, mut r_min) = (0, 0, 0, 0.0f32, 0.0f32, f32::MAX);
    for &k in which {
        let l = world.links[k];
        let (a, b) = (l.a as usize, l.b as usize);
        let Some(plastic) = world.mat[a].props().link.and_then(|k| k.plastic) else { continue };
        let len = world.pos[a].distance(world.pos[b]);
        // (Drawn out: a dent's stretch shows in how far apart its ends now are.)
        let drawn = l.rest.max(len) / l.made - 1.0 > plastic.ductility;
        let wide = len > l.rest + 2.0 * crate::sim::DIAMETER;
        if wide || (drawn && links_at(a) > 1 && links_at(b) > 1) {
            world.links[k].rest = -1.0;
            torn = true;
            if debug {
                if wide { n_wide += 1 } else { n_drawn += 1 }
            }
        }
        if debug && l.rest >= 0.0 {
            let r = l.rest / l.made;
            r_sum += r;
            r_max = r_max.max(r);
            r_min = r_min.min(r);
            n_all += 1;
        }
    }
    if debug {
        eprintln!("tear: wide {n_wide} drawn {n_drawn}; rest/made mean {:.3} min {r_min:.3} max {r_max:.3} over {n_all}", r_sum / n_all.max(1) as f32);
    }
    if torn {
        world.links.retain(|l| l.rest >= 0.0);
    }
}

