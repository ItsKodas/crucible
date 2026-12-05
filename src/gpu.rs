//! The GPU engine: the simulation runs on the graphics card as MLS-MPM (see gpu.wgsl), every
//! particle and grid cell at once, for the materials ported so far (`on_gpu`: water, sand,
//! steel and stone). The world's particles stay in `World`: each frame they go up to the GPU
//! with each one's MPM state (how it is deformed, whether it has broken), the GPU runs the
//! substeps, and it all comes back (for drawing, the tools and undo). The CPU then makes what
//! the GPU decided visible: cracked stone loses its bonds, torn steel its links. What the GPU
//! doesn't do yet (heat, sound, air, the other materials and tools) is off while it runs;
//! `--cpu` runs the old engine.

use crate::sim::{Material, World};
use glam::Vec2;
use std::sync::atomic::{AtomicBool, Ordering};

/// The grid's cell size (world units: about 4 particles a cell).
const CELL: f32 = 2.0;
/// Each particle's share of space (a hexagonal lattice of spacing 1).
const P_VOL: f32 = 0.866;
const WG: u32 = 256;
/// Substeps a frame at least and at most (the step is set by how fast stress travels through
/// the stiffest material there: under about a third of a cell a substep).
const MIN_SUBSTEPS: u32 = 6;
const MAX_SUBSTEPS: u32 = 64;
const COURANT: f32 = 0.35;
/// How strongly particles are nudged from crowded spots to sparse ones each substep (see
/// `g2p` in gpu.wgsl).
const SHIFT: f32 = 0.0;
/// Water in sand: how fast (units/s, per unit a cell is overfilled) water is pushed up out of
/// sand and sand settles through it, and the drag between them where they share a cell.
const SEEP: f32 = 60.0;
const DRAG: f32 = 20.0;
/// How hard solids grip the world's walls.
const WALL_FRICTION: f32 = 0.6;

static ACTIVE: AtomicBool = AtomicBool::new(false);

/// Whether the GPU engine is running (so the UI offers only what it can do).
pub fn active() -> bool {
    ACTIVE.load(Ordering::Relaxed)
}

/// The materials the GPU engine does so far.
pub fn on_gpu(m: Material) -> bool {
    matches!(m, Material::Water | Material::Sand | Material::Steel | Material::Stone)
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

/// A particle's MPM state, kept in `World::mpm` between frames: its affine velocity C and
/// deformation F (both column-major 2x2), and (J for liquids, broken, how much it has given,
/// strain as a share of breaking).
pub type State = [f32; 12];

/// A fresh particle's state: undeformed, unbroken.
pub const FRESH: State = [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0];

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    n: u32,
    gw: u32,
    gh: u32,
    radial: u32,
    world: [f32; 2],
    dt: f32,
    dx: f32,
    gravity: [f32; 2],
    p_vol: f32,
    vmax: f32,
    wall_friction: f32,
    shift: f32,
    fill: f32,
    seep: f32,
    drag: f32,
    cohesion: f32,
    _p: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable, Default)]
struct Mat {
    mass: f32,
    model: u32,
    mu: f32,
    lambda: f32,
    a: f32,
    b: f32,
    gravity_scale: f32,
    friction: f32,
}

/// How each material behaves on the GPU (see `Mat` in gpu.wgsl), and how fast stress travels
/// through it (units/s), which sets the substep.
fn material(m: Material) -> (Mat, f32) {
    let p = m.props();
    let mass = if p.inv_mass > 0.0 { 1.0 / p.inv_mass } else { 0.0 };
    let rho = mass / P_VOL;
    // Lame parameters from stiffness (Young's modulus) and Poisson's ratio.
    let lame = |e: f32, nu: f32| (e / (2.0 * (1.0 + nu)), e * nu / ((1.0 + nu) * (1.0 - 2.0 * nu)));
    let wave = |mu: f32, lambda: f32| ((lambda + 2.0 * mu) / rho.max(1e-6)).sqrt();
    let base = Mat { mass, gravity_scale: p.gravity_scale, friction: p.mu_static, ..Default::default() };
    if !on_gpu(m) {
        return (Mat { model: 0, ..base }, 0.0);
    }
    match m {
        Material::Water => {
            // (Stiff enough that the deepest pool, under gravity of 250, squeezes a few percent.)
            let k = 600_000.0;
            (Mat { model: 1, lambda: k, ..base }, (k / rho).sqrt())
        }
        Material::Sand => {
            let (mu, lambda) = lame(3_000_000.0, 0.3);
            // Piles at about 35 degrees.
            let phi = 35f32.to_radians();
            let alpha = (2.0f32 / 3.0).sqrt() * 2.0 * phi.sin() / (3.0 - phi.sin());
            (Mat { model: 2, mu, lambda, a: alpha, ..base }, wave(mu, lambda))
        }
        Material::Stone => {
            let (mu, lambda) = lame(15_000_000.0, 0.2);
            let crack = std::env::var("STONE_CRACK").ok().and_then(|v| v.parse().ok()).unwrap_or(STONE_CRACK);
            (Mat { model: 3, mu, lambda, a: crack, ..base }, wave(mu, lambda))
        }
        _ => {
            // Metal: stiff, gives past its yield, tears past its ductility.
            let plastic = p.link.and_then(|l| l.plastic);
            let (mu, lambda) = lame(40_000_000.0, 0.3);
            let (give, ductility) = plastic.map_or((0.02, 0.5), |pl| (pl.yield_strain, pl.ductility));
            (Mat { model: 4, mu, lambda, a: give, b: ductility, ..base }, wave(mu, lambda))
        }
    }
}

/// How far stone stretches along any axis before it cracks.
const STONE_CRACK: f32 = 0.04;

/// The particle buffers, for up to `cap` particles.
struct Buffers {
    cap: usize,
    pos: wgpu::Buffer,
    vel: wgpu::Buffer,
    aff: wgpu::Buffer,
    def: wgpu::Buffer,
    st: wgpu::Buffer,
    mat: wgpu::Buffer,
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
    grid: wgpu::Buffer,
    gvel: wgpu::Buffer,
    cells: (u32, u32),
    bufs: Option<Buffers>,
}

impl Gpu {
    /// The engine for a world `width` x `height`, on the best graphics card there is (Vulkan
    /// first: it compiles the GPU's programs far faster than DirectX 12, and keeps them
    /// between runs), or None if there is none it can use.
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
        // (Never OpenGL: macroquad draws with it, and wgpu's own OpenGL would take its context.)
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
        if info.device_type == wgpu::DeviceType::Cpu {
            return None;
        }
        let mut limits = wgpu::Limits::default();
        limits.max_storage_buffers_per_shader_stage = adapter.limits().max_storage_buffers_per_shader_stage.min(16);
        limits.max_storage_buffer_binding_size = adapter.limits().max_storage_buffer_binding_size;
        limits.max_buffer_size = adapter.limits().max_buffer_size;
        let cacheable = adapter.features().contains(wgpu::Features::PIPELINE_CACHE);
        let required_features = if cacheable { wgpu::Features::PIPELINE_CACHE } else { wgpu::Features::empty() };
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor { label: Some("crucible"), required_limits: limits, required_features, ..Default::default() })).ok()?;
        eprintln!("GPU engine on {}", info.name);
        // The compiled programs from last time, if any (used only if they match this card and
        // driver).
        let cache_file = cache_path();
        let cache = cacheable.then(|| {
            let data = cache_file.as_ref().and_then(|p| std::fs::read(p).ok());
            // SAFETY: wgpu checks the data's header against this device, and with `fallback`
            // starts empty if it doesn't match.
            unsafe { device.create_pipeline_cache(&wgpu::PipelineCacheDescriptor { label: Some("crucible"), data: data.as_deref(), fallback: true }) }
        });

        let entry = |binding: u32, ty: wgpu::BufferBindingType| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let rw = wgpu::BufferBindingType::Storage { read_only: false };
        let ro = wgpu::BufferBindingType::Storage { read_only: true };
        let entries = [entry(0, wgpu::BufferBindingType::Uniform), entry(1, rw), entry(2, rw), entry(3, rw), entry(4, rw), entry(5, rw), entry(6, ro), entry(7, ro), entry(8, rw), entry(9, rw)];
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: None, entries: &entries });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("gpu"), source: wgpu::ShaderSource::Wgsl(include_str!("gpu.wgsl").into()) });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(&layout)], ..Default::default() });
        // (Compiled side by side.)
        let names = ["clear", "p2g", "update", "g2p"];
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
        if let (Some(c), Some(p)) = (&cache, &cache_file) {
            if let Some(data) = c.get_data() {
                let _ = std::fs::create_dir_all(p.parent().unwrap_or(p));
                let _ = std::fs::write(p, data);
            }
        }
        eprintln!("GPU engine ({:?}) ready in {:.2} s", info.backend, started.elapsed().as_secs_f32());
        let buffer = |size: u64, usage: wgpu::BufferUsages| device.create_buffer(&wgpu::BufferDescriptor { label: None, size: size.max(16), usage, mapped_at_creation: false });
        let params = buffer(std::mem::size_of::<Params>() as u64, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        let mats = buffer((Material::ALL.len() * std::mem::size_of::<Mat>()) as u64, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST);
        let (grid, gvel) = (buffer(16, wgpu::BufferUsages::STORAGE), buffer(16, wgpu::BufferUsages::STORAGE));
        let mut gpu = Self { device, queue, layout, passes, params, mats, grid, gvel, cells: (0, 0), bufs: None };
        gpu.set_size(width, height);
        Some(gpu)
    }

    /// Make the grids for a world `width` x `height` (a new density changes its size).
    pub fn set_size(&mut self, width: f32, height: f32) {
        let (gw, gh) = ((width / CELL).ceil() as u32 + 1, (height / CELL).ceil() as u32 + 1);
        if (gw, gh) == self.cells {
            return;
        }
        let mk = |size: u64| self.device.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage: wgpu::BufferUsages::STORAGE, mapped_at_creation: false });
        self.grid = mk((gw * gh) as u64 * 9 * 4);
        self.gvel = mk((gw * gh) as u64 * 16);
        self.cells = (gw, gh);
        // (The particle buffers' binding names the grids: made again on the next step.)
        self.bufs = None;
    }

    /// Room on the GPU for `n` particles (grown by half again when it runs out).
    fn room(&mut self, n: usize) {
        if self.bufs.as_ref().is_some_and(|b| b.cap >= n) {
            return;
        }
        let cap = (n + n / 2).max(4096);
        let d = &self.device;
        let mk = |size: usize, usage: wgpu::BufferUsages| d.create_buffer(&wgpu::BufferDescriptor { label: None, size: size as u64, usage, mapped_at_creation: false });
        let rw = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC;
        let (pos, vel) = (mk(cap * 8, rw), mk(cap * 8, rw));
        let (aff, def, st) = (mk(cap * 16, rw), mk(cap * 16, rw), mk(cap * 16, rw));
        let mat = mk(cap * 4, rw);
        let read = mk(cap * (8 + 8 + 16 * 3), wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
        fn e(binding: u32, b: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
            wgpu::BindGroupEntry { binding, resource: b.as_entire_binding() }
        }
        let group = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.layout,
            entries: &[e(0, &self.params), e(1, &pos), e(2, &vel), e(3, &aff), e(4, &def), e(5, &st), e(6, &mat), e(7, &self.mats), e(8, &self.grid), e(9, &self.gvel)],
        });
        self.bufs = Some(Buffers { cap, pos, vel, aff, def, st, mat, read, group });
    }

    /// One frame of `dt` seconds: up to the GPU, the substeps, and back.
    pub fn step(&mut self, world: &mut World, dt: f32) {
        let t = std::time::Instant::now();
        world.gpu_begin(dt);
        let n = world.len();
        if n == 0 {
            return;
        }
        // Each particle's MPM state (fresh for one new or moved here since last frame).
        world.mpm_align();
        let table: Vec<(Mat, f32)> = Material::ALL.iter().map(|&m| material(m)).collect();
        // The substep: stress must cross under a third of a cell each, in the stiffest
        // material there.
        let mut present = vec![false; Material::ALL.len()];
        for &m in &world.mat {
            present[m as usize] = true;
        }
        let wave = table.iter().zip(&present).filter(|(_, p)| **p).map(|((_, c), _)| *c).fold(1.0f32, f32::max);
        let substeps = ((dt * wave / (COURANT * CELL)).ceil() as u32).clamp(MIN_SUBSTEPS, MAX_SUBSTEPS);
        let h = dt / substeps as f32;
        let p = &world.params;
        let gravity = match p.gravity_mode {
            crate::sim::GravityMode::Off => Vec2::ZERO,
            _ => p.gravity,
        };
        let params = Params {
            n: n as u32,
            gw: self.cells.0,
            gh: self.cells.1,
            radial: (p.gravity_mode == crate::sim::GravityMode::Radial) as u32,
            world: [world.width, world.height],
            dt: h,
            dx: CELL,
            gravity: gravity.into(),
            p_vol: P_VOL,
            vmax: 0.45 * CELL / h,
            wall_friction: WALL_FRICTION * p.friction_scale,
            shift: std::env::var("GPU_SHIFT").ok().and_then(|v| v.parse().ok()).unwrap_or(SHIFT),
            fill: CELL * CELL / P_VOL,
            seep: std::env::var("GPU_SEEP").ok().and_then(|v| v.parse().ok()).unwrap_or(SEEP),
            drag: std::env::var("GPU_DRAG").ok().and_then(|v| v.parse().ok()).unwrap_or(DRAG),
            cohesion: std::env::var("GPU_COH").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0),
            _p: [0.0; 2],
        };
        let mats: Vec<Mat> = table.iter().map(|(m, _)| *m).collect();
        let ids: Vec<u32> = world.mat.iter().map(|&m| m as u32).collect();
        let (mut aff, mut def, mut st) = (Vec::with_capacity(n * 4), Vec::with_capacity(n * 4), Vec::with_capacity(n * 4));
        for s in &world.mpm {
            aff.extend_from_slice(&s[0..4]);
            def.extend_from_slice(&s[4..8]);
            st.extend_from_slice(&s[8..12]);
        }
        self.room(n);
        let b = self.bufs.as_ref().unwrap();
        self.queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&params));
        self.queue.write_buffer(&self.mats, 0, bytemuck::cast_slice(&mats));
        self.queue.write_buffer(&b.pos, 0, bytemuck::cast_slice(&world.pos));
        self.queue.write_buffer(&b.vel, 0, bytemuck::cast_slice(&world.vel));
        self.queue.write_buffer(&b.aff, 0, bytemuck::cast_slice(&aff));
        self.queue.write_buffer(&b.def, 0, bytemuck::cast_slice(&def));
        self.queue.write_buffer(&b.st, 0, bytemuck::cast_slice(&st));
        self.queue.write_buffer(&b.mat, 0, bytemuck::cast_slice(&ids));

        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let groups = |count: u32| count.div_ceil(WG);
            let (np, nc) = (groups(n as u32), groups(self.cells.0 * self.cells.1));
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            cp.set_bind_group(0, &b.group, &[]);
            let pass = |name: &str| &self.passes.iter().find(|p| p.0 == name).unwrap().1;
            for _ in 0..substeps {
                for (name, g) in [("clear", nc), ("p2g", np), ("update", nc), ("g2p", np)] {
                    cp.set_pipeline(pass(name));
                    cp.dispatch_workgroups(g, 1, 1);
                }
            }
        }
        let (b8, b16) = ((n * 8) as u64, (n * 16) as u64);
        enc.copy_buffer_to_buffer(&b.pos, 0, &b.read, 0, b8);
        enc.copy_buffer_to_buffer(&b.vel, 0, &b.read, b8, b8);
        enc.copy_buffer_to_buffer(&b.aff, 0, &b.read, b8 * 2, b16);
        enc.copy_buffer_to_buffer(&b.def, 0, &b.read, b8 * 2 + b16, b16);
        enc.copy_buffer_to_buffer(&b.st, 0, &b.read, b8 * 2 + b16 * 2, b16);
        self.queue.submit([enc.finish()]);

        // Back: positions, velocities and every particle's state.
        let total = b8 * 2 + b16 * 3;
        let slice = b.read.slice(..total);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        {
            let data = slice.get_mapped_range().expect("read back");
            let f: &[f32] = bytemuck::cast_slice(&data);
            for i in 0..n {
                world.pos[i] = Vec2::new(f[i * 2], f[i * 2 + 1]);
                world.vel[i] = Vec2::new(f[n * 2 + i * 2], f[n * 2 + i * 2 + 1]);
                let s = &mut world.mpm[i];
                s[0..4].copy_from_slice(&f[n * 4 + i * 4..n * 4 + i * 4 + 4]);
                s[4..8].copy_from_slice(&f[n * 8 + i * 4..n * 8 + i * 4 + 4]);
                s[8..12].copy_from_slice(&f[n * 12 + i * 4..n * 12 + i * 4 + 4]);
            }
        }
        b.read.unmap();
        world.gpu_broken();
        world.gpu_end(t.elapsed().as_secs_f32() * 1000.0);
    }
}
