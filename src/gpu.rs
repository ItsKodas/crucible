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
/// where the CPU's one does: the whole would bounce things about). Kept low (2 units a second
/// a substep) so a stone dropped on stone lands dead instead of springing back up; 3 already
/// bounces a big ball. `GPU_SOLID_SEP` to try other speeds.
const SEPARATION_SHARE: f32 = 0.05;
/// Rubber: how many of the link rounds a substep its links are solved in (fewer: softer and
/// bouncier, a squash springs back over more substeps), and how fast its own links may fling
/// it apart (units/s past how fast it was going that way: caps its bounce).
const SPRING_ROUNDS: f32 = 10.0;
const SPRING_SEP: f32 = 400.0;
/// Metal: rounds of fitting its clusters each solver pass (more: stiffer, a long beam sags
/// less), and how far (diameters) past its length a link's ends must be pulled apart for it to
/// tear at once.
const METAL_ROUNDS: u32 = 2;
const METAL_GAP_WIDE: f32 = 1.5;
/// Metal bits of one piece neighbours again (within 2 diameters) and this close (diameters) in
/// its rest shape tie together; bits of two pieces this close (`WELD_REACH`) weld, if they
/// slammed together faster than `WELD_SPEED` (units/s), or are both `FORGE` of the way to
/// melting (white-hot).
const JOIN_REACH: f32 = 1.5;
const WELD_REACH: f32 = 1.1;
const WELD_SPEED: f32 = 100.0;
const FORGE: f32 = 0.75;
/// Pieces bigger than this don't move when a link tied to them pulls (as in gpu.wgsl).
const PIECE_MOVE_MAX: u32 = 256;
/// How fast pushing water apart may launch it (units/s, past what it already had that way).
/// The CPU allows 3, but here several passes a substep push it, and water landing on sand
/// stayed restless (at 10 too, and it hardly helped waves once viscosity was down); much
/// lower (0.5) and water couldn't get out of the way of sand sinking through it, and it soaks
/// the energy out of waves.
const LIQUID_SEPARATION: f32 = 3.0;
/// The share of each liquid's viscosity the GPU engine uses: it runs viscosity every substep,
/// and the full amount damped waves out within a second or two.
const VISCOSITY_SHARE: f32 = 0.3;
/// Superfluid helium's creeping film (see `viscosity` in gpu.wgsl): how hard it creeps along
/// the solids it touches (units/s^2; gravity is 250), and its fastest (units/s). Env vars
/// `CLING` and `FILM_SPEED` override.
const CLING: f32 = 1500.0;
const FILM_SPEED: f32 = 40.0;
use crate::pressure::knob;
/// Loose grains: how fast pushing them apart may launch them (units/s), and the share of the
/// speed they hit with that they may bounce back with.
const GRAIN_SEPARATION: f32 = 0.5;
const GRAIN_BOUNCE: f32 = 0.0;


static ACTIVE: AtomicBool = AtomicBool::new(false);

/// Whether the GPU engine is running (so the UI offers only what it can do).
pub fn active() -> bool {
    ACTIVE.load(Ordering::Relaxed)
}

/// The materials the GPU engine does so far (gases, fire and plasma as amounts in the air,
/// see gas.rs; the rest as particles).
pub fn on_gpu(m: Material) -> bool {
    use Material::*;
    matches!(m, Water | Ice | Steam | Sand | Glass | MoltenGlass | GlassVapour | Stone | Lava | RockVapour | Gravel | Steel | Fire | Smoke | Plasma | Wall | Pump | Vacuum
        | Brick | Mortar | Ceramic | MoltenCeramic | CeramicVapour | Wax | MoltenWax | WaxVapour | Oil | FrozenOil | OilVapour | Clone | Void
        | Wood | Coal | CoalDust | Ash | Gunpowder | Tnt
        | Oxygen | LiquidOxygen | SolidOxygen | Hydrogen | LiquidHydrogen | SolidHydrogen | CarbonDioxide | DryIce
        | String | Fabric | Rubber | MoltenRubber
        | Battery | Lamp | Laser | Photon
        | Iron | MoltenIron | MoltenSteel | Copper | MoltenCopper | Tin | MoltenTin | Bronze | MoltenBronze | Rust
        | IronVapour | SteelVapour | CopperVapour | TinVapour | BronzeVapour
        | Helium | LiquidHelium | SuperfluidHelium | SolidHelium
        | Acid | Sodium | MoltenSodium | Lye | Salt | SaltWater | Chlorine | PressedIce)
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
    sep_spring: f32,
    metal_from: u32,
    /// The world's edges (0 walls, 1 none, 2 loop).
    edges: u32,
    _e: [u32; 3],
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
    /// Putty (melted rubber): the share of a link's stretch or squash it gives way to each
    /// substep (see `Linkage::creep`).
    creep: f32,
    /// Springy links (rubber): solved in only this many of the link rounds a substep (0: all).
    spring_rounds: f32,
    /// Superfluid helium's film: how hard it creeps along solids (`CLING`), and how fast it
    /// runs at most (`FILM_SPEED`). 0 for everything else.
    cling: f32,
    film_speed: f32,
    _m: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GLink {
    a: u32,
    b: u32,
    rest: f32,
    /// How hard it pulls back (its stiffness, softened by heat); below zero: a rope's or
    /// cloth's, which only pulls (slack, it doesn't push).
    k: f32,
}

/// Metal's clusters: where each bit's entries start (and the end), and the entries: the metal
/// bits it is tied to.
struct Clusters {
    off: Vec<u32>,
    ent: Vec<u32>,
}

/// The particle buffers, for up to `cap` particles, `link_cap` links and `ent_cap` metal
/// cluster entries.
struct Buffers {
    cap: usize,
    link_cap: usize,
    ent_cap: usize,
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
    pvisc: wgpu::Buffer,
    moff: wgpu::Buffer,
    ment: wgpu::Buffer,
    work: wgpu::Buffer,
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
    /// The air.
    gas: GasGpu,
    /// Which metal piece each metal bit (by id) was in last frame (see `place_metal`).
    metal_last: std::collections::HashMap<u32, u32>,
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
        limits.max_storage_buffers_per_shader_stage = adapter.limits().max_storage_buffers_per_shader_stage.min(24);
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
        // (Each particle's viscosity this frame: lava's depends on its heat.)
        entries.push(entry(17, wgpu::BufferBindingType::Storage { read_only: true }));
        // (Metal's clusters: where each bit's start, the entries (their shapes written back as
        // metal dents), and each cluster's fit.)
        entries.extend((18..=19).map(|b| entry(b, wgpu::BufferBindingType::Storage { read_only: true })));
        entries.push(entry(20, wgpu::BufferBindingType::Storage { read_only: false }));
        // (What each particle's contacts did: heat and pressure, read back.)
        entries.push(entry(21, wgpu::BufferBindingType::Storage { read_only: false }));
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: None, entries: &entries });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("gpu"), source: wgpu::ShaderSource::Wgsl(include_str!("gpu.wgsl").into()) });
        if std::env::var("GPU_TIME").is_ok() { eprintln!("  module: {:.2} s", started.elapsed().as_secs_f32()); }
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(&layout)], ..Default::default() });
        let knobs = metal_knobs();
        // (Compiled side by side: one after another, the GPU's compiler took many seconds.)
        let names = ["clear", "predict", "bin", "lambda", "solve", "apply", "finish", "viscosity", "commit", "touch", "touch_solids", "links_all", "shapes", "shapes_record", "rigid_vel", "metal_fit", "metal_goal", "metal_shape", "metal_shape_take"];
        let passes: Vec<(&'static str, wgpu::ComputePipeline)> = std::thread::scope(|scope| {
            let jobs: Vec<_> = names
                .into_iter()
                .map(|name| {
                    let (device, pl, module, cache, knobs) = (&device, &pl, &module, cache.as_ref(), &knobs);
                    scope.spawn(move || {
                        let p = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                            label: Some(name),
                            layout: Some(pl),
                            module,
                            entry_point: Some(name),
                            compilation_options: wgpu::PipelineCompilationOptions { constants: knobs, ..Default::default() },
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
        let gas = GasGpu::new(&device, cache.as_ref());
        if let (Some(c), Some(p)) = (&cache, &cache_file) {
            if let Some(data) = c.get_data() {
                let _ = std::fs::create_dir_all(p.parent().unwrap_or(p));
                let _ = std::fs::write(p, data);
            }
        }
        eprintln!("GPU engine ({:?}) ready in {:.2} s", info.backend, started.elapsed().as_secs_f32());
        let (cells, items) = (buffer(16, wgpu::BufferUsages::STORAGE), buffer(16, wgpu::BufferUsages::STORAGE));
        let mut gpu = Self { device, queue, layout, passes, params, mats, cells, items, grid: (0, 0), bufs: None, gas, metal_last: Default::default() };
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

    /// Room on the GPU for `n` particles, `nl` links and `ne` metal cluster entries (grown by
    /// half again when it runs out).
    fn room(&mut self, n: usize, nl: usize, ne: usize) {
        if self.bufs.as_ref().is_some_and(|b| b.cap >= n && b.link_cap >= nl && b.ent_cap >= ne) {
            return;
        }
        let cap = (n + n / 2).max(4096).max(self.bufs.as_ref().map_or(0, |b| b.cap));
        let link_cap = (nl + nl / 2).max(1024).max(self.bufs.as_ref().map_or(0, |b| b.link_cap));
        let ent_cap = (ne + ne / 2).max(4096).max(self.bufs.as_ref().map_or(0, |b| b.ent_cap));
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
        let pvisc = mk(cap * 4, rw);
        let moff = mk((cap + 1) * 4, rw);
        let ment = mk(ent_cap * 4, rw);
        let mfit = mk(cap * 32, rw);
        let work = mk(cap * 16, rw);
        // (Read back: positions and velocities, the links, settling counts, outside pushes,
        // the rest shapes (metal's dents) and what the contacts did.)
        let read = mk(cap * (8 + 8 + 4 + 8 + 8 + 16) + link_cap * 16, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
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
                e(17, &pvisc),
                e(18, &moff),
                e(19, &ment),
                e(20, &mfit),
                e(21, &work),
            ],
        });
        self.bufs = Some(Buffers { cap, link_cap, ent_cap, pos, vel, mat, links, push, adj, still, members, ranges, rest, pvisc, moff, ment, work, read, group });
    }

    /// One frame of `dt` seconds: up to the GPU, the substeps, and back.
    pub fn step(&mut self, world: &mut World, dt: f32) {
        let t = std::time::Instant::now();
        // Gas particles into the air, and the cells the rest fill.
        world.gas_in(dt);
        let gas_on = world.gas.active;
        world.gpu_begin(dt);
        let n = world.len();
        if n == 0 {
            if gas_on {
                self.gas_only(world, dt);
            }
            return;
        }
        // (`GPU_SUB` / `GPU_ITER`: other substeps and passes, for tuning.)
        let substeps = std::env::var("GPU_SUB").ok().and_then(|v| v.parse().ok()).unwrap_or(SUBSTEPS);
        let contact_passes = std::env::var("GPU_CONTACT").ok().and_then(|v| v.parse().ok()).unwrap_or(CONTACT_PASSES);
        let iterations = std::env::var("GPU_ITER").ok().and_then(|v| v.parse().ok()).unwrap_or(ITERATIONS);
        let metal_rounds = std::env::var("METAL_ROUNDS").ok().and_then(|v| v.parse().ok()).unwrap_or(METAL_ROUNDS);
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
        // The steady wind, if there is one.
        if let Some(b) = world.breeze {
            let open = world.params.leaky || world.params.edges != crate::sim::Edges::Walls;
            b.blow(&mut world.gas, world.width, open);
        }
        let p = &world.params;
        let (rho0, grad_sum) = world.gpu_rest();
        let r = CELL;
        let gravity = match p.gravity_mode {
            crate::sim::GravityMode::Off => Vec2::ZERO,
            _ => p.gravity,
        };
        // (Looped, the grid's cells fit the world exactly, each at least a cell across: see
        // `cell_of` in gpu.wgsl.)
        let edges = match p.edges {
            crate::sim::Edges::Walls => 0,
            crate::sim::Edges::Void => 1,
            crate::sim::Edges::Loop => 2,
        };
        let (gw, gh) = if edges == 2 { (((world.width / CELL).floor() as u32).clamp(3, self.grid.0), ((world.height / CELL).floor() as u32).clamp(3, self.grid.1)) } else { self.grid };
        let params = Params {
            n: n as u32,
            edges,
            gw,
            gh,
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
            sep_solid: std::env::var("GPU_SOLID_SEP").ok().and_then(|v| v.parse().ok()).unwrap_or(p.max_separation_speed * SEPARATION_SHARE),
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
            sep_spring: std::env::var("RUBBER_SEP").ok().and_then(|v| v.parse().ok()).unwrap_or(SPRING_SEP),
            metal_from: 0,
            _e: [0; 3],
        };
        // Viscosity is eased in per substep: the same blend over a frame as the CPU's.
        let mats: Vec<Mat> = Material::ALL
            .iter()
            .map(|&m| {
                let pr = m.props();
                // (Gases never reach the GPU as particles: they go into the air first.)
                let kind = if !on_gpu(m) || m.is_gas() || crate::gas::GASES.iter().any(|g| g.0 == m) {
                    0
                } else if m.is_fluid() {
                    1
                } else if pr.inv_mass == 0.0 {
                    3
                } else {
                    2
                };
                let (mu_s, mu_k) = if m.is_bondable() { pr.loose_mu } else { (pr.mu_static, pr.mu_kinetic) };
                // (Superfluid helium: no friction at all, and a creeping film.)
                let superfluid = m == Material::SuperfluidHelium;
                let (mu_s, mu_k) = if superfluid { (0.0, 0.0) } else { (mu_s, mu_k) };
                let (cling, film_speed) = if superfluid { (knob("CLING", CLING), knob("FILM_SPEED", FILM_SPEED)) } else { (0.0, 0.0) };
                let c = (crate::sim::water_viscosity(m) * world.params.viscosity_scale * VISCOSITY_SHARE).clamp(0.0, 1.0);
                let visc = 1.0 - (1.0 - c).powf(CPU_SUBSTEPS / substeps as f32);
                let spring_rounds = match pr.link {
                    Some(l) if l.plastic.is_none() && l.weave == crate::soft::Weave::Solid => std::env::var("RUBBER_ROUNDS").ok().and_then(|v| v.parse().ok()).unwrap_or(SPRING_ROUNDS),
                    _ => 0.0,
                };
                let (link_k, give, creep) = match pr.link {
                    Some(l) => (l.stiffness, l.plastic.map_or(f32::INFINITY, |p| p.yield_strain), l.creep),
                    None => (0.0, f32::INFINITY, 0.0),
                };
                // (String, fabric and rubber never settle: a link pulling a settled bit was
                // undone every substep, and a draped rope hung stiff from it.)
                let sleep = match pr.link {
                    Some(l) if l.plastic.is_some() => pr.loose_sleep,
                    Some(_) => 0.0,
                    None => pr.sleep_speed,
                };
                Mat { inv_mass: pr.inv_mass, gravity_scale: pr.gravity_scale, mu_s, mu_k, kind, visc, tension: pr.tension, link_k, give, sleep: sleep * world.params.sleep_scale, creep, spring_rounds, cling, film_speed, _m: [0.0; 2] }
            })
            .collect();
        let ids: Vec<u32> = world.mat.iter().map(|&m| m as u32).collect();
        // String's, fabric's and rubber's links (and theirs to what they are tied to). Each
        // one's pull: its material's stiffness, softened by heat (rubber), below zero for a
        // rope's or cloth's (it only pulls). (Metal's are its clusters: below.)
        let metal = |m: Material| m.props().link.is_some_and(|l| l.plastic.is_some());
        let mut which: Vec<usize> = Vec::new();
        let mut glinks = Vec::new();
        for (k, l) in world.links.iter().enumerate() {
            let (a, b) = (l.a as usize, l.b as usize);
            if l.rest < 0.0 || a >= n || b >= n || !on_gpu(world.mat[a]) || !on_gpu(world.mat[b]) {
                continue;
            }
            let (ma, mb) = (world.mat[a], world.mat[b]);
            if metal(ma) && metal(mb) {
                continue;
            }
            let Some(kind) = ma.props().link.or(mb.props().link) else { continue };
            let warm = crate::soft::link_warmth(kind, ma, world.temp[a]).min(crate::soft::link_warmth(kind, mb, world.temp[b]));
            let pull = kind.stiffness * warm;
            which.push(k);
            glinks.push(GLink { a: l.a, b: l.b, rest: l.rest, k: if kind.weave == crate::soft::Weave::Solid { pull } else { -pull } });
        }
        let nl = glinks.len();
        let clusters = metal_clusters(world, n);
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
        let nbodies = ranges.len();
        // Metal's pieces (bits tied together by metal links), after them: fitted on their own
        // (see gpu.wgsl), and not one rigid piece (they bend, and push themselves apart).
        let mut seen = vec![false; n];
        for i in 0..n {
            if seen[i] || clusters.off[i] == clusters.off[i + 1] {
                continue;
            }
            let start = members.len();
            seen[i] = true;
            members.push(i as u32);
            let mut k = start;
            while k < members.len() {
                let j = members[k] as usize;
                for &o in &clusters.ent[clusters.off[j] as usize..clusters.off[j + 1] as usize] {
                    if !seen[o as usize] {
                        seen[o as usize] = true;
                        members.push(o);
                    }
                }
                k += 1;
            }
            ranges.push([start as u32, members.len() as u32]);
        }
        let nmetal = ranges.len() - nbodies;
        place_metal(world, &mut self.metal_last, &members, &ranges[nbodies..]);
        let mut piece = vec![u32::MAX; n];
        for (k, r) in ranges[nbodies..].iter().enumerate() {
            for &i in &members[r[0] as usize..r[1] as usize] {
                piece[i as usize] = k as u32;
            }
        }
        // Group the links so no two in a group share a particle, or a piece (a link tied to a
        // piece moves all of it), greedily: each takes the first group neither end is in yet;
        // then sort them group by group.
        // (Pieces too big to be moved by a link, `PIECE_MOVE_MAX` in gpu.wgsl, hold like walls.)
        let slot = |i: u32| {
            let body = ids[i as usize] >> 8;
            let small = body > 0 && {
                let [s, e] = ranges[body as usize - 1];
                e - s <= PIECE_MOVE_MAX
            };
            if small { n + body as usize - 1 } else { i as usize }
        };
        let mut used = vec![0u64; n + nbodies];
        let mut color = Vec::with_capacity(nl);
        for l in &glinks {
            let (sa, sb) = (slot(l.a), slot(l.b));
            let taken = used[sa] | used[sb];
            let c = (!taken).trailing_zeros().min(63);
            used[sa] |= 1 << c;
            used[sb] |= 1 << c;
            color.push(c);
        }
        let colors = color.iter().copied().max().map_or(0, |c| c + 1) as usize;
        let mut order: Vec<usize> = (0..nl).collect();
        order.sort_by_key(|&k| color[k]);
        let glinks: Vec<GLink> = order.iter().map(|&k| glinks[k]).collect();
        which = order.iter().map(|&k| which[k]).collect();
        let mut color_start = vec![0u32; colors + 1];
        for &c in &color {
            color_start[c as usize + 1] += 1;
        }
        for c in 0..colors {
            color_start[c + 1] += color_start[c];
        }
        // (Only rubber's links: they're solved in only the first few rounds, so no more.)
        let springy = |m: Material| mats[m as usize].spring_rounds;
        let rounds = glinks.iter().map(|l| springy(world.mat[l.a as usize]).max(springy(world.mat[l.b as usize]))).fold(0.0f32, |a, r| if a < 0.0 || r == 0.0 { -1.0 } else { a.max(r) });
        let link_passes = if rounds > 0.0 { (rounds as u32).min(params.link_passes) } else { params.link_passes };
        let params = Params { nlinks: nl as u32, colors: colors as u32, nbodies: nbodies as u32, metal_from: nbodies as u32, link_passes, ..params };
        let ne = clusters.ent.len();
        self.room(n, nl, ne);
        let b = self.bufs.as_ref().unwrap();
        if ne > 0 {
            self.queue.write_buffer(&b.moff, 0, bytemuck::cast_slice(&clusters.off));
            self.queue.write_buffer(&b.ment, 0, bytemuck::cast_slice(&clusters.ent));
        }
        if nl > 0 {
            self.queue.write_buffer(&b.links, 0, bytemuck::cast_slice(&glinks));
            self.queue.write_buffer(&b.adj, 0, bytemuck::cast_slice(&color_start));
        }
        self.queue.write_buffer(&b.mat, 0, bytemuck::cast_slice(&ids));
        if !ranges.is_empty() {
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
        // Each liquid particle's viscosity at its heat, eased in per substep as the CPU's.
        let pvisc: Vec<f32> = (0..n)
            .map(|i| {
                let m = world.mat[i];
                // (For metal: how much of its strength it keeps at its heat.)
                if m.props().link.is_some_and(|l| l.plastic.is_some()) {
                    return crate::soft::metal_strength(m, world.temp[i]);
                }
                if !m.is_fluid() {
                    return 0.0;
                }
                let c = (crate::sim::liquid_viscosity(m, world.temp[i]) * world.params.viscosity_scale * VISCOSITY_SHARE).clamp(0.0, 1.0);
                1.0 - (1.0 - c).powf(CPU_SUBSTEPS / substeps as f32)
            })
            .collect();
        self.queue.write_buffer(&b.pvisc, 0, bytemuck::cast_slice(&pvisc));

        if gas_on {
            self.gas.upload(&self.device, &self.queue, world, dt);
        }
        let t_enc = std::time::Instant::now();
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        enc.clear_buffer(&self.cells, (params.gw * params.gh) as u64 * 4, Some(4));
        enc.clear_buffer(&b.work, 0, Some((n * 16) as u64));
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
                    // Metal: its pieces (the first pass of a substep, with all of what hit or
                    // pulled at it still there, takes the dents), then its clusters.
                    if nmetal > 0 {
                        run(if it == 0 { "metal_shape_take" } else { "metal_shape" }, nmetal as u32);
                        for _ in 0..metal_rounds {
                            run("metal_fit", np);
                            run("metal_goal", np);
                        }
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
        if gas_on {
            self.gas.encode(&mut enc);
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
        let rest_bytes = if nmetal > 0 { bytes } else { 0 };
        if nmetal > 0 {
            enc.copy_buffer_to_buffer(&b.rest, 0, &b.read, bytes * 3 + link_bytes + still_bytes, bytes);
        }
        // (And what the contacts did.)
        let work_at = bytes * 3 + link_bytes + still_bytes + rest_bytes;
        enc.copy_buffer_to_buffer(&b.work, 0, &b.read, work_at, bytes * 2);
        let enc_ms = t_enc.elapsed().as_secs_f32() * 1000.0;
        let t_gpu = std::time::Instant::now();
        self.queue.submit([enc.finish()]);

        // Back: positions, velocities, and how long each link now is at rest.
        let slice = b.read.slice(..work_at + bytes * 2);
        let work: Vec<[f32; 4]>;
        let push: Vec<Vec2>;
        slice.map_async(wgpu::MapMode::Read, |_| {});
        if gas_on {
            self.gas.map();
        }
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
            if nmetal > 0 {
                let rest: &[Vec2] = bytemuck::cast_slice(&data[at + bytes as usize..at + 2 * bytes as usize]);
                world.rest.copy_from_slice(&rest[..n]);
            }
            work = bytemuck::cast_slice::<u8, [f32; 4]>(&data[work_at as usize..(work_at + bytes * 2) as usize]).to_vec();
        }
        b.read.unmap();
        if gas_on {
            self.gas.read(world);
        }
        tear(world, &which, &clusters);
        world.gpu_end(t.elapsed().as_secs_f32() * 1000.0);
        if nmetal > 0 {
            metal_join(world, &clusters, &piece, &members, &ranges[nbodies..], &v0);
        }
        if nbodies > 0 {
            world.gpu_crack(dt, h, &push, &v0);
        }
        // Rubbing and squashing: heat, and how hard each particle is pressed.
        world.contact_work(&work, substeps, dt);
        // Heat: the air's side, between touching particles, and states changing.
        world.gpu_heat(dt);
        world.gpu_machines(dt);
        world.drop_outside();
    }

    /// A frame with no particles, only air.
    fn gas_only(&mut self, world: &mut World, dt: f32) {
        self.gas.upload(&self.device, &self.queue, world, dt);
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        self.gas.encode(&mut enc);
        self.queue.submit([enc.finish()]);
        self.gas.map();
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        self.gas.read(world);
        world.gpu_heat(dt);
    }
}

/// Metal's knobs in gpu.wgsl, each from its environment variable if set (see there for what
/// each does).
fn metal_knobs() -> Vec<(&'static str, f64)> {
    [("METAL_HOLD", 0.5), ("METAL_PULL", 1.0), ("METAL_YIELD", 0.5), ("METAL_FLOW", 1.0)]
        .into_iter()
        .map(|(k, v)| (k, std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(v)))
        .collect()
}

/// Metal's clusters for this frame (see gpu.wgsl): for each metal bit, the metal bits it is
/// tied to.
fn metal_clusters(world: &mut World, n: usize) -> Clusters {
    let metal = |m: Material| m.props().link.is_some_and(|l| l.plastic.is_some()) && on_gpu(m);
    let mut off = vec![0u32; n + 1];
    let ties: Vec<(u32, u32)> = world
        .links
        .iter()
        .filter(|l| l.rest >= 0.0 && (l.a as usize) < n && (l.b as usize) < n && metal(world.mat[l.a as usize]) && metal(world.mat[l.b as usize]))
        .map(|l| (l.a, l.b))
        .collect();
    for &(a, b) in &ties {
        off[a as usize + 1] += 1;
        off[b as usize + 1] += 1;
    }
    for i in 0..n {
        off[i + 1] += off[i];
    }
    let mut fill = off.clone();
    let mut ent = vec![0u32; off[n] as usize];
    for &(a, b) in &ties {
        ent[fill[a as usize] as usize] = b;
        ent[fill[b as usize] as usize] = a;
        fill[a as usize] += 1;
        fill[b as usize] += 1;
    }
    world.rest.resize(n, Vec2::ZERO);
    Clusters { off, ent }
}

/// A set of metal bits' fit: its middle now and in the rest shape, and how far it has turned.
fn fit_bits(w: &World, set: &[u32]) -> (Vec2, Vec2, f32) {
    let sp = w.space();
    let k = set.len() as f32;
    // (Measured from its first bit: a piece across a looped world's join stays whole.)
    let anchor = w.pos[set[0] as usize];
    let c = anchor + set.iter().map(|&i| sp.d(w.pos[i as usize] - anchor)).sum::<Vec2>() / k;
    let rc = set.iter().map(|&i| w.rest[i as usize]).sum::<Vec2>() / k;
    let (mut a, mut b) = (0.0f32, 0.0f32);
    for &i in set {
        let (p, q) = (sp.d(w.pos[i as usize] - c), w.rest[i as usize] - rc);
        a += p.x * q.x + p.y * q.y;
        b += p.y * q.x - p.x * q.y;
    }
    (c, rc, b.atan2(a))
}

/// Turn the rest places of `set` into the rest frame of a piece fitted as `to` (they keep
/// where they are now, as `set`'s own fit has them).
fn into_frame(w: &mut World, set: &[u32], to: (Vec2, Vec2, f32)) {
    let (cb, rcb, tb) = fit_bits(w, set);
    let (ca, rca, ta) = to;
    let (turn_b, back_a) = (Vec2::from_angle(tb), Vec2::from_angle(-ta));
    let sp = w.space();
    for &k in set {
        let k = k as usize;
        w.rest[k] = rca + back_a.rotate(sp.d(cb + turn_b.rotate(w.rest[k] - rcb) - ca));
    }
}

/// Each metal piece's rest shape kept in one frame, once a frame: bits new to metal (painted,
/// or molten metal just set) take where they are, put into their piece's frame; and a piece
/// that is two or more of last frame's (joined by metal setting between them) has the rest of
/// them turned into the frame of its biggest.
fn place_metal(world: &mut World, last: &mut std::collections::HashMap<u32, u32>, members: &[u32], ranges: &[[u32; 2]]) {
    let n = world.len();
    world.rest.resize(n, Vec2::ZERO);
    let known = world.ids.len() == n;
    let mut next = std::collections::HashMap::with_capacity(last.len());
    for (k, r) in ranges.iter().enumerate() {
        let set = &members[r[0] as usize..r[1] as usize];
        let mut groups: std::collections::HashMap<u32, Vec<u32>> = std::collections::HashMap::new();
        let mut fresh = Vec::new();
        for &i in set {
            match known.then(|| last.get(&world.ids[i as usize])).flatten() {
                Some(&p) => groups.entry(p).or_default().push(i),
                None => fresh.push(i),
            }
        }
        let mut groups: Vec<Vec<u32>> = groups.into_values().collect();
        groups.sort_by_key(|g| std::cmp::Reverse(g.len()));
        if let Some(main) = groups.first() {
            let to = fit_bits(world, main);
            for g in &groups[1..] {
                into_frame(world, g, to);
            }
            let (ca, rca, ta) = to;
            let back = Vec2::from_angle(-ta);
            let sp = world.space();
            for &i in &fresh {
                world.rest[i as usize] = rca + back.rotate(sp.d(world.pos[i as usize] - ca));
            }
        } else if let Some(&first) = fresh.first() {
            // (From its first bit, so one painted across a looped world's join is whole.)
            let sp = world.space();
            let anchor = world.pos[first as usize];
            for &i in &fresh {
                world.rest[i as usize] = anchor + sp.d(world.pos[i as usize] - anchor);
            }
        }
        if known {
            next.extend(set.iter().map(|&i| (world.ids[i as usize], k as u32)));
        }
    }
    *last = next;
}

/// Metal joining up, once a frame (with the neighbour lists fresh): bits of one piece that have
/// come to touch (it flowed: squashed, bent, drawn out) tie together, at how far apart they sit
/// in its rest shape; and two pieces of metal (any two metals) weld into one where they slammed
/// together faster than `WELD_SPEED`, or touch with both white-hot (`FORGE` of the way to
/// melting): the one's rest shape is turned into the other's frame, and they're tied there.
fn metal_join(world: &mut World, clusters: &Clusters, piece: &[u32], members: &[u32], ranges: &[[u32; 2]], v0: &[Vec2]) {
    let n = world.len().min(piece.len());
    if world.neighbor_count.len() < n {
        return;
    }
    let weld_speed = std::env::var("WELD_SPEED").ok().and_then(|v| v.parse().ok()).unwrap_or(WELD_SPEED);
    let hot = |w: &World, i: usize| w.mat[i].props().melt.is_some_and(|p| w.temp[i] >= 20.0 + FORGE * (p.at - 20.0));
    // (Pieces welded this frame: each piece's root, and each root's bits.)
    let mut root: Vec<usize> = (0..ranges.len()).collect();
    let mut bits: Vec<Vec<u32>> = ranges.iter().map(|r| members[r[0] as usize..r[1] as usize].to_vec()).collect();
    fn find(root: &mut [usize], mut p: usize) -> usize {
        while root[p] != p {
            root[p] = root[root[p]];
            p = root[p];
        }
        p
    }
    let tied = |i: usize, j: usize| clusters.ent[clusters.off[i] as usize..clusters.off[i + 1] as usize].contains(&(j as u32));
    let mut new = Vec::new();
    let (mut joined, mut welded, mut fastest) = (0, 0, 0.0f32);
    for i in 0..n {
        if piece[i] == u32::MAX {
            continue;
        }
        // (A copy: welding below changes the world.)
        let count = world.neighbor_count[i] as usize;
        let mut near = [0u32; crate::sim::MAX_NEIGHBORS];
        near[..count].copy_from_slice(&world.neighbors[i * crate::sim::MAX_NEIGHBORS..i * crate::sim::MAX_NEIGHBORS + count]);
        for &j in &near[..count] {
            let j = j as usize;
            if j <= i || j >= n || piece[j] == u32::MAX || tied(i, j) {
                continue;
            }
            let gap = world.space().d(world.pos[j] - world.pos[i]);
            let d = gap.length();
            if d < 1e-4 {
                continue;
            }
            let (ri, rj) = (find(&mut root, piece[i] as usize), find(&mut root, piece[j] as usize));
            if ri != rj {
                if d > WELD_REACH * crate::sim::DIAMETER {
                    continue;
                }
                let closing = (v0.get(i).copied().unwrap_or(Vec2::ZERO) - v0.get(j).copied().unwrap_or(Vec2::ZERO)).dot(gap / d);
                fastest = fastest.max(closing);
                if closing < weld_speed && !(hot(world, i) && hot(world, j)) {
                    continue;
                }
                // Weld: the smaller piece's rest shape into the bigger's frame.
                let (keep, take) = if bits[ri].len() >= bits[rj].len() { (ri, rj) } else { (rj, ri) };
                let to = fit_bits(world, &bits[keep]);
                into_frame(world, &bits[take], to);
                let moved = std::mem::take(&mut bits[take]);
                bits[keep].extend(moved);
                root[take] = keep;
                welded += 1;
            } else if world.rest[i].distance(world.rest[j]) > JOIN_REACH * crate::sim::DIAMETER {
                // (Out of reach in its rest shape: torn, it stays torn.)
                continue;
            } else {
                joined += 1;
            }
            let rest = world.rest[i].distance(world.rest[j]).max(0.5 * crate::sim::DIAMETER);
            new.push(crate::soft::Link::new(i as u32, j as u32, rest));
        }
    }
    if std::env::var("STEEL_DEBUG").is_ok() && (joined > 0 || welded > 0 || fastest > 0.0) {
        eprintln!("join: {joined} rejoined, {welded} welds; pieces met at up to {fastest:.0} u/s");
    }
    world.links.extend(new);
}

/// What the CPU decides once a frame: string's, fabric's and rubber's links snap stretched
/// past their limit; metal's tear drawn out past their metal's ductility (their cluster shapes
/// stretched that far: a neck pulled thin), only if neither end is left with no links (no
/// grain is stripped bare), or pulled plainly apart.
fn tear(world: &mut World, which: &[usize], clusters: &Clusters) {
    let sp = world.space();
    let mut torn = false;
    for &k in which {
        let l = world.links[k];
        let (a, b) = (l.a as usize, l.b as usize);
        let Some(kind) = world.mat[a].props().link.or(world.mat[b].props().link) else { continue };
        if l.rest > 0.0 && sp.d(world.pos[a] - world.pos[b]).length() > l.rest * kind.snaps_at {
            world.links[k].rest = -1.0;
            world.snapped(a, b);
            torn = true;
        }
    }
    let links_at = |i: usize| clusters.off[i + 1] - clusters.off[i];
    let debug = std::env::var("STEEL_DEBUG").is_ok();
    let (mut n_wide, mut n_drawn, mut n_all, mut r_sum, mut r_max) = (0, 0, 0, 0.0f32, 0.0f32);
    let metal = |m: Material| m.props().link.and_then(|k| k.plastic);
    for k in 0..world.links.len() {
        let l = world.links[k];
        let (a, b) = (l.a as usize, l.b as usize);
        if l.rest < 0.0 || links_at(a) == 0 || links_at(b) == 0 {
            continue;
        }
        let (Some(plastic), Some(_)) = (metal(world.mat[a]), metal(world.mat[b])) else { continue };
        let len = sp.d(world.pos[a] - world.pos[b]).length();
        let rest = world.rest[a].distance(world.rest[b]);
        world.links[k].rest = rest;
        let drawn = rest / l.made - 1.0 > plastic.ductility;
        let wide = len > rest + METAL_GAP_WIDE * crate::sim::DIAMETER;
        if wide || (drawn && links_at(a) > 1 && links_at(b) > 1) {
            world.links[k].rest = -1.0;
            world.snapped(a, b);
            torn = true;
            if wide { n_wide += 1 } else { n_drawn += 1 }
        }
        if debug {
            r_sum += rest / l.made;
            r_max = r_max.max(rest / l.made);
            n_all += 1;
        }
    }
    if debug {
        eprintln!("tear: wide {n_wide} drawn {n_drawn}; rest/made mean {:.3} max {r_max:.3} over {n_all}", r_sum / n_all.max(1) as f32);
    }
    if torn {
        world.links.retain(|l| l.rest >= 0.0);
    }
}

// --- The air (gases, fire, plasma: see gas.rs and gas.wgsl) ---

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GasParams {
    gx: u32,
    gy: u32,
    reset: u32,
    leak: f32,
    cell: f32,
    dt: f32,
    ambient: f32,
    radial: f32,
    gravity: [f32; 2],
    world: [f32; 2],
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
    fix_a: [f32; 4],
    fix_b: [f32; 4],
    lift: f32,
    lapse: f32,
    sound: f32,
    fade: f32,
    edge_fade: f32,
    edge: f32,
    _p1: [f32; 2],
    fix_c: [f32; 4],
    fix_d: [f32; 4],
    lift_d: [f32; 4],
    fix_e: [f32; 4],
    lift_e: [f32; 4],
    fix_f: [f32; 4],
    lift_f: [f32; 4],
}

/// Bytes read back per air cell: flow, then the six fields of amounts.
const READ_BYTES: usize = 8 + 16 * 6;

/// The air's grid on the GPU, for a world of `size` cells.
struct GasBufs {
    size: (usize, usize),
    vel: wgpu::Buffer,
    vel2: wgpu::Buffer,
    ga: wgpu::Buffer,
    ga2: wgpu::Buffer,
    gb: wgpu::Buffer,
    gb2: wgpu::Buffer,
    solid: wgpu::Buffer,
    /// What goes into the six fields this frame, six per cell (a to f).
    src: wgpu::Buffer,
    srcv: wgpu::Buffer,
    gc: wgpu::Buffer,
    gc2: wgpu::Buffer,
    gd: wgpu::Buffer,
    gd2: wgpu::Buffer,
    ge: wgpu::Buffer,
    ge2: wgpu::Buffer,
    gf: wgpu::Buffer,
    gf2: wgpu::Buffer,
    read: wgpu::Buffer,
    group: wgpu::BindGroup,
}

struct GasGpu {
    layout: wgpu::BindGroupLayout,
    passes: Vec<(&'static str, wgpu::ComputePipeline)>,
    params: wgpu::Buffer,
    bufs: Option<GasBufs>,
    /// The buffers were just made (empty): the air starts afresh.
    fresh: bool,
    /// The six fields' sources, side by side per cell, on their way up.
    src: Vec<[f32; 4]>,
}

impl GasGpu {
    fn new(device: &wgpu::Device, cache: Option<&wgpu::PipelineCache>) -> Self {
        let entry = |binding: u32, ty: wgpu::BufferBindingType| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let rw = wgpu::BufferBindingType::Storage { read_only: false };
        let ro = wgpu::BufferBindingType::Storage { read_only: true };
        let mut entries = vec![entry(0, wgpu::BufferBindingType::Uniform)];
        entries.extend((1..=6).map(|b| entry(b, rw)));
        entries.extend((7..=8).map(|b| entry(b, ro)));
        entries.push(entry(9, rw));
        entries.push(entry(10, ro));
        entries.extend((11..=19).map(|b| entry(b, rw)));
        entries.extend((21..=22).map(|b| entry(b, rw)));
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("gas"), entries: &entries });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("gas"), source: wgpu::ShaderSource::Wgsl(include_str!("gas.wgsl").into()) });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(&layout)], ..Default::default() });
        let names = ["source", "spin", "forces", "carry", "spread", "settle_ab", "settle_ba", "even_out"];
        let passes = names
            .into_iter()
            .map(|name| {
                let p = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(name),
                    layout: Some(&pl),
                    module: &module,
                    entry_point: Some(name),
                    compilation_options: Default::default(),
                    cache,
                });
                (name, p)
            })
            .collect();
        let params = device.create_buffer(&wgpu::BufferDescriptor { label: None, size: std::mem::size_of::<GasParams>() as u64, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        GasGpu { layout, passes, params, bufs: None, fresh: true, src: Vec::new() }
    }

    /// Buffers for a grid `nx` x `ny` (made afresh, cleared, when the size changes).
    fn room(&mut self, device: &wgpu::Device, nx: usize, ny: usize) {
        if self.bufs.as_ref().is_some_and(|b| b.size == (nx, ny)) {
            return;
        }
        let n = nx * ny;
        let rw = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC;
        let mk = |size: usize| device.create_buffer(&wgpu::BufferDescriptor { label: None, size: size.max(16) as u64, usage: rw, mapped_at_creation: false });
        let (vel, vel2) = (mk(n * 8), mk(n * 8));
        let (ga, ga2, gb, gb2) = (mk(n * 16), mk(n * 16), mk(n * 16), mk(n * 16));
        let (solid, src, srcv) = (mk(n * 16), mk(n * 16 * 6), mk(n * 16));
        let (curl, div, pa, pb) = (mk(n * 4), mk(n * 4), mk(n * 4), mk(n * 4));
        let (gc, gc2) = (mk(n * 16), mk(n * 16));
        let (gd, gd2) = (mk(n * 16), mk(n * 16));
        let (ge, ge2) = (mk(n * 16), mk(n * 16));
        let (gf, gf2) = (mk(n * 16), mk(n * 16));
        let read = device.create_buffer(&wgpu::BufferDescriptor { label: None, size: (n * READ_BYTES).max(16) as u64, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        fn e(binding: u32, b: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
            wgpu::BindGroupEntry { binding, resource: b.as_entire_binding() }
        }
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gas"),
            layout: &self.layout,
            entries: &[
                e(0, &self.params),
                e(1, &vel),
                e(2, &vel2),
                e(3, &ga),
                e(4, &ga2),
                e(5, &gb),
                e(6, &gb2),
                e(7, &solid),
                e(8, &src),
                e(9, &gf),
                e(10, &srcv),
                e(11, &curl),
                e(12, &div),
                e(13, &pa),
                e(14, &pb),
                e(15, &gc),
                e(16, &gc2),
                e(17, &gf2),
                e(18, &gd),
                e(19, &gd2),
                e(21, &ge),
                e(22, &ge2),
            ],
        });
        self.bufs = Some(GasBufs { size: (nx, ny), vel, vel2, ga, ga2, gb, gb2, solid, src, srcv, gc, gc2, gd, gd2, ge, ge2, gf, gf2, read, group });
        self.fresh = true;
    }

    /// Up to the GPU: this frame's settings, what the particles fill and put in.
    fn upload(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, world: &mut World, dt: f32) {
        let g = &world.gas;
        self.room(device, g.nx, g.ny);
        let p = &world.params;
        let gravity = match p.gravity_mode {
            crate::sim::GravityMode::Off => Vec2::ZERO,
            _ => p.gravity,
        };
        use crate::gas::*;
        let params = GasParams {
            gx: g.nx as u32,
            gy: g.ny as u32,
            reset: (g.reset || self.fresh) as u32,
            leak: if p.leaky { crate::pressure::knob("WALL_OPEN", crate::gas::WALL_OPEN).clamp(0.0, 1.0) } else { 0.0 },
            cell: CELL,
            dt,
            ambient: p.ambient,
            radial: if p.gravity_mode == crate::sim::GravityMode::Radial { 1.0 } else { 0.0 },
            gravity: gravity.into(),
            world: [world.width, world.height],
            buoy: BUOYANCY,
            vort: SWIRL,
            cool: AIR_COOLING,
            drag: AIR_DRAG,
            fire_life: FIRE_LIFE,
            fire_smoke: FIRE_SMOKE,
            fire_heat: FIRE_HEAT,
            smoke_life: SMOKE_LIFE,
            plasma_life: PLASMA_LIFE,
            plasma_heat: PLASMA_HEAT,
            touch: TOUCH_HEAT,
            max_speed: AIR_MAX_SPEED,
            fix_a: [g.fix[0], 1.0, 1.0, 1.0],
            fix_b: [1.0, g.fix[1], g.fix[2], 1.0],
            fix_c: [g.fix[3], g.fix[4], g.fix[5], g.fix[9]],
            fix_d: [g.fix[6], g.fix[7], g.fix[8], g.fix[14]],
            lift_d: [OXYGEN_LIFT, HYDROGEN_LIFT, CO2_LIFT, crate::gas::HELIUM_LIFT],
            fix_e: [g.fix[10], g.fix[11], g.fix[12], g.fix[13]],
            lift_e: [crate::gas::METAL_VAPOUR_LIFT; 4],
            fix_f: [1.0; 4],
            lift_f: [crate::gas::CHLORINE_LIFT, 0.0, 0.0, 0.0],
            lift: STEAM_LIFT,
            lapse: LAPSE,
            sound: SOUND_SPEED,
            fade: PRESSURE_FADE,
            edge_fade: EDGE_FADE,
            edge: EDGE_CELLS,
            _p1: [
                std::env::var("AIR_FOLLOW").ok().and_then(|v| v.parse().ok()).unwrap_or(AIR_FOLLOW),
                match p.edges {
                    crate::sim::Edges::Walls => 0.0,
                    crate::sim::Edges::Loop => 1.0,
                    crate::sim::Edges::Void => 2.0,
                },
            ],
        };
        let b = self.bufs.as_ref().unwrap();
        queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&params));
        queue.write_buffer(&b.solid, 0, bytemuck::cast_slice(&g.solid));
        // (The six fields' sources, side by side per cell: one buffer, not six.)
        {
            use rayon::prelude::*;
            self.src.resize(g.len() * 6, [0.0; 4]);
            self.src.par_chunks_mut(6).with_min_len(1024).enumerate().for_each(|(k, c)| {
                c.copy_from_slice(&[g.src_a[k], g.src_b[k], g.src_c[k], g.src_d[k], g.src_e[k], g.src_f[k]]);
            });
        }
        queue.write_buffer(&b.src, 0, bytemuck::cast_slice(&self.src));
        queue.write_buffer(&b.srcv, 0, bytemuck::cast_slice(&g.src_v));
        world.gas.sent();
        self.fresh = false;
    }

    /// The air's step, and its fields copied out to be read back.
    fn encode(&self, enc: &mut wgpu::CommandEncoder) {
        let b = self.bufs.as_ref().unwrap();
        let n = b.size.0 * b.size.1;
        let groups = (n as u32).div_ceil(256);
        let pass = |name: &str| &self.passes.iter().find(|p| p.0 == name).unwrap().1;
        {
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            cp.set_bind_group(0, &b.group, &[]);
            for name in ["source", "spin", "forces", "carry"] {
                cp.set_pipeline(pass(name));
                cp.dispatch_workgroups(groups, 1, 1);
            }
        }
        enc.copy_buffer_to_buffer(&b.vel2, 0, &b.vel, 0, (n * 8) as u64);
        enc.copy_buffer_to_buffer(&b.ga2, 0, &b.ga, 0, (n * 16) as u64);
        enc.copy_buffer_to_buffer(&b.gb2, 0, &b.gb, 0, (n * 16) as u64);
        enc.copy_buffer_to_buffer(&b.gc2, 0, &b.gc, 0, (n * 16) as u64);
        enc.copy_buffer_to_buffer(&b.gd2, 0, &b.gd, 0, (n * 16) as u64);
        enc.copy_buffer_to_buffer(&b.ge2, 0, &b.ge, 0, (n * 16) as u64);
        enc.copy_buffer_to_buffer(&b.gf2, 0, &b.gf, 0, (n * 16) as u64);
        {
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            cp.set_bind_group(0, &b.group, &[]);
            cp.set_pipeline(pass("spread"));
            cp.dispatch_workgroups(groups, 1, 1);
            for _ in 0..crate::gas::PRESSURE_PASSES / 2 {
                cp.set_pipeline(pass("settle_ab"));
                cp.dispatch_workgroups(groups, 1, 1);
                cp.set_pipeline(pass("settle_ba"));
                cp.dispatch_workgroups(groups, 1, 1);
            }
            cp.set_pipeline(pass("even_out"));
            cp.dispatch_workgroups(groups, 1, 1);
        }
        enc.copy_buffer_to_buffer(&b.vel, 0, &b.read, 0, (n * 8) as u64);
        enc.copy_buffer_to_buffer(&b.ga, 0, &b.read, (n * 8) as u64, (n * 16) as u64);
        enc.copy_buffer_to_buffer(&b.gb, 0, &b.read, (n * 24) as u64, (n * 16) as u64);
        enc.copy_buffer_to_buffer(&b.gc, 0, &b.read, (n * 40) as u64, (n * 16) as u64);
        enc.copy_buffer_to_buffer(&b.gd, 0, &b.read, (n * 56) as u64, (n * 16) as u64);
        enc.copy_buffer_to_buffer(&b.ge, 0, &b.read, (n * 72) as u64, (n * 16) as u64);
        enc.copy_buffer_to_buffer(&b.gf, 0, &b.read, (n * 88) as u64, (n * 16) as u64);
    }

    /// Ask for the read-back (wait for the device before `read`).
    fn map(&self) {
        let b = self.bufs.as_ref().unwrap();
        let n = b.size.0 * b.size.1;
        b.read.slice(..(n * READ_BYTES) as u64).map_async(wgpu::MapMode::Read, |_| {});
    }

    /// The air's fields, back into the world.
    fn read(&self, world: &mut World) {
        let b = self.bufs.as_ref().unwrap();
        let n = b.size.0 * b.size.1;
        {
            let data = b.read.slice(..(n * READ_BYTES) as u64).get_mapped_range().expect("air read back");
            let g = &mut world.gas;
            if g.len() == n {
                g.v.copy_from_slice(bytemuck::cast_slice(&data[..n * 8]));
                g.a.copy_from_slice(bytemuck::cast_slice(&data[n * 8..n * 24]));
                g.b.copy_from_slice(bytemuck::cast_slice(&data[n * 24..n * 40]));
                g.c.copy_from_slice(bytemuck::cast_slice(&data[n * 40..n * 56]));
                g.d.copy_from_slice(bytemuck::cast_slice(&data[n * 56..n * 72]));
                g.e.copy_from_slice(bytemuck::cast_slice(&data[n * 72..n * 88]));
                g.f.copy_from_slice(bytemuck::cast_slice(&data[n * 88..n * 104]));
            }
        }
        b.read.unmap();
    }
}
