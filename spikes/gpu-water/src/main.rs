//! GPU water spike: position-based fluids entirely on the GPU (compute shaders), drawn
//! straight from the GPU's buffers. Keys 1-6 restart with 50k / 100k / 250k / 500k / 1M / 2M
//! particles, R restarts, Space pauses; hold the left mouse to push water away, the right to
//! pull it in. The title shows the particle count and frame rate.

use std::sync::Arc;
use std::time::Instant;
use winit::application::ApplicationHandler;
use winit::event::{ElementState, MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

/// Particles per substep group, solver iterations, substeps per frame.
const WG: u32 = 256;
const ITERATIONS: u32 = 3;
const SUBSTEPS: u32 = 3;
const H: f32 = 2.0;
const CAP: u32 = 24;
const SIZES: [u32; 6] = [50_000, 100_000, 250_000, 500_000, 1_000_000, 2_000_000];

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
    rho0: f32,
    eps: f32,
    gravity: f32,
    visc: f32,
    mouse: [f32; 2],
    mouse_r: f32,
    mouse_k: f32,
    vmax: f32,
    poly6_k: f32,
    spiky_k: f32,
    _pad: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct View {
    scale: [f32; 2],
    offset: [f32; 2],
    radius: [f32; 2],
    _pad: [f32; 2],
}

struct Sim {
    n: u32,
    world: [f32; 2],
    gw: u32,
    gh: u32,
    rho0: f32,
    eps: f32,
    pos: wgpu::Buffer,
    vel: wgpu::Buffer,
    sim_group: wgpu::BindGroup,
    draw_group: wgpu::BindGroup,
}

struct Gpu {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    params: wgpu::Buffer,
    view: wgpu::Buffer,
    sim_layout: wgpu::BindGroupLayout,
    draw_layout: wgpu::BindGroupLayout,
    passes: Vec<(&'static str, wgpu::ComputePipeline)>,
    draw: wgpu::RenderPipeline,
    sim: Option<Sim>,
}

fn poly6_k(h: f32) -> f32 {
    4.0 / (std::f32::consts::PI * h.powi(8))
}
fn spiky_k(h: f32) -> f32 {
    30.0 / (std::f32::consts::PI * h.powi(5))
}

/// Rest density and the gradient sum for a particle inside a square lattice of spacing 1.
fn rest() -> (f32, f32) {
    let (k6, ks) = (poly6_k(H), spiky_k(H));
    let mut rho = 0.0;
    let mut grad = [0.0f32; 2];
    let mut g2 = 0.0;
    for y in -3i32..=3 {
        for x in -3i32..=3 {
            let r2 = (x * x + y * y) as f32;
            if r2 < H * H {
                rho += k6 * (H * H - r2).powi(3);
                if r2 > 0.0 {
                    let r = r2.sqrt();
                    let m = -ks * (H - r).powi(2);
                    let g = [x as f32 / r * m, y as f32 / r * m];
                    grad[0] += g[0];
                    grad[1] += g[1];
                    g2 += g[0] * g[0] + g[1] * g[1];
                }
            }
        }
    }
    (rho, g2 / (rho * rho))
}

impl Gpu {
    fn new(window: Arc<Window>) -> Self {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_with_display_handle(Box::new(window.clone())));
        let surface = instance.create_surface(window.clone()).expect("surface");
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        }))
        .expect("a GPU");
        eprintln!("GPU: {:?}", adapter.get_info().name);
        let mut limits = wgpu::Limits::default();
        limits.max_storage_buffer_binding_size = adapter.limits().max_storage_buffer_binding_size;
        limits.max_buffer_size = adapter.limits().max_buffer_size;
        limits.max_storage_buffers_per_shader_stage = 8;
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: None,
            required_limits: limits,
            ..Default::default()
        }))
        .expect("device");
        let size = window.inner_size();
        let caps = surface.get_capabilities(&adapter);
        let format = caps.formats.iter().copied().find(|f| !f.is_srgb()).unwrap_or(caps.formats[0]);
        let present_mode = if caps.present_modes.contains(&wgpu::PresentMode::Immediate) {
            wgpu::PresentMode::Immediate
        } else {
            wgpu::PresentMode::AutoNoVsync
        };
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            color_space: Default::default(),
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode,
            desired_maximum_frame_latency: 2,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
        };
        surface.configure(&device, &config);

        let uniform = |size: usize| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: size as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let params = uniform(std::mem::size_of::<Params>());
        let view = uniform(std::mem::size_of::<View>());

        let storage = |binding: u32, read_only: bool, vis: wgpu::ShaderStages| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: vis,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only }, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let uniform_entry = |vis: wgpu::ShaderStages| wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: vis,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let c = wgpu::ShaderStages::COMPUTE;
        let mut sim_entries = vec![uniform_entry(c)];
        sim_entries.extend((1..=7).map(|b| storage(b, false, c)));
        let sim_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: None, entries: &sim_entries });
        let v = wgpu::ShaderStages::VERTEX;
        let draw_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[uniform_entry(v), storage(1, true, v), storage(2, true, v)],
        });

        let sim_module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("sim"), source: wgpu::ShaderSource::Wgsl(include_str!("sim.wgsl").into()) });
        let sim_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(&sim_layout)], ..Default::default() });
        let passes = ["clear", "predict", "bin", "lambda", "solve", "apply", "finish", "viscosity", "commit"]
            .into_iter()
            .map(|name| {
                (
                    name,
                    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                        label: Some(name),
                        layout: Some(&sim_pl),
                        module: &sim_module,
                        entry_point: Some(name),
                        compilation_options: Default::default(),
                        cache: None,
                    }),
                )
            })
            .collect();

        let draw_module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("draw"), source: wgpu::ShaderSource::Wgsl(include_str!("draw.wgsl").into()) });
        let draw_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(&draw_layout)], ..Default::default() });
        let draw = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("draw"),
            layout: Some(&draw_pl),
            vertex: wgpu::VertexState { module: &draw_module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
            fragment: Some(wgpu::FragmentState {
                module: &draw_module,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState { format, blend: None, write_mask: wgpu::ColorWrites::ALL })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        Self { window, surface, device, queue, config, params, view, sim_layout, draw_layout, passes, draw, sim: None }
    }

    /// A fresh dam break of `n` particles: a tall block of water at the left of a box sized
    /// so the water fills about a third of it.
    fn reset(&mut self, n: u32) {
        let area = n as f32 / 0.33;
        let ww = (area * 16.0 / 9.0).sqrt().ceil();
        let wh = (area / ww).ceil();
        let block_w = (ww * 0.45).floor();
        let mut pos = Vec::with_capacity(n as usize);
        let mut k = 0u32;
        while pos.len() < n as usize {
            let (x, y) = (k % block_w as u32, k / block_w as u32);
            // (A little jitter, so it doesn't stand as a perfect lattice.)
            let j = ((k.wrapping_mul(2654435761) >> 16) & 255) as f32 / 255.0 - 0.5;
            pos.push([1.0 + x as f32 + 0.05 * j, 1.0 + y as f32 * 0.95]);
            k += 1;
        }
        let (gw, gh) = ((ww / H).ceil() as u32 + 1, (wh / H).ceil() as u32 + 1);
        let (rho0, g2) = rest();
        let bytes2 = n as u64 * 8;
        let make = |size: u64, data: Option<&[u8]>| {
            let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
            match data {
                Some(d) => {
                    let b = self.device.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage, mapped_at_creation: true });
                    b.slice(..).get_mapped_range_mut().expect("mapped").copy_from_slice(d);
                    b.unmap();
                    b
                }
                None => self.device.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage, mapped_at_creation: false }),
            }
        };
        let pos_b = make(bytes2, Some(bytemuck::cast_slice(&pos)));
        let vel_b = make(bytes2, None);
        let pred_b = make(bytes2, None);
        let lam_b = make(n as u64 * 4, None);
        let delta_b = make(bytes2, None);
        let cnt_b = make((gw * gh) as u64 * 4, None);
        let items_b = make((gw * gh * CAP) as u64 * 4, None);
        fn entry(binding: u32, b: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
            wgpu::BindGroupEntry { binding, resource: b.as_entire_binding() }
        }
        let sim_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.sim_layout,
            entries: &[entry(0, &self.params), entry(1, &pos_b), entry(2, &vel_b), entry(3, &pred_b), entry(4, &lam_b), entry(5, &delta_b), entry(6, &cnt_b), entry(7, &items_b)],
        });
        let draw_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.draw_layout,
            entries: &[entry(0, &self.view), entry(1, &pos_b), entry(2, &vel_b)],
        });
        self.sim = Some(Sim { n, world: [ww, wh], gw, gh, rho0, eps: 0.05 * g2, pos: pos_b, vel: vel_b, sim_group, draw_group });
    }

    fn resize(&mut self, w: u32, h: u32) {
        self.config.width = w.max(1);
        self.config.height = h.max(1);
        self.surface.configure(&self.device, &self.config);
    }

    /// Where the world sits in the window: (pixels per unit, left, bottom).
    fn fit(&self) -> (f32, f32, f32) {
        let s = self.sim.as_ref().unwrap();
        let (w, h) = (self.config.width as f32, self.config.height as f32);
        let k = (w / s.world[0]).min(h / s.world[1]);
        (k, (w - s.world[0] * k) * 0.5, (h - s.world[1] * k) * 0.5)
    }

    fn frame(&mut self, run: bool, mouse: Option<([f32; 2], f32)>) {
        let Some(sim) = &self.sim else { return };
        let dt = 1.0 / 60.0 / SUBSTEPS as f32;
        let (k, ox, oy) = self.fit();
        let (mouse_pos, mouse_k) = mouse.map_or(([0.0, 0.0], 0.0), |(p, k)| (p, k));
        let params = Params {
            n: sim.n,
            gw: sim.gw,
            gh: sim.gh,
            cap: CAP,
            world: sim.world,
            dt,
            h: H,
            rho0: sim.rho0,
            eps: sim.eps,
            gravity: 60.0,
            visc: 0.05,
            mouse: mouse_pos,
            mouse_r: 40.0f32.max(sim.world[0] * 0.04),
            mouse_k,
            vmax: 0.8 * H / dt,
            poly6_k: poly6_k(H),
            spiky_k: spiky_k(H),
            _pad: 0.0,
        };
        self.queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&params));
        let (w, h) = (self.config.width as f32, self.config.height as f32);
        let px = (0.55 * k).max(0.6);
        let view = View {
            scale: [2.0 * k / w, 2.0 * k / h],
            offset: [2.0 * ox / w - 1.0, 2.0 * oy / h - 1.0],
            radius: [2.0 * px / w, 2.0 * px / h],
            _pad: [0.0; 2],
        };
        self.queue.write_buffer(&self.view, 0, bytemuck::bytes_of(&view));

        let frame = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(f) | wgpu::CurrentSurfaceTexture::Suboptimal(f) => f,
            _ => {
                self.surface.configure(&self.device, &self.config);
                return;
            }
        };
        let target = frame.texture.create_view(&wgpu::TextureViewDescriptor::default());
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        if run {
            let pass = |name: &str| &self.passes.iter().find(|p| p.0 == name).unwrap().1;
            let groups = |count: u32| count.div_ceil(WG);
            let (np, nc) = (groups(sim.n), groups(sim.gw * sim.gh));
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            cp.set_bind_group(0, &sim.sim_group, &[]);
            let mut run_pass = |name: &str, g: u32| {
                cp.set_pipeline(pass(name));
                cp.dispatch_workgroups(g, 1, 1);
            };
            for _ in 0..SUBSTEPS {
                run_pass("predict", np);
                run_pass("clear", nc);
                run_pass("bin", np);
                for _ in 0..ITERATIONS {
                    run_pass("lambda", np);
                    run_pass("solve", np);
                    run_pass("apply", np);
                }
                run_pass("finish", np);
                run_pass("viscosity", np);
                run_pass("commit", np);
            }
        }
        {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.03, g: 0.035, b: 0.05, a: 1.0 }), store: wgpu::StoreOp::Store },
                })],
                ..Default::default()
            });
            rp.set_pipeline(&self.draw);
            rp.set_bind_group(0, &sim.draw_group, &[]);
            rp.draw(0..6, 0..sim.n);
        }
        self.queue.submit([enc.finish()]);
        self.window.pre_present_notify();
        self.queue.present(frame);
    }
}

#[derive(Default)]
struct App {
    gpu: Option<Gpu>,
    size: usize,
    paused: bool,
    cursor: (f64, f64),
    buttons: [bool; 2],
    frames: u32,
    since: Option<Instant>,
}

impl ApplicationHandler for App {
    fn resumed(&mut self, el: &ActiveEventLoop) {
        if self.gpu.is_some() {
            return;
        }
        let attrs = Window::default_attributes().with_title("GPU water").with_inner_size(winit::dpi::LogicalSize::new(1600.0, 900.0));
        let window = Arc::new(el.create_window(attrs).expect("window"));
        let mut gpu = Gpu::new(window.clone());
        self.size = 2;
        gpu.reset(SIZES[self.size]);
        self.gpu = Some(gpu);
        window.request_redraw();
    }

    fn window_event(&mut self, el: &ActiveEventLoop, _: WindowId, event: WindowEvent) {
        let Some(gpu) = self.gpu.as_mut() else { return };
        match event {
            WindowEvent::CloseRequested => el.exit(),
            WindowEvent::Resized(s) => gpu.resize(s.width, s.height),
            WindowEvent::CursorMoved { position, .. } => self.cursor = (position.x, position.y),
            WindowEvent::MouseInput { state, button, .. } => {
                let down = state == ElementState::Pressed;
                match button {
                    MouseButton::Left => self.buttons[0] = down,
                    MouseButton::Right => self.buttons[1] = down,
                    _ => {}
                }
            }
            WindowEvent::KeyboardInput { event, .. } if event.state == ElementState::Pressed && !event.repeat => {
                let PhysicalKey::Code(code) = event.physical_key else { return };
                let digit = [KeyCode::Digit1, KeyCode::Digit2, KeyCode::Digit3, KeyCode::Digit4, KeyCode::Digit5, KeyCode::Digit6].iter().position(|&k| k == code);
                if let Some(d) = digit {
                    self.size = d;
                    gpu.reset(SIZES[d]);
                } else if code == KeyCode::KeyR {
                    gpu.reset(SIZES[self.size]);
                } else if code == KeyCode::Space {
                    self.paused = !self.paused;
                } else if code == KeyCode::Escape {
                    el.exit();
                }
            }
            WindowEvent::RedrawRequested => {
                let (k, ox, oy) = gpu.fit();
                let h = gpu.config.height as f32;
                let world_mouse = [(self.cursor.0 as f32 - ox) / k, (h - self.cursor.1 as f32 - oy) / k];
                let mouse = if self.buttons[0] {
                    Some((world_mouse, 2500.0))
                } else if self.buttons[1] {
                    Some((world_mouse, -2500.0))
                } else {
                    None
                };
                gpu.frame(!self.paused, mouse);
                self.frames += 1;
                let since = *self.since.get_or_insert_with(Instant::now);
                let secs = since.elapsed().as_secs_f32();
                if secs >= 0.5 {
                    let fps = self.frames as f32 / secs;
                    let n = gpu.sim.as_ref().map_or(0, |s| s.n);
                    let title = format!("GPU water  |  {} particles  |  {:.0} fps ({:.1} ms)  |  keys 1-6: 50k..2M, R reset, Space pause, mouse: push/pull", group(n), fps, 1000.0 / fps);
                    gpu.window.set_title(&title);
                    println!("{} particles: {:.0} fps ({:.1} ms)", n, fps, 1000.0 / fps);
                    self.frames = 0;
                    self.since = Some(Instant::now());
                }
                gpu.window.request_redraw();
            }
            _ => {}
        }
    }
}

fn group(n: u32) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (k, ch) in s.chars().enumerate() {
        if k > 0 && (s.len() - k) % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

fn main() {
    let event_loop = EventLoop::new().expect("event loop");
    let mut app = App::default();
    event_loop.run_app(&mut app).expect("run");
}
