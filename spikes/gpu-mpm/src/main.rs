//! MPM water spike: MLS-MPM water entirely on the GPU, drawn straight from its buffers. Keys
//! 1-6 restart with 50k / 100k / 250k / 500k / 1M / 2M particles, R restarts, Space pauses;
//! hold the left mouse to push water away, the right to pull it in. The title shows the
//! particle count and frame rate.

use std::sync::Arc;
use std::time::Instant;
use winit::application::ApplicationHandler;
use winit::event::{ElementState, MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

const WG: u32 = 256;
/// Substeps a frame (MPM's step is limited by how fast pressure waves cross a cell).
const SUBSTEPS: u32 = 8;
const SIZES: [u32; 6] = [50_000, 100_000, 250_000, 500_000, 1_000_000, 2_000_000];
/// Particles per cell side (so PPC^2 per cell).
const SPACING: f32 = 0.5;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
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
    gw: u32,
    gh: u32,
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

fn entry(binding: u32, b: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry { binding, resource: b.as_entire_binding() }
}

impl Gpu {
    fn new(window: Arc<Window>) -> Self {
        // (Vulkan: it compiles shaders far faster here than DirectX 12.)
        let mut desc = wgpu::InstanceDescriptor::new_with_display_handle(Box::new(window.clone()));
        desc.backends = wgpu::Backends::VULKAN;
        let instance = wgpu::Instance::new(desc);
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
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor { label: None, required_limits: limits, ..Default::default() })).expect("device");
        let size = window.inner_size();
        let caps = surface.get_capabilities(&adapter);
        let format = caps.formats.iter().copied().find(|f| !f.is_srgb()).unwrap_or(caps.formats[0]);
        let present_mode = if caps.present_modes.contains(&wgpu::PresentMode::Immediate) { wgpu::PresentMode::Immediate } else { wgpu::PresentMode::AutoNoVsync };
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
        let uniform = |size: usize| device.create_buffer(&wgpu::BufferDescriptor { label: None, size: size as u64, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let params = uniform(std::mem::size_of::<Params>());
        let view = uniform(std::mem::size_of::<View>());
        let layout_entry = |binding: u32, ty: wgpu::BufferBindingType, vis: wgpu::ShaderStages| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: vis,
            ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let c = wgpu::ShaderStages::COMPUTE;
        let mut sim_entries = vec![layout_entry(0, wgpu::BufferBindingType::Uniform, c)];
        sim_entries.extend((1..=6).map(|b| layout_entry(b, wgpu::BufferBindingType::Storage { read_only: false }, c)));
        let sim_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: None, entries: &sim_entries });
        let v = wgpu::ShaderStages::VERTEX;
        let draw_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[
                layout_entry(0, wgpu::BufferBindingType::Uniform, v),
                layout_entry(1, wgpu::BufferBindingType::Storage { read_only: true }, v),
                layout_entry(2, wgpu::BufferBindingType::Storage { read_only: true }, v),
            ],
        });
        let sim_module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("mpm"), source: wgpu::ShaderSource::Wgsl(include_str!("mpm.wgsl").into()) });
        let sim_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(&sim_layout)], ..Default::default() });
        let passes = ["clear", "p2g", "update", "g2p"]
            .into_iter()
            .map(|name| {
                let p = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(name),
                    layout: Some(&sim_pl),
                    module: &sim_module,
                    entry_point: Some(name),
                    compilation_options: Default::default(),
                    cache: None,
                });
                (name, p)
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

    /// A fresh dam break of `n` particles (4 to a cell): a tall block of water at the left of a
    /// box sized so the water fills about a third of it.
    fn reset(&mut self, n: u32) {
        let cells = n as f32 * SPACING * SPACING / 0.33;
        let gw = ((cells * 16.0 / 9.0).sqrt().ceil() as u32).max(32);
        let gh = ((cells / gw as f32).ceil() as u32).max(32);
        let block_w = ((gw as f32 * 0.45) / SPACING).floor() as u32;
        let mut pos = Vec::with_capacity(n as usize);
        let mut k = 0u32;
        while pos.len() < n as usize {
            let (x, y) = (k % block_w, k / block_w);
            let j = ((k.wrapping_mul(2654435761) >> 16) & 255) as f32 / 255.0 - 0.5;
            pos.push([4.0 + x as f32 * SPACING + 0.05 * j, 4.0 + y as f32 * SPACING]);
            k += 1;
        }
        let rw = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        let make = |size: u64, data: Option<&[u8]>| match data {
            Some(d) => {
                let b = self.device.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage: rw, mapped_at_creation: true });
                b.slice(..).get_mapped_range_mut().expect("mapped").copy_from_slice(d);
                b.unmap();
                b
            }
            None => self.device.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage: rw, mapped_at_creation: false }),
        };
        let pos_b = make(n as u64 * 8, Some(bytemuck::cast_slice(&pos)));
        let vel_b = make(n as u64 * 8, None);
        let aff_b = make(n as u64 * 16, None);
        let vol_b = make(n as u64 * 4, Some(bytemuck::cast_slice(&vec![1.0f32; n as usize])));
        let grid_b = make((gw * gh) as u64 * 12, None);
        let gvel_b = make((gw * gh) as u64 * 8, None);
        let sim_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.sim_layout,
            entries: &[entry(0, &self.params), entry(1, &pos_b), entry(2, &vel_b), entry(3, &aff_b), entry(4, &vol_b), entry(5, &grid_b), entry(6, &gvel_b)],
        });
        let draw_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.draw_layout,
            entries: &[entry(0, &self.view), entry(1, &pos_b), entry(2, &vel_b)],
        });
        self.sim = Some(Sim { n, gw, gh, sim_group, draw_group });
    }

    fn resize(&mut self, w: u32, h: u32) {
        self.config.width = w.max(1);
        self.config.height = h.max(1);
        self.surface.configure(&self.device, &self.config);
    }

    /// Where the world sits in the window: (pixels per cell, left, bottom).
    fn fit(&self) -> (f32, f32, f32) {
        let s = self.sim.as_ref().unwrap();
        let (w, h) = (self.config.width as f32, self.config.height as f32);
        let k = (w / s.gw as f32).min(h / s.gh as f32);
        (k, (w - s.gw as f32 * k) * 0.5, (h - s.gh as f32 * k) * 0.5)
    }

    fn frame(&mut self, run: bool, mouse: Option<([f32; 2], f32)>) {
        let Some(sim) = &self.sim else { return };
        // Stiff enough that the deepest water squeezes about 10% under its own weight; the
        // substep follows from how fast pressure then travels (under a third of a cell each).
        let gravity = 60.0 * (sim.gh as f32 / 180.0).sqrt();
        let stiffness = 10.0 * gravity * sim.gh as f32;
        let substeps = ((stiffness.sqrt() / 60.0 / 0.3).ceil() as u32).max(SUBSTEPS);
        let dt = 1.0 / 60.0 / substeps as f32;
        let (k, ox, oy) = self.fit();
        let (m, mk) = mouse.unwrap_or(([0.0, 0.0], 0.0));
        let p_vol = SPACING * SPACING;
        let params = Params {
            n: sim.n,
            gw: sim.gw,
            gh: sim.gh,
            _p0: 0,
            dt,
            gravity,
            stiffness,
            p_vol,
            p_mass: p_vol,
            mouse_x: m[0],
            mouse_y: m[1],
            mouse_r: (sim.gw as f32 * 0.05).max(12.0),
            mouse_k: mk,
            vmax: 0.5 / dt,
            _p1: 0.0,
            _p2: 0.0,
        };
        self.queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&params));
        let (w, h) = (self.config.width as f32, self.config.height as f32);
        let px = (0.35 * k).max(0.6);
        let view = View { scale: [2.0 * k / w, 2.0 * k / h], offset: [2.0 * ox / w - 1.0, 2.0 * oy / h - 1.0], radius: [2.0 * px / w, 2.0 * px / h], _pad: [0.0; 2] };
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
            let groups = |count: u32| count.div_ceil(WG);
            let (np, nc) = (groups(sim.n), groups(sim.gw * sim.gh));
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            cp.set_bind_group(0, &sim.sim_group, &[]);
            let pass = |name: &str| &self.passes.iter().find(|p| p.0 == name).unwrap().1;
            for _ in 0..substeps {
                for (name, g) in [("clear", nc), ("p2g", np), ("update", nc), ("g2p", np)] {
                    cp.set_pipeline(pass(name));
                    cp.dispatch_workgroups(g, 1, 1);
                }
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
        let attrs = Window::default_attributes().with_title("MPM water").with_inner_size(winit::dpi::LogicalSize::new(1600.0, 900.0));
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
                let wm = [(self.cursor.0 as f32 - ox) / k, (h - self.cursor.1 as f32 - oy) / k];
                let push = 3000.0;
                let mouse = if self.buttons[0] { Some((wm, push)) } else if self.buttons[1] { Some((wm, -push)) } else { None };
                gpu.frame(!self.paused, mouse);
                self.frames += 1;
                let since = *self.since.get_or_insert_with(Instant::now);
                let secs = since.elapsed().as_secs_f32();
                if secs >= 0.5 {
                    let fps = self.frames as f32 / secs;
                    let n = gpu.sim.as_ref().map_or(0, |s| s.n);
                    gpu.window.set_title(&format!("MPM water  |  {n} particles  |  {fps:.0} fps ({:.1} ms)  |  keys 1-6: 50k..2M, R reset, Space pause, mouse: push/pull", 1000.0 / fps));
                    println!("{n} particles: {fps:.0} fps ({:.1} ms)", 1000.0 / fps);
                    self.frames = 0;
                    self.since = Some(Instant::now());
                }
                gpu.window.request_redraw();
            }
            _ => {}
        }
    }
}

/// `--check`: compile the GPU programs without a window, and say whether they're valid.
fn check() {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = wgpu::Backends::VULKAN;
    let instance = wgpu::Instance::new(desc);
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default())).expect("a GPU");
    let (device, _q) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).expect("device");
    for (name, src) in [("mpm", include_str!("mpm.wgsl")), ("draw", include_str!("draw.wgsl"))] {
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let _m = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some(name), source: wgpu::ShaderSource::Wgsl(src.into()) });
        match pollster::block_on(scope.pop()) {
            Some(e) => println!("{name}: {e}"),
            None => println!("{name}: ok"),
        }
    }
}

fn main() {
    if std::env::args().any(|a| a == "--check") {
        check();
        return;
    }
    let event_loop = EventLoop::new().expect("event loop");
    let mut app = App::default();
    event_loop.run_app(&mut app).expect("run");
}
