use std::any::Any;
use std::cmp::Ordering;
use std::hash::{Hash, Hasher};
use std::mem::size_of;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering as AtomicOrdering};
use std::sync::{Arc, Weak};

use ahash::HashMap;
use cfg_if::cfg_if;
use effects::horizon::HorizonPipeline;
use effects::space::SpacePipeline;
use galileo_types::cartesian::{CartesianPoint2d, Point2, Rect, Size, Vector2};
use lyon::tessellation::VertexBuffers;
use nalgebra::{Point4, Rotation3, Vector3};
use parking_lot::Mutex;
use web_time::Duration;
use wgpu::util::DeviceExt;
use wgpu::{
    Adapter, BindGroup, Buffer, BufferAddress, BufferDescriptor, BufferUsages,
    COPY_BYTES_PER_ROW_ALIGNMENT, CurrentSurfaceTexture, Device, Extent3d, Origin3d, QuerySet,
    Queue, RenderPassDepthStencilAttachment, StoreOp, Surface, SurfaceConfiguration, SurfaceStatus,
    SurfaceTexture, TexelCopyBufferInfo, TexelCopyBufferLayout, TexelCopyTextureInfo, Texture,
    TextureAspect, TextureDescriptor, TextureDimension, TextureFormat, TextureUsages, TextureView,
    TextureViewDescriptor, WasmNotSendSync,
};

use super::render_bundle::screen_set::{RenderSetState, ScreenSetData};
use super::{BundleSlice, BundleSource, Canvas, PackedBundle, RenderOptions};
use crate::Color;
use crate::decoded_image::DecodedImage;
use crate::error::GalileoError;
use crate::globe::Globe;
use crate::map::Map;
use crate::render::render_bundle::RenderBundle;
use crate::render::render_bundle::world_set::{PointInstance, PolyVertex, WorldRenderSet};
use crate::render::wgpu::pipelines::Pipelines;
use crate::render::wgpu::pipelines::image::WgpuImage;
use crate::view::MapView;

mod effects;
mod pipelines;

pub use effects::horizon::HorizonOptions;

const DEFAULT_BACKGROUND: Color = Color::WHITE;

/// Describes a shader which uses the shared map projection.
macro_rules! map_shader {
    ($path:literal) => {
        wgpu::ShaderModuleDescriptor {
            label: Some($path),
            source: wgpu::ShaderSource::Wgsl(
                concat!(include_str!("../shaders/view.wgsl"), include_str!($path)).into(),
            ),
        }
    };
}
pub(crate) use map_shader;

const DEPTH_FORMAT: TextureFormat = TextureFormat::Depth24PlusStencil8;
const TARGET_TEXTURE_FORMAT: TextureFormat = TextureFormat::Rgba8Unorm;

type TexturesMap = HashMap<u64, TextureCacheEntry>;

struct TextureCacheEntry {
    images: Vec<Weak<DecodedImage>>,
    texture: Arc<WgpuTexture>,
}

impl GpuTiming {
    fn new(device: &Device, queue: &Queue) -> Option<Self> {
        let required =
            wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS;
        if !device.features().contains(required) {
            return None;
        }

        Some(Self {
            query_set: device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("Felrax map timestamps"),
                ty: wgpu::QueryType::Timestamp,
                count: 2,
            }),
            resolve_buffer: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Felrax map timestamp resolve"),
                size: 16,
                usage: BufferUsages::QUERY_RESOLVE | BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            readback_buffer: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Felrax map timestamp readback"),
                size: 16,
                usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            timestamp_period_ns: queue.get_timestamp_period(),
            readback_in_flight: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            last_render_ms: Arc::new(Mutex::new(None)),
            sample_count: Arc::new(AtomicU64::new(0)),
        })
    }

    fn map_sample(&self) {
        let readback_buffer = self.readback_buffer.clone();
        let mapped_readback_buffer = self.readback_buffer.clone();
        let readback_in_flight = self.readback_in_flight.clone();
        let last_render_ms = self.last_render_ms.clone();
        let sample_count = self.sample_count.clone();
        let timestamp_period_ns = self.timestamp_period_ns;
        readback_buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                if result.is_ok() {
                    let Ok(data) = mapped_readback_buffer.slice(..).get_mapped_range() else {
                        readback_in_flight.store(false, AtomicOrdering::Release);
                        return;
                    };
                    let start = u64::from_ne_bytes(data[0..8].try_into().unwrap());
                    let end = u64::from_ne_bytes(data[8..16].try_into().unwrap());
                    let elapsed_ms = end.wrapping_sub(start) as f64
                        * f64::from(timestamp_period_ns)
                        / 1_000_000.0;
                    if elapsed_ms.is_finite() && elapsed_ms <= 60_000.0 {
                        *last_render_ms.lock() = Some(elapsed_ms);
                        sample_count.fetch_add(1, AtomicOrdering::Relaxed);
                    }
                    drop(data);
                    mapped_readback_buffer.unmap();
                }
                readback_in_flight.store(false, AtomicOrdering::Release);
            });
    }
}

pub(super) struct WgpuTexture {
    pub(super) bind_group: Arc<BindGroup>,
    byte_size: u64,
}

impl WgpuTexture {
    fn new(bind_group: Arc<BindGroup>, byte_size: u64) -> Self {
        LIVE_GPU_IMAGE_BYTES.fetch_add(byte_size, AtomicOrdering::Relaxed);
        Self {
            bind_group,
            byte_size,
        }
    }
}

impl Drop for WgpuTexture {
    fn drop(&mut self) {
        LIVE_GPU_IMAGE_BYTES.fetch_sub(self.byte_size, AtomicOrdering::Relaxed);
    }
}

#[allow(missing_docs)]
#[derive(Debug, Clone, Copy, Default)]
pub struct WgpuRendererStats {
    pub texture_entries: usize,
    pub live_texture_entries: usize,
    pub render_target_bytes: u64,
    pub gpu_image_bytes: u64,
    pub packed_bundles: usize,
    pub packed_buffer_bytes: u64,
    pub map_gpu_render_ms: Option<f64>,
    pub map_gpu_sample_count: u64,
}

static LIVE_PACKED_BUNDLES: AtomicUsize = AtomicUsize::new(0);
static LIVE_PACKED_BUFFER_BYTES: AtomicU64 = AtomicU64::new(0);
static LIVE_GPU_IMAGE_BYTES: AtomicU64 = AtomicU64::new(0);

/// Render backend that uses `wgpu` crate to render the map.
pub struct WgpuRenderer {
    device: Device,
    queue: Queue,
    renderer_targets: Option<RendererTargets>,
    background: Color,
    textures: Mutex<TexturesMap>,
    horizon_options: Option<HorizonOptions>,
    antialiasing: bool,
    image_hashes: Mutex<HashMap<usize, (Weak<DecodedImage>, u64)>>,
    texture_trim_counter: AtomicUsize,
    gpu_timing: Option<Mutex<GpuTiming>>,
    gpu_timing_frame_counter: AtomicUsize,
    instance_buffers: Mutex<InstanceBufferPool>,
    last_render_cpu_ms: AtomicU64,
    frame_bundle_count: AtomicUsize,
    frame_draw_batch_count: AtomicUsize,
    frame_resolve_count: AtomicUsize,
}

#[derive(Default)]
struct InstanceBufferPool {
    display: Vec<Buffer>,
    screen: Vec<Buffer>,
    display_instances: Vec<DisplayInstance>,
    screen_instances: Vec<DisplayInstance>,
}

impl InstanceBufferPool {
    fn write(
        buffers: &mut Vec<Buffer>,
        index: usize,
        device: &Device,
        queue: &Queue,
        data: &[u8],
    ) -> Buffer {
        let size = (data.len() as u64).max(4);
        while buffers.len() <= index {
            buffers.push(device.create_buffer(&BufferDescriptor {
                label: Some("Map instance buffer"),
                size,
                usage: BufferUsages::VERTEX | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
        }

        if buffers[index].size() < size {
            let capacity = size.max(buffers[index].size().saturating_mul(2));
            buffers[index] = device.create_buffer(&BufferDescriptor {
                label: Some("Map instance buffer"),
                size: capacity,
                usage: BufferUsages::VERTEX | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }

        queue.write_buffer(&buffers[index], 0, data);
        buffers[index].clone()
    }

    fn write_display(
        &mut self,
        index: usize,
        device: &Device,
        queue: &Queue,
        data: &[u8],
    ) -> Buffer {
        Self::write(&mut self.display, index, device, queue, data)
    }

    fn write_screen(&mut self, device: &Device, queue: &Queue, data: &[u8]) -> Buffer {
        Self::write(&mut self.screen, 0, device, queue, data)
    }
}

struct GpuTiming {
    query_set: QuerySet,
    resolve_buffer: Buffer,
    readback_buffer: Buffer,
    timestamp_period_ns: f32,
    readback_in_flight: Arc<std::sync::atomic::AtomicBool>,
    last_render_ms: Arc<Mutex<Option<f64>>>,
    sample_count: Arc<AtomicU64>,
}

struct RendererTargets {
    render_target: RenderTarget,
    pipelines: Pipelines,
    multisampling_view: Option<TextureView>,
    stencil_view_multisample: Option<TextureView>,
    stencil_view: TextureView,
    horizon_effect: Option<HorizonPipeline>,
    space_effect: Option<SpacePipeline>,
}

enum RenderTarget {
    Surface {
        config: SurfaceConfiguration,
        surface: Surface<'static>,
    },
    Texture(Texture, Size<u32>),
}

enum RenderTargetTexture<'a> {
    Surface(SurfaceTexture),
    Texture(&'a Texture),
}

impl RenderTargetTexture<'_> {
    fn view(&self) -> TextureView {
        match self {
            RenderTargetTexture::Surface(t) => t.texture.create_view(&Default::default()),
            RenderTargetTexture::Texture(t) => t.create_view(&Default::default()),
        }
    }

    fn present(self, queue: &Queue) {
        match self {
            RenderTargetTexture::Surface(t) => queue.present(t),
            RenderTargetTexture::Texture(_) => {}
        }
    }
}

impl RenderTarget {
    fn texture(&self) -> Result<RenderTargetTexture<'_>, SurfaceStatus> {
        match &self {
            RenderTarget::Surface { surface, .. } => {
                let texture = match surface.get_current_texture() {
                    CurrentSurfaceTexture::Success(texture) => texture,
                    CurrentSurfaceTexture::Suboptimal(texture) => texture,
                    CurrentSurfaceTexture::Lost => return Err(SurfaceStatus::Lost),
                    CurrentSurfaceTexture::Occluded => return Err(SurfaceStatus::Occluded),
                    CurrentSurfaceTexture::Outdated => return Err(SurfaceStatus::Outdated),
                    CurrentSurfaceTexture::Timeout => return Err(SurfaceStatus::Timeout),
                    CurrentSurfaceTexture::Validation => return Err(SurfaceStatus::Validation),
                };
                Ok(RenderTargetTexture::Surface(texture))
            }
            RenderTarget::Texture(texture, _) => Ok(RenderTargetTexture::Texture(texture)),
        }
    }

    fn size(&self) -> Size<u32> {
        match &self {
            RenderTarget::Surface { config, .. } => Size::new(config.width, config.height),
            RenderTarget::Texture(_, size) => *size,
        }
    }

    fn format(&self) -> TextureFormat {
        match &self {
            RenderTarget::Surface { config, .. } => config.format,
            RenderTarget::Texture(_, _) => TARGET_TEXTURE_FORMAT,
        }
    }
}

impl WgpuRenderer {
    /// Creates a new wgpu renderer with default parameters.
    ///
    /// Returns `None` if a device adapter cannot be acquired.
    pub async fn new() -> Option<Self> {
        let instance = Self::create_instance();
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::default(),
                compatible_surface: None,
                force_fallback_adapter: false,
                apply_limit_buckets: true,
            })
            .await
            .ok()?;

        let (device, queue) = Self::create_device(&adapter).await;
        let gpu_timing = GpuTiming::new(&device, &queue).map(Mutex::new);

        Some(Self {
            device,
            queue,
            renderer_targets: None,
            background: DEFAULT_BACKGROUND,
            textures: Default::default(),
            horizon_options: Some(HorizonOptions::default()),
            antialiasing: true,
            image_hashes: Mutex::new(HashMap::default()),
            texture_trim_counter: AtomicUsize::new(0),
            gpu_timing,
            gpu_timing_frame_counter: AtomicUsize::new(0),
            instance_buffers: Mutex::default(),
            last_render_cpu_ms: AtomicU64::new(0),
            frame_bundle_count: AtomicUsize::new(0),
            frame_draw_batch_count: AtomicUsize::new(0),
            frame_resolve_count: AtomicUsize::new(0),
        })
    }

    /// Creates a new wgpu renderer that renders the map to an image buffer of the given size.
    ///
    /// Returns `None` if a device adapter cannot be acquired.
    pub async fn new_with_texture_rt(size: Size<u32>) -> Option<Self> {
        let mut renderer = Self::new().await?;
        renderer.init_target_texture(size);

        Some(renderer)
    }

    fn init_target_texture(&mut self, size: Size<u32>) {
        let target_texture = Self::create_target_texture(&self.device, size);
        let render_target = RenderTarget::Texture(target_texture, size);
        self.init_renderer_targets(render_target);
    }

    fn create_target_texture(device: &Device, size: Size<u32>) -> Texture {
        device.create_texture(&TextureDescriptor {
            label: Some("Render target texture"),
            size: Extent3d {
                width: size.width(),
                height: size.height(),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TARGET_TEXTURE_FORMAT,
            usage: TextureUsages::RENDER_ATTACHMENT
                | TextureUsages::COPY_SRC
                | TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
    }

    fn init_renderer_targets(&mut self, new_target: RenderTarget) {
        let current_set = self.renderer_targets.take();
        match current_set {
            Some(RendererTargets {
                render_target,
                pipelines,
                multisampling_view,
                stencil_view_multisample,
                stencil_view,
                horizon_effect,
                space_effect,
            }) if new_target.size() == render_target.size() => {
                let pipelines = if new_target.format() == render_target.format() {
                    pipelines
                } else {
                    Pipelines::create(&self.device, new_target.format())
                };

                self.renderer_targets = Some(RendererTargets {
                    render_target: new_target,
                    pipelines,
                    multisampling_view,
                    stencil_view_multisample,
                    stencil_view,
                    horizon_effect,
                    space_effect,
                })
            }
            _ => self.renderer_targets = Some(self.create_renderer_targets(new_target)),
        }
    }

    fn create_renderer_targets(&self, render_target: RenderTarget) -> RendererTargets {
        let size = render_target.size();
        let format = render_target.format();

        let multisampling_view = self
            .antialiasing
            .then(|| Self::create_multisample_texture(&self.device, size, format));
        let stencil_view_multisample = self
            .antialiasing
            .then(|| Self::create_stencil_texture(&self.device, size, 4));
        let stencil_view = Self::create_stencil_texture(&self.device, size, 1);

        let pipelines = Pipelines::create(&self.device, format);

        let horizon_effect = self.horizon_options.map(|options| {
            HorizonPipeline::create(
                &self.device,
                format,
                &pipelines.map_view_bind_group_layout,
                options,
            )
        });

        let space_effect = self.create_space_effect(format, &pipelines);

        RendererTargets {
            render_target,
            pipelines,
            multisampling_view,
            stencil_view_multisample,
            stencil_view,
            horizon_effect,
            space_effect,
        }
    }

    /// Creates the surroundings of the globe. They are part of the sky, so they are controlled by the same options.
    fn create_space_effect(
        &self,
        format: TextureFormat,
        pipelines: &Pipelines,
    ) -> Option<SpacePipeline> {
        (cfg!(feature = "scene-3d") && self.horizon_options.is_some()).then(|| {
            SpacePipeline::create(
                &self.device,
                format,
                &pipelines.map_view_bind_group_layout,
                self.antialiasing,
            )
        })
    }

    /// Creates a new wgpu renderer that renders the map to the given window. The given size must be equal to the
    /// window size.
    ///
    /// Returns `None` if a device adapter cannot be acquired.
    pub async fn new_with_window<W>(window: Arc<W>, size: Size<u32>) -> Option<Self>
    where
        W: raw_window_handle::HasWindowHandle
            + raw_window_handle::HasDisplayHandle
            + WasmNotSendSync
            + 'static,
    {
        let (surface, adapter) = Self::get_window_surface(window).await?;
        let (device, queue) = Self::create_device(&adapter).await;

        let config = Self::get_surface_configuration(&surface, &adapter, size);
        log::info!("Configuring surface with size {size:?}");
        surface.configure(&device, &config);

        Some(Self::new_with_device_and_surface(
            device, surface, queue, config,
        ))
    }

    /// Creates a wgpu surface for the given window.
    ///
    /// Returns `None` if a device adapter cannot be acquired.
    pub async fn get_window_surface<W>(window: Arc<W>) -> Option<(Surface<'static>, Adapter)>
    where
        W: raw_window_handle::HasWindowHandle
            + raw_window_handle::HasDisplayHandle
            + WasmNotSendSync
            + 'static,
    {
        let instance = Self::create_instance();

        log::info!("Creating new surface");
        let surface = match instance.create_surface(window) {
            Ok(s) => s,
            Err(err) => {
                log::warn!("Failed to create a surface from window: {err:?}");
                return None;
            }
        };

        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
                apply_limit_buckets: true,
            })
            .await
            .ok()?;
        Some((surface, adapter))
    }

    fn get_surface_configuration(
        surface: &Surface,
        adapter: &Adapter,
        size: Size<u32>,
    ) -> SurfaceConfiguration {
        let surface_caps = surface.get_capabilities(adapter);

        SurfaceConfiguration {
            usage: TextureUsages::RENDER_ATTACHMENT,
            format: TARGET_TEXTURE_FORMAT,
            width: size.width(),
            height: size.height(),
            present_mode: surface_caps.present_modes[0],
            desired_maximum_frame_latency: 2,
            alpha_mode: surface_caps.alpha_modes[0],
            view_formats: vec![],
            color_space: wgpu::SurfaceColorSpace::Auto,
        }
    }

    /// Creates a new renderer from the initialized wgpu structs.
    pub fn new_with_device_and_surface(
        device: Device,
        surface: Surface<'static>,
        queue: Queue,
        config: SurfaceConfiguration,
    ) -> Self {
        let render_target = RenderTarget::Surface { surface, config };
        let gpu_timing = GpuTiming::new(&device, &queue).map(Mutex::new);
        let mut renderer = Self {
            device,
            queue,
            renderer_targets: None,
            background: DEFAULT_BACKGROUND,
            textures: Default::default(),
            horizon_options: Some(HorizonOptions::default()),
            antialiasing: true,
            image_hashes: Mutex::new(HashMap::default()),
            texture_trim_counter: AtomicUsize::new(0),
            gpu_timing,
            gpu_timing_frame_counter: AtomicUsize::new(0),
            instance_buffers: Mutex::default(),
            last_render_cpu_ms: AtomicU64::new(0),
            frame_bundle_count: AtomicUsize::new(0),
            frame_draw_batch_count: AtomicUsize::new(0),
            frame_resolve_count: AtomicUsize::new(0),
        };
        renderer.init_renderer_targets(render_target);

        renderer
    }

    /// Creates a new rendering using the given wgpu device and queue, and rendering to a texture
    /// with the given size.
    pub fn new_with_device_and_texture(device: Device, queue: Queue, size: Size<u32>) -> Self {
        Self::new_with_device_and_texture_and_antialiasing(device, queue, size, true)
    }

    #[allow(missing_docs)]
    pub fn new_with_device_and_texture_and_antialiasing(
        device: Device,
        queue: Queue,
        size: Size<u32>,
        antialiasing: bool,
    ) -> Self {
        let gpu_timing = GpuTiming::new(&device, &queue).map(Mutex::new);
        let mut renderer = Self {
            device,
            queue,
            renderer_targets: None,
            background: DEFAULT_BACKGROUND,
            textures: Default::default(),
            horizon_options: Some(HorizonOptions::default()),
            antialiasing,
            image_hashes: Mutex::new(HashMap::default()),
            texture_trim_counter: AtomicUsize::new(0),
            gpu_timing,
            gpu_timing_frame_counter: AtomicUsize::new(0),
            instance_buffers: Mutex::default(),
            last_render_cpu_ms: AtomicU64::new(0),
            frame_bundle_count: AtomicUsize::new(0),
            frame_draw_batch_count: AtomicUsize::new(0),
            frame_resolve_count: AtomicUsize::new(0),
        };

        renderer.init_target_texture(size);

        renderer
    }

    /// Set the background color for the map.
    pub fn set_background(&mut self, color: Color) {
        self.background = color;
    }

    #[allow(missing_docs)]
    pub fn set_antialiasing(&mut self, antialiasing: bool) {
        if self.antialiasing == antialiasing {
            return;
        }
        self.antialiasing = antialiasing;

        let Some((size, format)) = self
            .renderer_targets
            .as_ref()
            .map(|targets| (targets.render_target.size(), targets.render_target.format()))
        else {
            return;
        };

        let multisampling_view =
            antialiasing.then(|| Self::create_multisample_texture(&self.device, size, format));
        let stencil_view_multisample =
            antialiasing.then(|| Self::create_stencil_texture(&self.device, size, 4));

        if let Some(targets) = &mut self.renderer_targets {
            targets.multisampling_view = multisampling_view;
            targets.stencil_view_multisample = stencil_view_multisample;
        }
        self.recreate_space_effect();
    }

    /// Returns `true` if the renderer can be used to draw to.
    pub fn initialized(&self) -> bool {
        self.renderer_targets.is_some()
    }

    fn create_instance() -> wgpu::Instance {
        cfg_if! {
            if #[cfg(target_os = "android")] {
                let backends = wgpu::Backends::GL;
            } else {
                let backends = wgpu::Backends::all();
            }
        }

        wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends,
            flags: Default::default(),
            memory_budget_thresholds: Default::default(),
            backend_options: Default::default(),
            display: None,
        })
    }

    async fn create_device(adapter: &Adapter) -> (Device, Queue) {
        let timestamp_features =
            wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS;
        let required_features = if adapter.features().contains(timestamp_features) {
            timestamp_features
        } else {
            wgpu::Features::empty()
        };
        adapter
            .request_device(&wgpu::DeviceDescriptor {
                required_features,
                required_limits: if cfg!(any(target_arch = "wasm32", target_os = "android")) {
                    wgpu::Limits {
                        max_texture_dimension_2d: 4096,
                        ..wgpu::Limits::downlevel_webgl2_defaults()
                    }
                } else {
                    wgpu::Limits::default()
                },
                label: None,
                memory_hints: Default::default(),
                trace: wgpu::Trace::Off,
                experimental_features: wgpu::ExperimentalFeatures::disabled(),
            })
            .await
            .expect("Failed to obtain WGPU device")
    }

    fn create_multisample_texture(
        device: &Device,
        size: Size<u32>,
        format: TextureFormat,
    ) -> TextureView {
        let multisampling_texture = device.create_texture(&TextureDescriptor {
            label: Some("Multisampling texture"),
            size: Extent3d {
                width: size.width(),
                height: size.height(),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 4,
            dimension: TextureDimension::D2,
            format,
            usage: TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });

        multisampling_texture.create_view(&TextureViewDescriptor::default())
    }

    fn create_stencil_texture(device: &Device, size: Size<u32>, sample_count: u32) -> TextureView {
        let texture = device.create_texture(&TextureDescriptor {
            label: Some("Stencil/depth texture"),
            size: Extent3d {
                width: size.width(),
                height: size.height(),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count,
            dimension: TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });

        texture.create_view(&TextureViewDescriptor::default())
    }

    /// De-initializes the renderer.
    pub fn clear_render_target(&mut self) {
        self.renderer_targets = None;
    }

    /// Re-initializes the renderer with the given window.
    ///
    /// Returns an error if a device adapter cannot be acquired.
    pub async fn init_with_window<W>(
        &mut self,
        window: Arc<W>,
        size: Size<u32>,
    ) -> Result<(), GalileoError>
    where
        W: raw_window_handle::HasWindowHandle
            + raw_window_handle::HasDisplayHandle
            + WasmNotSendSync
            + 'static,
    {
        let Some((surface, adapter)) = Self::get_window_surface(window).await else {
            return Err(GalileoError::Generic("Failed to create surface".into()));
        };
        self.init_with_surface(surface, adapter, size);

        Ok(())
    }

    /// Re-initializes the renderer with the given surface and adapter.
    pub fn init_with_surface(
        &mut self,
        surface: Surface<'static>,
        adapter: Adapter,
        size: Size<u32>,
    ) {
        let config = Self::get_surface_configuration(&surface, &adapter, size);
        surface.configure(&self.device, &config);

        let render_target = RenderTarget::Surface { surface, config };
        self.init_renderer_targets(render_target);
    }

    /// Changes the size of the buffer to be drawn to.
    ///
    /// This must be called if a window size is change before any render calls are done.
    pub fn resize(&mut self, new_size: Size<u32>) {
        if cfg!(target_os = "android") {
            let _ = self.device.poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            });
        }
        let format = self.target_format();
        let Some(renderer_targets) = &mut self.renderer_targets else {
            return;
        };

        if renderer_targets.render_target.size() != new_size
            && new_size.width() > 0
            && new_size.height() > 0
        {
            match &mut renderer_targets.render_target {
                RenderTarget::Surface { config, surface } => {
                    config.width = new_size.width();
                    config.height = new_size.height();
                    log::info!("Configuring surface with size {new_size:?}");
                    surface.configure(&self.device, config);
                }
                RenderTarget::Texture(texture, size) => {
                    *texture = Self::create_target_texture(&self.device, new_size);
                    *size = new_size
                }
            }

            renderer_targets.multisampling_view = self
                .antialiasing
                .then(|| Self::create_multisample_texture(&self.device, new_size, format));
            renderer_targets.stencil_view_multisample = self
                .antialiasing
                .then(|| Self::create_stencil_texture(&self.device, new_size, 4));
            renderer_targets.stencil_view = Self::create_stencil_texture(&self.device, new_size, 1);
        }
    }

    fn target_format(&self) -> TextureFormat {
        match &self.renderer_targets {
            Some(RendererTargets {
                render_target: RenderTarget::Surface { config, .. },
                ..
            }) => config.format,
            _ => TARGET_TEXTURE_FORMAT,
        }
    }

    /// Returns target texture view.
    ///
    /// Returns `None` if render target is not initialized.
    pub fn get_target_texture_view(&self) -> Option<TextureView> {
        self.renderer_targets
            .as_ref()
            .and_then(|rs| rs.render_target.texture().ok().map(|rt| rt.view()))
    }

    /// Returns the image of the last render operation.
    pub async fn get_image(&self) -> Result<Vec<u8>, SurfaceStatus> {
        let Some(renderer_targets) = &self.renderer_targets else {
            return Err(SurfaceStatus::Lost);
        };

        let render_target_size = renderer_targets.render_target.size();
        if render_target_size.width() == 0 || render_target_size.height() == 0 {
            return Err(SurfaceStatus::Lost);
        }

        const RGBA_BYTES_PER_PIXEL: u32 = 4;
        let bytes_per_row = render_target_size.width() * RGBA_BYTES_PER_PIXEL;
        let bytes_per_row_aligned = bytes_per_row
            .div_ceil(COPY_BYTES_PER_ROW_ALIGNMENT)
            .saturating_mul(COPY_BYTES_PER_ROW_ALIGNMENT);

        let buffer_size = (bytes_per_row_aligned * render_target_size.height()) as BufferAddress;
        let buffer_desc = BufferDescriptor {
            size: buffer_size,
            usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
            label: None,
            mapped_at_creation: false,
        };
        let buffer = self.device.create_buffer(&buffer_desc);

        let RenderTarget::Texture(texture, _) = &renderer_targets.render_target else {
            todo!()
        };

        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            TexelCopyTextureInfo {
                aspect: TextureAspect::All,
                texture,
                mip_level: 0,
                origin: Origin3d::ZERO,
            },
            TexelCopyBufferInfo {
                buffer: &buffer,
                layout: TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row_aligned),
                    rows_per_image: Some(render_target_size.height()),
                },
            },
            Extent3d {
                width: render_target_size.width(),
                height: render_target_size.height(),
                depth_or_array_layers: 1,
            },
        );

        self.queue.submit(Some(encoder.finish()));

        let buffer_slice = buffer.slice(..);
        let (tx, rx) = futures_intrusive::channel::shared::oneshot_channel();
        buffer_slice.map_async(wgpu::MapMode::Read, move |result| {
            if let Err(err) = tx.send(result) {
                log::error!("Failed to send by channel: {err:?}");
            }
        });

        if let Err(err) = self.device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: Some(web_time::Duration::from_secs(60)),
        }) {
            log::error!("polling device failed: {err:?}");
            return Err(SurfaceStatus::Lost);
        }

        match rx.receive().await {
            Some(result) => match result {
                Ok(()) => {}
                Err(err) => {
                    log::error!("Writing to image buffer failed: {err:?}.");
                    return Err(SurfaceStatus::Lost);
                }
            },
            None => {
                log::error!("Channel was closed");
                return Err(SurfaceStatus::Lost);
            }
        }

        let Ok(data) = buffer_slice.get_mapped_range() else {
            return Err(SurfaceStatus::Lost);
        };
        let mut pixels = vec![
            0u8;
            (render_target_size.width() * render_target_size.height() * RGBA_BYTES_PER_PIXEL)
                as usize
        ];

        for row_index in 0..render_target_size.height() {
            let first_byte_index_buf = (row_index * bytes_per_row_aligned) as usize;
            let last_byte_index_buf = first_byte_index_buf + bytes_per_row as usize;

            let first_byte_index_pix = (row_index * bytes_per_row) as usize;
            let last_byte_index_pix = first_byte_index_pix + bytes_per_row as usize;

            pixels[first_byte_index_pix..last_byte_index_pix]
                .copy_from_slice(&data[first_byte_index_buf..last_byte_index_buf]);
        }

        drop(data);
        buffer.unmap();

        Ok(pixels)
    }

    /// Renders the map to the given texture.
    pub fn render_to_texture_view(&self, map: &Map, view: &TextureView) -> bool {
        if self
            .texture_trim_counter
            .fetch_add(1, AtomicOrdering::Relaxed)
            % 32
            == 0
        {
            self.trim_textures();
        }

        let Some(renderer_targets) = &self.renderer_targets else {
            return false;
        };
        let render_started_at = web_time::Instant::now();
        self.frame_bundle_count.store(0, AtomicOrdering::Relaxed);
        self.frame_draw_batch_count
            .store(0, AtomicOrdering::Relaxed);
        self.frame_resolve_count.store(0, AtomicOrdering::Relaxed);

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Render Encoder"),
            });
        let mut gpu_timing = self.gpu_timing.as_ref().map(|timing| timing.lock());
        let timing_sample = if let Some(timing) = &mut gpu_timing {
            let frame = self
                .gpu_timing_frame_counter
                .fetch_add(1, AtomicOrdering::Relaxed);
            if frame % 8 == 0 && !timing.readback_in_flight.swap(true, AtomicOrdering::AcqRel) {
                encoder.write_timestamp(&timing.query_set, 0);
                true
            } else {
                false
            }
        } else {
            false
        };

        let background = self.background.to_f32_array();
        let target = if self.antialiasing {
            renderer_targets
                .multisampling_view
                .as_ref()
                .expect("multisampling target missing while antialiasing is enabled")
        } else {
            view
        };
        let mut background_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Render Pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: background[0] as f64,
                        g: background[1] as f64,
                        b: background[2] as f64,
                        a: background[3] as f64,
                    }),
                    store: StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        if let Some(space) = &renderer_targets.space_effect {
            renderer_targets
                .pipelines
                .set_bindings(&mut background_pass);
            space.render_space(
                map.view(),
                self.background,
                &self.queue,
                &mut background_pass,
            );
        }
        drop(background_pass);

        let mut instance_buffers = self.instance_buffers.lock();
        self.render_map(
            map,
            view,
            renderer_targets,
            &mut encoder,
            &mut instance_buffers,
        );
        if timing_sample && let Some(timing) = &mut gpu_timing {
            encoder.write_timestamp(&timing.query_set, 1);
            encoder.resolve_query_set(&timing.query_set, 0..2, &timing.resolve_buffer, 0);
            encoder.copy_buffer_to_buffer(
                &timing.resolve_buffer,
                0,
                &timing.readback_buffer,
                0,
                16,
            );
        }
        self.queue.submit(std::iter::once(encoder.finish()));
        if timing_sample && let Some(timing) = &mut gpu_timing {
            timing.map_sample();
            let _ = self.device.poll(wgpu::PollType::Poll);
        }
        self.last_render_cpu_ms.store(
            (render_started_at.elapsed().as_secs_f64() * 1000.0).to_bits(),
            AtomicOrdering::Relaxed,
        );
        true
    }

    /// Renders the map.
    pub fn render(&self, map: &Map) -> Result<(), SurfaceStatus> {
        let Some(renderer_targets) = &self.renderer_targets else {
            return Ok(());
        };

        let texture = renderer_targets.render_target.texture()?;
        let view = texture.view();

        self.render_to_texture_view(map, &view);

        texture.present(&self.queue);

        Ok(())
    }

    fn render_map(
        &self,
        map: &Map,
        texture_view: &TextureView,
        renderer_targets: &RendererTargets,
        encoder: &mut wgpu::CommandEncoder,
        instance_buffers: &mut InstanceBufferPool,
    ) {
        let view = map.view();

        let Some(mut canvas) = WgpuCanvas::new(
            self,
            renderer_targets,
            texture_view,
            view.clone(),
            encoder,
            instance_buffers,
        ) else {
            log::warn!("Layer cannot be rendered to the map view.");
            if self.antialiasing {
                self.frame_resolve_count
                    .fetch_add(1, AtomicOrdering::Relaxed);
                resolve_multisampled_view(
                    encoder,
                    renderer_targets
                        .multisampling_view
                        .as_ref()
                        .expect("multisampling target missing while antialiasing is enabled"),
                    texture_view,
                    StoreOp::Store,
                );
            }
            return;
        };

        let surface = (view.dimension() == crate::MapDimension::ThreeD)
            .then(|| {
                map.layers()
                    .iter_visible()
                    .find_map(|layer| layer.terrain_surface(view.crs()))
            })
            .flatten();
        for layer in map.layers().iter_visible() {
            layer.render_with_terrain(view, &mut canvas, surface.as_ref());
        }

        let needs_animation = canvas.draw_screen_sets();
        if needs_animation {
            map.redraw();
        }

        canvas.finish_render();
        drop(canvas);
        self.draw_horizon(view, renderer_targets, texture_view, encoder);
    }

    /// Returns options of the horizon effect used by the renderer.
    pub fn horizon_options(&self) -> &Option<HorizonOptions> {
        &self.horizon_options
    }

    /// Updates the options of the horizon effect.
    ///
    /// If `None` is given, the effect will not be used.
    pub fn set_horizon_options(&mut self, options: Option<HorizonOptions>) {
        self.horizon_options = options;
        if let Some(targets) = &mut self.renderer_targets {
            targets.horizon_effect = options.map(|op| {
                HorizonPipeline::create(
                    &self.device,
                    targets.render_target.format(),
                    &targets.pipelines.map_view_bind_group_layout,
                    op,
                )
            });
        }
        self.recreate_space_effect();
    }

    fn recreate_space_effect(&mut self) {
        let Some(mut targets) = self.renderer_targets.take() else {
            return;
        };
        targets.space_effect =
            self.create_space_effect(targets.render_target.format(), &targets.pipelines);
        self.renderer_targets = Some(targets);
    }

    fn draw_horizon(
        &self,
        view: &MapView,
        renderer_targets: &RendererTargets,
        texture_view: &TextureView,
        encoder: &mut wgpu::CommandEncoder,
    ) {
        let Some(pipeline) = &renderer_targets.horizon_effect else {
            return;
        };

        if let Some(space) = &renderer_targets.space_effect {
            let mut render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Atmosphere Render Pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: texture_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            renderer_targets.pipelines.set_bindings(&mut render_pass);
            space.render_haze(view, &mut render_pass);
        }

        {
            let mut render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Horizon Render Pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: texture_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                    view: &renderer_targets.stencil_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: StoreOp::Discard,
                    }),
                    stencil_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0),
                        store: StoreOp::Discard,
                    }),
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });

            renderer_targets.pipelines.set_bindings(&mut render_pass);
            pipeline.render(view, &self.queue, &mut render_pass, 0);
        }
    }

    /// Returns the size of the rendering area.
    pub fn size(&self) -> Size {
        let size = match &self.renderer_targets {
            Some(set) => set.render_target.size(),
            None => Size::default(),
        };

        Size::new(size.width() as f64, size.height() as f64)
    }

    /// Deallocates all unneeded textures.
    ///
    /// A texture is considered unneeded if there are no rereferences left to the underlying image.
    pub fn trim_textures(&self) {
        let mut textures = self.textures.lock();
        let before = textures.len();
        textures.retain(|_, entry| {
            entry.images.retain(|image| image.strong_count() > 0);
            !entry.images.is_empty()
        });
        let remaining = textures.len();
        drop(textures);
        self.image_hashes
            .lock()
            .retain(|_, (image, _)| image.strong_count() > 0);
        let removed = before.saturating_sub(remaining);
        if removed > 0 {
            log::trace!(
                "GPU texture cache trimmed removed={} remaining={}",
                removed,
                remaining
            );
        }
    }

    #[allow(missing_docs)]
    pub fn stats(&self) -> WgpuRendererStats {
        let textures = self.textures.lock();
        let render_target_bytes = self
            .renderer_targets
            .as_ref()
            .map(|targets| {
                let size = targets.render_target.size();
                let pixels = size.width() as u64 * size.height() as u64;
                let target_bytes = if matches!(&targets.render_target, RenderTarget::Texture(..)) {
                    pixels * 4
                } else {
                    0
                };
                let stencil_bytes = pixels * 4;
                let multisample_bytes = if self.antialiasing { pixels * 32 } else { 0 };
                target_bytes + stencil_bytes + multisample_bytes
            })
            .unwrap_or_default();
        let gpu_image_bytes = LIVE_GPU_IMAGE_BYTES.load(AtomicOrdering::Relaxed);
        let (map_gpu_render_ms, map_gpu_sample_count) = self.gpu_timing();
        WgpuRendererStats {
            texture_entries: textures.len(),
            live_texture_entries: textures
                .values()
                .filter(|entry| entry.images.iter().any(|image| image.strong_count() > 0))
                .count(),
            render_target_bytes,
            gpu_image_bytes,
            packed_bundles: LIVE_PACKED_BUNDLES.load(AtomicOrdering::Relaxed),
            packed_buffer_bytes: LIVE_PACKED_BUFFER_BYTES.load(AtomicOrdering::Relaxed),
            map_gpu_render_ms,
            map_gpu_sample_count,
        }
    }

    #[allow(missing_docs)]
    pub fn gpu_timing(&self) -> (Option<f64>, u64) {
        self.gpu_timing
            .as_ref()
            .map(|timing| {
                let timing = timing.lock();
                (
                    *timing.last_render_ms.lock(),
                    timing.sample_count.load(AtomicOrdering::Relaxed),
                )
            })
            .unwrap_or_default()
    }

    #[allow(missing_docs)]
    pub fn render_workload(&self) -> (f64, usize, usize, usize) {
        (
            f64::from_bits(self.last_render_cpu_ms.load(AtomicOrdering::Relaxed)),
            self.frame_draw_batch_count.load(AtomicOrdering::Relaxed),
            self.frame_bundle_count.load(AtomicOrdering::Relaxed),
            self.frame_resolve_count.load(AtomicOrdering::Relaxed),
        )
    }

    fn get_or_create_image_texture(&self, image: &Arc<DecodedImage>) -> Arc<WgpuTexture> {
        let image_ptr = Arc::as_ptr(image) as usize;
        let image_weak = Arc::downgrade(image);
        let cached_hash = {
            self.image_hashes
                .lock()
                .get(&image_ptr)
                .filter(|(known_image, _)| Weak::ptr_eq(known_image, &image_weak))
                .map(|(_, hash)| *hash)
        };
        let hash = cached_hash.unwrap_or_else(|| {
            let mut hasher = ahash::AHasher::default();
            image.hash(&mut hasher);
            let hash = hasher.finish();
            self.image_hashes
                .lock()
                .insert(image_ptr, (image_weak.clone(), hash));
            hash
        });

        let mut textures = self.textures.lock();
        if let Some(entry) = textures.get_mut(&hash) {
            if !entry
                .images
                .iter()
                .any(|existing| Weak::ptr_eq(existing, &Arc::downgrade(image)))
            {
                entry.images.push(Arc::downgrade(image));
            }
            return entry.texture.clone();
        }

        let bind_group = self
            .renderer_targets
            .as_ref()
            .expect("trying to use pipelines of uninitialized renderer")
            .pipelines
            .create_image_texture(&self.device, &self.queue, image);
        let texture = Arc::new(WgpuTexture::new(bind_group, image.byte_size() as u64));

        textures.insert(
            hash,
            TextureCacheEntry {
                images: vec![Arc::downgrade(image)],
                texture: texture.clone(),
            },
        );

        texture
    }
}

struct WgpuCanvas<'a> {
    renderer: &'a WgpuRenderer,
    renderer_targets: &'a RendererTargets,
    view: &'a TextureView,
    map_view: MapView,
    encoder: &'a mut wgpu::CommandEncoder,
    instance_buffers: &'a mut InstanceBufferPool,
    display_instances: Vec<DisplayInstance>,
    screen_instances: Vec<DisplayInstance>,
    screen_sets: Vec<(Arc<Mutex<WgpuScreenSet>>, f32, Vector2<f32>)>,
    display_buffer_index: usize,
    multisample_dirty: bool,
}

impl<'a> WgpuCanvas<'a> {
    fn new(
        renderer: &'a WgpuRenderer,
        renderer_targets: &'a RendererTargets,
        view: &'a TextureView,
        map_view: MapView,
        encoder: &'a mut wgpu::CommandEncoder,
        instance_buffers: &'a mut InstanceBufferPool,
    ) -> Option<Self> {
        let rotation_mtx = Rotation3::new(Vector3::new(
            map_view.rotation_x(),
            0.0,
            -map_view.rotation_z(),
        ))
        .to_homogeneous();
        let globe = Globe::for_view(&map_view);
        let [globe_center, globe_eye] = globe.uniform();
        renderer.queue.write_buffer(
            renderer_targets.pipelines.map_view_buffer(),
            0,
            bytemuck::cast_slice(&[ViewUniform {
                view_proj: map_view.map_to_scene_mtx()?,
                view_rotation: rotation_mtx.cast::<f32>().data.0,
                inv_screen_size: [
                    1.0 / renderer.size().width() as f32,
                    1.0 / renderer.size().height() as f32,
                ],
                resolution: map_view.resolution() as f32,
                globe_blend: globe.blend() as f32,
                globe_proj: map_view
                    .globe_to_scene_transform(&globe)?
                    .cast::<f32>()
                    .data
                    .0,
                globe_center,
                globe_eye,
            }]),
        );

        let display_instances = std::mem::take(&mut instance_buffers.display_instances);
        let screen_instances = std::mem::take(&mut instance_buffers.screen_instances);

        Some(Self {
            renderer,
            renderer_targets,
            view,
            map_view,
            encoder,
            instance_buffers,
            display_instances,
            screen_instances,
            screen_sets: vec![],
            display_buffer_index: 0,
            multisample_dirty: renderer.antialiasing,
        })
    }

    fn resolve_multisample_if_needed(&mut self, store: StoreOp) {
        if !self.multisample_dirty {
            return;
        }

        let Some(multisampling_view) = &self.renderer_targets.multisampling_view else {
            return;
        };
        resolve_multisampled_view(self.encoder, multisampling_view, self.view, store);
        self.multisample_dirty = false;
        self.renderer
            .frame_resolve_count
            .fetch_add(1, AtomicOrdering::Relaxed);
    }

    fn finish_render(&mut self) {
        self.resolve_multisample_if_needed(StoreOp::Store);
        self.display_instances.clear();
        self.screen_instances.clear();
        self.instance_buffers.display_instances = std::mem::take(&mut self.display_instances);
        self.instance_buffers.screen_instances = std::mem::take(&mut self.screen_instances);
    }
}

fn resolve_multisampled_view(
    encoder: &mut wgpu::CommandEncoder,
    multisampling_view: &TextureView,
    view: &TextureView,
    store: StoreOp,
) {
    let _ = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("Map multisample resolve"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: multisampling_view,
            depth_slice: None,
            resolve_target: Some(view),
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Load,
                store,
            },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
}

impl Canvas for WgpuCanvas<'_> {
    fn size(&self) -> Size {
        self.renderer.size()
    }

    fn pack_bundle(&self, bundle: &RenderBundle) -> Box<dyn PackedBundle> {
        Box::new(WgpuPackedBundle::new(
            bundle,
            self.renderer,
            self.renderer_targets,
        ))
    }

    fn draw_bundles(&mut self, bundles: &[super::BundleToDraw], options: RenderOptions) {
        self.draw_bundle_source(&BundleSlice::new(bundles), options);
    }

    fn draw_bundle_source(&mut self, source: &dyn BundleSource, options: RenderOptions) {
        if source.len() == 0 {
            log::trace!("Requested drawing of 0 bundles");
            return;
        }
        self.renderer
            .frame_bundle_count
            .fetch_add(source.len(), AtomicOrdering::Relaxed);
        self.renderer
            .frame_draw_batch_count
            .fetch_add(1, AtomicOrdering::Relaxed);

        let options = RenderOptions {
            antialias: options.antialias && self.renderer.antialiasing,
        };
        if options.antialias {
            self.multisample_dirty = true;
        } else {
            self.resolve_multisample_if_needed(StoreOp::Store);
        }
        {
            let (view, depth_view) = if options.antialias {
                (
                    self.renderer_targets
                        .multisampling_view
                        .as_ref()
                        .expect("multisampling target missing while antialiasing is enabled"),
                    self.renderer_targets
                        .stencil_view_multisample
                        .as_ref()
                        .expect("multisample depth target missing while antialiasing is enabled"),
                )
            } else {
                (self.view, &self.renderer_targets.stencil_view)
            };

            let mut render_pass = self.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Render Pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                    view: depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: StoreOp::Discard,
                    }),
                    stencil_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0),
                        store: StoreOp::Discard,
                    }),
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });

            self.display_instances.clear();
            source.visit(&mut |_, opacity, offset| {
                self.display_instances.push(DisplayInstance {
                    opacity,
                    offset: [offset.dx(), offset.dy(), 0.0],
                });
            });

            let display_buffer_index = self.display_buffer_index;
            self.display_buffer_index += 1;
            let display_buffer = self.instance_buffers.write_display(
                display_buffer_index,
                &self.renderer.device,
                &self.renderer.queue,
                bytemuck::cast_slice(&self.display_instances),
            );
            render_pass.set_vertex_buffer(1, display_buffer.slice(..));

            let renderer_targets = self.renderer_targets;
            let screen_sets = &mut self.screen_sets;
            let mut index = 0_u32;
            source.visit(&mut |bundle, opacity, offset| {
                if let Some(cast) = bundle.as_any().downcast_ref::<WgpuPackedBundle>() {
                    renderer_targets
                        .pipelines
                        .render(&mut render_pass, cast, options, index);

                    for screen_set in &cast.screen_sets {
                        screen_sets.push((screen_set.clone(), opacity, offset));
                    }
                }
                index += 1;
            });
        }
    }

    fn draw_screen_sets(&mut self) -> bool {
        if self.screen_sets.is_empty() {
            return false;
        }

        let view = &self.map_view;
        let globe = Globe::for_view(view);
        let transform = if globe.active() {
            view.globe_to_scene_transform(&globe)
        } else {
            view.map_to_scene_transform()
        };
        let Some(transform) = transform else {
            // current view cannot be rendered to screen
            return false;
        };
        let size = view.size();

        let screen_sets = std::mem::take(&mut self.screen_sets);
        let mut sets: Vec<_> = screen_sets
            .iter()
            .enumerate()
            .filter_map(|(order, (set, _, offset))| {
                let Some(locked) = set.try_lock() else {
                    // TODO: this means that the same tile is reused. We just wait for it to
                    // disappear from the map. This would result in some visual bugs, but not so
                    // critical as to be blocked by it ATM.
                    return None;
                };

                if let (Some(filter), Some(group)) = (&view.screen_group, &locked.group)
                    && filter != group
                {
                    return None;
                }
                let offset = locked.segment_offset(view, *offset)?;
                let mut anchor = [
                    locked.anchor_point[0] as f64 + offset.dx() as f64,
                    locked.anchor_point[1] as f64 + offset.dy() as f64,
                    locked.anchor_point[2] as f64,
                ];
                if globe.active() {
                    if globe.horizon(anchor[0], anchor[1]) < 0.0 {
                        return None;
                    }
                    anchor = globe.project(anchor[0], anchor[1], anchor[2]);
                }
                let projected_anchor =
                    transform * Point4::new(anchor[0], anchor[1], anchor[2], 1.0);
                let normalaized = projected_anchor / projected_anchor.w.abs();

                Some((locked, normalaized, offset, order))
            })
            .collect();
        sets.sort_by(|a, b| {
            let displayed_cmp = match (a.0.state.is_displayed(), b.0.state.is_displayed()) {
                (true, false) => Ordering::Less,
                (false, true) => Ordering::Greater,
                _ => Ordering::Equal,
            };

            displayed_cmp
                .then(
                    a.1.z
                        .partial_cmp(&b.1.z)
                        .unwrap_or(std::cmp::Ordering::Equal),
                )
                .then(a.3.cmp(&b.3))
        });

        let now = web_time::Instant::now();
        let mut displayed: Vec<Rect<f32>> = vec![];
        let mut overlap_grid = HashMap::<(i32, i32), Vec<usize>>::default();
        let mut large_overlaps = Vec::new();
        let mut overlap_marks = Vec::new();
        let mut overlap_generation = 0_u32;
        let mut filtered_sets: Vec<_> = sets
            .into_iter()
            .filter_map(|(mut set, anchor, offset, order)| {
                if anchor.w <= 0.0 {
                    // The point is in imaginary plane
                    return None;
                }

                let dx = anchor.x * size.width() / 2.0;
                let dy = anchor.y * size.height() / 2.0;

                let set_bbox = set.bbox.shift(dx as f32, dy as f32);

                if set.hide_on_overlay
                    && screen_set_overlaps(
                        set_bbox,
                        &displayed,
                        &overlap_grid,
                        &large_overlaps,
                        &mut overlap_marks,
                        &mut overlap_generation,
                    )
                {
                    // Hiding the set
                    match set.state {
                        RenderSetState::Hidden => None,
                        RenderSetState::FadingIn { start_time } => {
                            let fade_out_start_time =
                                now + (now - start_time) - set.animation_duration;
                            set.state = RenderSetState::FadingOut {
                                start_time: fade_out_start_time,
                            };

                            Some((set, offset, anchor.z, order))
                        }
                        RenderSetState::Displayed => {
                            set.state = RenderSetState::FadingOut {
                                start_time: web_time::Instant::now(),
                            };
                            Some((set, offset, anchor.z, order))
                        }
                        RenderSetState::FadingOut { .. } => Some((set, offset, anchor.z, order)),
                    }
                } else {
                    // Showing the set
                    let index = displayed.len();
                    displayed.push(set_bbox);
                    overlap_marks.push(0);
                    add_screen_set_to_grid(set_bbox, index, &mut overlap_grid, &mut large_overlaps);

                    match set.state {
                        RenderSetState::Hidden => {
                            set.state = RenderSetState::FadingIn {
                                start_time: web_time::Instant::now(),
                            };
                        }
                        RenderSetState::FadingOut { start_time } => {
                            let fade_in_start_time =
                                now + (now - start_time) - set.animation_duration;
                            set.state = RenderSetState::FadingIn {
                                start_time: fade_in_start_time,
                            };
                        }
                        _ => {}
                    }

                    Some((set, offset, anchor.z, order))
                }
            })
            .collect();
        filtered_sets.sort_by(|a, b| {
            a.2.partial_cmp(&b.2)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.3.cmp(&b.3))
        });

        if filtered_sets.is_empty() {
            return false;
        }
        self.renderer
            .frame_draw_batch_count
            .fetch_add(1, AtomicOrdering::Relaxed);

        let mut is_animating = false;
        {
            if self.renderer.antialiasing {
                self.multisample_dirty = true;
            }
            let (view, depth_view) = if self.renderer.antialiasing {
                (
                    self.renderer_targets
                        .multisampling_view
                        .as_ref()
                        .expect("multisampling target missing while antialiasing is enabled"),
                    self.renderer_targets
                        .stencil_view_multisample
                        .as_ref()
                        .expect("multisample depth target missing while antialiasing is enabled"),
                )
            } else {
                (self.view, &self.renderer_targets.stencil_view)
            };

            let mut render_pass = self.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Render Pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                    view: depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: StoreOp::Discard,
                    }),
                    stencil_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0),
                        store: StoreOp::Discard,
                    }),
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });

            self.screen_instances.clear();
            self.screen_instances
                .extend(filtered_sets.iter_mut().map(|(set, offset, _, _)| {
                    let opacity = match set.state {
                        RenderSetState::Hidden => 0.0,
                        RenderSetState::FadingIn { start_time } => {
                            is_animating = true;

                            let mut opacity = if set.animation_duration.is_zero() {
                                1.0
                            } else {
                                (now - start_time).as_millis() as f32
                                    / set.animation_duration.as_millis() as f32
                            };

                            if opacity >= 1.0 {
                                set.state = RenderSetState::Displayed;
                                opacity = 1.0;
                            }

                            opacity
                        }
                        RenderSetState::Displayed => 1.0,
                        RenderSetState::FadingOut { start_time } => {
                            is_animating = true;

                            let mut opacity = if set.animation_duration.is_zero() {
                                0.0
                            } else {
                                1.0 - ((now - start_time).as_millis() as f32
                                    / set.animation_duration.as_millis() as f32)
                            };

                            if opacity <= 0.0 {
                                set.state = RenderSetState::Hidden;
                                opacity = 0.0;
                            }

                            opacity
                        }
                    };

                    let anchor = [
                        set.anchor_point[0] + offset.dx(),
                        set.anchor_point[1] + offset.dy(),
                        set.anchor_point[2],
                    ];

                    DisplayInstance {
                        opacity,
                        offset: anchor,
                    }
                }));

            let display_buffer = self.instance_buffers.write_screen(
                &self.renderer.device,
                &self.renderer.queue,
                bytemuck::cast_slice(&self.screen_instances),
            );

            render_pass.set_vertex_buffer(1, display_buffer.slice(..));

            for (index, set) in filtered_sets.iter().enumerate().rev() {
                self.renderer_targets.pipelines.render_screen_set(
                    &set.0.data,
                    &mut render_pass,
                    self.renderer.antialiasing,
                    index as u32,
                );
            }
        }

        is_animating
    }
}

fn screen_set_overlaps(
    bbox: Rect<f32>,
    displayed: &[Rect<f32>],
    grid: &HashMap<(i32, i32), Vec<usize>>,
    large: &[usize],
    marks: &mut Vec<u32>,
    generation: &mut u32,
) -> bool {
    if large.iter().any(|index| displayed[*index].intersects(bbox)) {
        return true;
    }

    let Some((min_x, min_y, max_x, max_y)) = screen_set_grid_bounds(bbox) else {
        return displayed.iter().any(|previous| previous.intersects(bbox));
    };
    if screen_set_grid_too_large(min_x, min_y, max_x, max_y) {
        return displayed.iter().any(|previous| previous.intersects(bbox));
    }

    *generation = generation.wrapping_add(1);
    if *generation == 0 {
        marks.fill(0);
        *generation = 1;
    }
    for y in min_y..=max_y {
        for x in min_x..=max_x {
            if let Some(indices) = grid.get(&(x, y)) {
                for index in indices {
                    if marks[*index] != *generation {
                        marks[*index] = *generation;
                        if displayed[*index].intersects(bbox) {
                            return true;
                        }
                    }
                }
            }
        }
    }
    false
}

fn add_screen_set_to_grid(
    bbox: Rect<f32>,
    index: usize,
    grid: &mut HashMap<(i32, i32), Vec<usize>>,
    large: &mut Vec<usize>,
) {
    let Some((min_x, min_y, max_x, max_y)) = screen_set_grid_bounds(bbox) else {
        large.push(index);
        return;
    };
    if screen_set_grid_too_large(min_x, min_y, max_x, max_y) {
        large.push(index);
        return;
    }
    for y in min_y..=max_y {
        for x in min_x..=max_x {
            grid.entry((x, y)).or_default().push(index);
        }
    }
}

fn screen_set_grid_bounds(bbox: Rect<f32>) -> Option<(i32, i32, i32, i32)> {
    let bounds = [bbox.x_min(), bbox.y_min(), bbox.x_max(), bbox.y_max()];
    if bounds.iter().any(|bound| !bound.is_finite()) {
        return None;
    }
    let cell = |value: f32| (value / 64.0).floor() as i32;
    Some((
        cell(bbox.x_min()),
        cell(bbox.y_min()),
        cell(bbox.x_max()),
        cell(bbox.y_max()),
    ))
}

fn screen_set_grid_too_large(min_x: i32, min_y: i32, max_x: i32, max_y: i32) -> bool {
    let columns = i64::from(max_x) - i64::from(min_x) + 1;
    let rows = i64::from(max_y) - i64::from(min_y) + 1;
    columns > 64 || rows > 64 || columns.saturating_mul(rows) > 64
}

struct WgpuPackedBundle {
    clip_area_buffers: Option<WgpuVertexBuffers>,
    map_ref_buffers: WgpuVertexBuffers,
    dot_buffers: Option<WgpuDotBuffers>,
    image_buffers: Vec<WgpuImage>,

    screen_sets: Vec<Arc<Mutex<WgpuScreenSet>>>,
    resource_bytes: u64,
    image_bytes: u64,
}

struct WgpuScreenSet {
    state: RenderSetState,
    animation_duration: Duration,
    anchor_point: [f32; 3],
    group: Option<Arc<str>>,
    segment: Option<crate::render::render_bundle::screen_set::SegmentPlacement>,
    bbox: Rect<f32>,
    hide_on_overlay: bool,
    data: WgpuScreenSetData,
}

impl WgpuScreenSet {
    fn segment_offset(&self, view: &MapView, offset: Vector2<f32>) -> Option<Vector2<f32>> {
        let Some(segment) = self.segment else {
            return Some(offset);
        };
        let [a, b] = segment.endpoints.map(|[x, y]| {
            view.map_to_screen(Point2::new(x + offset.dx() as f64, y + offset.dy() as f64))
        });
        let (a, b) = (a?, b?);
        if (a.x() - b.x()).abs() < 2.0 * segment.clearance[0] as f64
            && (a.y() - b.y()).abs() < 2.0 * segment.clearance[1] as f64
        {
            return None;
        }
        let x = (a.x() + b.x()) * 0.5;
        let y = (a.y() + b.y()) * 0.5;
        let half_w = self.bbox.width() as f64 * 0.5;
        let half_h = self.bbox.height() as f64 * 0.5;
        let gap_x = half_w + segment.clearance[0] as f64;
        let gap_y = half_h + segment.clearance[1] as f64;
        // Keep the original segment anchor unless a symbol would be obscured.
        if (a.x() - x).abs() >= gap_x || (a.y() - y).abs() >= gap_y {
            return Some(offset);
        }
        let candidates = [
            Point2::new(x, a.y().max(b.y()) + gap_y),
            Point2::new(x, a.y().min(b.y()) - gap_y),
            Point2::new(a.x().max(b.x()) + gap_x, y),
            Point2::new(a.x().min(b.x()) - gap_x, y),
        ];
        let distance = |p: &Point2| (p.x() - x).hypot(p.y() - y);
        let center = candidates
            .into_iter()
            .filter(|p| {
                p.x() >= half_w
                    && p.x() + half_w <= view.size().width()
                    && p.y() >= half_h
                    && p.y() + half_h <= view.size().height()
            })
            .min_by(|p, q| distance(p).total_cmp(&distance(q)))?;
        let point = view.screen_to_map(center)?;
        Some(Vector2::new(
            (point.x() - self.anchor_point[0] as f64) as f32,
            (point.y() - self.anchor_point[1] as f64) as f32,
        ))
    }
}

enum WgpuScreenSetData {
    Vertex(WgpuVertexBuffers),
    Image(WgpuImage),
}

struct WgpuVertexBuffers {
    vertex: Buffer,
    index: Buffer,
    index_count: u32,
}

struct WgpuDotBuffers {
    buffer: Buffer,
    point_count: u32,
}

impl WgpuPackedBundle {
    fn new(
        bundle: &RenderBundle,
        renderer: &WgpuRenderer,
        renderer_targets: &RendererTargets,
    ) -> Self {
        let RenderBundle {
            world_set,
            screen_sets: bundle_screen_sets,
        } = bundle;
        let WorldRenderSet {
            poly_tessellation,
            points,
            images,
            meshes,
            clip_area,
            image_store,
            ..
        } = world_set;

        let clip_area_buffers = clip_area
            .as_ref()
            .map(|v| Self::write_poly_buffers(v, renderer));

        let poly_buffers = Self::write_poly_buffers(poly_tessellation, renderer);

        let dot_buffers = if points.is_empty() {
            None
        } else {
            let point_instance_buffer =
                renderer
                    .device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: None,
                        usage: wgpu::BufferUsages::VERTEX,
                        contents: bytemuck::cast_slice(points),
                    });
            let count = points.len();
            Some(WgpuDotBuffers {
                buffer: point_instance_buffer,
                point_count: count as u32,
            })
        };

        let textures: Vec<_> = image_store
            .iter()
            .map(|decoded_image| renderer.get_or_create_image_texture(decoded_image))
            .collect();

        let mut image_buffers = vec![];
        for image_info in images {
            let image = renderer_targets.pipelines.image_pipeline().create_image(
                &renderer.device,
                textures
                    .get(image_info.store_index)
                    .expect("texture at index must exist")
                    .clone(),
                &image_info.vertices,
            );
            image_buffers.push(image);
        }

        for mesh in meshes {
            let image = renderer_targets.pipelines.image_pipeline().create_mesh(
                &renderer.device,
                textures
                    .get(mesh.store_index)
                    .expect("mesh texture must exist")
                    .clone(),
                &mesh.vertices,
                &mesh.indices,
                mesh.depth_test,
            );
            image_buffers.push(image);
        }

        let mut screen_sets = vec![];
        for bundle_screen_set in bundle_screen_sets {
            let data = match &bundle_screen_set.data {
                ScreenSetData::Vertices(buffers) => {
                    let index_buffer =
                        renderer
                            .device
                            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                                label: None,
                                contents: bytemuck::cast_slice(&buffers.indices),
                                usage: wgpu::BufferUsages::INDEX,
                            });

                    let vertex_buffer =
                        renderer
                            .device
                            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                                label: None,
                                usage: wgpu::BufferUsages::VERTEX,
                                contents: bytemuck::cast_slice(&buffers.vertices),
                            });

                    let buffers = WgpuVertexBuffers {
                        index: index_buffer,
                        vertex: vertex_buffer,
                        index_count: buffers.indices.len() as u32,
                    };

                    WgpuScreenSetData::Vertex(buffers)
                }
                ScreenSetData::Image { vertices, bitmap } => {
                    let bind_group = renderer.get_or_create_image_texture(bitmap);
                    let image = renderer_targets
                        .pipelines
                        .screen_set_image_pipeline()
                        .create_image(&renderer.device, bind_group, vertices);
                    WgpuScreenSetData::Image(image)
                }
            };

            screen_sets.push(Arc::new(Mutex::new(WgpuScreenSet {
                state: RenderSetState::Hidden,
                animation_duration: bundle_screen_set.animation_duration,
                anchor_point: bundle_screen_set.anchor_point,
                group: bundle_screen_set.group.clone(),
                segment: bundle_screen_set.segment,
                bbox: bundle_screen_set.bbox,
                hide_on_overlay: bundle_screen_set.hide_on_overlay,
                data,
            })));
        }

        let packed = Self {
            clip_area_buffers,
            map_ref_buffers: poly_buffers,
            image_buffers,
            dot_buffers,
            screen_sets,
            resource_bytes: 0,
            image_bytes: 0,
        };
        let resource_bytes = packed.resource_bytes();
        let image_bytes = packed.image_bytes();
        LIVE_PACKED_BUNDLES.fetch_add(1, AtomicOrdering::Relaxed);
        LIVE_PACKED_BUFFER_BYTES.fetch_add(resource_bytes, AtomicOrdering::Relaxed);
        let mut packed = packed;
        packed.resource_bytes = resource_bytes;
        packed.image_bytes = image_bytes;
        packed
    }

    fn resource_bytes(&self) -> u64 {
        let vertex_bytes = |buffers: &WgpuVertexBuffers| {
            buffers.vertex.size().saturating_add(buffers.index.size())
        };
        let mut bytes = vertex_bytes(&self.map_ref_buffers);
        if let Some(buffers) = &self.clip_area_buffers {
            bytes = bytes.saturating_add(vertex_bytes(buffers));
        }
        if let Some(buffers) = &self.dot_buffers {
            bytes = bytes.saturating_add(buffers.buffer.size());
        }
        bytes = bytes.saturating_add(
            self.image_buffers
                .iter()
                .map(|image| {
                    image.vertex_buffer.size()
                        + image.mesh.as_ref().map_or(0, |mesh| mesh.indices.size())
                })
                .sum::<u64>(),
        );
        for screen_set in &self.screen_sets {
            let screen_set = screen_set.lock();
            bytes = bytes.saturating_add(match &screen_set.data {
                WgpuScreenSetData::Vertex(buffers) => vertex_bytes(buffers),
                WgpuScreenSetData::Image(image) => image.vertex_buffer.size(),
            });
        }
        bytes
    }

    fn image_bytes(&self) -> u64 {
        let mut bytes = self
            .image_buffers
            .iter()
            .map(|image| image.texture.byte_size)
            .sum::<u64>();
        for screen_set in &self.screen_sets {
            let screen_set = screen_set.lock();
            if let WgpuScreenSetData::Image(image) = &screen_set.data {
                bytes = bytes.saturating_add(image.texture.byte_size);
            }
        }
        bytes
    }

    fn write_poly_buffers(
        tessellation: &VertexBuffers<PolyVertex, u32>,
        renderer: &WgpuRenderer,
    ) -> WgpuVertexBuffers {
        let index_bytes = bytemuck::cast_slice(&tessellation.indices);
        let bytes = bytemuck::cast_slice(&tessellation.vertices);

        let index = renderer
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: index_bytes,
                usage: wgpu::BufferUsages::INDEX,
            });

        let vertex = renderer
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                usage: wgpu::BufferUsages::VERTEX,
                contents: bytes,
            });

        WgpuVertexBuffers {
            index,
            vertex,
            index_count: tessellation.indices.len() as u32,
        }
    }
}

impl PackedBundle for WgpuPackedBundle {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn memory_size_bytes(&self) -> u64 {
        self.resource_bytes.saturating_add(self.image_bytes)
    }
}

impl Drop for WgpuPackedBundle {
    fn drop(&mut self) {
        LIVE_PACKED_BUNDLES.fetch_sub(1, AtomicOrdering::Relaxed);
        LIVE_PACKED_BUFFER_BYTES.fetch_sub(self.resource_bytes, AtomicOrdering::Relaxed);
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct ViewUniform {
    view_proj: [[f32; 4]; 4],
    view_rotation: [[f32; 4]; 4],
    inv_screen_size: [f32; 2],
    resolution: f32,
    globe_blend: f32,
    globe_proj: [[f32; 4]; 4],
    globe_center: [f32; 4],
    globe_eye: [f32; 4],
}

impl PointInstance {
    fn wgpu_desc() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: size_of::<PointInstance>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: (size_of::<[f32; 3]>()) as wgpu::BufferAddress,
                    shader_location: 1,
                    format: wgpu::VertexFormat::Uint8x4,
                },
            ],
        }
    }
}

impl PolyVertex {
    fn wgpu_desc() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: size_of::<PolyVertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: size_of::<[f32; 3]>() as wgpu::BufferAddress,
                    shader_location: 1,
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: (size_of::<[f32; 3]>() + size_of::<[f32; 4]>()) as wgpu::BufferAddress,
                    shader_location: 2,
                    format: wgpu::VertexFormat::Float32x2,
                },
                wgpu::VertexAttribute {
                    offset: (size_of::<[f32; 3]>() + size_of::<[f32; 4]>() + size_of::<[f32; 2]>())
                        as wgpu::BufferAddress,
                    shader_location: 3,
                    format: wgpu::VertexFormat::Float32,
                },
            ],
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct DisplayInstance {
    pub opacity: f32,
    pub offset: [f32; 3],
}

impl DisplayInstance {
    fn wgpu_desc() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: size_of::<DisplayInstance>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 10,
                    format: wgpu::VertexFormat::Float32,
                },
                wgpu::VertexAttribute {
                    offset: size_of::<f32>() as wgpu::BufferAddress,
                    shader_location: 11,
                    format: wgpu::VertexFormat::Float32x3,
                },
            ],
        }
    }
}
