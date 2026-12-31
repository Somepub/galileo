use wgpu::{BindGroupLayout, Device, Queue, RenderPass, RenderPipeline, TextureFormat};

use crate::globe::Globe;
use crate::render::wgpu::map_shader;
use crate::render::wgpu::pipelines::{default_pipeline_descriptor, default_targets};
use crate::{Color, MapView};

/// Stars and the atmosphere around the globe.
pub struct SpacePipeline {
    space: RenderPipeline,
    haze: RenderPipeline,
    binding: wgpu::BindGroup,
    uniform_buffer: wgpu::Buffer,
}

impl SpacePipeline {
    pub fn create(
        device: &Device,
        format: TextureFormat,
        map_view_layout: &BindGroupLayout,
        antialiasing: bool,
    ) -> Self {
        let shader = device.create_shader_module(map_shader!("./shaders/space.wgsl"));
        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Space uniform buffer"),
            size: size_of::<SpaceUniform>() as wgpu::BufferAddress,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Space bind group layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let binding = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Space bind group"),
            layout: &bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(map_view_layout), Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let targets = default_targets(format);
        let pipeline = |entry_point, antialiasing| {
            let mut descriptor =
                default_pipeline_descriptor(&layout, &shader, &targets, &[], antialiasing);
            if let Some(fragment) = &mut descriptor.fragment {
                fragment.entry_point = Some(entry_point);
            }
            descriptor.depth_stencil = None;
            device.create_render_pipeline(&descriptor)
        };

        Self {
            space: pipeline("fs_space", antialiasing),
            haze: pipeline("fs_haze", false),
            binding,
            uniform_buffer,
        }
    }

    /// Draws everything behind the map. The background color is used for the parts of the globe that are not loaded.
    pub fn render_space(
        &self,
        view: &MapView,
        background: Color,
        queue: &Queue,
        render_pass: &mut RenderPass<'_>,
    ) {
        let globe = Globe::for_view(view);
        if !globe.active() {
            return;
        }
        let [right, up, forward] = globe.camera_axes();
        queue.write_buffer(
            &self.uniform_buffer,
            0,
            bytemuck::bytes_of(&SpaceUniform {
                right,
                up,
                forward,
                ground: background.to_f32_array(),
            }),
        );
        self.draw(&self.space, render_pass);
    }

    /// Draws the haze over the edge of the globe. Must be called after [`Self::render_space`].
    pub fn render_haze(&self, view: &MapView, render_pass: &mut RenderPass<'_>) {
        if Globe::for_view(view).active() {
            self.draw(&self.haze, render_pass);
        }
    }

    fn draw(&self, pipeline: &RenderPipeline, render_pass: &mut RenderPass<'_>) {
        render_pass.set_pipeline(pipeline);
        render_pass.set_bind_group(1, &self.binding, &[]);
        render_pass.draw(0..3, 0..1);
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct SpaceUniform {
    right: [f32; 4],
    up: [f32; 4],
    forward: [f32; 4],
    ground: [f32; 4],
}
