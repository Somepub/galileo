use std::sync::Arc;

use wgpu::util::DeviceExt;
use wgpu::{
    BindGroup, BindGroupLayout, Device, RenderPass, RenderPipeline, RenderPipelineDescriptor,
    TextureFormat,
};

use crate::render::RenderOptions;
use crate::render::render_bundle::world_set::ImageVertex;
use crate::render::wgpu::WgpuTexture;
use crate::render::wgpu::map_shader;
use crate::render::wgpu::pipelines::default_targets;
use crate::render::wgpu::{DisplayInstance, pipelines};

const INDICES: &[u16] = &[1, 0, 2, 1, 2, 3];

pub struct WgpuImage {
    pub texture: Arc<WgpuTexture>,
    pub vertex_buffer: wgpu::Buffer,
    pub mesh: Option<WgpuMeshIndices>,
}

pub struct WgpuMeshIndices {
    pub indices: wgpu::Buffer,
    count: u32,
    depth_test: bool,
}

pub struct ImagePipeline {
    wgpu_pipeline: RenderPipeline,
    index_buffer: wgpu::Buffer,
    pub wgpu_pipeline_antialias: RenderPipeline,
    mesh_pipeline: RenderPipeline,
    mesh_pipeline_antialias: RenderPipeline,
}

impl ImagePipeline {
    pub fn create(
        device: &Device,
        format: TextureFormat,
        map_view_layout: &BindGroupLayout,
        texture_bind_group_layout: &BindGroupLayout,
    ) -> Self {
        let shader = device.create_shader_module(map_shader!("./shaders/image.wgsl"));
        let buffers = [
            Some(ImageVertex::wgpu_desc()),
            Some(DisplayInstance::wgpu_desc()),
        ];

        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(map_view_layout), Some(texture_bind_group_layout)],
            immediate_size: 0,
        });

        let targets = default_targets(format);

        let mut desc = RenderPipelineDescriptor {
            ..pipelines::default_pipeline_descriptor(&layout, &shader, &targets, &buffers, false)
        };

        let wgpu_pipeline = device.create_render_pipeline(&desc);
        let mut mesh_desc = desc.clone();
        if let Some(depth) = &mut mesh_desc.depth_stencil {
            depth.depth_write_enabled = Some(true);
            depth.depth_compare = Some(wgpu::CompareFunction::LessEqual);
        }
        let mesh_pipeline = device.create_render_pipeline(&mesh_desc);
        mesh_desc.multisample.count = 4;
        let mesh_pipeline_antialias = device.create_render_pipeline(&mesh_desc);
        desc.multisample.count = 4;
        let wgpu_pipeline_antialias = device.create_render_pipeline(&desc);

        let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Image index buffer"),
            contents: bytemuck::cast_slice(INDICES),
            usage: wgpu::BufferUsages::INDEX,
        });

        Self {
            wgpu_pipeline,
            wgpu_pipeline_antialias,
            mesh_pipeline,
            mesh_pipeline_antialias,
            index_buffer,
        }
    }

    pub fn create_image(
        &self,
        device: &Device,
        texture: Arc<WgpuTexture>,
        vertices: &[ImageVertex; 4],
    ) -> WgpuImage {
        let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Image vertex buffer"),
            usage: wgpu::BufferUsages::VERTEX,
            contents: bytemuck::cast_slice(vertices),
        });

        WgpuImage {
            texture,
            vertex_buffer,
            mesh: None,
        }
    }

    pub fn create_mesh(
        &self,
        device: &Device,
        texture: Arc<WgpuTexture>,
        vertices: &[ImageVertex],
        indices: &[u32],
        depth_test: bool,
    ) -> WgpuImage {
        let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Textured mesh vertices"),
            usage: wgpu::BufferUsages::VERTEX,
            contents: bytemuck::cast_slice(vertices),
        });
        let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Textured mesh indices"),
            usage: wgpu::BufferUsages::INDEX,
            contents: bytemuck::cast_slice(indices),
        });
        WgpuImage {
            texture,
            vertex_buffer,
            mesh: Some(WgpuMeshIndices {
                indices: index_buffer,
                count: indices.len() as u32,
                depth_test,
            }),
        }
    }

    pub fn render<'a>(
        &'a self,
        buffers: &'a WgpuImage,
        render_pass: &mut RenderPass<'a>,
        render_options: RenderOptions,
        bundle_index: u32,
    ) {
        let depth_test = buffers.mesh.as_ref().is_some_and(|mesh| mesh.depth_test);
        let pipeline = match (depth_test, render_options.antialias) {
            (true, true) => &self.mesh_pipeline_antialias,
            (true, false) => &self.mesh_pipeline,
            (false, true) => &self.wgpu_pipeline_antialias,
            (false, false) => &self.wgpu_pipeline,
        };
        render_pass.set_pipeline(pipeline);

        let bind_group: &BindGroup = &buffers.texture.bind_group;
        render_pass.set_bind_group(1, bind_group, &[]);
        render_pass.set_vertex_buffer(0, buffers.vertex_buffer.slice(..));
        if let Some(mesh) = &buffers.mesh {
            render_pass.set_index_buffer(mesh.indices.slice(..), wgpu::IndexFormat::Uint32);
            render_pass.draw_indexed(0..mesh.count, 0, bundle_index..(bundle_index + 1));
        } else {
            render_pass.set_index_buffer(self.index_buffer.slice(..), wgpu::IndexFormat::Uint16);
            render_pass.draw_indexed(0..INDICES.len() as u32, 0, bundle_index..(bundle_index + 1));
        }
    }
}

impl ImageVertex {
    fn wgpu_desc() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<ImageVertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: std::mem::size_of::<[f32; 3]>() as wgpu::BufferAddress,
                    shader_location: 1,
                    format: wgpu::VertexFormat::Float32,
                },
                wgpu::VertexAttribute {
                    offset: (std::mem::size_of::<[f32; 3]>() + std::mem::size_of::<f32>())
                        as wgpu::BufferAddress,
                    shader_location: 2,
                    format: wgpu::VertexFormat::Float32x2,
                },
                wgpu::VertexAttribute {
                    offset: (std::mem::size_of::<[f32; 3]>()
                        + std::mem::size_of::<f32>()
                        + std::mem::size_of::<[f32; 2]>())
                        as wgpu::BufferAddress,
                    shader_location: 3,
                    format: wgpu::VertexFormat::Float32x2,
                },
            ],
        }
    }
}
