// Vertex shader

struct HorizonUniform {
    transform: mat4x4<f32>,
}

@group(1) @binding(0)
var<uniform> horizon: HorizonUniform;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) color: vec4<u32>,
}

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(1) color: vec4<f32>,
};

@vertex
fn vs_main(
    model: VertexInput,
) -> VertexOutput {
    var out: VertexOutput;
    var color = vec4<f32>(model.color) / 255.0;
    // There is no flat horizon around a globe.
    color.a = color.a * clamp(3.0 - transform.globe_blend / 0.15, 0.0, 1.0);
    out.color = color;

    let map_position = horizon.transform * vec4<f32>(model.position, 1.0);
    let vertex_position = transform.view_proj * map_position;

    out.clip_position = vertex_position;

    return out;
}


// Fragment shader

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    return in.color;
}

