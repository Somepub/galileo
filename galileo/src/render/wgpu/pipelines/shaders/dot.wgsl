// Vertex shader

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) color: vec4<u32>,
    @location(10) bundle_opacity: f32,
    @location(11) bundle_offset: vec3<f32>,
}

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(1) color: vec4<f32>,
    @location(2) horizon: f32,
};

@vertex
fn vs_main(
    model: VertexInput,
) -> VertexOutput {
    var out: VertexOutput;
    var color = vec4<f32>(model.color) / 255.0;
    color[3] = color[3] * model.bundle_opacity;
    out.color = color;
    let projected = project_map(model.position + model.bundle_offset, vec2<f32>(0.0));
    out.clip_position = projected.clip;
    out.horizon = projected.horizon;

    return out;
}

// Fragment shader

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    return vec4<f32>(in.color.rgb, in.color.a * horizon_alpha(in.horizon));
}
