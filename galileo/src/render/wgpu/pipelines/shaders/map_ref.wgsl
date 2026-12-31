// Vertex shader

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) color: vec4<f32>,
    @location(2) norm: vec2<f32>,
    @location(3) norm_limit: f32,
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
    var color = model.color;
    color[3] = model.color[3] * model.bundle_opacity;
    out.color = color;

    var norm_length = sqrt(model.norm[0] * model.norm[0] + model.norm[1] * model.norm[1]) * transform.resolution;

    var norm_limit = 1.0;
    if (norm_length > model.norm_limit) {
        norm_limit = model.norm_limit / norm_length;
    }

    let norm = model.norm * norm_limit * transform.resolution;
    let position = model.position + model.bundle_offset;
    let projected = project_map(position, norm);
    out.clip_position = projected.clip;
    out.horizon = projected.horizon;

    return out;
}


// Fragment shader

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    return vec4<f32>(in.color.rgb, in.color.a * horizon_alpha(in.horizon));
}
