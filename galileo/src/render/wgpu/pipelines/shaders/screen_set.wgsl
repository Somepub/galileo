// Vertex shader

struct ViewUniform {
    view_proj: mat4x4<f32>,
    view_rotation: mat4x4<f32>,
    inv_screen_size: vec2<f32>,
    resolution: f32,
}

@group(0) @binding(0)
var<uniform> transform: ViewUniform;

struct VertexInput {
    @location(0) position: vec2<f32>,
    @location(1) color: vec4<u32>,
    @location(2) segment: vec4<f32>,
    @location(3) segment_height: f32,
}

struct SetInput {
    @location(10) opacity: f32,
    @location(11) anchor: vec3<f32>,
}

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(1) color: vec4<f32>,
    @location(2) shaft: vec3<f32>,
};

@vertex
fn vs_main(
    vertex: VertexInput,
    screen_set: SetInput,
) -> VertexOutput {
    var out: VertexOutput;

    var color = vec4<f32>(vertex.color) / 255.0;
    color[3] = color[3] * screen_set.opacity;
    out.color = color;
    out.shaft = vec3<f32>(0.0);

    var point_position = transform.view_proj * vec4<f32>(screen_set.anchor, 1.0);
    var position_normalized = point_position / point_position[3];

    var local = vertex.position;
    if vertex.segment.z > 0.0 {
        let start = transform.view_proj * vec4<f32>(screen_set.anchor.xy - vertex.segment.xy, screen_set.anchor.z - vertex.segment_height, 1.0);
        let delta = (position_normalized.xy - start.xy / start.w) / (2.0 * transform.inv_screen_size);
        let clearance = vertex.segment.z;
        let available = length(delta) - 2.0 * clearance;
        let scale = vertex.segment.w;
        if available < 20.0 * abs(scale) || start.w <= 0.0 {
            out.clip_position = vec4<f32>(2.0, 2.0, 0.0, 1.0);
            return out;
        }
        if scale > 0.0 {
            let base = 13.0 * scale;
            let along = vertex.position.x * max(available - base, 0.0);
            local = vec2<f32>(-clearance - base - along, vertex.position.y * scale);
            out.shaft = vec3<f32>(along / scale, vertex.position.y, 1.0);
        }
        let axis = normalize(delta);
        local = axis * local.x + vec2<f32>(-axis.y, axis.x) * local.y;
    }
    var vertex_delta = vec4<f32>(local * transform.inv_screen_size * 2.0, 0.0, 0.0);

    out.clip_position = position_normalized + vertex_delta;

    return out;
}


// Fragment shader

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    if in.shaft.z > 0.0 {
        let phase = in.shaft.x % 22.0;
        if phase > 14.0 { discard; }
        if abs(in.shaft.y) > 1.5 || phase > 13.0 || (phase < 1.0 && in.shaft.x > 1.0) {
            return vec4<f32>(0.0, 0.0, 0.0, in.color.a);
        }
    }
    return in.color;
}
