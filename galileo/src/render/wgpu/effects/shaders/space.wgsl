struct SpaceUniform {
    // Camera axes relative to the map at the center of the view, in units of one half of the height of the screen.
    right: vec4<f32>,
    up: vec4<f32>,
    forward: vec4<f32>,
    // Color of the globe where the map is not loaded.
    ground: vec4<f32>,
}

@group(1) @binding(0)
var<uniform> space: SpaceUniform;

const STAR_CELLS: f32 = 34.0;
const STAR_PROBABILITY: f32 = 0.35;
const ATMOSPHERE_COLOR: vec3<f32> = vec3<f32>(0.62, 0.84, 1.0);

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) ray: vec3<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> VertexOutput {
    // One triangle that covers the whole screen.
    let position = vec2<f32>(f32(index & 1u) * 4.0 - 1.0, f32(index >> 1u) * 4.0 - 1.0);
    var out: VertexOutput;
    out.clip_position = vec4<f32>(position, 0.0, 1.0);
    out.ray = space.forward.xyz + space.right.xyz * position.x + space.up.xyz * position.y;
    return out;
}

fn hash(cell: vec3<f32>) -> vec4<f32> {
    var p = fract(vec4<f32>(cell.xyzx) * vec4<f32>(0.1031, 0.1030, 0.0973, 0.1099));
    p += dot(p, p.wzxy + 33.33);
    return fract((p.xxyz + p.yzzw) * p.zywx);
}

// Color of the stars in the given direction. They are fixed relative to the Earth, so they turn with the globe.
fn stars(ray: vec3<f32>) -> vec3<f32> {
    let lon = transform.globe_center.x / EARTH_RADIUS;
    let sin_lat = transform.globe_center.z;
    let cos_lat = transform.globe_center.w;
    let out_of_axis = cos_lat * ray.z - sin_lat * ray.y;
    let direction = vec3<f32>(
        cos(lon) * out_of_axis - sin(lon) * ray.x,
        sin(lon) * out_of_axis + cos(lon) * ray.x,
        cos_lat * ray.y + sin_lat * ray.z,
    );

    // Every side of a cube is split into cells with one star at most.
    let size = abs(direction);
    var side = 0.0;
    var plane = direction.yz;
    var depth = direction.x;
    if size.y > size.x && size.y >= size.z {
        side = 1.0;
        plane = direction.xz;
        depth = direction.y;
    } else if size.z > size.x {
        side = 2.0;
        plane = direction.xy;
        depth = direction.z;
    }
    if depth < 0.0 {
        side += 3.0;
    }
    let position = plane / abs(depth) * STAR_CELLS;
    let cell = floor(position);
    let random = hash(vec3<f32>(cell + 100.0, side * 17.0 + 1.0));
    if random.x > STAR_PROBABILITY {
        return vec3<f32>(0.0);
    }

    let on_side = (cell + 0.15 + 0.7 * random.yz) / STAR_CELLS * abs(depth);
    var star = vec3<f32>(depth, on_side);
    if size.y > size.x && size.y >= size.z {
        star = vec3<f32>(on_side.x, depth, on_side.y);
    } else if size.z > size.x {
        star = vec3<f32>(on_side, depth);
    }
    let sine = length(cross(normalize(direction), normalize(star)));
    let pixels = sine * length(ray) * 0.5 / transform.inv_screen_size.y;
    // Few stars are bright, and the bright ones are slightly larger.
    let brightness = pow(random.w, 5.0);
    let radius = 0.7 + 0.7 * brightness;
    let light = clamp(radius + 0.5 - pixels, 0.0, 1.0) * (0.25 + 0.75 * brightness);
    let tint = mix(vec3<f32>(1.0, 0.86, 0.72), vec3<f32>(0.78, 0.88, 1.0), random.x / STAR_PROBABILITY);
    return tint * light;
}

// Distance between the center of the globe and the line of sight in radii, and the change of it over one pixel. The
// distance is negative if the globe is behind the camera.
fn ray_distance(ray: vec3<f32>) -> vec2<f32> {
    let eye = transform.globe_eye.xyz;
    let direction = normalize(ray);
    let distance = length(cross(eye, direction));
    let pixel = max(fwidth(distance), 1e-6);
    return vec2<f32>(select(distance, -1.0, dot(eye, direction) > 0.0), pixel);
}

// The effects appear at the same scale at which the sky of the flat map fades out.
fn opacity() -> f32 {
    return clamp(transform.globe_blend / 0.15 - 2.0, 0.0, 1.0);
}

// Everything behind the map.
@fragment
fn fs_space(in: VertexOutput) -> @location(0) vec4<f32> {
    let edge = ray_distance(in.ray);
    let distance = edge.x;
    let pixel = edge.y;
    var color = stars(in.ray);
    if distance > 0.0 {
        let height = max(distance - 1.0, 0.0);
        let glow = 0.9 * exp(-height / 0.006) + 0.12 * exp(-height / 0.03);
        // The shape of a partially bent map differs from the one of the atmosphere.
        let atmosphere = glow * smoothstep(0.7, 1.0, transform.globe_blend);
        color = mix(color, ATMOSPHERE_COLOR, atmosphere);
        color = mix(space.ground.rgb, color, clamp((distance - 1.0) / pixel + 0.5, 0.0, 1.0));
    }
    return vec4<f32>(color, opacity());
}

// Haze over the edge of the globe.
@fragment
fn fs_haze(in: VertexOutput) -> @location(0) vec4<f32> {
    let edge = ray_distance(in.ray);
    let distance = edge.x;
    let pixel = edge.y;
    let inside = clamp((1.0 - distance) / pixel + 0.5, 0.0, 1.0);
    // Sine of the angle between the ray and the surface.
    let slope = sqrt(max(1.0 - distance * distance, 0.0));
    let haze = 0.7 * pow(1.0 - slope, 5.0) * inside * step(0.0, distance);
    return vec4<f32>(ATMOSPHERE_COLOR, haze * smoothstep(0.7, 1.0, transform.globe_blend));
}
