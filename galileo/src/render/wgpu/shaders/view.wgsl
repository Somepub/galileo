// Map view uniform and the projection shared by all map shaders. It is prepended to each of them.
// The projection must match `src/globe.rs`, which is used for picking and labels.

struct ViewUniform {
    view_proj: mat4x4<f32>,
    view_rotation: mat4x4<f32>,
    inv_screen_size: vec2<f32>,
    resolution: f32,
    // 0 for a flat map, 1 for a sphere.
    globe_blend: f32,
    // Transforms positions relative to the center of the view.
    globe_proj: mat4x4<f32>,
    // Map coordinates of the center of the view, sine and cosine of its latitude.
    globe_center: vec4<f32>,
    // Camera position relative to the center of the globe in radii, radius of the globe.
    globe_eye: vec4<f32>,
}

@group(0) @binding(0)
var<uniform> transform: ViewUniform;

const PI: f32 = 3.14159265358979;
const EARTH_RADIUS: f32 = 6378137.0;
const POLE_SNAP: f32 = PI - 1e-4;

struct MapPosition {
    clip: vec4<f32>,
    // Height above the horizon plane, negative on the far side of the globe.
    horizon: f32,
}

// Projects map coordinates. `offset` is added in the plane of the map after the projection.
fn project_map(position: vec3<f32>, offset: vec2<f32>) -> MapPosition {
    var out: MapPosition;
    if transform.globe_blend == 0.0 {
        out.clip = transform.view_proj * vec4<f32>(position.xy + offset, position.z, 1.0);
        out.horizon = 1.0;
        return out;
    }

    let flat_position = vec3<f32>(position.xy - transform.globe_center.xy, position.z);
    let lon = flat_position.x / EARTH_RADIUS;
    let y = position.y / EARTH_RADIUS;
    let sin_lon = sin(lon);
    let cos_lon = cos(lon);
    let stretch = 1.0 / cosh(clamp(y, -POLE_SNAP, POLE_SNAP));
    var sin_lat = tanh(clamp(y, -POLE_SNAP, POLE_SNAP));
    var cos_lat = stretch;
    if abs(y) >= POLE_SNAP {
        sin_lat = sign(y);
        cos_lat = 0.0;
    }
    let sin_center = transform.globe_center.z;
    let cos_center = transform.globe_center.w;
    let radius = transform.globe_eye.w;

    let normal = vec3<f32>(
        cos_lat * sin_lon,
        cos_center * sin_lat - sin_center * cos_lat * cos_lon,
        sin_center * sin_lat + cos_center * cos_lat * cos_lon,
    );
    let east = vec3<f32>(cos_lon, sin_center * sin_lon, -cos_center * sin_lon);
    let north = cross(normal, east);
    let height = position.z * stretch * radius / EARTH_RADIUS;
    let sphere = normal * (radius + height) - vec3<f32>(0.0, 0.0, radius)
        + east * offset.x + north * offset.y;

    let blend = transform.globe_blend;
    let world = 2.0 * PI * EARTH_RADIUS;
    let wrapped = vec3<f32>(
        flat_position.x - round(flat_position.x / world) * world + offset.x,
        flat_position.y + offset.y,
        flat_position.z,
    );
    let blended = mix(wrapped, sphere, blend);
    out.clip = transform.globe_proj * vec4<f32>(blended, 1.0);
    // A partially bent map is cut at the meridian opposite to the center. The cut is never in sight.
    let flat_horizon = 1.0 - max(-cos_lon - 0.9, 0.0) * 40.0;
    out.horizon = (dot(normal, transform.globe_eye.xyz) - 1.0) * blend
        + pow(1.0 - blend, 4.0) * flat_horizon;
    return out;
}

// Hides fragments on the far side of the globe with a smooth edge.
fn horizon_alpha(horizon: f32) -> f32 {
    return clamp(horizon / max(fwidth(horizon), 1e-6), 0.0, 1.0);
}
