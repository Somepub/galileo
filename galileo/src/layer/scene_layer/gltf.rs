use super::SceneModel;
use crate::{Color, error::GalileoError};
use gltf::{buffer::Source, mesh::Mode};
use nalgebra::{Matrix4, Point3};

/// Loads static triangle primitives from glTF or GLB into east, north, up coordinates.
/// External buffers are supplied by their glTF buffer index. Materials use their base color.
/// Textures, skinning and animation channels are not imported.
pub fn load_gltf(
    data: &[u8],
    buffers: &[&[u8]],
    units_per_meter: f64,
) -> Result<Vec<SceneModel>, GalileoError> {
    let invalid = |message: String| GalileoError::Configuration(message);
    if !units_per_meter.is_finite() || units_per_meter <= 0.0 {
        return Err(invalid("invalid model scale".into()));
    }
    let asset = gltf::Gltf::from_slice(data).map_err(|e| invalid(e.to_string()))?;
    let scene = asset
        .default_scene()
        .or_else(|| asset.scenes().next())
        .ok_or_else(|| invalid("glTF has no scene".into()))?;
    let mut models = Vec::new();
    for node in scene.nodes() {
        visit(
            node,
            Matrix4::identity(),
            &asset,
            buffers,
            units_per_meter,
            &mut models,
            0,
        )?;
    }
    if models.is_empty() {
        return Err(invalid("glTF has no triangle meshes".into()));
    }
    Ok(models)
}

fn visit(
    node: gltf::Node<'_>,
    parent: Matrix4<f32>,
    asset: &gltf::Gltf,
    buffers: &[&[u8]],
    scale: f64,
    models: &mut Vec<SceneModel>,
    depth: usize,
) -> Result<(), GalileoError> {
    if depth > 64 {
        return Err(GalileoError::Configuration(
            "glTF hierarchy too deep".into(),
        ));
    }
    let matrix = node.transform().matrix();
    let transform = parent * Matrix4::from_fn(|r, c| matrix[c][r]);
    if let Some(mesh) = node.mesh() {
        for primitive in mesh.primitives() {
            if primitive.mode() != Mode::Triangles {
                continue;
            }
            let reader = primitive.reader(|buffer| match buffer.source() {
                Source::Bin => asset.blob.as_deref(),
                Source::Uri(_) => buffers.get(buffer.index()).copied(),
            });
            let Some(positions) = reader.read_positions() else {
                return Err(GalileoError::Configuration(
                    "glTF position buffer unavailable".into(),
                ));
            };
            let vertices: Vec<_> = positions
                .map(|p| {
                    let p = transform.transform_point(&Point3::new(p[0], p[1], p[2]));
                    [
                        f64::from(p.x) * scale,
                        -f64::from(p.z) * scale,
                        f64::from(p.y) * scale,
                    ]
                })
                .collect();
            let indices = reader
                .read_indices()
                .map(|i| i.into_u32().collect())
                .unwrap_or_else(|| (0..vertices.len() as u32).collect());
            let color = primitive
                .material()
                .pbr_metallic_roughness()
                .base_color_factor()
                .map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8);
            models.push(SceneModel::new(
                vertices,
                indices,
                Color::rgba(color[0], color[1], color[2], color[3]),
            )?);
        }
    }
    for child in node.children() {
        visit(child, transform, asset, buffers, scale, models, depth + 1)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::load_gltf;

    #[test]
    fn loads_external_triangle_and_rejects_missing_buffers() {
        let json = br#"{
            "asset":{"version":"2.0"},
            "scene":0,"scenes":[{"nodes":[0]}],
            "nodes":[{"mesh":0,"translation":[1,2,3]}],
            "meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}],
            "buffers":[{"uri":"triangle.bin","byteLength":36}],
            "bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36}],
            "accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3",
                "min":[0,0,0],"max":[1,1,0]}]
        }"#;
        let positions: Vec<u8> = [0_f32, 0., 0., 1., 0., 0., 0., 1., 0.]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        assert_eq!(load_gltf(json, &[&positions], 1.0).unwrap().len(), 1);
        assert!(load_gltf(json, &[], 1.0).is_err());
        assert!(load_gltf(json, &[&positions], f64::NAN).is_err());
    }

    #[test]
    fn loads_a_binary_glb() {
        let json = br#"{"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],
            "nodes":[{"mesh":0}],"meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}],
            "buffers":[{"byteLength":36}],"bufferViews":[{"buffer":0,"byteLength":36}],
            "accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3",
                "min":[0,0,0],"max":[1,1,0]}]}"#;
        let mut json = json.to_vec();
        while json.len() % 4 != 0 {
            json.push(b' ');
        }
        let positions: Vec<u8> = [0_f32, 0., 0., 1., 0., 0., 0., 1., 0.]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let mut glb = Vec::new();
        for value in [
            0x46546c67_u32,
            2,
            (12 + 8 + json.len() + 8 + positions.len()) as u32,
            json.len() as u32,
            0x4e4f534a,
        ] {
            glb.extend(value.to_le_bytes());
        }
        glb.extend(json);
        glb.extend((positions.len() as u32).to_le_bytes());
        glb.extend(0x004e4942_u32.to_le_bytes());
        glb.extend(positions);
        assert_eq!(load_gltf(&glb, &[], 1.0).unwrap().len(), 1);
    }
}
