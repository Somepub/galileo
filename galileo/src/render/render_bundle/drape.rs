use galileo_types::cartesian::Rect;
use std::borrow::Cow;
use std::collections::HashMap;

use super::RenderBundle;
use super::screen_set::ScreenSetData;
use super::world_set::{ImageInfo, ImageMeshInfo, ImageVertex, PolyVertex};
use crate::globe;
use crate::layer::scene_layer::TerrainSurface;

impl RenderBundle {
    /// Splits long edges so that the bundle follows the curvature of the globe.
    ///
    /// The shape of the bundle on a flat map does not change. Most of the bundles are small enough and are returned
    /// as they are.
    pub(crate) fn for_globe(&self) -> Cow<'_, Self> {
        if !cfg!(feature = "scene-3d") {
            return Cow::Borrowed(self);
        }
        let world = &self.world_set;
        let mesh = &world.poly_tessellation;
        let long_polygons = mesh.indices.as_chunks::<3>().0.iter().any(|triangle| {
            let [a, b, c] = triangle.map(|i| mesh.vertices[i as usize]);
            [(a, b), (b, c), (c, a)]
                .iter()
                .any(|(a, b)| edge_length(*a, *b) > globe::MAX_EDGE)
        });
        if !long_polygons && !world.images.iter().any(|image| image_steps(image) > 1) {
            return Cow::Borrowed(self);
        }

        let mut bundle = self.clone();
        let world = &mut bundle.world_set;
        subdivide(&mut world.poly_tessellation, globe::MAX_EDGE, |_| true);
        if let Some(clip) = &mut world.clip_area {
            subdivide(clip, globe::MAX_EDGE, |_| true);
        }
        let (images, large): (Vec<_>, Vec<_>) = std::mem::take(&mut world.images)
            .into_iter()
            .partition(|image| image_steps(image) <= 1);
        world.images = images;
        world.meshes.extend(large.iter().map(image_mesh));
        Cow::Owned(bundle)
    }

    pub(crate) fn terrain_bounds(&self) -> Option<Rect> {
        let world = &self.world_set;
        let positions = world
            .poly_tessellation
            .vertices
            .iter()
            .map(|v| v.position)
            .chain(world.points.iter().map(|v| v.position))
            .chain(
                world
                    .images
                    .iter()
                    .flat_map(|image| image.vertices.iter().map(|v| v.position)),
            )
            .chain(
                world
                    .meshes
                    .iter()
                    .flat_map(|mesh| mesh.vertices.iter().map(|v| v.position)),
            )
            .chain(self.screen_sets.iter().map(|set| set.anchor_point))
            .chain(self.screen_sets.iter().flat_map(|set| {
                let endpoints = set.segment.map(|segment| segment.endpoints);
                let arrow_start = match &set.data {
                    ScreenSetData::Vertices(mesh) => {
                        mesh.vertices.iter().find(|v| v.segment[2] > 0.0).map(|v| {
                            [
                                f64::from(set.anchor_point[0] - v.segment[0]),
                                f64::from(set.anchor_point[1] - v.segment[1]),
                            ]
                        })
                    }
                    ScreenSetData::Image { .. } => None,
                };
                endpoints
                    .into_iter()
                    .flatten()
                    .chain(arrow_start)
                    .map(|[x, y]| [x as f32, y as f32, 0.0])
            }));
        let mut bounds: Option<[f64; 4]> = None;
        for [x, y, _] in positions {
            let (x, y) = (f64::from(x), f64::from(y));
            if !x.is_finite() || !y.is_finite() {
                continue;
            }
            bounds = Some(match bounds {
                Some([min_x, min_y, max_x, max_y]) => {
                    [min_x.min(x), min_y.min(y), max_x.max(x), max_y.max(y)]
                }
                None => [x, y, x, y],
            });
        }
        bounds.map(|[a, b, c, d]| Rect::new(a, b, c, d))
    }

    /// Adds terrain elevation to a two-dimensional feature bundle.
    ///
    /// Long triangles are subdivided before sampling so lines and fills follow
    /// the terrain between their original vertices. Explicit 3D layers should
    /// keep their supplied elevations instead.
    pub fn drape_on_terrain(&mut self, surface: &TerrainSurface) {
        self.drape_on_terrain_at(surface, [0.0, 0.0]);
    }

    pub(crate) fn drape_on_terrain_at(&mut self, surface: &TerrainSurface, origin: [f64; 2]) {
        let world_bounds = |bounds: Rect| {
            Rect::new(
                bounds.x_min() + origin[0],
                bounds.y_min() + origin[1],
                bounds.x_max() + origin[0],
                bounds.y_max() + origin[1],
            )
        };
        if !self
            .terrain_bounds()
            .is_some_and(|bounds| surface.intersects_bounds(world_bounds(bounds)))
        {
            return;
        }
        let world = &mut self.world_set;
        subdivide(&mut world.poly_tessellation, surface.spacing, |bounds| {
            surface.intersects_bounds(world_bounds(bounds))
        });
        let mut hint = None;
        for vertex in &mut world.poly_tessellation.vertices {
            sample(surface, origin, &mut hint, &mut vertex.position);
        }
        for point in &mut world.points {
            sample(surface, origin, &mut hint, &mut point.position);
        }
        for image in &mut world.images {
            for vertex in &mut image.vertices {
                sample(surface, origin, &mut hint, &mut vertex.position);
            }
        }
        for mesh in &mut world.meshes {
            for vertex in &mut mesh.vertices {
                sample(surface, origin, &mut hint, &mut vertex.position);
            }
        }
        if let Some(clip) = &mut world.clip_area {
            for vertex in &mut clip.vertices {
                sample(surface, origin, &mut hint, &mut vertex.position);
            }
        }
        for set in &mut self.screen_sets {
            let anchor = set.anchor_point;
            sample(surface, origin, &mut hint, &mut set.anchor_point);
            if let ScreenSetData::Vertices(mesh) = &mut set.data {
                for vertex in &mut mesh.vertices {
                    if vertex.segment[2] > 0.0 {
                        let start = surface
                            .sample_with_hint(
                                origin[0] + f64::from(anchor[0] - vertex.segment[0]),
                                origin[1] + f64::from(anchor[1] - vertex.segment[1]),
                                &mut hint,
                            )
                            .unwrap_or(0.0);
                        vertex.segment_height = (set.anchor_point[2] - anchor[2]) - start;
                    }
                }
            }
        }
    }
}

fn sample(
    surface: &TerrainSurface,
    origin: [f64; 2],
    hint: &mut Option<usize>,
    position: &mut [f32; 3],
) {
    if let Some(height) = surface.sample_with_hint(
        origin[0] + f64::from(position[0]),
        origin[1] + f64::from(position[1]),
        hint,
    ) {
        position[2] += height;
    }
}

fn edge_length(a: PolyVertex, b: PolyVertex) -> f64 {
    let dx = f64::from(a.position[0]) - f64::from(b.position[0]);
    let dy = f64::from(a.position[1]) - f64::from(b.position[1]);
    dx.hypot(dy)
}

/// Number of parts to split each side of the image into.
fn image_steps(image: &ImageInfo) -> u32 {
    let vertices = &image.vertices;
    let length = [(0, 1), (0, 2), (1, 3), (2, 3)]
        .into_iter()
        .map(|(a, b)| {
            let [a, b] = [a, b].map(|i: usize| vertices[i].position.map(f64::from));
            (a[0] - b[0]).hypot(a[1] - b[1])
        })
        .fold(0.0, f64::max);
    ((length / globe::MAX_EDGE - 1e-3).ceil().clamp(1.0, 128.0)) as u32
}

fn image_mesh(image: &ImageInfo) -> ImageMeshInfo {
    let steps = image_steps(image);
    let [a, b, c, d] = image.vertices;
    let mix = |a: f32, b: f32, k: f64| (f64::from(a) + (f64::from(b) - f64::from(a)) * k) as f32;
    let mix_vertex = |a: ImageVertex, b: ImageVertex, k: f64| ImageVertex {
        position: std::array::from_fn(|i| mix(a.position[i], b.position[i], k)),
        opacity: mix(a.opacity, b.opacity, k),
        tex_coords: std::array::from_fn(|i| mix(a.tex_coords[i], b.tex_coords[i], k)),
        offset: std::array::from_fn(|i| mix(a.offset[i], b.offset[i], k)),
    };
    let mut vertices = Vec::with_capacity((steps as usize + 1).pow(2));
    for row in 0..=steps {
        let k = f64::from(row) / f64::from(steps);
        let (left, right) = (mix_vertex(a, b, k), mix_vertex(c, d, k));
        vertices.extend(
            (0..=steps).map(|col| mix_vertex(left, right, f64::from(col) / f64::from(steps))),
        );
    }
    let mut indices = Vec::with_capacity((steps as usize).pow(2) * 6);
    for row in 0..steps {
        for col in 0..steps {
            let first = row * (steps + 1) + col;
            let next = first + steps + 1;
            indices.extend([first, first + 1, next, first + 1, next + 1, next]);
        }
    }
    ImageMeshInfo {
        store_index: image.store_index,
        vertices,
        indices,
        depth_test: false,
    }
}

fn midpoint(a: PolyVertex, b: PolyVertex) -> PolyVertex {
    PolyVertex {
        position: std::array::from_fn(|i| (a.position[i] + b.position[i]) * 0.5),
        color: std::array::from_fn(|i| (a.color[i] + b.color[i]) * 0.5),
        normal: std::array::from_fn(|i| (a.normal[i] + b.normal[i]) * 0.5),
        norm_limit: (a.norm_limit * 0.5) + (b.norm_limit * 0.5),
    }
}

fn subdivide(
    mesh: &mut lyon::tessellation::VertexBuffers<PolyVertex, u32>,
    spacing: f64,
    intersects: impl Fn(Rect) -> bool,
) {
    if !spacing.is_finite() || spacing <= 0.0 || !mesh.indices.len().is_multiple_of(3) {
        return;
    }
    const MAX_NEW_VERTICES: usize = 65_536;
    let limit = mesh
        .vertices
        .len()
        .saturating_add(MAX_NEW_VERTICES)
        .min(u32::MAX as usize);
    let mut edges = HashMap::new();
    let mut pending = std::mem::take(&mut mesh.indices);
    let mut result = Vec::with_capacity(pending.len());
    while let Some(c) = pending.pop() {
        let (Some(b), Some(a)) = (pending.pop(), pending.pop()) else {
            break;
        };
        let pairs = [(a, b, c), (b, c, a), (c, a, b)];
        let Some((a, b, c)) = pairs.into_iter().max_by(|(a, b, _), (c, d, _)| {
            edge_length(mesh.vertices[*a as usize], mesh.vertices[*b as usize]).total_cmp(
                &edge_length(mesh.vertices[*c as usize], mesh.vertices[*d as usize]),
            )
        }) else {
            unreachable!()
        };
        if edge_length(mesh.vertices[a as usize], mesh.vertices[b as usize]) <= spacing
            || mesh.vertices.len() >= limit
        {
            result.extend([a, b, c]);
            continue;
        }
        let key = (a.min(b), a.max(b));
        let positions = [a, b, c].map(|i| mesh.vertices[i as usize].position);
        let bounds = Rect::new(
            positions
                .iter()
                .map(|p| f64::from(p[0]))
                .fold(f64::INFINITY, f64::min),
            positions
                .iter()
                .map(|p| f64::from(p[1]))
                .fold(f64::INFINITY, f64::min),
            positions
                .iter()
                .map(|p| f64::from(p[0]))
                .fold(f64::NEG_INFINITY, f64::max),
            positions
                .iter()
                .map(|p| f64::from(p[1]))
                .fold(f64::NEG_INFINITY, f64::max),
        );
        if !intersects(bounds) {
            result.extend([a, b, c]);
            continue;
        }
        let mid = *edges.entry(key).or_insert_with(|| {
            let index = mesh.vertices.len() as u32;
            mesh.vertices.push(midpoint(
                mesh.vertices[a as usize],
                mesh.vertices[b as usize],
            ));
            index
        });
        pending.extend([a, mid, c, mid, b, c]);
    }
    mesh.indices = result;
}

#[cfg(test)]
mod tests {
    use super::{midpoint, subdivide};
    use crate::render::render_bundle::world_set::PolyVertex;

    fn vertex(x: f32, y: f32) -> PolyVertex {
        PolyVertex {
            position: [x, y, 0.0],
            color: [1.0; 4],
            normal: [0.0; 2],
            norm_limit: 1.0,
        }
    }

    #[test]
    fn splits_shared_edges_and_preserves_attributes() {
        let mut mesh = lyon::tessellation::VertexBuffers {
            vertices: vec![
                vertex(0.0, 0.0),
                vertex(4.0, 0.0),
                vertex(0.0, 4.0),
                vertex(4.0, 4.0),
            ],
            indices: vec![0, 1, 2, 1, 3, 2],
        };
        subdivide(&mut mesh, 3.0, |_| true);
        assert!(mesh.indices.len() > 6);
        assert_eq!(
            mesh.vertices
                .iter()
                .filter(|v| v.position == [2.0, 2.0, 0.0])
                .count(),
            1
        );
        assert_eq!(
            midpoint(vertex(0.0, 0.0), vertex(4.0, 2.0)).position,
            [2.0, 1.0, 0.0]
        );
        assert!(
            mesh.indices
                .iter()
                .all(|i| (*i as usize) < mesh.vertices.len())
        );
    }

    #[test]
    fn drapes_screen_anchors_and_arrow_endpoints() {
        use crate::layer::scene_layer::{TerrainGrid, TerrainSurface};
        use crate::render::render_bundle::{RenderBundle, screen_set::ScreenSetData};
        use galileo_types::cartesian::{Point3, Rect};

        let grid = TerrainGrid::new(
            Rect::new(0.0, 0.0, 10.0, 10.0),
            2,
            2,
            vec![0.0, 10.0, 20.0, 30.0],
        )
        .unwrap();
        let surface = TerrainSurface::new(vec![grid]);
        let mut bundle = RenderBundle::default();
        bundle.add_screen_circle(
            &Point3::new(5.0, 5.0, 2.0),
            5.0,
            [255; 4],
            None,
            Default::default(),
            false,
        );
        bundle.add_segment_arrow([[0.0, 10.0], [10.0, 0.0]], 1.0, 3.0, [255; 4]);
        bundle.drape_on_terrain(&surface);
        assert_eq!(bundle.screen_sets[0].anchor_point[2], 17.0);
        let arrow = &bundle.screen_sets[1];
        assert_eq!(arrow.anchor_point[2], 30.0);
        let ScreenSetData::Vertices(mesh) = &arrow.data else {
            panic!("expected vertices")
        };
        assert!(mesh.vertices.iter().all(|v| v.segment_height == 30.0));
    }

    #[test]
    fn drapes_long_triangles_and_leaves_uncovered_vertices_unchanged() {
        use crate::layer::scene_layer::{TerrainGrid, TerrainSurface};
        use crate::render::render_bundle::RenderBundle;
        use galileo_types::cartesian::Rect;

        let grid = TerrainGrid::new(Rect::new(0.0, 0.0, 10.0, 10.0), 2, 2, vec![5.0; 4]).unwrap();
        let mut bundle = RenderBundle::default();
        bundle.world_set.poly_tessellation.vertices =
            vec![vertex(-5.0, 0.0), vertex(10.0, 0.0), vertex(0.0, 10.0)];
        bundle.world_set.poly_tessellation.indices = vec![0, 1, 2];
        bundle.drape_on_terrain(&TerrainSurface::new(vec![grid]));
        let mesh = &bundle.world_set.poly_tessellation;
        assert!(mesh.vertices.len() > 3);
        assert_eq!(mesh.vertices[0].position[2], 0.0);
        assert_eq!(mesh.vertices[1].position[2], 5.0);
        assert!(mesh.vertices.iter().any(|v| v.position[2] == 5.0));
    }

    #[test]
    fn drapes_tile_local_vertices_at_world_origin() {
        use crate::layer::scene_layer::{TerrainGrid, TerrainSurface};
        use crate::render::render_bundle::RenderBundle;
        use galileo_types::cartesian::Rect;

        let origin = [2_700_000.0, 8_200_000.0];
        let grid = TerrainGrid::new(
            Rect::new(origin[0], origin[1] - 10.0, origin[0] + 10.0, origin[1]),
            2,
            2,
            vec![0.0, 10.0, 20.0, 30.0],
        )
        .unwrap();
        let mut bundle = RenderBundle::default();
        bundle.world_set.poly_tessellation.vertices =
            vec![vertex(0.0, 0.0), vertex(10.0, 0.0), vertex(0.0, -10.0)];
        bundle.world_set.poly_tessellation.indices = vec![0, 1, 2];
        bundle.drape_on_terrain_at(&TerrainSurface::new(vec![grid]), origin);
        let vertices = &bundle.world_set.poly_tessellation.vertices;
        assert_eq!(vertices[0].position, [0.0, 0.0, 0.0]);
        assert_eq!(vertices[1].position, [10.0, 0.0, 10.0]);
        assert_eq!(vertices[2].position, [0.0, -10.0, 20.0]);
    }
}
