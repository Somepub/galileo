//! [`RenderBundle`] is used to store primitives and prepare them for rendering with the rendering backend.

use std::sync::Arc;
use web_time::Duration;

use galileo_types::Polygon;
use galileo_types::cartesian::{CartesianPoint3d, Point2, Point3, Vector2};
use galileo_types::contour::Contour;
use num_traits::AsPrimitive;
use screen_set::{ScreenRenderSet, ScreenSetData};
use serde::{Deserialize, Serialize};

use super::point_paint::MarkerStyle;
use super::text::TextStyle;
use crate::decoded_image::DecodedImage;
use crate::render::point_paint::PointPaint;
use crate::render::render_bundle::world_set::WorldRenderSet;
use crate::render::{ImagePaint, LinePaint, PolygonPaint};

mod drape;
pub(crate) mod screen_set;
pub(crate) mod world_set;

/// Vertex of a textured mesh.
pub use world_set::ImageVertex;

/// Render bundle is used to store render primitives and prepare them to be rendered with the rendering backend.
#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct RenderBundle {
    pub(crate) world_set: WorldRenderSet,
    pub(crate) screen_sets: Vec<ScreenRenderSet>,
}

impl RenderBundle {
    /// Creates a new render bundle with the given DPI scale factor.
    pub fn new(dpi_scale_factor: f32) -> Self {
        Self {
            world_set: WorldRenderSet::new(dpi_scale_factor),
            screen_sets: Vec::new(),
        }
    }

    /// Adds an indexed textured mesh in projected map coordinates.
    /// Meshes use depth testing against other meshes in the same draw batch.
    pub fn add_image_mesh(
        &mut self,
        image: Arc<DecodedImage>,
        vertices: Vec<ImageVertex>,
        indices: Vec<u32>,
    ) -> Result<(), crate::error::GalileoError> {
        if vertices.is_empty()
            || indices.is_empty()
            || !indices.len().is_multiple_of(3)
            || indices
                .iter()
                .any(|&index| index as usize >= vertices.len())
            || vertices.iter().any(|v| {
                !v.position
                    .iter()
                    .chain(v.tex_coords.iter())
                    .chain(v.offset.iter())
                    .chain(std::iter::once(&v.opacity))
                    .all(|n| n.is_finite())
            })
        {
            return Err(crate::error::GalileoError::Generic(
                "invalid textured mesh".into(),
            ));
        }
        self.world_set.add_image_mesh(image, vertices, indices);
        Ok(())
    }

    /// Adds an image to the bundle.
    pub fn add_image(
        &mut self,
        image: Arc<DecodedImage>,
        vertices: [Point2; 4],
        paint: ImagePaint,
    ) {
        self.world_set.add_image(image, vertices, paint);
    }
    ///
    /// Adds an image to the bundle.
    pub fn add_image_owned(
        &mut self,
        image: DecodedImage,
        vertices: [Point2; 4],
        paint: ImagePaint,
    ) {
        self.world_set.add_image_owned(image, vertices, paint);
    }

    /// Adds a point to the bundle.
    pub fn add_point<N, P>(&mut self, point: &P, paint: &PointPaint, _min_resolution: f64)
    where
        N: AsPrimitive<f32>,
        P: CartesianPoint3d<Num = N>,
    {
        self.world_set.add_point(point, paint);
    }

    /// Adds a line to the bundle.
    pub fn add_line<N, P, C>(&mut self, line: &C, paint: &LinePaint, min_resolution: f64)
    where
        N: AsPrimitive<f32>,
        P: CartesianPoint3d<Num = N> + Copy,
        C: Contour<Point = P>,
    {
        self.world_set.add_line(line, paint, min_resolution);
    }

    /// Adds a polygon to the bundle.
    pub fn add_polygon<N, P, Poly>(
        &mut self,
        polygon: &Poly,
        paint: &PolygonPaint,
        min_resolution: f64,
    ) where
        N: AsPrimitive<f32>,
        P: CartesianPoint3d<Num = N> + Copy,
        Poly: Polygon,
        Poly::Contour: Contour<Point = P>,
    {
        self.world_set.add_polygon(polygon, paint, min_resolution);
    }

    /// Adds a label to the bundle.
    pub fn add_label<N, P>(
        &mut self,
        position: &P,
        text: &str,
        style: &TextStyle,
        offset: Vector2<f32>,
        attach_to_map: bool,
        hide_on_overlay: bool,
        animation_on: Option<Duration>,
    ) where
        N: AsPrimitive<f32>,
        P: CartesianPoint3d<Num = N>,
    {
        if attach_to_map {
            self.world_set.add_label(position, text, style, offset);
        } else if let Some(set) = ScreenRenderSet::new_from_label(
            position,
            text,
            style,
            offset,
            hide_on_overlay,
            animation_on,
        ) {
            self.screen_sets.push(set);
        }
    }

    /// Adds a shape to the screen set bundle.
    pub fn add_screen_shape<N, P>(
        &mut self,
        position: &P,
        shape: &[(f32, f32)],
        scale_px: f32,
        fill_rgba: [u8; 4],
        outline: Option<(f32, [u8; 4])>,
        offset: Vector2<f32>,
        hide_on_overlay: bool,
    ) where
        N: AsPrimitive<f32>,
        P: CartesianPoint3d<Num = N>,
    {
        if let Some(set) = ScreenRenderSet::new_from_shape(
            position,
            shape,
            scale_px,
            fill_rgba,
            outline,
            offset,
            hide_on_overlay,
        ) {
            self.screen_sets.push(set);
        }
    }

    /// Adds a circle to the screen set bundle.
    pub fn add_screen_circle<N, P>(
        &mut self,
        position: &P,
        radius_px: f32,
        fill_rgba: [u8; 4],
        outline: Option<(f32, [u8; 4])>,
        offset: Vector2<f32>,
        hide_on_overlay: bool,
    ) where
        N: AsPrimitive<f32>,
        P: CartesianPoint3d<Num = N>,
    {
        if let Some(set) = ScreenRenderSet::new_from_circle(
            position,
            radius_px,
            fill_rgba,
            outline,
            offset,
            hide_on_overlay,
        ) {
            self.screen_sets.push(set);
        }
    }

    /// Adds a marker to the bundle.
    pub fn add_marker<N, P>(&mut self, position: &P, style: &MarkerStyle)
    where
        N: AsPrimitive<f32>,
        P: CartesianPoint3d<Num = N>,
    {
        if let Some(set) = ScreenRenderSet::new_from_marker(position, style) {
            self.screen_sets.push(set);
        }
    }

    /// Tag the screen graphics submitted by this operation for per-view filtering.
    pub fn screen_group(&mut self, group: &Arc<str>, draw: impl FnOnce(&mut Self)) {
        let start = self.screen_sets.len();
        draw(self);
        for item in &mut self.screen_sets[start..] {
            item.group = Some(group.clone());
        }
    }

    /// Draw a dashed shaft and arrowhead with a shared screen-space endpoint.
    pub fn add_segment_arrow(
        &mut self,
        endpoints: [[f64; 2]; 2],
        scale: f32,
        clearance: f32,
        fill: [u8; 4],
    ) {
        let [a, b] = endpoints;
        let end = Point3::new(b[0], b[1], 0.0);
        let Some(mut set) = ScreenRenderSet::new_from_shape(
            &end,
            &[(0.0, 0.0), (-17.0, 7.0), (-14.0, 0.0), (-17.0, -7.0)],
            scale,
            fill,
            Some((3.0 * scale, [0, 0, 0, 255])),
            Vector2::new(-clearance, 0.0),
            false,
        ) else {
            return;
        };
        if let ScreenSetData::Vertices(mesh) = &mut set.data {
            let dx = (b[0] - a[0]) as f32;
            let dy = (b[1] - a[1]) as f32;
            // Negative scale identifies head vertices, positive scale identifies the shaft.
            for vertex in &mut mesh.vertices {
                vertex.segment = [dx, dy, clearance, -scale];
            }
            // The shader stretches this quad between the arrow base and the source.
            // Its longitudinal coordinate starts at the head so a dash always joins it.
            let first = mesh.vertices.len() as u32;
            for position in [[0.0, -2.5], [1.0, -2.5], [1.0, 2.5], [0.0, 2.5]] {
                mesh.vertices.push(screen_set::ScreenSetVertex {
                    position,
                    color: fill,
                    segment: [dx, dy, clearance, scale],
                    segment_height: 0.0,
                });
            }
            mesh.indices
                .extend([first, first + 1, first + 2, first, first + 2, first + 3]);
        }
        self.screen_sets.push(set);
    }

    /// Center a marker on a segment, reserving horizontal and vertical space
    /// around its endpoints in screen pixels for each view.
    pub fn add_segment_marker(
        &mut self,
        endpoints: [[f64; 2]; 2],
        clearance: [f32; 2],
        style: &MarkerStyle,
    ) {
        let [a, b] = endpoints;
        let center = Point3::new((a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5, 0.0);
        if let Some(mut set) = ScreenRenderSet::new_from_marker(&center, style) {
            set.segment = Some(screen_set::SegmentPlacement {
                endpoints,
                clearance,
            });
            self.screen_sets.push(set);
        }
    }

    /// Number of world-space poly vertices currently in the bundle.
    pub fn world_vertex_count(&self) -> usize {
        self.world_set.poly_vertex_count()
    }

    /// Shift world-space poly vertex positions starting from `start_index` by `offset`.
    /// Used to center geometry around a local origin for f32 precision, then shift back.
    pub fn offset_world_vertices(&mut self, start_index: usize, offset: [f32; 2]) {
        self.world_set.offset_poly_vertices(start_index, offset);
    }
}
