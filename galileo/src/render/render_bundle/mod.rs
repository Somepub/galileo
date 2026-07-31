//! [`RenderBundle`] is used to store primitives and prepare them for rendering with the rendering backend.

use std::sync::Arc;
use web_time::Duration;    

use galileo_types::Polygon;
use galileo_types::cartesian::{CartesianPoint3d, Point2, Vector2};
use galileo_types::contour::Contour;
use num_traits::AsPrimitive;
use screen_set::ScreenRenderSet;
use serde::{Deserialize, Serialize};

use super::point_paint::MarkerStyle;
use super::text::TextStyle;
use crate::decoded_image::DecodedImage;
use crate::render::point_paint::PointPaint;
use crate::render::render_bundle::world_set::WorldRenderSet;
use crate::render::{ImagePaint, LinePaint, PolygonPaint};

pub(crate) mod screen_set;
pub(crate) mod world_set;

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
