use std::sync::Arc;

use crate::globe::{self, Globe};
use crate::layer::scene_layer::TerrainSurface;
use galileo_types::cartesian::{
    CartesianPoint2d, CartesianPoint3d, Point2, Point3, Rect, Size, Vector2, Vector3,
};
use galileo_types::geo::impls::GeoPoint2d;
use galileo_types::geo::{Crs, GeoPoint};
use nalgebra::{Matrix4, OMatrix, Perspective3, Rotation3, Scale3, Translation3, U4};

/// Controls the map projection and camera mode.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum MapDimension {
    /// Switch between the flat map and globe with zoom.
    #[default]
    Auto,
    /// Keep the map flat.
    TwoD,
    /// Use the globe at world scale and allow a tilted camera.
    ThreeD,
}

/// Map view specifies the area of the map that should be drawn. In other words, it sets the position of "camera" that
/// looks at the map.
///
/// The main view parameters are:
/// * position - coordinates of the point in the center of the map
/// * resolution - number of map units in a single pixel at the center of the map
/// * size - size of the rendering area in pixels
/// * crs - coordinate system that the map will be rendered to. This specifies the geographic projection that the map is
///   displayed in. Note, that currently geographic CRSs are not supported, and a map with such a view will not be
///   drawn.
///
/// The view can also specify rotation along *x* (tilt) and *z* (rotation) axis.
#[derive(Debug, Clone)]
pub struct MapView {
    projected_position: Option<Point3<f64>>,
    resolution: f64,
    rotation_x: f64,
    rotation_z: f64,
    size: Size,
    crs: Crs,
    dpi_scale_factor: f32,
    dimension: MapDimension,
    pub(crate) screen_group: Option<std::sync::Arc<str>>,
    terrain_surface: Option<Arc<TerrainSurface>>,
}

impl MapView {
    /// Creates a new view with the given position and resolution with default CRS (web-mercator EPSG:3857).
    pub fn new(position: &impl GeoPoint<Num = f64>, resolution: f64) -> Self {
        Self::new_with_crs(position, resolution, Crs::EPSG3857)
    }

    /// Creates a new view with the given CRS.
    pub fn new_with_crs(position: &impl GeoPoint<Num = f64>, resolution: f64, crs: Crs) -> Self {
        let projected = crs
            .get_projection()
            .and_then(|projection| projection.project(&GeoPoint2d::from(position)))
            .map(|p: Point2| Point3::new(p.x(), p.y(), 0.0));
        Self {
            projected_position: projected,
            resolution,
            rotation_z: 0.0,
            rotation_x: 0.0,
            size: Default::default(),
            crs,
            dpi_scale_factor: 1.0,
            dimension: MapDimension::Auto,
            screen_group: None,
            terrain_surface: None,
        }
    }

    /// Creates a new view, taking position value as projected coordinates. Default CRS is used (EPSG:3857).
    pub fn new_projected(position: &impl CartesianPoint2d<Num = f64>, resolution: f64) -> Self {
        Self::new_projected_with_crs(position, resolution, Crs::EPSG3857)
    }

    /// Creates a new view, taking position value as projected coordinates.
    pub fn new_projected_with_crs(
        position: &impl CartesianPoint2d<Num = f64>,
        resolution: f64,
        crs: Crs,
    ) -> Self {
        Self {
            projected_position: Some(Point3::new(position.x(), position.y(), 0.0)),
            resolution,
            rotation_z: 0.0,
            rotation_x: 0.0,
            size: Default::default(),
            crs,
            dpi_scale_factor: 1.0,
            dimension: MapDimension::Auto,
            screen_group: None,
            terrain_surface: None,
        }
    }

    /// Returns the selected map dimension.
    pub fn dimension(&self) -> MapDimension {
        self.dimension
    }

    /// Returns a view using the selected map dimension.
    ///
    /// Without the `scene-3d` feature the view stays flat whichever dimension is selected.
    pub fn with_dimension(&self, dimension: MapDimension) -> Self {
        if !cfg!(feature = "scene-3d") {
            return self.clone();
        }
        Self {
            dimension,
            rotation_x: if dimension == MapDimension::TwoD {
                0.0
            } else {
                self.rotation_x
            },
            ..self.clone()
        }
    }

    /// Limit grouped screen graphics to a single group. Ungrouped graphics stay visible.
    pub fn with_screen_group(&self, group: Option<&str>) -> Self {
        Self {
            screen_group: group.map(Into::into),
            ..self.clone()
        }
    }

    /// CRS of the view.
    pub fn crs(&self) -> &Crs {
        &self.crs
    }

    /// Position of the center point of the map (screen).
    ///
    /// If the projected position cannot be projected into geographic coordinates, `None` is returned.
    pub fn position(&self) -> Option<GeoPoint2d> {
        self.projected_position.and_then(|p| {
            self.crs
                .get_projection()
                .and_then(|proj| proj.unproject(&Point2::new(p.x(), p.y())))
        })
    }

    /// Projected position of the center point of the map (screen).
    ///
    /// Returns `None` if the current set position for the map center is invalid with the view
    /// projection.
    pub fn projected_position(&self) -> Option<Point3<f64>> {
        self.projected_position
    }

    /// Sets the camera target elevation in projected map units.
    pub fn with_center_elevation(&self, elevation: f64) -> Self {
        let projected_position = self.projected_position.and_then(|p| {
            elevation
                .is_finite()
                .then(|| Point3::new(p.x(), p.y(), elevation))
        });
        Self {
            projected_position,
            ..self.clone()
        }
    }

    /// Intersects the screen ray with a constant elevation plane in a local 3D view.
    pub fn screen_to_map_at_elevation(&self, screen: Point2, elevation: f64) -> Option<Point2> {
        if self.size.is_zero() || !elevation.is_finite() {
            return None;
        }
        let inverse = self.map_to_scene_transform()?.try_inverse()?;
        let x = screen.x() * 2.0 / self.size.width() - 1.0;
        let y = 1.0 - screen.y() * 2.0 / self.size.height();
        let unproject = |z| {
            let p = inverse * nalgebra::Vector4::new(x, y, z, 1.0);
            (p.w.abs() > 1e-12).then(|| nalgebra::Point3::new(p.x / p.w, p.y / p.w, p.z / p.w))
        };
        let near = unproject(-0.5)?;
        let far = unproject(0.0)?;
        let dz = far.z - near.z;
        if dz.abs() < 1e-12 {
            return None;
        }
        let t = (elevation - near.z) / dz;
        if t < 0.0 {
            return None;
        }
        let p = near + (far - near) * t;
        (p.x.is_finite() && p.y.is_finite()).then(|| Point2::new(p.x, p.y))
    }

    /// Creates a new view same as the current one but with the given position.
    pub fn with_position(&self, position: &impl GeoPoint<Num = f64>) -> Self {
        let projected_position = self
            .crs
            .get_projection()
            .and_then(|projection| projection.project(&GeoPoint2d::from(position)))
            .map(|p: Point2| Point3::new(p.x(), p.y(), 0.0));
        Self {
            projected_position,
            ..self.clone()
        }
    }

    /// Resolution at the center of the map.
    pub fn resolution(&self) -> f64 {
        self.resolution * self.dpi_scale_factor as f64
    }

    /// Map units per unit of the view size at the center of the flat map.
    pub(crate) fn pixel_size(&self) -> f64 {
        self.resolution
    }

    /// Creates a new view, same as the current one, but with the given resolution.
    pub fn with_resolution(&self, resolution: f64) -> Self {
        Self {
            resolution: resolution / self.dpi_scale_factor as f64,
            ..self.clone()
        }
    }

    /// Size of the view in pixels.
    pub fn size(&self) -> Size {
        self.size
    }

    /// Creates a new view, same as the current one, but with the given size.
    pub fn with_size(&self, new_size: Size) -> Self {
        Self {
            size: new_size,
            ..self.clone()
        }
    }

    pub(crate) fn horizon_k(&self) -> f64 {
        4.0
    }

    /// Returns bounding rectangle of the view (in projected coordinates).
    pub fn get_bbox(&self) -> Option<Rect> {
        let globe = Globe::for_view(self);
        if !globe.active() {
            return self.get_flat_bbox();
        }
        let bounds = globe.visible_bounds();
        if globe.blend() < 1.0 {
            // The map is only partially bent, so it may reach further than the sphere.
            return Some(bounds.merge(self.get_flat_bbox()?));
        }
        Some(bounds)
    }

    fn get_flat_bbox(&self) -> Option<Rect> {
        let points = [
            Point2::new(0.0, 0.0),
            Point2::new(self.size.width(), 0.0),
            Point2::new(0.0, self.size.height()),
            Point2::new(self.size.width(), self.size.height()),
        ];

        let position = self.projected_position?;
        let max_bbox = Rect::new(
            position.x() - self.size.half_width() * self.resolution,
            position.y() - self.size.half_height() * self.resolution,
            position.x() + self.size.half_width() * self.resolution,
            position.y() + self.size.half_height() * self.resolution,
        )
        .magnify(self.horizon_k());

        if let Some(points) = points
            .into_iter()
            .map(|p| self.screen_to_flat_map(p))
            .collect::<Option<Vec<Point2<f64>>>>()
        {
            let bbox = Rect::from_points(points)?;
            Some(bbox.limit(max_bbox))
        } else {
            Some(max_bbox)
        }
    }

    fn map_to_screen_center_transform(&self) -> Option<OMatrix<f64, U4, U4>> {
        if self.size.is_zero() {
            return None;
        }

        let position = self.projected_position?;
        let x = (position.x() / self.resolution).round() * self.resolution;
        let y = (position.y() / self.resolution).round() * self.resolution;
        let z = (position.z() / self.resolution).round() * self.resolution;
        let translate = Translation3::new(-x, -y, -z).to_homogeneous();
        Some(self.camera_transform(&Globe::for_view(self)) * translate)
    }

    /// Transforms coordinates relative to the center of the view.
    fn camera_transform(&self, globe: &Globe) -> Matrix4<f64> {
        let rotation_x =
            Rotation3::new(nalgebra::Vector3::new(-self.rotation_x, 0.0, 0.0)).to_homogeneous();
        let rotation_z =
            Rotation3::new(nalgebra::Vector3::new(0.0, 0.0, self.rotation_z)).to_homogeneous();

        let scale = Scale3::new(
            1.0 / self.resolution,
            1.0 / self.resolution,
            1.0 / self.resolution,
        )
        .to_homogeneous();

        let translate_z = Translation3::new(0.0, 0.0, -self.size.height() / 2.0).to_homogeneous();
        let mut far = self.size.height();
        if globe.active() {
            far = globe.far_plane(far);
        }
        let perspective = Perspective3::new(
            self.size.width() / self.size.height(),
            std::f64::consts::PI / 2.0,
            10.0,
            far,
        )
        .to_homogeneous();
        perspective * translate_z * scale * rotation_x * rotation_z
    }

    /// Transforms coordinates given by [`Globe::project`] to scene coordinates.
    pub(crate) fn globe_to_scene_transform(&self, globe: &Globe) -> Option<Matrix4<f64>> {
        if self.size.is_zero() {
            return None;
        }
        let elevation = self.projected_position?.z();
        let scale = Scale3::new(1.0, 1.0, 0.5).to_homogeneous();
        let translate = Translation3::new(0.0, 0.0, -elevation).to_homogeneous();
        Some(scale * self.camera_transform(globe) * translate)
    }

    /// Returns transformation matrix that transforms map coordinates to scene coordinates.
    ///
    /// Scene coordinates are `[-1.0, 1.0]` coordinates of the render area with *Y* going from bottom to top.
    pub fn map_to_scene_transform(&self) -> Option<OMatrix<f64, U4, U4>> {
        let scale = Scale3::new(1.0, 1.0, 0.5).to_homogeneous();
        Some(scale * self.map_to_screen_center_transform()?)
    }

    /// Returns a snapshot that projects map coordinates onto the supplied terrain.
    pub fn with_terrain_surface(&self, surface: Option<Arc<TerrainSurface>>) -> Self {
        Self {
            terrain_surface: surface,
            ..self.clone()
        }
    }

    /// Returns the screen point for a map position.
    pub fn map_to_screen(&self, map_pos: Point2) -> Option<Point2> {
        let height = if self.dimension == MapDimension::ThreeD {
            self.terrain_surface
                .as_ref()
                .and_then(|surface| surface.elevation_at(map_pos.x(), map_pos.y()))
                .unwrap_or(0.0)
        } else {
            0.0
        };
        self.map_to_screen_at_elevation(map_pos, f64::from(height))
    }

    /// Projects a map position at an elevation in projected map units.
    ///
    /// Returns `None` if the position is behind the camera, on the far side of the globe or hidden by the sky of a
    /// tilted map.
    pub fn map_to_screen_at_elevation(&self, map_pos: Point2, elevation: f64) -> Option<Point2> {
        let globe = Globe::for_view(self);
        if globe.active() && globe.horizon(map_pos.x(), map_pos.y()) < 0.0 {
            return None;
        }
        // The sky fades out while the map bends to a globe.
        if globe.blend() < 0.4 && self.is_beyond_sky(map_pos) {
            return None;
        }
        self.project_to_screen(map_pos, elevation)
    }

    /// Distance from the center of the view, in map units, at which the sky of a tilted map starts.
    pub(crate) fn sky_distance(&self) -> f64 {
        self.size.half_width().min(self.size.half_height()) * self.resolution() * self.horizon_k()
    }

    fn is_beyond_sky(&self, map_pos: Point2) -> bool {
        self.rotation_x != 0.0
            && self.projected_position.is_some_and(|center| {
                (map_pos.x() - center.x()).hypot(map_pos.y() - center.y()) > self.sky_distance()
            })
    }

    /// Same as [`Self::map_to_screen_at_elevation`], but includes positions hidden behind the globe.
    pub(crate) fn project_to_screen(&self, map_pos: Point2, elevation: f64) -> Option<Point2> {
        if !elevation.is_finite() {
            return None;
        }
        let globe = Globe::for_view(self);
        if globe.active() {
            let position = globe.project(map_pos.x(), map_pos.y(), elevation);
            self.scene_to_screen(&self.globe_to_scene_transform(&globe)?, position)
        } else {
            let position = [map_pos.x(), map_pos.y(), elevation];
            self.scene_to_screen(&self.map_to_scene_transform()?, position)
        }
    }

    pub(crate) fn scene_to_screen(
        &self,
        transform: &Matrix4<f64>,
        [x, y, z]: [f64; 3],
    ) -> Option<Point2> {
        let scene = transform * nalgebra::Vector4::new(x, y, z, 1.0);
        if scene.w <= 0.0 {
            return None;
        }
        Some(Point2::new(
            (scene.x / scene.w + 1.0) * self.size.width() / 2.0,
            (1.0 - scene.y / scene.w) * self.size.height() / 2.0,
        ))
    }

    /// Returns whether the screen position is visible
    pub fn screen_point_visible(&self, screen_pos: &Point2) -> bool {
        screen_pos.x() < 0.0
            || screen_pos.x() > self.size.width()
            || screen_pos.y() < 0.0
            || screen_pos.y() > self.size.height()
    }

    /// Returns screen point from translating the map position
    /// Clipping out of bounds to `None`
    pub fn map_to_screen_clipped(&self, map_pos: Point2) -> Option<Point2> {
        let screen = self.map_to_screen(map_pos)?;

        // Check if the screen coordinates are within bounds
        if self.screen_point_visible(&screen) {
            return None;
        }

        Some(screen)
    }

    /// Converts geographic coordinates to screen coordinates.
    pub fn map_geo_to_screen(&self, geo_position: &GeoPoint2d) -> Option<Point2> {
        self.crs
            .get_projection()
            .and_then(|proj| proj.project(geo_position))
            .and_then(|map_pos| self.map_to_screen(map_pos))
    }

    /// Returns screen point from translating the geographic map position
    /// Clipping out of bounds to `None`
    pub fn map_geo_to_screen_clipped(&self, geo_position: &GeoPoint2d) -> Option<Point2> {
        let screen = self.map_geo_to_screen(geo_position)?;

        // Check if the screen coordinates are within bounds
        if self.screen_point_visible(&screen) {
            return None;
        }

        Some(screen)
    }

    /// Returns transformation matrix that transforms map coordinates to scene coordinates.
    ///
    /// Scene coordinates are `[-1.0, 1.0]` coordinates of the render area with *Y* going from bottom to top.
    pub fn map_to_scene_mtx(&self) -> Option<[[f32; 4]; 4]> {
        Some(self.map_to_scene_transform()?.cast::<f32>().data.0)
    }

    /// Rotation angle around *X* axis in radians (tilt).
    pub fn rotation_x(&self) -> f64 {
        self.rotation_x
    }

    /// Rotation angle around *Z* axis in radians.
    pub fn rotation_z(&self) -> f64 {
        self.rotation_z
    }

    /// Creates a new view, same as the current one, but with the given rotation x.
    pub fn with_rotation_x(&self, rotation_x: f64) -> Self {
        Self {
            rotation_x: if self.dimension == MapDimension::TwoD {
                0.0
            } else {
                rotation_x
            },
            ..self.clone()
        }
    }

    /// Creates a new view, same as the current one, but with the given rotation z.
    pub fn with_rotation_z(&self, rotation_z: f64) -> Self {
        Self {
            rotation_z,
            ..self.clone()
        }
    }

    /// Creates a new view, same as the current one, but with the given rotation values.
    pub fn with_rotation(&self, rotation_x: f64, rotation_z: f64) -> Self {
        Self {
            rotation_x: if self.dimension == MapDimension::TwoD {
                0.0
            } else {
                rotation_x
            },
            rotation_z,
            ..self.clone()
        }
    }

    /// DPI scale factor.
    pub fn dpi_scale_factor(&self) -> f32 {
        self.dpi_scale_factor
    }

    /// Creates a new view, same as the current one, but with the given dpi_scale_factor.
    pub fn with_dpi_scale_factor(&self, dpi_scale_factor: f32) -> Self {
        Self {
            dpi_scale_factor,
            ..self.clone()
        }
    }

    /// Projects the given screen point into map coordinates at the 0 elevation.
    ///
    /// Returns `None` if the point is outside of map (this can be possible, if the map is tilted and the point is
    /// above the horizon, or if the point is outside the projection bounds).
    pub fn screen_to_map(&self, px_position: Point2) -> Option<Point2> {
        if self.dimension == MapDimension::ThreeD
            && let Some(surface) = &self.terrain_surface
        {
            return self.screen_to_map_on_terrain(px_position, surface);
        }
        self.screen_to_plane(px_position)
    }

    /// Intersects a screen ray with the supplied terrain, falling back to the map plane.
    pub fn screen_to_map_on_terrain(
        &self,
        screen: Point2,
        surface: &TerrainSurface,
    ) -> Option<Point2> {
        let plane = self.screen_to_plane(screen);
        if self.dimension != MapDimension::ThreeD || Globe::for_view(self).active() {
            return plane;
        }
        let Some((min, max)) = surface.height_range() else {
            return plane;
        };
        let (min, max) = (f64::from(min), f64::from(max));
        let Some((top, bottom)) = self
            .screen_to_map_at_elevation(screen, max)
            .zip(self.screen_to_map_at_elevation(screen, min))
        else {
            return plane;
        };
        surface
            .intersect_segment([top.x(), top.y(), max], [bottom.x(), bottom.y(), min])
            .or(plane)
    }

    fn screen_to_plane(&self, px_position: Point2) -> Option<Point2> {
        let globe = Globe::for_view(self);
        if !globe.active() {
            return self.screen_to_flat_map(px_position);
        }
        let sphere = globe.pick(px_position);
        if globe.blend() == 1.0 {
            return sphere;
        }
        // The map is between a plane and a sphere, so the exact position has to be searched for.
        let mut point = sphere.or_else(|| self.screen_to_flat_map(px_position))?;
        let step = self.resolution * 0.5;
        let limit = self.resolution * self.size.height();
        for _ in 0..16 {
            let screen = self.project_to_screen(point, 0.0)?;
            let dx = px_position.x() - screen.x();
            let dy = px_position.y() - screen.y();
            if dx.hypot(dy) < 0.01 {
                return (globe.horizon(point.x(), point.y()) >= 0.0)
                    .then(|| Point2::new(globe::wrap_x(point.x()), point.y()));
            }
            let sx = self.project_to_screen(Point2::new(point.x() + step, point.y()), 0.0)?;
            let sy = self.project_to_screen(Point2::new(point.x(), point.y() + step), 0.0)?;
            let a = (sx.x() - screen.x()) / step;
            let b = (sy.x() - screen.x()) / step;
            let c = (sx.y() - screen.y()) / step;
            let d = (sy.y() - screen.y()) / step;
            let det = a * d - b * c;
            if !det.is_finite() || det == 0.0 {
                return None;
            }
            let x = point.x() + ((d * dx - b * dy) / det).clamp(-limit, limit);
            let y = point.y() + ((a * dy - c * dx) / det).clamp(-limit, limit);
            point = Point2::new(x, y.clamp(-globe::HALF_WORLD, globe::HALF_WORLD));
        }
        None
    }

    fn screen_to_flat_map(&self, px_position: Point2) -> Option<Point2> {
        // todo: this must be calculated with matrices somehow but I'm not bright enough
        // to figure out how to do it...
        let x = px_position.x();
        let y = px_position.y();
        let a = (self.size.half_height() - y) * std::f64::consts::FRAC_PI_4.tan()
            / self.size.half_height();

        let s = 1.0 / ((std::f64::consts::FRAC_PI_2 - self.rotation_x).tan() / a - 1.0) + 1.0;

        let x0 = (x - self.size.half_width()) * self.resolution;
        let y0 = (self.size.half_height() - y) * self.resolution;

        if s.is_infinite() || s.is_nan() || s <= 0.0 {
            return None;
        }

        let y0_ang = y0 / self.rotation_x.cos();

        let x0_scaled = x0 * s;
        let y0_scaled = y0_ang * s;

        let rotation_z = Rotation3::new(nalgebra::Vector3::new(0.0, 0.0, -self.rotation_z));
        let position = self.projected_position?;
        let translation = Translation3::new(position.x(), position.y(), position.z());

        let p = nalgebra::Point3::new(x0_scaled, y0_scaled, 0.0);
        let transformed = translation * rotation_z * p;

        Some(Point2::new(transformed.x, transformed.y))
    }

    /// Projects the given screen point into map coordinates at the 0 elevation, and then projects them into
    /// geographic coordinates.
    ///
    /// Returns `None` if the point is outside of map (this can be possible, if the map is tilted and the point is
    /// above the horizon, or if the point is outside the projection bounds).
    pub fn screen_to_map_geo(&self, px_position: Point2) -> Option<GeoPoint2d> {
        self.screen_to_map(px_position).and_then(|p| {
            self.crs
                .get_projection()
                .and_then(|proj| proj.unproject(&Point2::new(p.x(), p.y())))
        })
    }

    /// Creates a new view, same as the current one, but translated so that point `from` on the current view becomes
    /// the point `to` in the new view.
    pub fn translate_by_pixels(&self, from: Point2, to: Point2) -> Self {
        let globe = Globe::for_view(self);
        if globe.active() {
            let (dx, dy) = (to.x() - from.x(), to.y() - from.y());
            if let Some(grabbed) = self.screen_to_plane(from) {
                let moved = self.with_point_at(grabbed, to);
                let follows = moved
                    .map_to_screen_at_elevation(grabbed, 0.0)
                    .is_some_and(|screen| (screen.x() - to.x()).hypot(screen.y() - to.y()) < 1.0);
                // Close to the edge or behind a pole a small drag may turn the globe around.
                if follows && self.center_shift(&globe, &moved) < 4.0 * dx.hypot(dy) {
                    return moved;
                }
            }
            // Dragging the space around the globe spins it too.
            return self.rotate_globe(&globe, dx, dy);
        }
        let Some(from_projected) = self.screen_to_map(from) else {
            return self.clone();
        };
        let Some(to_projected) = self.screen_to_map(to) else {
            return self.clone();
        };

        const MAX_TRANSLATE: f64 = 100.0;
        let max_translate = MAX_TRANSLATE * self.resolution;
        let mut delta = to_projected - from_projected;
        if delta.dx().abs() > max_translate {
            delta.set_dx(max_translate * delta.dx().signum());
        }
        if delta.dy().abs() > max_translate {
            delta.set_dy(max_translate * delta.dy().signum());
        }

        self.translate(delta)
    }

    /// Move the view by the given projected coordinates delta.
    pub fn translate(&self, delta: Vector2<f64>) -> Self {
        match self.projected_position {
            Some(v) => {
                let projected_position = v - Vector3::new(delta.dx(), delta.dy(), 0.0);
                Self {
                    projected_position: Some(projected_position),
                    ..self.clone()
                }
            }
            None => Self { ..self.clone() },
        }
    }

    /// Moves the globe so that the map position `point` is displayed as close as possible to the screen position
    /// `target`.
    fn with_point_at(&self, point: Point2, target: Point2) -> Self {
        const MAX_ITERATIONS: usize = 16;
        const PRECISION: f64 = 0.05;
        /// Rotation used to find out how the point moves on the screen, in pixels.
        const PROBE: f64 = 0.1;

        let offset = |view: &Self| {
            let screen = view.map_to_screen_at_elevation(point, 0.0)?;
            Some((target.x() - screen.x(), target.y() - screen.y()))
        };
        let mut view = self.clone();
        let Some((mut dx, mut dy)) = offset(&view) else {
            return view;
        };
        let mut damping = 1.0;
        for _ in 0..MAX_ITERATIONS {
            let globe = Globe::for_view(&view);
            if dx.hypot(dy) < PRECISION {
                break;
            }
            if !globe.active() {
                let Some(current) = view.screen_to_flat_map(target) else {
                    break;
                };
                return view.translate(Vector2::new(
                    globe::wrap_x(current.x() - point.x()),
                    current.y() - point.y(),
                ));
            }
            // The same rotation moves points in different directions, depending on their distance to the center and
            // to the poles.
            let Some((right, down)) = offset(&view.rotate_globe(&globe, PROBE, 0.0))
                .zip(offset(&view.rotate_globe(&globe, 0.0, PROBE)))
            else {
                break;
            };
            let (a, b) = ((dx - right.0) / PROBE, (dx - down.0) / PROBE);
            let (c, d) = ((dy - right.1) / PROBE, (dy - down.1) / PROBE);
            let det = a * d - b * c;
            if !det.is_finite() || det.abs() < 1e-6 {
                break;
            }
            let candidate = view.rotate_globe(
                &globe,
                (d * dx - b * dy) / det * damping,
                (a * dy - c * dx) / det * damping,
            );
            match offset(&candidate) {
                Some((x, y)) if x.hypot(y) < dx.hypot(dy) => {
                    view = candidate;
                    (dx, dy) = (x, y);
                    damping = 1.0;
                }
                _ => damping *= 0.5,
            }
        }
        view
    }

    /// Distance in pixels between the centers of the two views, measured on the surface of the globe.
    fn center_shift(&self, globe: &Globe, other: &Self) -> f64 {
        let Some((from, to)) = self.projected_position.zip(other.projected_position) else {
            return 0.0;
        };
        globe::wrap_x(to.x() - from.x()).hypot(to.y() - from.y()) * globe.center_scale()
            / self.resolution
    }

    /// Rotates the globe so that its surface at the center of the view moves by the given number of pixels.
    fn rotate_globe(&self, globe: &Globe, dx: f64, dy: f64) -> Self {
        let Some(position) = self.projected_position else {
            return self.clone();
        };
        let limit = self.size.height() / 2.0;
        let dy = dy / self.rotation_x.cos().max(0.2);
        let units = self.resolution / globe.center_scale();
        let moved = Rotation3::new(nalgebra::Vector3::new(0.0, 0.0, -self.rotation_z))
            * nalgebra::Vector3::new(dx.clamp(-limit, limit), -dy.clamp(-limit, limit), 0.0)
            * units;
        // The poles of the projection are infinitely far away.
        let max_y = globe::HALF_WORLD * 0.999;
        Self {
            projected_position: Some(Point3::new(
                globe::wrap_x(position.x() - moved.x),
                (position.y() - moved.y).clamp(-max_y, max_y),
                position.z(),
            )),
            ..self.clone()
        }
    }

    pub(crate) fn zoom(&self, zoom: f64, base_point: Point2) -> Self {
        let resolution = self.resolution * zoom;
        let zoomed = Self {
            resolution,
            ..self.clone()
        };
        let target = base_point;
        let base_point = self.screen_to_map(base_point);
        if Globe::for_view(self).active() || Globe::for_view(&zoomed).active() {
            return match base_point {
                Some(base_point) => zoomed.with_point_at(base_point, target),
                None => zoomed,
            };
        }

        let new_position = base_point.and_then(|base_point| {
            self.projected_position.map(|position| {
                let position2d = Point2::new(position.x(), position.y());
                let result = base_point.add((position2d - base_point) * zoom);
                Point3::new(result.x(), result.y(), position.z())
            })
        });

        Self {
            projected_position: new_position,
            resolution,
            ..self.clone()
        }
    }

    pub(crate) fn interpolate(&self, target: &MapView, k: f64) -> Self {
        let Some(mut source_position) = self.projected_position else {
            return self.clone();
        };
        let Some(target_position) = target.projected_position else {
            return self.clone();
        };

        let dx = target_position.x() - source_position.x();
        if dx.abs() > globe::HALF_WORLD && Globe::for_view(self).active() {
            // Take the short way over the date line.
            source_position = Point3::new(
                source_position.x() + 2.0 * globe::HALF_WORLD * dx.signum(),
                source_position.y(),
                source_position.z(),
            );
        }

        let projected_position = source_position + (target_position - source_position) * k;
        Self {
            projected_position: Some(projected_position),
            dimension: target.dimension,
            rotation_x: self.rotation_x + (target.rotation_x - self.rotation_x) * k,
            resolution: self.resolution + (target.resolution - self.resolution) * k,
            ..self.clone()
        }
    }
}

#[cfg(test)]
mod tests {
    use approx::assert_abs_diff_eq;
    use galileo_types::latlon;

    use super::*;

    fn test_view() -> MapView {
        MapView::new_projected(&Point2::new(0.0, 0.0), 1.0)
    }

    #[test]
    fn elevated_plane_picking_round_trips() {
        use galileo_types::cartesian::{Point2, Size};
        let view = super::MapView::new_projected(&Point2::new(0.0, 0.0), 5.0)
            .with_size(Size::new(800.0, 600.0))
            .with_dimension(super::MapDimension::ThreeD)
            .with_rotation(0.6, 0.0)
            .with_center_elevation(120.0);
        let center = view
            .screen_to_map_at_elevation(Point2::new(400.0, 300.0), 120.0)
            .unwrap();
        assert!(center.x().hypot(center.y()) < 2.0);
        let ground = view
            .screen_to_map_at_elevation(Point2::new(400.0, 300.0), 0.0)
            .unwrap();
        assert!((ground.y() - center.y()).abs() > 10.0);
    }

    #[test]
    fn screen_to_map_size() {
        let view = test_view().with_size(Size::new(100.0, 100.0));

        assert_abs_diff_eq!(
            view.screen_to_map(Point2::new(0.0, 0.0)).unwrap(),
            Point2::new(-50.0, 50.0),
            epsilon = 0.0001,
        );
        assert_abs_diff_eq!(
            view.screen_to_map(Point2::new(50.0, 50.0)).unwrap(),
            Point2::new(0.0, 0.0),
            epsilon = 0.0001,
        );

        let view = test_view().with_size(Size::new(200.0, 50.0));

        assert_abs_diff_eq!(
            view.screen_to_map(Point2::new(0.0, 0.0)).unwrap(),
            Point2::new(-100.0, 25.0),
            epsilon = 0.0001,
        );
        assert_abs_diff_eq!(
            view.screen_to_map(Point2::new(25.0, 49.0)).unwrap(),
            Point2::new(-75.0, -24.0),
            epsilon = 0.0001,
        );
    }

    #[test]
    fn screen_to_map_zero_size() {
        let view = test_view().with_size(Size::new(0.0, 0.0));
        let projected = view.screen_to_map(Point2::new(0.0, 0.0));
        assert!(projected.is_none());
    }

    #[test]
    fn screen_to_map_position() {
        let view = MapView::new_projected(&Point2::new(-100.0, -100.0), 1.0)
            .with_size(Size::new(100.0, 100.0));

        assert_abs_diff_eq!(
            view.screen_to_map(Point2::new(0.0, 0.0)).unwrap(),
            Point2::new(-150.0, -50.0),
            epsilon = 0.0001,
        );
        assert_abs_diff_eq!(
            view.screen_to_map(Point2::new(50.0, 50.0)).unwrap(),
            Point2::new(-100.0, -100.0),
            epsilon = 0.0001,
        );
        assert_abs_diff_eq!(
            view.screen_to_map(Point2::new(100.0, 100.0)).unwrap(),
            Point2::new(-50.0, -150.0),
            epsilon = 0.0001,
        );
    }

    #[test]
    fn screen_to_map_resolution() {
        let view = test_view()
            .with_resolution(2.0)
            .with_size(Size::new(100.0, 100.0));

        assert_abs_diff_eq!(
            view.screen_to_map(Point2::new(0.0, 0.0)).unwrap(),
            Point2::new(-100.0, 100.0),
            epsilon = 0.0001,
        );
        assert_abs_diff_eq!(
            view.screen_to_map(Point2::new(100.0, 100.0)).unwrap(),
            Point2::new(100.0, -100.0),
            epsilon = 0.0001,
        );
    }

    #[test]
    fn screen_to_map_rotation_x() {
        let view = test_view()
            .with_rotation_x(std::f64::consts::PI / 4.0)
            .with_size(Size::new(100.0, 100.0));

        assert_abs_diff_eq!(
            view.screen_to_map(Point2::new(50.0, 50.0)).unwrap(),
            Point2::new(0.0, 0.0),
            epsilon = 0.0001,
        );

        let projected = view.screen_to_map(Point2::new(0.0, 0.0));
        assert!(projected.is_none());

        assert_abs_diff_eq!(
            view.screen_to_map(Point2::new(100.0, 100.0)).unwrap(),
            Point2::new(25.0, -35.35),
            epsilon = 0.1,
        );
    }

    #[test]
    fn map_to_scene() {
        let view = test_view().with_size(Size::new(100.0, 100.0));
        let point = nalgebra::Point3::new(-50.0, 50.0, 0.0).to_homogeneous();
        let transform = view.map_to_scene_transform().unwrap();
        let projected = transform * point;

        assert_abs_diff_eq!(
            projected.unscale(projected.w),
            nalgebra::Point3::new(-1.0, 1.0, 0.388).to_homogeneous(),
            epsilon = 0.01
        );

        let point = nalgebra::Point3::new(0.0, 0.0, 0.0).to_homogeneous();
        let transform = view.map_to_scene_transform().unwrap();
        let projected = transform * point;

        assert_abs_diff_eq!(
            projected.unscale(projected.w),
            nalgebra::Point3::new(0.0, 0.0, 0.3888).to_homogeneous(),
            epsilon = 0.01
        );
    }

    #[test]
    fn map_to_screen() {
        let view = test_view().with_size(Size::new(100.0, 100.0));

        // Test center point (0, 0) should map to center of screen
        let screen_point = view.map_to_screen(Point2::new(0.0, 0.0)).unwrap();
        assert_abs_diff_eq!(screen_point, Point2::new(50.0, 50.0), epsilon = 0.01);

        // Test round-trip: map -> screen -> map
        let original_map_point = Point2::new(-25.0, 25.0);
        let screen_point = view.map_to_screen(original_map_point).unwrap();
        let recovered_map_point = view.screen_to_map(screen_point).unwrap();

        assert_abs_diff_eq!(original_map_point, recovered_map_point, epsilon = 0.01);

        // Test another round-trip with different point
        let original_map_point = Point2::new(10.0, -15.0);
        let screen_point = view.map_to_screen(original_map_point).unwrap();
        let recovered_map_point = view.screen_to_map(screen_point).unwrap();

        assert_abs_diff_eq!(original_map_point, recovered_map_point, epsilon = 0.01);
    }

    #[test]
    fn map_to_screen_out_of_bounds() {
        let view = test_view().with_size(Size::new(100.0, 100.0));

        // Test point that should be outside screen bounds (far left)
        let out_of_bounds_point = Point2::new(-200.0, 0.0);
        let screen_point = view.map_to_screen_clipped(out_of_bounds_point);
        assert!(screen_point.is_none());

        // Test point that should be outside screen bounds (far right)
        let out_of_bounds_point = Point2::new(200.0, 0.0);
        let screen_point = view.map_to_screen_clipped(out_of_bounds_point);
        assert!(screen_point.is_none());

        // Test point that should be outside screen bounds (far up)
        let out_of_bounds_point = Point2::new(0.0, 200.0);
        let screen_point = view.map_to_screen_clipped(out_of_bounds_point);
        assert!(screen_point.is_none());

        // Test point that should be outside screen bounds (far down)
        let out_of_bounds_point = Point2::new(0.0, -200.0);
        let screen_point = view.map_to_screen_clipped(out_of_bounds_point);
        assert!(screen_point.is_none());
    }

    #[test]
    fn map_geo_to_screen() {
        let view = MapView::new(&latlon!(0.0, 0.0), 1.0).with_size(Size::new(100.0, 100.0));

        // Test round-trip: screen -> geo -> screen
        let original_screen_point = Point2::new(25.0, 75.0);
        let geo_point = view.screen_to_map_geo(original_screen_point).unwrap();
        let recovered_screen_point = view.map_geo_to_screen(&geo_point).unwrap();
        assert_abs_diff_eq!(
            original_screen_point,
            recovered_screen_point,
            epsilon = 0.01
        );

        // Test round-trip: geo -> screen -> geo
        let original_geo_point = latlon!(0.001, 0.001);
        let screen_point = view.map_geo_to_screen(&original_geo_point).unwrap();
        let recovered_geo_point = view.screen_to_map_geo(screen_point).unwrap();
        assert_abs_diff_eq!(original_geo_point, recovered_geo_point, epsilon = 0.0001);
    }
}
