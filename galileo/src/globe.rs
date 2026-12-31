//! Projection of Web Mercator coordinates onto a globe.
//!
//! The same projection runs in `render/wgpu/shaders/view.wgsl`. Every layer goes through one of the two, so
//! rendered features, labels and picking agree with each other. Keep the two implementations in step.

use std::f64::consts::{FRAC_PI_2, PI};

use galileo_types::cartesian::{CartesianPoint2d, CartesianPoint3d, Point2, Rect, Size};
use galileo_types::geo::Crs;
use nalgebra::{Rotation3, Vector3};

use crate::view::{MapDimension, MapView};

const R: f64 = 6_378_137.0;
/// Half of the width of the Web Mercator world.
pub(crate) const HALF_WORLD: f64 = PI * R;
/// Mercator ordinate (in radians) from which vertices snap to the pole, closing the gap above 85.05 degrees.
const POLE_SNAP: f64 = PI - 1e-4;
/// Longest edge, in map units, which is drawn as a straight chord of the globe.
pub(crate) const MAX_EDGE: f64 = 2.0 * HALF_WORLD / 128.0;

/// The view height as an angle on the globe at which the map starts to bend, and at which it is a full sphere.
/// The visible part of the world is almost flat here, so the change of the projection is hard to notice.
const BLEND_SPAN: (f64, f64) = (0.2, 0.45);
/// View height in earth radii between which the size of the globe stops following the Mercator scale.
const SCALE_SPAN: (f64, f64) = (0.5, 2.0);

/// Projection state of the globe for one view. Inactive by default, which leaves the map flat.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct Globe {
    center: [f64; 2],
    sin_lat: f64,
    cos_lat: f64,
    /// 0 for a flat map, 1 for a sphere.
    blend: f64,
    /// Radius of the globe in map units.
    radius: f64,
    /// Camera position relative to the center of the globe, in radii.
    eye: [f64; 3],
    rotation_x: f64,
    rotation_z: f64,
    /// Map units per pixel.
    pixel: f64,
    size: [f64; 2],
}

fn smoothstep(from: f64, to: f64, value: f64) -> f64 {
    let t = ((value - from) / (to - from)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Moves `x` into the primary copy of the world.
pub(crate) fn wrap_x(x: f64) -> f64 {
    if (-HALF_WORLD..=HALF_WORLD).contains(&x) {
        x
    } else {
        (x + HALF_WORLD).rem_euclid(2.0 * HALF_WORLD) - HALF_WORLD
    }
}

impl Globe {
    pub(crate) fn for_view(view: &MapView) -> Self {
        if !cfg!(feature = "scene-3d")
            || view.dimension() == MapDimension::TwoD
            || view.crs() != &Crs::EPSG3857
            || view.size().is_zero()
        {
            return Self::default();
        }
        let Some(center) = view.projected_position() else {
            return Self::default();
        };
        let pixel = view.pixel_size();
        let span = view.size().height() * pixel / R;
        // Avoids trigonometry for the common case of a zoomed in map.
        if span <= BLEND_SPAN.0 {
            return Self::default();
        }

        let y = center.y().clamp(-HALF_WORLD, HALF_WORLD) / R;
        let (sin_lat, cos_lat) = (y.tanh(), y.cosh().recip());
        let scale = smoothstep(SCALE_SPAN.0.ln(), SCALE_SPAN.1.ln(), span.ln());
        let radius = R * cos_lat.powf(scale - 1.0);
        let blend = smoothstep(BLEND_SPAN.0, BLEND_SPAN.1, span * R / radius);
        if blend == 0.0 {
            return Self::default();
        }

        let mut globe = Self {
            center: [center.x(), center.y()],
            sin_lat,
            cos_lat,
            blend,
            radius,
            eye: [0.0; 3],
            rotation_x: view.rotation_x(),
            rotation_z: view.rotation_z(),
            pixel,
            size: [view.size().width(), view.size().height()],
        };
        let eye = globe.to_map_axes(Vector3::new(0.0, 0.0, view.size().half_height() * pixel));
        globe.eye = [
            eye.x / radius,
            eye.y / radius,
            (eye.z + center.z()) / radius + 1.0,
        ];
        globe
    }

    pub(crate) fn active(&self) -> bool {
        self.blend > 0.0
    }

    pub(crate) fn blend(&self) -> f64 {
        self.blend
    }

    /// Values of `globe_center` and `globe_eye` of the view uniform.
    pub(crate) fn uniform(&self) -> [[f32; 4]; 2] {
        [
            [self.center[0], self.center[1], self.sin_lat, self.cos_lat].map(|v| v as f32),
            [self.eye[0], self.eye[1], self.eye[2], self.radius].map(|v| v as f32),
        ]
    }

    /// Vectors from the center to the right and to the top edges of the screen, and from the camera to the center of
    /// the screen, in units of one half of the height of the screen.
    pub(crate) fn camera_axes(&self) -> [[f32; 4]; 3] {
        [
            Vector3::new(self.size[0] / self.size[1], 0.0, 0.0),
            Vector3::new(0.0, 1.0, 0.0),
            Vector3::new(0.0, 0.0, -1.0),
        ]
        .map(|axis| {
            let axis = self.to_map_axes(axis).cast::<f32>();
            [axis.x, axis.y, axis.z, 0.0]
        })
    }

    /// Rotates a vector from the camera axes to the map axes.
    fn to_map_axes(self, vector: Vector3<f64>) -> Vector3<f64> {
        let tilt = Rotation3::from_axis_angle(&Vector3::x_axis(), self.rotation_x);
        let turn = Rotation3::from_axis_angle(&Vector3::z_axis(), -self.rotation_z);
        turn * (tilt * vector)
    }

    /// Direction from the center of the globe to the map position.
    fn normal(&self, x: f64, y: f64) -> [f64; 3] {
        let (sin_lon, cos_lon) = ((x - self.center[0]) / R).sin_cos();
        let y = y / R;
        let (sin_lat, cos_lat) = if y.abs() >= POLE_SNAP {
            (y.signum(), 0.0)
        } else {
            (y.tanh(), y.cosh().recip())
        };
        [
            cos_lat * sin_lon,
            self.cos_lat * sin_lat - self.sin_lat * cos_lat * cos_lon,
            self.sin_lat * sin_lat + self.cos_lat * cos_lat * cos_lon,
        ]
    }

    /// Projects map coordinates. The result is relative to the center of the view.
    pub(crate) fn project(&self, x: f64, y: f64, z: f64) -> [f64; 3] {
        let normal = self.normal(x, y);
        // Elevations are given in Mercator units, which are stretched by the latitude.
        let height = z * self.radius / R / (y / R).cosh();
        let radius = self.radius + height;
        let sphere = [
            normal[0] * radius,
            normal[1] * radius,
            normal[2] * radius - self.radius,
        ];
        let flat = [wrap_x(x - self.center[0]), y - self.center[1], z];
        std::array::from_fn(|i| flat[i] + (sphere[i] - flat[i]) * self.blend)
    }

    /// Height of the map position above the horizon plane. Positions with negative values are hidden by the globe.
    pub(crate) fn horizon(&self, x: f64, y: f64) -> f64 {
        let normal = self.normal(x, y);
        let above = normal[0] * self.eye[0] + normal[1] * self.eye[1] + normal[2] * self.eye[2];
        // A partially bent map is cut at the meridian opposite to the center. The cut is never in sight.
        let cos_lon = ((x - self.center[0]) / R).cos();
        let flat = 1.0 - (-cos_lon - 0.9).max(0.0) * 40.0;
        (above - 1.0) * self.blend + self.flat_horizon() * flat
    }

    /// Extends the horizon of a partially bent map, which reaches further than the one of a sphere.
    fn flat_horizon(&self) -> f64 {
        (1.0 - self.blend).powi(4)
    }

    /// Distance from the camera, in pixels, beyond which nothing on the globe is visible.
    pub(crate) fn far_plane(&self, flat: f64) -> f64 {
        let distance = Vector3::from(self.eye).norm_squared() - 1.0;
        let limb = distance.max(0.0).sqrt() * self.radius / self.pixel * 1.05;
        flat.max(flat + (limb - flat) * self.blend)
    }

    /// Point of the sphere under the screen position.
    pub(crate) fn pick(&self, screen: Point2) -> Option<Point2> {
        let [x, y] = self.pick_relative(screen)?;
        Some(Point2::new(wrap_x(self.center[0] + x), y))
    }

    /// Same as [`Self::pick`], but `x` is relative to the center of the view.
    fn pick_relative(&self, screen: Point2) -> Option<[f64; 2]> {
        let [width, height] = self.size;
        let ray = self
            .to_map_axes(Vector3::new(
                screen.x() - width / 2.0,
                height / 2.0 - screen.y(),
                -height / 2.0,
            ))
            .normalize();
        let eye = Vector3::from(self.eye);
        let along = eye.dot(&ray);
        let discriminant = along * along - eye.norm_squared() + 1.0;
        if discriminant < 0.0 {
            return None;
        }
        let distance = -along - discriminant.sqrt();
        if distance < 0.0 {
            return None;
        }
        let point = eye + ray * distance;
        let sin_lat = self.cos_lat * point.y + self.sin_lat * point.z;
        let y = sin_lat.clamp(-1.0, 1.0).atanh() * R;
        if y.abs() > HALF_WORLD {
            return None;
        }
        let lon = point
            .x
            .atan2(self.cos_lat * point.z - self.sin_lat * point.y);
        Some([lon * R, y])
    }

    /// Size of a map unit at the center of the view, relative to the flat map.
    pub(crate) fn center_scale(&self) -> f64 {
        1.0 + (self.cos_lat * self.radius / R - 1.0) * self.blend
    }

    /// Largest size of a map unit within the bounds, relative to the flat map.
    pub(crate) fn max_scale(&self, bounds: Rect) -> f64 {
        let nearest = if bounds.y_min() > 0.0 {
            bounds.y_min()
        } else {
            bounds.y_max().min(0.0)
        };
        let scale = self.radius / R / (nearest / R).cosh();
        1.0 + (scale - 1.0) * self.blend
    }

    /// Bounds of the visible part of the sphere. `x` may exceed the world, but never by more than its width.
    pub(crate) fn visible_bounds(&self) -> Rect {
        if self.blend < 1.0 {
            return self.cap_bounds();
        }
        self.outline_bounds().unwrap_or_else(|| self.cap_bounds())
    }

    /// Bounds of the edge of the screen, if the globe covers it and no pole is in sight.
    fn outline_bounds(&self) -> Option<Rect> {
        if [-HALF_WORLD, HALF_WORLD]
            .iter()
            .any(|y| self.horizon(self.center[0], *y) > 0.0)
        {
            return None;
        }
        const STEPS: u32 = 8;
        let [width, height] = self.size;
        let mut bounds: Option<Rect> = None;
        for step in 0..=STEPS {
            let k = f64::from(step) / f64::from(STEPS);
            for screen in [
                Point2::new(width * k, 0.0),
                Point2::new(width * k, height),
                Point2::new(0.0, height * k),
                Point2::new(width, height * k),
            ] {
                let [x, y] = self.pick_relative(screen)?;
                let point = Rect::new(x, y, x, y);
                bounds = Some(bounds.map_or(point, |bounds| bounds.merge(point)));
            }
        }
        let bounds = bounds?;
        let margin = bounds.width().max(bounds.height()) * 0.05;
        Some(Rect::new(
            self.center[0] + bounds.x_min() - margin,
            (bounds.y_min() - margin).max(-HALF_WORLD),
            self.center[0] + bounds.x_max() + margin,
            (bounds.y_max() + margin).min(HALF_WORLD),
        ))
    }

    /// Bounds of the part of the sphere in front of the horizon.
    fn cap_bounds(&self) -> Rect {
        let eye = Vector3::from(self.eye);
        let distance = eye.norm().max(1.0);
        let horizon = (1.0 - self.flat_horizon() / self.blend) / distance;
        let angle = horizon.clamp(-1.0, 1.0).acos();
        let eye = eye / distance;
        let lat = (self.cos_lat * eye.y + self.sin_lat * eye.z)
            .clamp(-1.0, 1.0)
            .asin();
        let lon = eye.x.atan2(self.cos_lat * eye.z - self.sin_lat * eye.y);
        let to_y = |lat: f64| {
            if lat.abs() >= FRAC_PI_2 {
                HALF_WORLD * lat.signum()
            } else {
                (lat.sin().atanh() * R).clamp(-HALF_WORLD, HALF_WORLD)
            }
        };
        let half_width = if lat.abs() + angle >= FRAC_PI_2 {
            HALF_WORLD
        } else {
            (angle.sin() / lat.cos()).clamp(0.0, 1.0).asin() * R
        };
        let x = self.center[0] + lon * R;
        Rect::new(
            x - half_width,
            to_y(lat - angle),
            x + half_width,
            to_y(lat + angle),
        )
    }
}

/// Returns a check whether a part of a map rectangle may be visible on the globe.
pub(crate) fn visibility_check<'a>(
    view: &'a MapView,
    globe: &'a Globe,
) -> Option<impl Fn(Rect) -> bool + 'a> {
    const STEPS: u32 = 4;
    // Parts of a rectangle can be visible while the samples next to them are just behind the horizon.
    const HORIZON_TOLERANCE: f64 = -0.1;

    let transform = view.globe_to_scene_transform(globe)?;
    let size: Size = view.size();
    Some(move |bounds: Rect| {
        let mut on_screen: Option<Rect> = None;
        for row in 0..=STEPS {
            let y = bounds.y_min() + bounds.height() * f64::from(row) / f64::from(STEPS);
            for col in 0..=STEPS {
                let x = bounds.x_min() + bounds.width() * f64::from(col) / f64::from(STEPS);
                if globe.horizon(x, y) < HORIZON_TOLERANCE {
                    continue;
                }
                let Some(screen) = view.scene_to_screen(&transform, globe.project(x, y, 0.0))
                else {
                    continue;
                };
                let point = Rect::new(screen.x(), screen.y(), screen.x(), screen.y());
                on_screen = Some(on_screen.map_or(point, |rect| rect.merge(point)));
            }
        }
        on_screen.is_some_and(|rect| {
            // The edges of the rectangle are curved between the samples.
            let (dx, dy) = (rect.width() * 0.05, rect.height() * 0.05);
            rect.x_max() + dx >= 0.0
                && rect.x_min() - dx <= size.width()
                && rect.y_max() + dy >= 0.0
                && rect.y_min() - dy <= size.height()
        })
    })
}

#[cfg(all(test, feature = "scene-3d"))]
mod tests {
    use galileo_types::latlon;

    use super::*;
    use crate::tile_schema::{TileSchemaBuilder, WrappingTileIndex};

    /// Creates a view with the given height in earth radii.
    fn view(lat: f64, lon: f64, span: f64, tilt: f64) -> MapView {
        MapView::new(&latlon!(lat, lon), span * R / 600.0)
            .with_size(Size::new(900.0, 600.0))
            .with_rotation(tilt, 0.4)
    }

    fn views() -> impl Iterator<Item = MapView> {
        let spans = [0.22, 0.3, 0.44, 0.7, 1.0, 1.7, 3.0];
        [(0.0, 0.0), (59.4, 24.7), (-45.0, 179.5), (80.0, -170.0)]
            .into_iter()
            .flat_map(move |(lat, lon)| {
                spans
                    .into_iter()
                    .flat_map(move |span| [0.0, 0.6].map(|tilt| view(lat, lon, span, tilt)))
            })
    }

    fn map_distance(a: Point2, b: Point2) -> f64 {
        let dx = wrap_x(a.x() - b.x());
        dx.hypot(a.y() - b.y())
    }

    #[test]
    fn zoomed_in_and_two_dimensional_views_are_flat() {
        let view = view(59.4, 24.7, 0.1, 0.0);
        assert!(!Globe::for_view(&view).active());
        let world = view.with_resolution(3.0 * R / 600.0);
        assert!(Globe::for_view(&world).active());
        assert!(!Globe::for_view(&world.with_dimension(MapDimension::TwoD)).active());
    }

    #[test]
    fn picking_round_trips() {
        let mut picked = 0;
        for view in views() {
            for x in (50..900).step_by(100) {
                for y in (50..600).step_by(100) {
                    let screen = Point2::new(f64::from(x), f64::from(y));
                    let Some(map) = view.screen_to_map(screen) else {
                        continue;
                    };
                    let Some(result) = view.map_to_screen(map) else {
                        continue;
                    };
                    picked += 1;
                    // The center of a flat map is aligned to pixels.
                    let precision = if Globe::for_view(&view).active() {
                        0.1
                    } else {
                        1.5
                    };
                    assert!(
                        (result.x() - screen.x()).hypot(result.y() - screen.y()) < precision,
                        "{screen:?} -> {map:?} -> {result:?} in {view:?}"
                    );
                }
            }
        }
        assert!(picked > 1000, "{picked}");
    }

    #[test]
    fn far_side_is_hidden() {
        let view = view(20.0, 0.0, 2.5, 0.0);
        let r = std::f64::consts::PI * R;
        assert!(view.map_to_screen(Point2::new(0.0, 0.0)).is_some());
        assert!(view.map_to_screen(Point2::new(r, 0.0)).is_none());
        assert!(view.map_to_screen(Point2::new(-r, 0.0)).is_none());
        assert!(view.screen_to_map(Point2::new(5.0, 5.0)).is_none());
    }

    #[test]
    fn projection_does_not_jump_while_zooming() {
        // Consecutive views differ by 0.5% in scale, so nothing may move by more than a few pixels.
        let points = [(59.4, 24.7), (52.0, 10.0), (45.0, 40.0), (65.0, 20.0)];
        let mut span = 0.15;
        let mut previous: Option<Vec<Option<Point2>>> = None;
        while span < 3.0 {
            let view = view(57.0, 22.0, span, 0.0);
            let current: Vec<_> = points
                .iter()
                .map(|(lat, lon)| view.map_geo_to_screen(&latlon!(*lat, *lon)))
                .collect();
            for (a, b) in previous.iter().flatten().zip(&current) {
                if let (Some(a), Some(b)) = (a, b) {
                    let radius = (a.x() - 450.0).hypot(a.y() - 300.0);
                    let moved = (a.x() - b.x()).hypot(a.y() - b.y());
                    assert!(moved < 1.0 + radius * 0.03, "{moved} at {radius}, {span}");
                }
            }
            previous = Some(current);
            span *= 1.005;
        }
    }

    #[test]
    fn dragging_and_zooming_keep_the_point_under_the_cursor() {
        for view in views() {
            let from = Point2::new(430.0, 330.0);
            let to = Point2::new(470.0, 300.0);
            let Some(grabbed) = view.screen_to_map(from) else {
                continue;
            };
            let limit = HALF_WORLD * 0.998;
            let moved = view.translate_by_pixels(from, to);
            if moved.projected_position().unwrap().y().abs() < limit {
                let screen = moved.map_to_screen(grabbed).unwrap();
                assert!(
                    (screen.x() - to.x()).hypot(screen.y() - to.y()) < 1.0,
                    "{screen:?} after a drag in {view:?}"
                );
            }
            let zoomed = view.zoom(0.9, from);
            if zoomed.projected_position().unwrap().y().abs() < limit {
                let picked = zoomed.screen_to_map(from).unwrap();
                let pixels = map_distance(picked, grabbed) / zoomed.resolution();
                assert!(pixels < 2.0, "{pixels} after a zoom in {view:?}");
            }
        }
    }

    #[test]
    fn dragging_never_gets_stuck() {
        for view in views() {
            let globe = Globe::for_view(&view);
            if !globe.active() {
                continue;
            }
            for x in (20..900).step_by(80) {
                for y in (20..600).step_by(80) {
                    let from = Point2::new(f64::from(x), f64::from(y));
                    let to = Point2::new(from.x() + 12.0, from.y() + 5.0);
                    let moved = view.translate_by_pixels(from, to);
                    let before = view.projected_position().unwrap();
                    let after = moved.projected_position().unwrap();
                    let shift = wrap_x(after.x() - before.x()).hypot(after.y() - before.y())
                        * globe.center_scale()
                        / view.resolution();
                    assert!(
                        shift > 1.0 && shift < 60.0,
                        "{shift} at {from:?} in {view:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn tiles_cover_the_visible_globe_once() {
        let schema = TileSchemaBuilder::web_mercator(0..18)
            .rect_tile_size(256)
            .build()
            .unwrap();
        for view in views() {
            let tiles: Vec<_> = schema.iter_tiles(&view).unwrap().collect();
            assert!(tiles.len() < 700, "{} tiles in {view:?}", tiles.len());
            let mut unique = tiles.clone();
            unique.sort_unstable_by_key(|tile| (tile.y, tile.x));
            unique.dedup_by_key(|tile| (tile.y, tile.x));
            assert_eq!(unique.len(), tiles.len());
            let world = 2.0 * HALF_WORLD / f64::from(1_u32 << tiles[0].z);
            for x in (5..900).step_by(35) {
                for y in (5..600).step_by(35) {
                    let screen = Point2::new(f64::from(x), f64::from(y));
                    // Everything beyond the horizon of a tilted map is covered by the sky.
                    let Some(point) = view
                        .screen_to_map(screen)
                        .filter(|point| point.y().abs() < HALF_WORLD)
                        .filter(|point| view.map_to_screen(*point).is_some())
                    else {
                        continue;
                    };
                    let index = WrappingTileIndex::new(
                        ((wrap_x(point.x()) + HALF_WORLD) / world).floor() as i32,
                        ((HALF_WORLD - point.y()) / world).floor() as i32,
                        tiles[0].z,
                    );
                    assert!(
                        tiles
                            .iter()
                            .any(|tile| (tile.x, tile.y) == (index.x, index.y)),
                        "no tile {index:?} at {screen:?} in {view:?}"
                    );
                }
            }
        }
    }
}
