use crate::view::{MapDimension, MapView};
use galileo_types::cartesian::CartesianPoint3d;
use galileo_types::geo::Crs;

const R: f64 = 6_378_137.0;

#[derive(Clone, Copy, Default, PartialEq)]
pub(crate) struct Globe {
    x: f64,
    y: f64,
    blend: f64,
}

impl Globe {
    pub(crate) fn for_view(view: &MapView) -> Self {
        if view.dimension() == MapDimension::TwoD {
            return Self::default();
        }
        let Some(center) = view.projected_position() else {
            return Self::default();
        };
        if view.crs() != &Crs::EPSG3857 {
            return Self::default();
        }
        let span = view.size().height().min(view.size().width()) * view.resolution();
        let t = (span / R - 0.6).clamp(0.0, 1.0);
        if t == 0.0 {
            return Self::default();
        }
        Self {
            x: center.x(),
            y: center.y(),
            blend: t * t * (3.0 - 2.0 * t),
        }
    }

    pub(crate) fn active(self) -> bool {
        self.blend > 0.0
    }

    pub(crate) fn project(self, point: [f32; 3]) -> [f32; 3] {
        if self.blend == 0.0 {
            return point;
        }
        let [x, y, z] = point.map(f64::from);
        let (sin_lon, cos_lon) = ((x - self.x) / R).sin_cos();
        let (sin_lat, cos_lat) = ((y / R).sinh().atan()).sin_cos();
        let (north, up) = ((self.y / R).sinh().atan()).sin_cos();
        let radius = R + z;
        let sphere = [
            self.x + radius * cos_lat * sin_lon,
            self.y + radius * (up * sin_lat - north * cos_lat * cos_lon),
            radius * (north * sin_lat + up * cos_lat * cos_lon) - R,
        ];
        std::array::from_fn(|i| {
            (f64::from(point[i]) * (1.0 - self.blend) + sphere[i] * self.blend) as f32
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{Globe, R};
    #[test]
    fn zoom_blends_only_at_world_scale() {
        use crate::view::MapView;
        use galileo_types::cartesian::{Point2, Size};
        let view = MapView::new_projected(&Point2::new(0.0, 0.0), 100.0)
            .with_size(Size::new(1000.0, 1000.0));
        assert_eq!(Globe::for_view(&view).blend, 0.0);
        let middle = Globe::for_view(&view.with_resolution(R * 1.1 / 1000.0));
        assert!((middle.blend - 0.5).abs() < 1e-10);
        assert_eq!(Globe::for_view(&view.with_resolution(19000.0)).blend, 1.0);
    }

    #[test]
    fn screen_coordinates_round_trip_on_globe() {
        use crate::view::MapView;
        use galileo_types::cartesian::{CartesianPoint2d, Point2, Size};
        let view = MapView::new_projected(&Point2::new(0.0, 0.0), 19_000.0)
            .with_size(Size::new(1000.0, 800.0));
        let position = Point2::new(1_000_000.0, 800_000.0);
        let screen = view.map_to_screen(position).unwrap();
        let recovered = view.screen_to_map(screen).unwrap();
        assert!((recovered.x() - position.x()).abs() < 10_000.0);
        assert!((recovered.y() - position.y()).abs() < 10_000.0);
    }

    #[test]
    fn screen_coordinates_round_trip_at_high_latitude_and_date_line() {
        use crate::view::MapView;
        use galileo_types::cartesian::{CartesianPoint2d, Point2, Size};
        let r = super::R;
        let x = 179.0_f64.to_radians() * r;
        let y = r * 70.0_f64.to_radians().tan().asinh();
        let view = MapView::new_projected(&Point2::new(x, y), 19_000.0)
            .with_size(Size::new(1000.0, 800.0));
        let position = Point2::new(x + 200_000.0, y - 100_000.0);
        let screen = view.map_to_screen(position).unwrap();
        let recovered = view.screen_to_map(screen).unwrap();
        assert!((recovered.x() - position.x()).abs() < 15_000.0);
        assert!((recovered.y() - position.y()).abs() < 15_000.0);
    }

    #[test]
    fn dimension_controls_globe_and_tilt() {
        use crate::{MapDimension, MapView};
        use galileo_types::cartesian::{Point2, Size};
        let view = MapView::new_projected(&Point2::new(0.0, 0.0), 19_000.0)
            .with_size(Size::new(1000.0, 800.0))
            .with_rotation_x(0.5);
        let flat = view.with_dimension(MapDimension::TwoD);
        assert!(!Globe::for_view(&flat).active());
        assert_eq!(flat.with_rotation_x(0.5).rotation_x(), 0.0);
        let globe = flat
            .with_dimension(MapDimension::ThreeD)
            .with_rotation_x(0.5);
        assert!(Globe::for_view(&globe).active());
        assert_eq!(globe.rotation_x(), 0.5);
        assert!(Globe::for_view(&globe.with_dimension(MapDimension::Auto)).active());
    }

    #[test]
    fn wraps_at_date_line_and_keeps_altitude() {
        let globe = Globe {
            blend: 1.0,
            ..Default::default()
        };
        let edge = (std::f64::consts::PI * R) as f32;
        let a = globe.project([edge, 0., 0.]);
        let b = globe.project([-edge, 0., 0.]);
        assert!((a[0] - b[0]).abs() < 3.);
        assert!((a[2] + 2. * R as f32).abs() < 2.);
        assert_eq!(globe.project([0., 0., 500.]), [0., 0., 500.]);
        assert_eq!(Globe::default().project([edge, 0., 1.]), [edge, 0., 1.]);
    }
}
