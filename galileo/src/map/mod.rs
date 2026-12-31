use std::{sync::Arc, time::Duration};

use galileo_types::cartesian::{CartesianPoint2d, CartesianPoint3d, Point2, Size};
use parking_lot::{RwLock, RwLockReadGuard, RwLockWriteGuard};
use web_time::SystemTime;

use crate::layer::Layer;
use crate::layer::scene_layer::TerrainSurface;
use crate::messenger::Messenger;
use crate::view::MapView;

mod builder;
mod layer_collection;

pub use builder::MapBuilder;
pub use layer_collection::LayerCollection;

/// Shared map type alias.
pub type SharedMap = Arc<RwLock<Map>>;
/// Read guard for the map.
pub type MapReadGuard<'a> = RwLockReadGuard<'a, Map>;
/// Write guard for the map.
pub type MapWriteGuard<'a> = RwLockWriteGuard<'a, Map>;

const FRAME_DURATION: Duration = Duration::from_millis(16);

/// Map specifies a set of layers, and the view that should be rendered.
pub struct Map {
    view: MapView,
    layers: LayerCollection,
    messenger: Option<Arc<dyn Messenger + Send + Sync + 'static>>,
    animation: Option<AnimationParameters>,
}

struct AnimationParameters {
    start_view: MapView,
    end_view: MapView,
    start_time: SystemTime,
    duration: Duration,
}

impl Map {
    /// Creates a new map.
    pub fn new(
        view: MapView,
        layers: Vec<Box<dyn Layer>>,
        messenger: Option<Box<dyn Messenger + Send + Sync + 'static>>,
    ) -> Self {
        Self {
            view,
            layers: layers.into(),
            messenger: messenger.map(Arc::from),
            animation: None,
        }
    }

    /// Converts the map into a thread-safe(?) shared map.
    pub fn into_shared(self) -> SharedMap {
        Arc::new(RwLock::new(self))
    }

    /// Current view of the map.
    pub fn view(&self) -> &MapView {
        &self.view
    }

    /// Returns the visible terrain surface, if one is available.
    pub fn terrain_surface(&self) -> Option<Arc<TerrainSurface>> {
        (self.view.dimension() == crate::MapDimension::ThreeD)
            .then(|| {
                self.layers
                    .iter_visible()
                    .find_map(|layer| layer.terrain_surface(self.view.crs()))
            })
            .flatten()
    }

    /// Projects a map position onto the screen using the current terrain elevation.
    pub fn map_to_screen(&self, position: Point2) -> Option<Point2> {
        let height = self
            .terrain_elevation(position.x(), position.y())
            .unwrap_or(0.0);
        self.view
            .map_to_screen_at_elevation(position, f64::from(height))
    }

    /// Converts a screen point to map coordinates, accounting for available terrain.
    pub fn screen_to_map(&self, screen: Point2) -> Option<Point2> {
        if let Some(surface) = self.terrain_surface() {
            self.view.screen_to_map_on_terrain(screen, &surface)
        } else {
            self.view.screen_to_map(screen)
        }
    }

    fn terrain_elevation(&self, x: f64, y: f64) -> Option<f32> {
        self.terrain_surface()?.elevation_at(x, y)
    }

    fn update_camera_elevation(&mut self) {
        let Some(position) = self.view.projected_position() else {
            return;
        };
        let elevation = if self.view.dimension() == crate::MapDimension::ThreeD {
            self.terrain_surface().map_or(0.0, |surface| {
                // Keeps the elevation while the terrain below the camera is loading, otherwise the map would jump.
                surface
                    .elevation_at(position.x(), position.y())
                    .map_or(position.z(), f64::from)
            })
        } else {
            0.0
        };
        if (position.z() - elevation).abs() > 0.01 {
            self.view = self.view.with_center_elevation(elevation);
        }
    }

    /// Returns the list of map's layers.
    pub fn layers(&self) -> &LayerCollection {
        &self.layers
    }

    /// Returns a mutable reference to the list of map's layers.
    pub fn layers_mut(&mut self) -> &mut LayerCollection {
        &mut self.layers
    }

    /// Adds a new layer to the map.
    pub fn add_layer<T>(&mut self, layer: Arc<RwLock<T>>)
    where
        T: Layer + 'static,
    {
        if let Some(messenger) = &self.messenger {
            layer.write().set_messenger(messenger.clone());
        }
        self.layers.push(layer);
        if let Some(messenger) = &self.messenger {
            messenger.request_redraw();
        }
    }

    /// Changes the view of the map to the given one.
    pub fn set_view(&mut self, view: MapView) {
        self.animation = None;
        self.view = view;

        if let Some(messenger) = &self.messenger {
            messenger.request_redraw();
        }
    }

    /// Calls [`Layer::prepare`] method on all the layers with the current map view.
    /// Used to preload layer data before the map is rendered.
    pub fn load_layers(&self) {
        for layer in self.layers.iter_visible() {
            layer.prepare(&self.view);
        }
    }

    /// Invalidates device-specific resources retained by all map layers.
    ///
    /// Call this before rendering the map with a newly created GPU device. Layer data remains
    /// available and is repacked or reloaded on subsequent frames.
    pub fn reset_renderer_cache(&mut self) {
        for layer in self.layers.iter_mut() {
            layer.reset_renderer_cache();
        }
    }

    /// Request redraw of the map.
    pub fn redraw(&self) {
        if let Some(messenger) = &self.messenger {
            messenger.request_redraw();
        }
    }

    /// Update the view of the map before the rendering in case [`Map::animate_to`] was called.
    pub fn animate(&mut self) {
        let Some(animation) = &self.animation else {
            self.update_camera_elevation();
            return;
        };

        let now = SystemTime::now();
        let viewport_size = self.view.size();
        let dpi_scale_factor = self.view.dpi_scale_factor();

        let k = now
            .duration_since(animation.start_time)
            .unwrap_or_default()
            .as_millis() as f64
            / animation.duration.as_millis() as f64;

        if k >= 1.0 {
            let animation = self
                .animation
                .take()
                .expect("the value was removed unexpectedly");

            self.view = animation
                .end_view
                .with_size(viewport_size)
                .with_dpi_scale_factor(dpi_scale_factor);
        } else {
            self.view = animation
                .start_view
                .interpolate(&animation.end_view, k)
                .with_size(viewport_size)
                .with_dpi_scale_factor(dpi_scale_factor);
        }

        self.update_camera_elevation();
        self.redraw();
    }

    /// Target view of the current animation.
    pub fn target_view(&self) -> &MapView {
        self.animation
            .as_ref()
            .map(|animation| &animation.end_view)
            .unwrap_or(&self.view)
    }

    /// Request a gradual change of the map view to the specified view.
    pub fn animate_to(&mut self, target: MapView, duration: Duration) {
        let target = target
            .with_size(self.view.size())
            .with_dpi_scale_factor(self.view.dpi_scale_factor());
        self.animation = Some(AnimationParameters {
            start_view: self.view.clone(),
            end_view: target,
            start_time: SystemTime::now() - FRAME_DURATION,
            duration,
        });
    }

    /// Set the size of the map.
    pub fn set_size(&mut self, new_size: Size) {
        self.view = self.view.with_size(new_size);
    }

    /// Sets the new event messenger for the map.
    pub fn set_messenger(&mut self, messenger: Option<impl Messenger + Send + Sync + 'static>) {
        self.messenger =
            messenger.map(|messenger| Arc::new(messenger) as Arc<dyn Messenger + Send + Sync>);
    }

    /// Removes the current messenger from the map.
    pub fn clear_messenger(&mut self) {
        self.messenger = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use galileo_types::cartesian::Size;
    use galileo_types::latlon;

    #[test]
    fn resize_during_camera_animation_keeps_current_viewport() {
        let mut map = MapBuilder::default()
            .with_position(latlon!(59.4, 24.7))
            .with_z_level(8)
            .build();
        map.set_size(Size::new(400.0, 800.0));
        map.set_view(map.view().clone().with_dpi_scale_factor(2.0));

        let target = map
            .view()
            .clone()
            .with_position(&latlon!(48.8, 2.3))
            .with_resolution(map.view().resolution() * 0.5);
        map.animate_to(target, Duration::from_secs(10));
        map.set_size(Size::new(720.0, 900.0));

        let animation = map.animation.as_mut().expect("animation was created");
        animation.start_time = SystemTime::now() - Duration::from_secs(5);
        map.animate();
        assert_eq!(map.view().size(), Size::new(720.0, 900.0));
        assert_eq!(map.view().dpi_scale_factor(), 2.0);

        let animation = map.animation.as_mut().expect("animation is still active");
        animation.start_time = SystemTime::now() - Duration::from_secs(11);
        map.animate();
        assert_eq!(map.view().size(), Size::new(720.0, 900.0));
        assert_eq!(map.view().dpi_scale_factor(), 2.0);
    }
}

#[cfg(all(test, feature = "scene-3d"))]
mod terrain_tests {
    use super::Map;
    use crate::{
        MapDimension, MapView,
        decoded_image::DecodedImage,
        layer::scene_layer::{SceneLayer, TerrainGrid, TerrainTile},
    };
    use galileo_types::{
        cartesian::{CartesianPoint2d, Point2, Rect, Size},
        geo::Crs,
    };
    use std::sync::Arc;

    fn terrain_map(dimension: MapDimension) -> Map {
        let grid = TerrainGrid::new(
            Rect::new(-1000.0, -1000.0, 1000.0, 1000.0),
            2,
            2,
            vec![100.0, 200.0, 250.0, 350.0],
        )
        .unwrap();
        let image = DecodedImage::from_raw(vec![255; 4], Size::new(1, 1)).unwrap();
        let scene = SceneLayer::new(Crs::EPSG3857);
        scene.set_terrain(vec![TerrainTile::new(grid, Arc::new(image))]);
        let view = MapView::new_projected(&Point2::new(0.0, 0.0), 1.0)
            .with_size(Size::new(800.0, 600.0))
            .with_dimension(dimension)
            .with_rotation(0.7, 0.2)
            .with_center_elevation(225.0);
        Map::new(view, vec![Box::new(scene)], None)
    }

    #[test]
    fn terrain_projection_and_picking_round_trip() {
        let map = terrain_map(MapDimension::ThreeD);
        let snapshot = map.view().with_terrain_surface(map.terrain_surface());
        for point in [
            Point2::new(0.0, 0.0),
            Point2::new(150.0, 80.0),
            Point2::new(-120.0, -50.0),
        ] {
            let screen = map.map_to_screen(point).unwrap();
            let recovered = map.screen_to_map(screen).unwrap();
            assert!((recovered.x() - point.x()).hypot(recovered.y() - point.y()) < 0.1);
            let ui_screen = snapshot.map_to_screen(point).unwrap();
            assert!((ui_screen.x() - screen.x()).hypot(ui_screen.y() - screen.y()) < 0.001);
            let ui_point = snapshot.screen_to_map(screen).unwrap();
            assert!((ui_point.x() - point.x()).hypot(ui_point.y() - point.y()) < 0.1);
        }
    }

    #[test]
    fn two_dimensional_views_ignore_terrain() {
        let map = terrain_map(MapDimension::TwoD);
        let point = Point2::new(50.0, 30.0);
        assert!(map.terrain_surface().is_none());
        let screen = map.map_to_screen(point).unwrap();
        let plane = map.view().map_to_screen_at_elevation(point, 0.0).unwrap();
        assert_eq!(screen, plane);
    }
}
