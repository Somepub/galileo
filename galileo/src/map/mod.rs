use std::{sync::Arc, time::Duration};

use galileo_types::cartesian::Size;
use parking_lot::{RwLock, RwLockReadGuard, RwLockWriteGuard};
use web_time::SystemTime;

use crate::layer::Layer;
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
    messenger: Option<Box<dyn Messenger + Send + Sync + 'static>>,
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
            messenger,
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
            messenger.map(|messenger| Box::new(messenger) as Box<dyn Messenger + Send + Sync>);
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
