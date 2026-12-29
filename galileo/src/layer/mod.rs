//! [Layers](Layer) specify a data source and the way the data should be rendered to the map.

use std::any::Any;
use std::sync::Arc;

use crate::maybe_sync::{MaybeSend, MaybeSync};
use galileo_types::geo::Crs;
use parking_lot::RwLock;

use crate::TileSchema;
use crate::layer::attribution::Attribution;
use crate::layer::scene_layer::TerrainSurface;
use crate::messenger::Messenger;
use crate::render::Canvas;
use crate::view::MapView;

pub mod attribution;
pub mod data_provider;
pub mod feature_layer;
pub mod raster_tile_layer;
pub mod scene_layer;
pub(crate) mod tiles;
pub mod vector_tile_layer;

pub use feature_layer::{FeatureId, FeatureLayer};
pub use raster_tile_layer::RasterTileLayer;
pub use vector_tile_layer::VectorTileLayer;

/// Layers specify a data source and the way the data should be rendered to the map.
///
/// There are currently 3 types of layers:
/// * [`RasterTileLayer`] - downloads prerendered tiles from an Internet source and draws them as is.
/// * [`VectorTileLayer`] - downloads vector tiles (in MVT format) from an Internet source and draws them using the
///   provided stylesheet.
/// * [`FeatureLayer`] - draws custom set of geographic objects with the given [`feature_layer::Symbol`];
pub trait Layer: MaybeSend + MaybeSync {
    /// Renders the layer to the given canvas.
    fn render(&self, view: &MapView, canvas: &mut dyn Canvas);
    /// Prepares the layer for rendering with the given `view`. The preparation may include data downloading, decoding
    /// or other asynchronous operations which cannot be awaited for during render cycle..
    fn prepare(&self, view: &MapView);
    /// Returns projected terrain elevation at a map coordinate when available.
    fn elevation_at(&self, _x: f64, _y: f64) -> Option<f32> {
        None
    }
    /// Returns an immutable surface for draping two-dimensional map features.
    fn terrain_surface(&self, _crs: &Crs) -> Option<Arc<TerrainSurface>> {
        None
    }
    /// Renders the layer with the current terrain surface, when available.
    fn render_with_terrain(
        &self,
        view: &MapView,
        canvas: &mut dyn Canvas,
        _surface: Option<&Arc<TerrainSurface>>,
    ) {
        self.render(view, canvas);
    }
    /// Sets the messenger for the layer. Messenger is used to notify the application when the layer thinks it should
    /// be updated on the screen.
    fn set_messenger(&mut self, messenger: Arc<dyn Messenger>);
    /// Invalidates GPU-backed resources retained by the layer.
    ///
    /// Implementations must keep CPU-side data and rebuild only resources tied to a renderer or
    /// device that may no longer exist.
    fn reset_renderer_cache(&mut self) {}
    #[allow(missing_docs)]
    fn trim_memory(&mut self, _aggressive: bool) {}
    /// A map stores layers as trait objects. This method can be used to convert the trait object into the concrete type.
    fn as_any(&self) -> &dyn Any;
    /// A map stores layers as trait objects. This method can be used to convert the trait object into the concrete type.
    fn as_any_mut(&mut self) -> &mut dyn Any;
    /// Tile schema of the layer if any.
    fn tile_schema(&self) -> Option<TileSchema> {
        None
    }
    /// Returns the attribution of the layer, if available.
    fn attribution(&self) -> Option<Attribution>;
    /// Returns all credits required by the layer.
    fn attributions(&self) -> Vec<Attribution> {
        self.attribution().into_iter().collect()
    }
}

impl<T: Layer + 'static> Layer for Arc<RwLock<T>> {
    fn render(&self, position: &MapView, canvas: &mut dyn Canvas) {
        self.read().render(position, canvas)
    }

    fn prepare(&self, view: &MapView) {
        self.read().prepare(view)
    }

    fn elevation_at(&self, x: f64, y: f64) -> Option<f32> {
        self.read().elevation_at(x, y)
    }

    fn terrain_surface(&self, crs: &Crs) -> Option<Arc<TerrainSurface>> {
        self.read().terrain_surface(crs)
    }

    fn render_with_terrain(
        &self,
        view: &MapView,
        canvas: &mut dyn Canvas,
        surface: Option<&Arc<TerrainSurface>>,
    ) {
        self.read().render_with_terrain(view, canvas, surface)
    }

    fn set_messenger(&mut self, messenger: Arc<dyn Messenger>) {
        self.write().set_messenger(messenger)
    }

    fn reset_renderer_cache(&mut self) {
        self.write().reset_renderer_cache()
    }

    fn trim_memory(&mut self, aggressive: bool) {
        self.write().trim_memory(aggressive)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn tile_schema(&self) -> Option<TileSchema> {
        self.read().tile_schema()
    }

    fn attribution(&self) -> Option<Attribution> {
        self.read().attribution()
    }

    fn attributions(&self) -> Vec<Attribution> {
        self.read().attributions()
    }
}

/// Used for doc-tests
#[cfg(feature = "_tests")]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct TestLayer(pub &'static str);

#[cfg(feature = "_tests")]
impl Layer for TestLayer {
    fn render(&self, _view: &MapView, _canvas: &mut dyn Canvas) {
        unimplemented!()
    }

    fn prepare(&self, _view: &MapView) {
        unimplemented!()
    }

    fn set_messenger(&mut self, _messenger: Arc<dyn Messenger>) {
        unimplemented!()
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
    fn attribution(&self) -> Option<Attribution> {
        None
    }
}
