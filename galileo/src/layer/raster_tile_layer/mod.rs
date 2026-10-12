//! Raster tile layer and its providers

use std::any::Any;
use std::sync::Arc;

use galileo_types::cartesian::Vector2;
use provider::RasterTileProvider;
use web_time::Duration;

use super::Layer;
use super::tiles::TilesContainer;
use crate::layer::attribution::Attribution;
use crate::messenger::Messenger;
use crate::render::{BundleToDraw, Canvas, RenderOptions};
use crate::tile_schema::{TileSchema, WrappingTileIndex};
use crate::view::MapView;

mod provider;
pub use provider::{RasterTileLoader, RasterTileStats, RestTileLoader};

mod builder;
pub use builder::RasterTileLayerBuilder;

#[cfg(target_arch = "wasm32")]
const FALLBACK_LEVELS: u32 = 1;

#[cfg(not(target_arch = "wasm32"))]
const FALLBACK_LEVELS: u32 = 3;

/// Raster tile layers load prerendered tile sets using [tile loader](RasterTileLoader) and render them to the map.
pub struct RasterTileLayer {
    tile_loader: Arc<dyn RasterTileLoader>,
    tile_container: Arc<TilesContainer<(), RasterTileProvider>>,
    tile_schema: TileSchema,
    messenger: Option<Arc<dyn Messenger>>,
    attribution: Option<Attribution>,
}

impl std::fmt::Debug for RasterTileLayer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RasterTileLayer")
            .field("tile_schema", &self.tile_schema)
            .finish()
    }
}

impl RasterTileLayer {
    /// Creates a new layer.
    pub fn new(
        tile_schema: TileSchema,
        tile_loader: impl RasterTileLoader + 'static,
        messenger: Option<Arc<dyn Messenger>>,
    ) -> Self {
        Self {
            tile_loader: Arc::new(tile_loader),
            tile_container: Arc::new(TilesContainer::new(
                tile_schema.clone(),
                RasterTileProvider::new(tile_schema.clone(), None),
            )),
            tile_schema,
            messenger,
            attribution: None,
        }
    }

    fn new_raw(
        tile_loader: Box<dyn RasterTileLoader>,
        tile_schema: TileSchema,
        messenger: Option<Box<dyn Messenger>>,
        attribution: Option<Attribution>,
        image_cache_bytes: Option<u64>,
    ) -> Self {
        Self {
            tile_loader: tile_loader.into(),
            tile_container: Arc::new(TilesContainer::new(
                tile_schema.clone(),
                RasterTileProvider::new(tile_schema.clone(), image_cache_bytes),
            )),
            tile_schema,
            messenger: messenger.map(|m| m.into()),
            attribution,
        }
    }

    /// Sets fade in duration for newly loaded tiles.
    pub fn set_fade_in_duration(&mut self, duration: Duration) {
        self.tile_container.set_fade_in_duration(duration);
    }

    fn visible_tile_indices(&self, view: &MapView) -> Vec<WrappingTileIndex> {
        let Some(tile_iter) = self.tile_schema.iter_tiles(view) else {
            return Vec::new();
        };

        tile_iter.collect()
    }

    fn fallback_z_levels(&self, exact_z: u32) -> Vec<u32> {
        let min_z = exact_z.saturating_sub(FALLBACK_LEVELS);
        (min_z..exact_z).collect()
    }

    fn fallback_tile_indices(&self, view: &MapView, exact_z: u32) -> Vec<WrappingTileIndex> {
        let mut result = Vec::new();

        for z in self.fallback_z_levels(exact_z) {
            let Some(iter) = self.tile_schema.iter_tiles_at_z(view, z) else {
                continue;
            };

            for index in iter {
                push_unique(&mut result, index);
            }
        }

        result
    }

    fn exact_tiles_missing(&self, indices: &[WrappingTileIndex]) -> bool {
        indices
            .iter()
            .any(|index| !self.tile_container.tile_provider.is_rendered(*index))
    }

    fn draw_tiles_by_indices(&self, indices: &[WrappingTileIndex], canvas: &mut dyn Canvas) {
        let bundles: Vec<_> = indices
            .iter()
            .filter_map(|index| self.tile_container.tile_provider.rendered_tile(*index))
            .collect();

        if bundles.is_empty() {
            return;
        }

        let to_render: Vec<_> = bundles
            .iter()
            .map(|bundle| BundleToDraw::new(&**bundle, 1.0, Vector2::default()))
            .collect();

        canvas.draw_bundles(&to_render, RenderOptions::default());
    }

    fn request_redraw(&self) {
        if let Some(messenger) = &self.messenger {
            messenger.request_redraw();
        }
    }

    async fn load_tile(
        index: WrappingTileIndex,
        tile_loader: Arc<dyn RasterTileLoader>,
        tiles: Arc<TilesContainer<(), RasterTileProvider>>,
        messenger: Option<Arc<dyn Messenger>>,
    ) {
        if !tiles.tile_provider.try_start_load() {
            return;
        }

        if tiles.tile_provider.set_loading(index) {
            tiles.tile_provider.finish_load();
            // Already loading
            return;
        }

        let load_result = tile_loader.load(index.into()).await;

        match load_result {
            Ok(decoded_image) => {
                log::trace!(
                    "Tile decoded z={} x={} y={} bytes={}",
                    index.z,
                    index.x,
                    index.y,
                    decoded_image.byte_size()
                );
                tiles.tile_provider.set_loaded(index, decoded_image);

                if let Some(messenger) = messenger {
                    messenger.request_redraw();
                }
            }
            Err(err) => {
                log::trace!(
                    "Tile load failed z={} x={} y={} error={err}",
                    index.z,
                    index.x,
                    index.y
                );
                tiles.tile_provider.set_error(index);

                if let Some(messenger) = messenger {
                    messenger.request_redraw();
                }
            }
        }

        tiles.tile_provider.finish_load();
    }

    /// Preload tiles for the given `view`.
    pub async fn load_tiles(&self, view: &MapView) {
        if let Some(iter) = self.tile_schema.iter_tiles(view) {
            for index in iter {
                let tile_provider = self.tile_loader.clone();
                let messenger = self.messenger.clone();

                Self::load_tile(index, tile_provider, self.tile_container.clone(), messenger).await;
            }
        }
    }

    /// Returns tile schema of the layer.
    pub fn tile_schema(&self) -> &TileSchema {
        &self.tile_schema
    }

    #[allow(missing_docs)]
    pub fn stats(&self) -> RasterTileStats {
        let mut stats = self.tile_container.tile_provider.stats();
        stats.displayed_tiles = self.tile_container.tiles.lock().len();
        stats
    }
}

impl Layer for RasterTileLayer {
    fn render(&self, view: &MapView, canvas: &mut dyn Canvas) {
        let exact_indices = self.visible_tile_indices(view);

        if exact_indices.is_empty() {
            return;
        }

        let needs_more_exact_pack_frames = self
            .tile_container
            .tile_provider
            .pack_tiles(&exact_indices, canvas);

        let requires_redraw = self
            .tile_container
            .update_displayed_tiles(exact_indices.clone(), ());

        let exact_z = exact_indices[0].z;
        let exact_missing = self.exact_tiles_missing(&exact_indices);

        let mut needs_more_fallback_pack_frames = false;

        if exact_missing {
            let fallback_indices = self.fallback_tile_indices(view, exact_z);

            needs_more_fallback_pack_frames = self
                .tile_container
                .tile_provider
                .pack_tiles(&fallback_indices, canvas);

            self.draw_tiles_by_indices(&fallback_indices, canvas);
        }

        let displayed_tiles = self.tile_container.tiles.lock();
        let to_render: Vec<_> = displayed_tiles
            .values()
            .map(|v| BundleToDraw::new(&*v.bundle, v.opacity, Vector2::default()))
            .collect();

        canvas.draw_bundles(&to_render, RenderOptions::default());

        if requires_redraw || needs_more_exact_pack_frames || needs_more_fallback_pack_frames {
            self.request_redraw();
        }
    }

    fn prepare(&self, view: &MapView) {
        let exact_indices = self.visible_tile_indices(view);

        if exact_indices.is_empty() {
            return;
        }

        let exact_z = exact_indices[0].z;

        for index in exact_indices {
            let tile_provider = self.tile_loader.clone();
            let container = self.tile_container.clone();
            let messenger = self.messenger.clone();

            crate::async_runtime::spawn(async move {
                Self::load_tile(index, tile_provider, container, messenger).await;
            });
        }

        for fallback_index in self.fallback_tile_indices(view, exact_z) {
            let tile_provider = self.tile_loader.clone();
            let container = self.tile_container.clone();
            let messenger = self.messenger.clone();

            crate::async_runtime::spawn(async move {
                Self::load_tile(fallback_index, tile_provider, container, messenger).await;
            });
        }
    }

    fn set_messenger(&mut self, messenger: Arc<dyn Messenger>) {
        self.messenger = Some(messenger);
    }

    fn reset_renderer_cache(&mut self) {
        self.tile_container.reset_renderer_cache();
        self.tile_container.tile_provider.reset_renderer_cache();
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn tile_schema(&self) -> Option<TileSchema> {
        Some(self.tile_schema.clone())
    }

    fn attribution(&self) -> Option<Attribution> {
        self.attribution.clone()
    }
}

fn push_unique(indices: &mut Vec<WrappingTileIndex>, index: WrappingTileIndex) {
    if !indices.contains(&index) {
        indices.push(index);
    }
}
