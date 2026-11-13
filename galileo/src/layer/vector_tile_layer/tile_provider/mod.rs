//! Vector tile layer tile providers

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use futures::future::{AbortHandle, Abortable};
use galileo_mvt::MvtTile;
use loader::VectorTileLoader;
use parking_lot::RwLock;
use processor::VectorTileProcessor;

use crate::layer::tiles::TileProvider;
use crate::layer::vector_tile_layer::style::VectorTileStyle;
use crate::messenger::Messenger;
use crate::render::{Canvas, PackedBundle};
use crate::tile_schema::{TileIndex, WrappingTileIndex};

pub mod loader;
pub mod processor;
mod tile_store;
mod vt_processor;

pub use vt_processor::{VectorTileDecodeContext, VtProcessor};

use crate::layer::vector_tile_layer::tile_provider::tile_store::{
    MvtTileState, PreparedTileState, TileStore,
};

/// Identifier of a vector tile style.
#[derive(Debug, Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct VtStyleId(u32);

impl VtStyleId {
    fn next_id() -> Self {
        static ID: AtomicU32 = AtomicU32::new(0);
        Self(ID.fetch_add(1, Ordering::Relaxed))
    }
}

/// Provider of vector tiles for a vector tile layer.
pub struct VectorTileProvider {
    tiles: Arc<RwLock<TileStore>>,
    loader: Arc<dyn VectorTileLoader>,
    processor: Arc<dyn VectorTileProcessor>,
    messenger: Option<Arc<dyn Messenger>>,
}

impl Clone for VectorTileProvider {
    fn clone(&self) -> Self {
        Self {
            tiles: self.tiles.clone(),
            loader: self.loader.clone(),
            processor: self.processor.clone(),
            messenger: self.messenger.clone(),
        }
    }
}

impl TileProvider<VtStyleId> for VectorTileProvider {
    fn get_tile(
        &self,
        index: WrappingTileIndex,
        style_id: VtStyleId,
    ) -> Option<Arc<dyn PackedBundle>> {
        VectorTileProvider::get_tile(self, index.into(), style_id)
    }
}

impl VectorTileProvider {
    /// Create a new instance of the provider.
    pub fn new(loader: Arc<dyn VectorTileLoader>, processor: Arc<dyn VectorTileProcessor>) -> Self {
        Self {
            tiles: Arc::default(),
            loader,
            processor,
            messenger: None,
        }
    }

    /// Return the style with the given id.
    pub fn get_style(&self, style_id: VtStyleId) -> Option<Arc<VectorTileStyle>> {
        self.processor.get_style(style_id)
    }

    /// Register a new style in the provider.
    pub fn add_style(&mut self, style: VectorTileStyle) -> VtStyleId {
        let id = VtStyleId::next_id();
        self.processor.add_style(id, style);

        id
    }

    /// Removes the style from the list of registered styles.
    pub fn drop_style(&mut self, style_id: VtStyleId) {
        self.tiles.write().drop_style(style_id);
        self.processor.drop_style(style_id);
    }

    /// Load and pre-render the tile with given index using given style.
    ///
    /// A style with given id must first be registered in the provider.
    pub fn load_tile(&self, index: TileIndex, style_id: VtStyleId) {
        if !self.processor.has_style(style_id) {
            log::warn!("Requested tile loading with non-existing style");
            return;
        }

        let tile_store = self.tiles.clone();
        let Some(mut store) = tile_store.try_write() else {
            self.request_redraw();
            return;
        };
        if store.contains(index, style_id) {
            return;
        }
        let cell = store.start_loading_tile(index, style_id);
        let (abort, registration) = AbortHandle::new_pair();
        store.set_abort(index, style_id, abort);
        drop(store);

        let processor = self.processor.clone();
        let data_provider = self.loader.clone();
        let messenger = self.messenger.clone();
        crate::async_runtime::spawn(async move {
            let work = async move {
                let tile_state = cell
                    .get_or_init(|| async { Self::download(index, data_provider).await })
                    .await;

                log::debug!("Tile {index:?} is loaded. Preparing.");

                let tile_state = Self::prepare_tile(tile_state, index, style_id, processor).await;

                log::debug!("tile {index:?} is prepared.");

                tile_store
                    .write()
                    .store_tile(index, style_id, cell, tile_state);

                if let Some(messenger) = messenger {
                    messenger.request_redraw();
                }
            };
            let _ = Abortable::new(work, registration).await;
        });
    }

    /// Prepares a viewport, retaining its tiles and cancelling work that is no longer visible.
    pub fn prepare_tiles(&self, indices: &[TileIndex], style_id: VtStyleId) {
        {
            let Some(mut store) = self.tiles.try_write() else {
                self.request_redraw();
                return;
            };
            store.set_visible(indices, style_id);
        }
        if indices.is_empty() {
            return;
        }
        let center_x =
            indices.iter().map(|index| index.x as f64).sum::<f64>() / indices.len() as f64;
        let center_y =
            indices.iter().map(|index| index.y as f64).sum::<f64>() / indices.len() as f64;
        let distance = |index: &TileIndex| {
            (index.x as f64 - center_x).powi(2) + (index.y as f64 - center_y).powi(2)
        };
        let mut ordered = indices.to_vec();
        ordered.sort_by(|a, b| distance(a).total_cmp(&distance(b)));
        for index in ordered {
            self.load_tile(index, style_id);
        }
    }

    /// Move the pre-renderred tile data into GPU memory.
    ///
    /// If any of the tiles with the given indices was not pre-renderred with the given style id,
    /// it is just skipped.
    pub fn pack_tiles(&self, indices: &[TileIndex], style_id: VtStyleId, canvas: &dyn Canvas) {
        for index in indices {
            let Some(store) = self.tiles.try_read() else {
                self.request_redraw();
                return;
            };
            let prepared = store.get_prepared(*index, style_id);
            drop(store);
            if let Some((tile, mvt_tile)) = prepared {
                let packed = canvas.pack_bundle(&tile);
                if let Some(mut store) = self.tiles.try_write() {
                    store.store_tile(
                        *index,
                        style_id,
                        mvt_tile,
                        PreparedTileState::Packed(packed.into()),
                    );
                }
                self.request_redraw();
                return;
            }
        }
    }

    /// Return render bundle for given tile.
    ///
    /// The tile must be packed before calling this method.
    pub fn get_tile(&self, index: TileIndex, style_id: VtStyleId) -> Option<Arc<dyn PackedBundle>> {
        let Some(store) = self.tiles.try_read() else {
            self.request_redraw();
            return None;
        };
        store.get_packed(index, style_id)
    }

    /// Returns raw tile data for the given index.
    pub fn get_mvt_tile(&self, index: TileIndex) -> Option<Arc<MvtTile>> {
        self.tiles.try_read()?.get_mvt_tile(index)
    }

    /// Set messenger to use to notify about tile updates.
    pub fn set_messenger(&mut self, messenger: Arc<dyn Messenger>) {
        self.messenger = Some(messenger);
    }

    pub(crate) fn reset_renderer_cache(&self) {
        self.tiles.write().reset_renderer_cache();
    }

    /// Notifies the messenger about a change to be processed by the map.
    // TODO: This method should not be here. This requires some refactoring.
    pub fn request_redraw(&self) {
        if let Some(messenger) = &self.messenger {
            messenger.request_redraw();
        }
    }

    async fn download(tile_index: TileIndex, loader: Arc<dyn VectorTileLoader>) -> MvtTileState {
        match loader.load(tile_index).await {
            Ok(mvt_tile) => MvtTileState::Loaded(Arc::new(mvt_tile)),
            Err(_) => MvtTileState::Error(),
        }
    }

    async fn prepare_tile(
        mvt_tile_state: &MvtTileState,
        index: TileIndex,
        style_id: VtStyleId,
        processor: Arc<dyn VectorTileProcessor>,
    ) -> PreparedTileState {
        match mvt_tile_state {
            MvtTileState::Loaded(mvt_tile) => {
                match processor
                    .process_tile(mvt_tile.clone(), index, style_id)
                    .await
                {
                    Ok(render_bundle) => PreparedTileState::Loaded(Arc::new(render_bundle)),
                    Err(_) => PreparedTileState::Error,
                }
            }
            MvtTileState::Error() => PreparedTileState::Error,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(not(target_arch = "wasm32"))]
    #[tokio::test(flavor = "multi_thread")]
    async fn visible_tiles_finish_once_when_viewport_exceeds_cache_capacity() {
        use crate::{
            layer::vector_tile_layer::tile_provider::loader::TileLoadError,
            platform::native::vt_processor::ThreadVtProcessor,
            render::{BundleToDraw, RenderOptions, render_bundle::RenderBundle},
            tile_schema::TileSchemaBuilder,
        };
        use std::sync::atomic::AtomicUsize;

        struct Loader(Arc<AtomicUsize>);
        #[async_trait::async_trait]
        impl VectorTileLoader for Loader {
            async fn load(&self, _: TileIndex) -> Result<MvtTile, TileLoadError> {
                self.0.fetch_add(1, Ordering::Relaxed);
                tokio::time::sleep(std::time::Duration::from_millis(5)).await;
                Ok(MvtTile { layers: vec![] })
            }
        }
        struct Packed;
        impl PackedBundle for Packed {
            fn as_any(&self) -> &dyn std::any::Any {
                self
            }
            fn memory_size_bytes(&self) -> u64 {
                2 * 1024 * 1024
            }
        }
        struct TestCanvas;
        impl Canvas for TestCanvas {
            fn size(&self) -> galileo_types::cartesian::Size {
                galileo_types::cartesian::Size::new(1920.0, 1080.0)
            }
            fn pack_bundle(&self, _: &RenderBundle) -> Box<dyn PackedBundle> {
                Box::new(Packed)
            }
            fn draw_bundles(&mut self, _: &[BundleToDraw], _: RenderOptions) {}
            fn draw_screen_sets(&mut self) -> bool {
                false
            }
        }
        let loads = Arc::new(AtomicUsize::new(0));
        let schema = TileSchemaBuilder::web_mercator(0..=14).build().unwrap();
        let mut provider = VectorTileProvider::new(
            Arc::new(Loader(loads.clone())),
            Arc::new(ThreadVtProcessor::new(schema)),
        );
        let style = provider.add_style(VectorTileStyle::default());
        let indices: Vec<_> = (0..48).map(|x| TileIndex::new(x, 0, 6)).collect();
        for _ in 0..300 {
            provider.prepare_tiles(&indices, style);
            provider.pack_tiles(&indices, style, &TestCanvas);
            if indices
                .iter()
                .all(|index| provider.get_tile(*index, style).is_some())
            {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(2)).await;
        }
        assert!(
            indices
                .iter()
                .all(|index| provider.get_tile(*index, style).is_some())
        );
        assert_eq!(loads.load(Ordering::Relaxed), indices.len());
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn gpu_uploads_are_limited_and_do_not_hold_the_tile_store_lock() {
        use crate::layer::vector_tile_layer::VectorTileLayerBuilder;
        use crate::render::render_bundle::RenderBundle;
        use crate::render::{BundleToDraw, RenderOptions};
        use std::cell::Cell;
        struct Packed;
        impl PackedBundle for Packed {
            fn as_any(&self) -> &dyn std::any::Any {
                self
            }
        }
        struct TestCanvas {
            provider: VectorTileProvider,
            count: Cell<usize>,
        }
        impl Canvas for TestCanvas {
            fn size(&self) -> galileo_types::cartesian::Size {
                galileo_types::cartesian::Size::new(800.0, 600.0)
            }
            fn pack_bundle(&self, _: &RenderBundle) -> Box<dyn PackedBundle> {
                assert!(
                    self.provider.tiles.try_write().is_some(),
                    "GPU packing must not hold the shared tile store lock"
                );
                self.count.set(self.count.get() + 1);
                Box::new(Packed)
            }
            fn draw_bundles(&mut self, _: &[BundleToDraw], _: RenderOptions) {}
            fn draw_screen_sets(&mut self) -> bool {
                false
            }
        }
        let layer = VectorTileLayerBuilder::new_rest(|_| String::new())
            .build()
            .unwrap();
        let provider = layer.tile_provider.clone();
        let style = layer.style_id;
        let indices = [TileIndex::new(0, 0, 1), TileIndex::new(1, 0, 1)];
        for index in indices {
            let mut store = provider.tiles.write();
            let cell = store.start_loading_tile(index, style);
            store.store_tile(
                index,
                style,
                cell,
                PreparedTileState::Loaded(Arc::new(RenderBundle::default())),
            );
        }
        let canvas = TestCanvas {
            provider: provider.clone(),
            count: Cell::new(0),
        };
        provider.pack_tiles(&indices, style, &canvas);
        assert_eq!(canvas.count.get(), 1);
        provider.pack_tiles(&indices, style, &canvas);
        assert_eq!(canvas.count.get(), 2);
        assert!(
            indices
                .iter()
                .all(|index| provider.get_tile(*index, style).is_some())
        );
    }

    #[test]
    fn ids_are_unique() {
        let id1 = VtStyleId::next_id();
        let id2 = VtStyleId::next_id();
        let id3 = VtStyleId::next_id();

        assert_ne!(id1, id2);
        assert_ne!(id2, id3);
        assert_ne!(id1, id3);
    }
}
