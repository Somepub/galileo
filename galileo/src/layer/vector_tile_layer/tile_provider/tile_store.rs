use futures::future::AbortHandle;
use std::collections::{HashMap, HashSet};
use std::fmt::{Debug, Formatter};
use std::sync::{Arc, Weak};

use galileo_mvt::MvtTile;
use quick_cache::unsync::Cache;
use quick_cache::{DefaultHashBuilder, Lifecycle, Weighter};
use tokio::sync::OnceCell;
use web_time::Instant;

use crate::layer::vector_tile_layer::tile_provider::VtStyleId;
use crate::layer::vector_tile_layer::tile_provider::loader::TileLoadError;
use crate::render::PackedBundle;
use crate::render::render_bundle::RenderBundle;
use crate::tile_schema::TileIndex;

const DEFAULT_CACHE_CAPACITY: usize = 50 * 2usize.pow(20);
const AVG_TILE_SIZE: usize = 2 * 2usize.pow(20);

#[derive(Debug, Clone)]
pub enum MvtTileState {
    Loaded(Arc<MvtTile>),
    Error(TileLoadError),
}

#[derive(Clone)]
pub enum PreparedTileState {
    Loading,
    Loaded(Arc<RenderBundle>),
    Packed {
        packed: Arc<dyn PackedBundle>,
        /// Kept to drape the tile over a terrain. Always `None` without the `scene-3d` feature.
        source: Option<Arc<RenderBundle>>,
    },
    Error {
        retry_at: Option<Instant>,
        retry_count: u8,
    },
}

impl Debug for PreparedTileState {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            PreparedTileState::Loading => write!(f, "PreparedTileState::Loading"),
            PreparedTileState::Loaded(_) => write!(f, "PreparedTileState::Loaded"),
            PreparedTileState::Packed { .. } => write!(f, "PreparedTileState::Packed"),
            PreparedTileState::Error {
                retry_at,
                retry_count,
            } => f
                .debug_struct("PreparedTileState::Error")
                .field("retry_at", retry_at)
                .field("retry_count", retry_count)
                .finish(),
        }
    }
}

struct TileStoreEntry {
    mvt_tile: Arc<OnceCell<MvtTileState>>,
    prepared_tile: PreparedTileState,
    abort: Option<AbortHandle>,
}

pub(super) struct TileStore {
    visible: HashMap<(TileIndex, VtStyleId), TileStoreEntry>,
    mvt_tiles: HashMap<TileIndex, Weak<OnceCell<MvtTileState>>, ahash::RandomState>,
    processed: Cache<
        (TileIndex, VtStyleId),
        TileStoreEntry,
        TileWeighter,
        DefaultHashBuilder,
        TileStoreLc,
    >,
}

impl Default for TileStore {
    fn default() -> Self {
        Self {
            visible: HashMap::new(),
            mvt_tiles: HashMap::default(),
            processed: Cache::with(
                DEFAULT_CACHE_CAPACITY / AVG_TILE_SIZE,
                DEFAULT_CACHE_CAPACITY as u64,
                TileWeighter,
                DefaultHashBuilder::default(),
                TileStoreLc,
            ),
        }
    }
}

struct TileWeighter;

impl Weighter<(TileIndex, VtStyleId), TileStoreEntry> for TileWeighter {
    fn weight(&self, _key: &(TileIndex, VtStyleId), val: &TileStoreEntry) -> u64 {
        match &val.prepared_tile {
            PreparedTileState::Loaded(v) => v.world_set.approx_buffer_size() as u64,
            PreparedTileState::Packed { packed, source } => packed
                .memory_size_bytes()
                .saturating_add(
                    source
                        .as_ref()
                        .map_or(0, |source| source.world_set.approx_buffer_size() as u64),
                )
                .max(1),
            _ => AVG_TILE_SIZE as u64,
        }
    }
}

struct TileStoreLc;

#[derive(Debug, Default, Clone)]
struct TileStoreLcState {
    evicted: Vec<TileIndex>,
}

impl Lifecycle<(TileIndex, VtStyleId), TileStoreEntry> for TileStoreLc {
    type RequestState = TileStoreLcState;

    fn on_evict(
        &self,
        state: &mut Self::RequestState,
        key: (TileIndex, VtStyleId),
        _val: TileStoreEntry,
    ) {
        state.evicted.push(key.0)
    }
}

impl TileStore {
    #[allow(dead_code)]
    pub fn with_capacity(bytes_size: usize) -> Self {
        Self {
            processed: Cache::with(
                bytes_size / AVG_TILE_SIZE,
                bytes_size as u64,
                TileWeighter,
                DefaultHashBuilder::default(),
                TileStoreLc,
            ),
            ..Self::default()
        }
    }

    pub fn contains(&self, tile_index: TileIndex, style_id: VtStyleId) -> bool {
        self.visible
            .get(&(tile_index, style_id))
            .or_else(|| self.processed.peek(&(tile_index, style_id)))
            .is_some_and(|entry| match &entry.prepared_tile {
                PreparedTileState::Error {
                    retry_at: Some(retry_at),
                    ..
                } => *retry_at > Instant::now(),
                _ => true,
            })
    }

    pub fn retry_count(&self, tile_index: TileIndex, style_id: VtStyleId) -> u8 {
        self.visible
            .get(&(tile_index, style_id))
            .or_else(|| self.processed.peek(&(tile_index, style_id)))
            .map(|entry| match &entry.prepared_tile {
                PreparedTileState::Error { retry_count, .. } => *retry_count,
                _ => 0,
            })
            .unwrap_or(0)
    }

    pub fn start_loading_tile(
        &mut self,
        index: TileIndex,
        style_id: VtStyleId,
    ) -> Arc<OnceCell<MvtTileState>> {
        let tile_cell = self
            .mvt_tiles
            .get(&index)
            .and_then(|v| v.upgrade())
            .filter(|cell| {
                !matches!(
                    cell.get(),
                    Some(MvtTileState::Error(TileLoadError::Network))
                )
            })
            .unwrap_or_default();
        self.mvt_tiles.insert(index, Arc::downgrade(&tile_cell));

        let entry = TileStoreEntry {
            mvt_tile: tile_cell.clone(),
            prepared_tile: PreparedTileState::Loading,
            abort: None,
        };

        self.visible.insert((index, style_id), entry);

        tile_cell
    }

    pub fn store_tile(
        &mut self,
        tile_index: TileIndex,
        style_id: VtStyleId,
        mvt_tile: Arc<OnceCell<MvtTileState>>,
        tile_state: PreparedTileState,
    ) {
        if let Some(entry) = self.visible.get_mut(&(tile_index, style_id)) {
            entry.mvt_tile = mvt_tile;
            entry.prepared_tile = tile_state;
        } else {
            self.insert_entry(
                tile_index,
                style_id,
                TileStoreEntry {
                    mvt_tile,
                    prepared_tile: tile_state,
                    abort: None,
                },
            );
        }
    }

    pub fn get_prepared(
        &self,
        index: TileIndex,
        style_id: VtStyleId,
    ) -> Option<(Arc<RenderBundle>, Arc<OnceCell<MvtTileState>>)> {
        self.visible
            .get(&(index, style_id))
            .or_else(|| self.processed.get(&(index, style_id)))
            .and_then(|entry| {
                if let PreparedTileState::Loaded(tile) = &entry.prepared_tile {
                    Some((tile.clone(), entry.mvt_tile.clone()))
                } else {
                    None
                }
            })
    }

    pub fn get_packed(
        &self,
        index: TileIndex,
        style_id: VtStyleId,
    ) -> Option<Arc<dyn PackedBundle>> {
        self.visible
            .get(&(index, style_id))
            .or_else(|| self.processed.get(&(index, style_id)))
            .and_then(|entry| {
                if let PreparedTileState::Packed { packed, .. } = &entry.prepared_tile {
                    Some(packed.clone())
                } else {
                    None
                }
            })
    }

    pub fn get_source(&self, index: TileIndex, style_id: VtStyleId) -> Option<Arc<RenderBundle>> {
        let entry = self
            .visible
            .get(&(index, style_id))
            .or_else(|| self.processed.get(&(index, style_id)))?;
        match &entry.prepared_tile {
            PreparedTileState::Loaded(source) => Some(source.clone()),
            PreparedTileState::Packed { source, .. } => source.clone(),
            _ => None,
        }
    }

    pub fn get_mvt_tile(&self, index: TileIndex) -> Option<Arc<MvtTile>> {
        match self
            .mvt_tiles
            .get(&index)
            .and_then(|r| r.upgrade())
            .and_then(|cell| cell.get().cloned())
        {
            Some(MvtTileState::Loaded(tile)) => Some(tile),
            _ => None,
        }
    }

    fn insert_entry(&mut self, index: TileIndex, style_id: VtStyleId, entry: TileStoreEntry) {
        let mut lc = TileStoreLcState::default();
        self.processed
            .insert_with_lifecycle((index, style_id), entry, &mut lc);

        for index in lc.evicted {
            self.on_bundle_evicted(index)
        }
    }

    fn on_bundle_evicted(&mut self, tile_index: TileIndex) {
        let Some(mvt_cell_ref) = self.mvt_tiles.get(&tile_index) else {
            return;
        };

        if mvt_cell_ref.strong_count() == 0 {
            self.mvt_tiles.remove(&tile_index);
        }
    }

    /// Pins the current viewport independently of the bounded offscreen cache.
    pub(super) fn set_visible(&mut self, indices: &[TileIndex], style_id: VtStyleId) {
        let needed: HashSet<_> = indices
            .iter()
            .copied()
            .map(|index| (index, style_id))
            .collect();
        let discarded: Vec<_> = self
            .visible
            .keys()
            .filter(|key| !needed.contains(key))
            .copied()
            .collect();
        for key in discarded {
            if let Some(mut entry) = self.visible.remove(&key) {
                if let Some(abort) = entry.abort.take() {
                    abort.abort();
                }
                match entry.prepared_tile {
                    PreparedTileState::Loaded(_)
                    | PreparedTileState::Packed { .. }
                    | PreparedTileState::Error { .. } => self.insert_entry(key.0, key.1, entry),
                    _ => {
                        drop(entry);
                        self.on_bundle_evicted(key.0);
                    }
                }
            }
        }
        for key in needed {
            if !self.visible.contains_key(&key)
                && let Some((_, entry)) = self.processed.remove(&key)
            {
                self.visible.insert(key, entry);
            }
        }
        self.mvt_tiles.retain(|_, cell| cell.strong_count() > 0);
    }

    /// Associates cancellation with a reserved load, so panning releases queued work.
    pub(super) fn set_abort(&mut self, index: TileIndex, style_id: VtStyleId, abort: AbortHandle) {
        if let Some(entry) = self.visible.get_mut(&(index, style_id)) {
            entry.abort = Some(abort);
        }
    }

    /// Cancels a removed layer's work and releases its cached preparations.
    pub(super) fn drop_style(&mut self, style_id: VtStyleId) {
        let keys: Vec<_> = self
            .visible
            .keys()
            .filter(|key| key.1 == style_id)
            .copied()
            .collect();
        for key in keys {
            if let Some(mut entry) = self.visible.remove(&key)
                && let Some(abort) = entry.abort.take()
            {
                abort.abort();
            }
        }
        let keys: Vec<_> = self
            .processed
            .iter()
            .filter(|(key, _)| key.1 == style_id)
            .map(|(key, _)| *key)
            .collect();
        for key in keys {
            self.processed.remove(&key);
        }
        self.mvt_tiles.retain(|_, cell| cell.strong_count() > 0);
    }

    /// Removes all device-dependent data and cancels outstanding loads.
    pub(super) fn reset_renderer_cache(&mut self) {
        for entry in self.visible.values_mut() {
            if let Some(abort) = entry.abort.take() {
                abort.abort();
            }
        }
        self.visible.clear();
        self.processed.clear();
        self.mvt_tiles.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn render_bundle(size: usize) -> RenderBundle {
        let mut bundle = RenderBundle::default();
        bundle.world_set.buffer_size = size;

        bundle
    }

    struct SizedBundle(u64);
    impl PackedBundle for SizedBundle {
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
        fn memory_size_bytes(&self) -> u64 {
            self.0
        }
    }

    fn tile_with_size(size: u64) -> PreparedTileState {
        PreparedTileState::Packed {
            packed: Arc::new(SizedBundle(size)),
            source: None,
        }
    }

    #[test]
    fn pending_tiles_survive_cache_pressure() {
        let mut store = TileStore::with_capacity(AVG_TILE_SIZE * 2);
        let style = VtStyleId::next_id();
        for x in 0..8 {
            store.start_loading_tile(TileIndex::new(x, 0, 4), style);
        }
        for x in 0..8 {
            assert!(
                store.contains(TileIndex::new(x, 0, 4), style),
                "pending tile {x} was evicted"
            );
        }
    }

    #[test]
    fn oversized_prepared_tile_remains_available_for_upload() {
        let mut store = TileStore::with_capacity(1_000_000);
        let style = VtStyleId::next_id();
        let index = TileIndex::new(0, 0, 0);
        let cell = store.start_loading_tile(index, style);
        store.store_tile(
            index,
            style,
            cell,
            PreparedTileState::Loaded(Arc::new(render_bundle(2_000_000))),
        );
        assert!(store.get_prepared(index, style).is_some());
    }

    #[test]
    fn visible_packed_tiles_are_not_rejected_by_the_offscreen_budget() {
        let mut store = TileStore::with_capacity(1_000_000);
        let style = VtStyleId::next_id();
        let index = TileIndex::new(0, 0, 0);
        let cell = store.start_loading_tile(index, style);
        store.store_tile(index, style, cell, tile_with_size(2_000_000));
        assert!(store.get_packed(index, style).is_some());
    }

    #[test]
    fn moving_the_viewport_cancels_obsolete_requests() {
        let mut store = TileStore::default();
        let style = VtStyleId::next_id();
        let index = TileIndex::new(0, 0, 1);
        store.start_loading_tile(index, style);
        let (abort, _) = AbortHandle::new_pair();
        store.set_abort(index, style, abort.clone());
        store.set_visible(&[TileIndex::new(1, 0, 1)], style);
        assert!(abort.is_aborted());
        assert!(!store.contains(index, style));
    }

    #[test]
    fn removing_a_layer_cancels_its_pending_requests() {
        let mut store = TileStore::default();
        let style = VtStyleId::next_id();
        let index = TileIndex::new(0, 0, 1);
        store.start_loading_tile(index, style);
        let (abort, _) = AbortHandle::new_pair();
        store.set_abort(index, style, abort.clone());
        store.drop_style(style);
        assert!(abort.is_aborted());
        assert!(!store.contains(index, style));
    }

    #[test]
    fn completed_tiles_are_reused_when_the_viewport_returns() {
        let mut store = TileStore::with_capacity(1_000_000);
        let style = VtStyleId::next_id();
        let index = TileIndex::new(0, 0, 0);
        let cell = store.start_loading_tile(index, style);
        store.store_tile(index, style, cell, tile_with_size(100_000));
        let packed = store.get_packed(index, style).unwrap();
        store.set_visible(&[], style);
        assert!(!store.visible.contains_key(&(index, style)));
        store.set_visible(&[index], style);
        assert!(Arc::ptr_eq(
            &packed,
            &store.get_packed(index, style).unwrap()
        ));
        assert!(store.visible.contains_key(&(index, style)));
    }

    #[test]
    fn returns_same_mvt_tile_for_different_styles() {
        let mut store = TileStore::with_capacity(1_000_000);
        let index = TileIndex::new(0, 0, 0);
        let mvt_cell = store.start_loading_tile(index, VtStyleId::next_id());
        let another_mvt_cell = store.start_loading_tile(index, VtStyleId::next_id());

        assert!(
            Arc::ptr_eq(&mvt_cell, &another_mvt_cell),
            "Mvt cells do not point to the same object"
        );
    }

    #[test]
    fn evicts_old_tiles() {
        const CAPACITY: u64 = 1_000_000;
        const ITEM_SIZE: u64 = 100_000;

        let mut store = TileStore::with_capacity(CAPACITY as usize);
        let style_id = VtStyleId::next_id();
        for i in 0..20 {
            let index = TileIndex::new(i, i, 10);
            let mvt_cell = Arc::default();
            let prepared_tile = tile_with_size(ITEM_SIZE);

            store.store_tile(index, style_id, mvt_cell, prepared_tile);
            store.set_visible(&[], style_id);
        }

        assert!(
            store.processed.weight() <= CAPACITY,
            "Cache size ({}) is larger than capacity ({})",
            store.processed.weight(),
            CAPACITY
        );
        assert!(
            store.processed.len() <= (CAPACITY / ITEM_SIZE) as usize,
            "Too many items ({}) in the cache",
            store.processed.len()
        );
        assert!(
            store.processed.len() > (CAPACITY / ITEM_SIZE) as usize - 2,
            "Too few items ({}) in the cache",
            store.processed.len()
        );
    }

    #[test]
    fn removes_mvt_tiles_after_eviction() {
        const CAPACITY: u64 = 1_000_000;
        const ITEM_SIZE: u64 = 100_000;

        let mut store = TileStore::with_capacity(CAPACITY as usize);
        let style_id = VtStyleId::next_id();
        for i in 0..20 {
            let index = TileIndex::new(i, i, 10);

            let mvt_cell = store.start_loading_tile(index, style_id);
            let prepared_tile = tile_with_size(ITEM_SIZE);

            store.store_tile(index, style_id, mvt_cell, prepared_tile);
            store.set_visible(&[], style_id);
        }

        assert!(
            store.mvt_tiles.len() <= (CAPACITY / ITEM_SIZE) as usize,
            "Too many mvt tiles ({}) in the cache",
            store.mvt_tiles.len()
        );
        assert!(
            store.mvt_tiles.len() > (CAPACITY / ITEM_SIZE) as usize - 2,
            "Too few mvt tiles ({}) in the cache",
            store.mvt_tiles.len()
        );
    }

    #[test]
    fn does_not_remove_mvt_tiles_if_multiple_styles_are_used() {
        const CAPACITY: u64 = 1_000_000;
        const ITEM_SIZE: u64 = 100_000;

        let mut store = TileStore::with_capacity(CAPACITY as usize);
        for _ in 0..3 {
            let style_id = VtStyleId::next_id();
            for i in 0..7 {
                let index = TileIndex::new(i, i, 10);

                let mvt_cell = store.start_loading_tile(index, style_id);
                let prepared_tile = tile_with_size(ITEM_SIZE);

                store.store_tile(index, style_id, mvt_cell, prepared_tile);
                store.set_visible(&[], style_id);
            }
        }

        for index in store.processed.iter().map(|((index, _), _)| index) {
            assert!(
                store.mvt_tiles.contains_key(index),
                "Mvt tiles does not contain index {index:?}"
            );
        }

        for mvt_index in store.mvt_tiles.keys() {
            assert!(
                store
                    .processed
                    .iter()
                    .any(|((index, _), _)| mvt_index == index),
                "Index {mvt_index:?} is in mvt store, but not in processed"
            );
        }
    }
}
