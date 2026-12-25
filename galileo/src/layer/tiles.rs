use std::hash::Hash;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use web_time::Duration;

use ahash::HashSet;
use galileo_types::cartesian::Vector2;
use ordered_hash_map::OrderedHashMap;
use parking_lot::Mutex;

use crate::TileSchema;
use crate::render::{BundleSource, PackedBundle};
use crate::tile_schema::WrappingTileIndex;

#[cfg(target_arch = "wasm32")]
const DEFAULT_FADE_IN_DURATION: Duration = Duration::from_millis(0);

#[cfg(not(target_arch = "wasm32"))]
const DEFAULT_FADE_IN_DURATION: Duration = Duration::from_millis(0);

#[cfg(target_os = "android")]
const DISPLAYED_FALLBACK_BYTES: u64 = 32 * 1024 * 1024;

#[cfg(not(target_os = "android"))]
const DISPLAYED_FALLBACK_BYTES: u64 = 64 * 1024 * 1024;

#[cfg(target_os = "android")]
const DISPLAYED_FALLBACK_TILES: usize = 256;

#[cfg(not(target_os = "android"))]
const DISPLAYED_FALLBACK_TILES: usize = 1024;

#[derive(Clone)]
pub(crate) struct DisplayedTile<StyleId: Copy> {
    pub(crate) index: WrappingTileIndex,
    pub(crate) bundle: Arc<dyn PackedBundle>,
    style_id: StyleId,
    pub(crate) opacity: f32,
    displayed_at: web_time::Instant,
}

impl<StyleId: Copy> DisplayedTile<StyleId> {
    pub(crate) fn is_opaque(&self) -> bool {
        self.opacity >= 0.999
    }
}

pub(crate) trait TileProvider<StyleId> {
    fn get_tile(
        &self,
        index: WrappingTileIndex,
        style_id: StyleId,
    ) -> Option<Arc<dyn PackedBundle>>;
}

pub(crate) struct TilesContainer<StyleId, Provider>
where
    StyleId: Copy + Hash + Eq,
    Provider: TileProvider<StyleId>,
{
    pub(crate) tiles: Mutex<OrderedHashMap<(WrappingTileIndex, StyleId), DisplayedTile<StyleId>>>,
    tile_schema: TileSchema,
    pub(crate) tile_provider: Provider,
    pub fade_in_duration: AtomicU64,
}

pub(crate) struct TileBundleSource<'a, StyleId: Copy> {
    tiles: &'a OrderedHashMap<(WrappingTileIndex, StyleId), DisplayedTile<StyleId>>,
}

impl<'a, StyleId: Copy> TileBundleSource<'a, StyleId> {
    pub(crate) fn new(
        tiles: &'a OrderedHashMap<(WrappingTileIndex, StyleId), DisplayedTile<StyleId>>,
    ) -> Self {
        Self { tiles }
    }
}

impl<StyleId: Copy> BundleSource for TileBundleSource<'_, StyleId> {
    fn len(&self) -> usize {
        self.tiles.len()
    }

    fn visit<'a>(&'a self, visitor: &mut dyn FnMut(&'a dyn PackedBundle, f32, Vector2<f32>)) {
        for tile in self.tiles.values() {
            visitor(&*tile.bundle, tile.opacity, Vector2::default());
        }
    }
}

impl<StyleId, Provider> TilesContainer<StyleId, Provider>
where
    StyleId: Copy + Hash + Eq,
    Provider: TileProvider<StyleId>,
{
    pub(crate) fn new(tile_schema: TileSchema, tile_provider: Provider) -> Self {
        Self {
            tiles: Default::default(),
            tile_schema,
            tile_provider,
            fade_in_duration: AtomicU64::new(DEFAULT_FADE_IN_DURATION.as_millis() as u64),
        }
    }

    pub(crate) fn update_displayed_tiles(
        &self,
        needed_indices: &[WrappingTileIndex],
        style_id: StyleId,
    ) -> bool {
        let mut displayed_tiles = self.tiles.lock();

        if displayed_tiles.len() == needed_indices.len()
            && needed_indices
                .iter()
                .all(|index| displayed_tiles.contains_key(&(*index, style_id)))
        {
            let now = web_time::Instant::now();
            let fade_in_secs = self.fade_in_duration().as_secs_f64();
            let mut requires_redraw = false;

            for displayed in displayed_tiles.values_mut() {
                if displayed.is_opaque() {
                    continue;
                }

                displayed.opacity = if fade_in_secs > 0.001 {
                    (now.duration_since(displayed.displayed_at).as_secs_f64() / fade_in_secs)
                        .min(1.0) as f32
                } else {
                    1.0
                };
                requires_redraw = true;
            }

            return requires_redraw;
        }

        let mut needed_tiles = vec![];
        let mut tile_indices = HashSet::default();
        let mut to_substitute = vec![];

        let now = web_time::Instant::now();
        let fade_in_time = self.fade_in_duration();
        let mut requires_redraw = false;

        for &index in needed_indices {
            if let Some(mut displayed) = displayed_tiles.remove(&(index, style_id)) {
                if !displayed.is_opaque() {
                    if let Some(bbox) = self.tile_schema.tile_bbox(index) {
                        to_substitute.push(bbox);
                    }

                    let fade_in_secs = fade_in_time.as_secs_f64();
                    displayed.opacity = if fade_in_secs > 0.001 {
                        ((now.duration_since(displayed.displayed_at)).as_secs_f64() / fade_in_secs)
                            .min(1.0) as f32
                    } else {
                        1.0
                    };
                    requires_redraw = true;
                }

                needed_tiles.push(displayed.clone());
                tile_indices.insert((index, style_id));
            } else {
                match self.tile_provider.get_tile(index, style_id) {
                    None => {
                        if let Some(bbox) = self.tile_schema.tile_bbox(index) {
                            to_substitute.push(bbox);
                        }
                    }
                    Some(bundle) => {
                        let opacity = if self.requires_animation() { 0.0 } else { 1.0 };
                        needed_tiles.push(DisplayedTile {
                            index,
                            bundle,
                            style_id,
                            opacity,
                            displayed_at: now,
                        });
                        tile_indices.insert((index, style_id));

                        if let Some(bbox) = self.tile_schema.tile_bbox(index) {
                            to_substitute.push(bbox);
                        }

                        requires_redraw = true;
                    }
                }
            }
        }

        let mut new_displayed = OrderedHashMap::new();
        let mut selected = Vec::with_capacity(displayed_tiles.len());
        let mut selected_keys = HashSet::default();

        for subst_bbox in &to_substitute {
            for key in displayed_tiles.keys() {
                let Some(displayed_bbox) = self.tile_schema.tile_bbox(key.0) else {
                    continue;
                };

                if displayed_bbox.intersects(*subst_bbox) && selected_keys.insert(*key) {
                    selected.push(*key);
                }
            }
        }

        selected.sort_by_key(|key| key.0.z);

        let mut fallback_bytes = 0u64;
        let mut fallback_tiles = 0usize;
        for key in &selected {
            let Some(tile) = displayed_tiles.remove(key) else {
                continue;
            };

            let tile_bytes = tile.bundle.memory_size_bytes();
            if fallback_tiles < DISPLAYED_FALLBACK_TILES
                && tile_bytes <= DISPLAYED_FALLBACK_BYTES.saturating_sub(fallback_bytes)
            {
                fallback_bytes = fallback_bytes.saturating_add(tile_bytes);
                fallback_tiles += 1;
                new_displayed.insert(*key, tile);
            }
        }

        for tile in needed_tiles {
            new_displayed.insert((tile.index, tile.style_id), tile);
        }
        *displayed_tiles = new_displayed;

        requires_redraw
    }

    pub fn fade_in_duration(&self) -> Duration {
        Duration::from_millis(self.fade_in_duration.load(Ordering::Relaxed))
    }

    pub fn set_fade_in_duration(&self, duration: Duration) {
        self.fade_in_duration
            .store(duration.as_millis() as u64, Ordering::Relaxed);
    }

    pub(crate) fn reset_renderer_cache(&self) {
        self.tiles.lock().clear();
    }

    pub(crate) fn trim_memory(&self) {
        self.tiles.lock().clear();
    }

    fn requires_animation(&self) -> bool {
        self.fade_in_duration.load(Ordering::Relaxed) > 1
    }
}
