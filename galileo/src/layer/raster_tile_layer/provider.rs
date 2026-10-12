use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use bytes::Bytes;
use maybe_sync::{MaybeSend, MaybeSync};
use parking_lot::Mutex;
use quick_cache::{Weighter, sync::Cache};
use web_time::{Duration, Instant};

use crate::TileSchema;
use crate::decoded_image::DecodedImage;
use crate::error::GalileoError;
use crate::layer::data_provider::{PersistentCacheController, UrlSource};
use crate::layer::tiles::TileProvider;
use crate::platform::PlatformService;
use crate::render::render_bundle::RenderBundle;
use crate::render::{Canvas, ImagePaint, PackedBundle};
use crate::tile_schema::{TileIndex, WrappingTileIndex};

#[cfg(any(target_os = "android", target_arch = "wasm32"))]
const IMAGE_CACHE_SIZE: usize = 256;

#[cfg(not(any(target_os = "android", target_arch = "wasm32")))]
const IMAGE_CACHE_SIZE: usize = 1024;

#[cfg(any(target_os = "android", target_arch = "wasm32"))]
const DEFAULT_IMAGE_CACHE_BYTES: u64 = 192 * 1024 * 1024;

#[cfg(not(any(target_os = "android", target_arch = "wasm32")))]
const DEFAULT_IMAGE_CACHE_BYTES: u64 = 512 * 1024 * 1024;

#[cfg(any(target_os = "android", target_arch = "wasm32"))]
const MAX_CONCURRENT_TILE_LOADS: usize = 8;

#[cfg(not(any(target_os = "android", target_arch = "wasm32")))]
const MAX_CONCURRENT_TILE_LOADS: usize = 32;
const TILE_LOADING_RETRY_AFTER: Duration = Duration::from_secs(8);
const TILE_ERROR_RETRY_AFTER: Duration = Duration::from_secs(2);

#[cfg(any(target_os = "android", target_arch = "wasm32"))]
const MAX_TILE_PACKS_PER_FRAME: usize = 3;

#[cfg(not(any(target_os = "android", target_arch = "wasm32")))]
const MAX_TILE_PACKS_PER_FRAME: usize = 8;

/// Provider of tlies for a [`RusterTileLayer`](super::RasterTileLayer).
#[cfg_attr(target_arch = "wasm32", async_trait::async_trait(?Send))]
#[cfg_attr(not(target_arch = "wasm32"), async_trait::async_trait)]
pub trait RasterTileLoader: MaybeSend + MaybeSync {
    /// Loads the tile with the given index.
    async fn load(&self, index: TileIndex) -> Result<DecodedImage, GalileoError>;
}

/// Raster tile loader that loads tiles one by one with REST HTTP GET requests.
///
/// This loader is able to load tiles from any protocol that use separate GET requests for each
/// tiles:
/// * OSM tile protocol
/// * OSG Tile Map Service (TMS)
/// * ArcGis TileService
/// * etc.
///
/// If constructed with a [`PersistentCacheController`] it will cache the loaded tiles and only
/// request new tiles from the source url if they are not in the cache.
///
/// If configured to use offline mode, it will only use tiles from the cache without attempting to
/// load them from the source. Nevertheless, even in this case url source must be correct to
/// identify the correct files to retrieve from the cache.
///
/// # Example
///
/// ```no_run
/// use galileo::layer::raster_tile_layer::{RasterTileLoader, RestTileLoader};
/// use galileo::tile_schema::TileIndex;
///
/// let loader = RestTileLoader::new(
///     |index| {
///         format!(
///             "https://tile.openstreetmap.org/{}/{}/{}.png",
///             index.z, index.x, index.y
///         )
///     },
///     None,
///     false
///     );
///
/// # tokio_test::block_on(async {
/// let tile = loader.load(TileIndex::new(3, 5, 3)).await.expect("failed to load tile");
/// # });
/// ```
pub struct RestTileLoader {
    url_source: Box<dyn UrlSource<TileIndex>>,
    cache: Option<Box<dyn PersistentCacheController<str, Bytes>>>,
    offline_mode: bool,
}

impl RestTileLoader {
    /// Creates a new instance of the provider.
    pub fn new(
        url_source: impl UrlSource<TileIndex> + 'static,
        cache: Option<Box<dyn PersistentCacheController<str, Bytes>>>,
        offline_mode: bool,
    ) -> Self {
        Self {
            url_source: Box::new(url_source),
            cache,
            offline_mode,
        }
    }

    async fn download_tile(&self, index: TileIndex) -> Result<Bytes, GalileoError> {
        let url = (self.url_source)(&index);

        if let Some(cache) = &self.cache
            && let Some(data) = cache.get(&url)
        {
            log::trace!(
                "Tile cache hit z={} x={} y={} bytes={}",
                index.z,
                index.x,
                index.y,
                data.len()
            );
            return Ok(data);
        }

        if self.cache.is_some() {
            log::trace!("Tile cache miss z={} x={} y={}", index.z, index.x, index.y);
        } else {
            log::trace!(
                "Tile cache disabled; downloading z={} x={} y={}",
                index.z,
                index.x,
                index.y
            );
        }

        if self.offline_mode {
            return Err(GalileoError::NotFound);
        }

        log::trace!("Loading {url}");
        let data = crate::platform::instance()
            .load_bytes_from_url(&url)
            .await?;

        if let Some(cache) = &self.cache
            && let Err(error) = cache.insert(&url, &data)
        {
            log::warn!("Failed to write persistent cache entry: {error:?}");
        } else if self.cache.is_some() {
            log::trace!(
                "Tile cache write z={} x={} y={} bytes={}",
                index.z,
                index.x,
                index.y,
                data.len()
            );
        }

        Ok(data)
    }
}

#[cfg_attr(target_arch = "wasm32", async_trait::async_trait(?Send))]
#[cfg_attr(not(target_arch = "wasm32"), async_trait::async_trait)]
impl RasterTileLoader for RestTileLoader {
    async fn load(&self, index: TileIndex) -> Result<DecodedImage, GalileoError> {
        let bytes = self.download_tile(index).await?;
        crate::platform::instance().decode_image(bytes).await
    }
}

#[derive(Clone)]
enum TileState {
    Loading(Instant),
    Loaded,
    Rendered(Arc<dyn PackedBundle>),
    Error(Instant),
}

#[derive(Clone, Copy, Debug, Default)]
struct ImageWeighter;

impl Weighter<TileIndex, Arc<DecodedImage>> for ImageWeighter {
    fn weight(&self, _key: &TileIndex, value: &Arc<DecodedImage>) -> u32 {
        value.byte_size().clamp(1, u32::MAX as usize) as u32
    }
}

#[derive(Debug)]
pub(crate) struct RasterTileProvider {
    tile_cache: Mutex<Cache<WrappingTileIndex, TileState>>,
    tile_images: Mutex<Cache<TileIndex, Arc<DecodedImage>, ImageWeighter>>,
    active_loads: AtomicUsize,
    tile_schema: TileSchema,
}

#[allow(missing_docs)]
#[derive(Debug, Clone, Copy, Default)]
pub struct RasterTileStats {
    pub tile_states: usize,
    pub tile_state_capacity: u64,
    pub image_count: usize,
    pub decoded_image_bytes: u64,
    pub decoded_image_capacity_bytes: u64,
    pub active_loads: usize,
    pub displayed_tiles: usize,
}

impl RasterTileProvider {
    pub(crate) fn new(tile_schema: TileSchema, image_cache_bytes: Option<u64>) -> Self {
        let image_cache_bytes = image_cache_bytes
            .unwrap_or(DEFAULT_IMAGE_CACHE_BYTES)
            .max(1);
        Self {
            tile_schema,
            tile_cache: Mutex::new(Cache::new(IMAGE_CACHE_SIZE)),
            tile_images: Mutex::new(Cache::with_weighter(
                IMAGE_CACHE_SIZE,
                image_cache_bytes,
                ImageWeighter,
            )),
            active_loads: AtomicUsize::new(0),
        }
    }

    pub(crate) fn stats(&self) -> RasterTileStats {
        let tile_cache = self.tile_cache.lock();
        let images = self.tile_images.lock();
        RasterTileStats {
            tile_states: tile_cache.len(),
            tile_state_capacity: tile_cache.capacity(),
            image_count: images.len(),
            decoded_image_bytes: images.weight(),
            decoded_image_capacity_bytes: images.capacity(),
            active_loads: self.active_loads.load(Ordering::Acquire),
            displayed_tiles: 0,
        }
    }

    pub(crate) fn reset_renderer_cache(&self) {
        self.tile_cache.lock().clear();
    }
}

impl RasterTileProvider {
    pub(crate) fn try_start_load(&self) -> bool {
        self.active_loads
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |active| {
                (active < MAX_CONCURRENT_TILE_LOADS).then_some(active + 1)
            })
            .is_ok()
    }

    pub(crate) fn finish_load(&self) {
        self.active_loads.fetch_sub(1, Ordering::AcqRel);
    }

    pub(crate) fn set_loading(&self, index: WrappingTileIndex) -> bool {
        let now = Instant::now();
        let tiles = self.tile_cache.lock();

        match tiles.get(&index) {
            Some(TileState::Loading(started_at)) => {
                if now.duration_since(started_at) < TILE_LOADING_RETRY_AFTER {
                    true
                } else {
                    tiles.insert(index, TileState::Loading(now));
                    false
                }
            }
            Some(TileState::Loaded) => {
                if self
                    .tile_images
                    .lock()
                    .get(&TileIndex::from(index))
                    .is_some()
                {
                    true
                } else {
                    tiles.insert(index, TileState::Loading(now));
                    false
                }
            }
            Some(TileState::Rendered(_)) => true,
            Some(TileState::Error(failed_at)) => {
                if now.duration_since(failed_at) < TILE_ERROR_RETRY_AFTER {
                    true
                } else {
                    tiles.insert(index, TileState::Loading(now));
                    false
                }
            }
            None => {
                tiles.insert(index, TileState::Loading(now));
                false
            }
        }
    }

    pub(crate) fn set_loaded(&self, index: WrappingTileIndex, image: DecodedImage) {
        self.tile_cache.lock().insert(index, TileState::Loaded);
        self.tile_images
            .lock()
            .insert(index.into(), Arc::new(image));
    }

    pub(crate) fn set_error(&self, index: WrappingTileIndex) {
        self.tile_cache
            .lock()
            .insert(index, TileState::Error(Instant::now()));
    }

    pub(crate) fn pack_tiles(&self, indices: &[WrappingTileIndex], canvas: &dyn Canvas) -> bool {
        let tiles = self.tile_cache.lock();
        let images = self.tile_images.lock();

        let mut packed_this_frame = 0;

        for index in indices {
            if packed_this_frame >= MAX_TILE_PACKS_PER_FRAME {
                return true;
            }

            if Self::pack_tile(&tiles, &images, &self.tile_schema, *index, canvas) {
                packed_this_frame += 1;
            }
        }

        false
    }

    pub(crate) fn is_rendered(&self, index: WrappingTileIndex) -> bool {
        let tiles = self.tile_cache.lock();

        matches!(tiles.get(&index), Some(TileState::Rendered(_)))
    }

    pub(crate) fn rendered_tile(&self, index: WrappingTileIndex) -> Option<Arc<dyn PackedBundle>> {
        let tiles = self.tile_cache.lock();

        match tiles.get(&index) {
            Some(TileState::Rendered(bundle)) => Some(bundle),
            _ => None,
        }
    }

    fn pack_tile(
        tiles: &Cache<WrappingTileIndex, TileState>,
        images: &Cache<TileIndex, Arc<DecodedImage>, ImageWeighter>,
        tile_schema: &TileSchema,
        index: WrappingTileIndex,
        canvas: &dyn Canvas,
    ) -> bool {
        if matches!(tiles.get(&index), Some(TileState::Rendered(_))) {
            return false;
        }

        let Some(TileState::Loaded) = tiles.get(&index) else {
            return false;
        };

        let Some(image) = images.get(&TileIndex::from(index)) else {
            return false;
        };

        let Some(tile_bbox) = tile_schema.tile_bbox(index) else {
            return false;
        };

        let mut bundle = RenderBundle::default();
        bundle.add_image(
            image.clone(),
            tile_bbox.into_quadrangle(),
            ImagePaint { opacity: 255 },
        );

        let packed = canvas.pack_bundle(&bundle);
        tiles.insert(index, TileState::Rendered(packed.into()));

        log::trace!("Tile GPU packed z={} x={} y={}", index.z, index.x, index.y);

        true
    }
}

impl TileProvider<()> for RasterTileProvider {
    fn get_tile(&self, index: WrappingTileIndex, _style_id: ()) -> Option<Arc<dyn PackedBundle>> {
        self.rendered_tile(index)
    }
}
