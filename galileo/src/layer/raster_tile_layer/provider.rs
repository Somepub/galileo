use std::collections::HashMap;
use std::sync::{
    Arc,
    atomic::{AtomicU64, AtomicUsize, Ordering},
};

use crate::maybe_sync::{MaybeSend, MaybeSync};
use bytes::Bytes;
use parking_lot::Mutex;
use quick_cache::{Weighter, sync::Cache};
use tokio::sync::watch;
use web_time::{Duration, Instant};

use crate::TileSchema;
use crate::decoded_image::DecodedImage;
use crate::error::GalileoError;
use crate::layer::data_provider::{PersistentCacheController, UrlSource};
use crate::layer::tiles::TileProvider;
use crate::platform;
use crate::platform::PlatformService;
use crate::render::render_bundle::RenderBundle;
use crate::render::{Canvas, ImagePaint, PackedBundle};
use crate::tile_schema::{TileIndex, WrappingTileIndex};

#[cfg(any(target_os = "android", target_arch = "wasm32"))]
const IMAGE_CACHE_SIZE: usize = 256;

#[cfg(not(any(target_os = "android", target_arch = "wasm32")))]
const IMAGE_CACHE_SIZE: usize = 1024;

#[cfg(any(target_os = "android", target_arch = "wasm32"))]
const DEFAULT_IMAGE_CACHE_BYTES: u64 = 96 * 1024 * 1024;

#[cfg(not(any(target_os = "android", target_arch = "wasm32")))]
const DEFAULT_IMAGE_CACHE_BYTES: u64 = 192 * 1024 * 1024;

#[cfg(any(target_os = "android", target_arch = "wasm32"))]
const RENDERED_TILE_CACHE_BYTES: u64 = 96 * 1024 * 1024;

#[cfg(not(any(target_os = "android", target_arch = "wasm32")))]
const RENDERED_TILE_CACHE_BYTES: u64 = 256 * 1024 * 1024;

#[cfg(any(target_os = "android", target_arch = "wasm32"))]
pub(crate) const MAX_CONCURRENT_TILE_LOADS: usize = 8;

#[cfg(not(any(target_os = "android", target_arch = "wasm32")))]
pub(crate) const MAX_CONCURRENT_TILE_LOADS: usize = 16;

#[cfg(any(target_os = "android", target_arch = "wasm32"))]
const MAX_FALLBACK_TILE_LOADS: usize = 2;

#[cfg(not(any(target_os = "android", target_arch = "wasm32")))]
const MAX_FALLBACK_TILE_LOADS: usize = 4;

fn increment_below(counter: &AtomicUsize, limit: usize) -> bool {
    let mut current = counter.load(Ordering::Acquire);
    loop {
        if current >= limit {
            return false;
        }
        match counter.compare_exchange_weak(
            current,
            current + 1,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => return true,
            Err(actual) => current = actual,
        }
    }
}

#[cfg(any(target_os = "android", target_arch = "wasm32"))]
const MAX_TILE_PACKS_PER_FRAME: usize = 3;

#[cfg(not(any(target_os = "android", target_arch = "wasm32")))]
const MAX_TILE_PACKS_PER_FRAME: usize = 8;

const TILE_ERROR_RETRY_AFTER: Duration = Duration::from_secs(2);
const TILE_ERROR_RETRY_MAX: Duration = Duration::from_secs(30);

fn tile_retry_delay(failure_count: u8) -> Duration {
    TILE_ERROR_RETRY_AFTER
        .saturating_mul(
            1u32.checked_shl(u32::from(failure_count.saturating_sub(1)))
                .unwrap_or(u32::MAX),
        )
        .min(TILE_ERROR_RETRY_MAX)
}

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
    cache: Option<Arc<dyn PersistentCacheController<str, Bytes>>>,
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
            cache: cache.map(Arc::from),
            offline_mode,
        }
    }

    async fn download_tile(&self, index: TileIndex) -> Result<Bytes, GalileoError> {
        let url = (self.url_source)(&index);

        if let Some(cache) = &self.cache {
            let started = Instant::now();
            let cached_result = cache_get(cache.clone(), url.clone()).await;
            super::log_slow_tile_stage("cache_read", started.elapsed(), index);
            let cached = cached_result?;
            if let Some(data) = cached {
                if data.len() <= platform::MAX_TILE_DOWNLOAD_BYTES {
                    log::trace!(
                        "Tile cache hit z={} x={} y={} bytes={}",
                        index.z,
                        index.x,
                        index.y,
                        data.len()
                    );
                    return Ok(data);
                }
                log::warn!(
                    "Removing oversized cached tile z={} x={} y={}",
                    index.z,
                    index.x,
                    index.y
                );
                cache_remove(cache.clone(), url.clone()).await?;
            }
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
        let started = Instant::now();
        let result = platform::instance().load_tile_bytes_from_url(&url).await;
        super::log_slow_tile_stage("download", started.elapsed(), index);
        let data = result?;

        if let Some(cache) = &self.cache {
            let started = Instant::now();
            if let Err(error) = cache_insert(cache.clone(), url, data.clone()).await {
                log::warn!("Failed to write persistent cache entry: {error:?}");
            }
            super::log_slow_tile_stage("cache_write", started.elapsed(), index);
        }

        Ok(data)
    }
}

#[cfg_attr(target_arch = "wasm32", async_trait::async_trait(?Send))]
#[cfg_attr(not(target_arch = "wasm32"), async_trait::async_trait)]
impl RasterTileLoader for RestTileLoader {
    async fn load(&self, index: TileIndex) -> Result<DecodedImage, GalileoError> {
        let bytes = self.download_tile(index).await?;
        let started = Instant::now();
        let result = platform::instance().decode_tile_image(bytes).await;
        super::log_slow_tile_stage("decode", started.elapsed(), index);
        if result.is_err()
            && let Some(cache) = &self.cache
        {
            cache_remove(cache.clone(), (self.url_source)(&index)).await?;
        }
        result
    }
}

#[cfg(not(target_arch = "wasm32"))]
async fn cache_get(
    cache: Arc<dyn PersistentCacheController<str, Bytes>>,
    key: String,
) -> Result<Option<Bytes>, GalileoError> {
    let permit = cache_io_semaphore()
        .clone()
        .acquire_owned()
        .await
        .map_err(|error| GalileoError::Generic(error.to_string()))?;
    tokio::task::spawn_blocking(move || {
        let _permit = permit;
        cache.get(&key)
    })
    .await
    .map_err(|error| GalileoError::Generic(error.to_string()))
}

#[cfg(target_arch = "wasm32")]
async fn cache_get(
    cache: Arc<dyn PersistentCacheController<str, Bytes>>,
    key: String,
) -> Result<Option<Bytes>, GalileoError> {
    Ok(cache.get(&key))
}

#[cfg(not(target_arch = "wasm32"))]
async fn cache_insert(
    cache: Arc<dyn PersistentCacheController<str, Bytes>>,
    key: String,
    data: Bytes,
) -> Result<(), GalileoError> {
    let permit = cache_io_semaphore()
        .clone()
        .acquire_owned()
        .await
        .map_err(|error| GalileoError::Generic(error.to_string()))?;
    tokio::task::spawn_blocking(move || {
        let _permit = permit;
        cache.insert(&key, &data)
    })
    .await
    .map_err(|error| GalileoError::Generic(error.to_string()))?
}

#[cfg(not(target_arch = "wasm32"))]
async fn cache_remove(
    cache: Arc<dyn PersistentCacheController<str, Bytes>>,
    key: String,
) -> Result<(), GalileoError> {
    let permit = cache_io_semaphore()
        .clone()
        .acquire_owned()
        .await
        .map_err(|error| GalileoError::Generic(error.to_string()))?;
    tokio::task::spawn_blocking(move || {
        let _permit = permit;
        cache.remove(&key);
    })
    .await
    .map_err(|error| GalileoError::Generic(error.to_string()))
}

#[cfg(target_arch = "wasm32")]
async fn cache_remove(
    cache: Arc<dyn PersistentCacheController<str, Bytes>>,
    key: String,
) -> Result<(), GalileoError> {
    cache.remove(&key);
    Ok(())
}

#[cfg(target_arch = "wasm32")]
async fn cache_insert(
    cache: Arc<dyn PersistentCacheController<str, Bytes>>,
    key: String,
    data: Bytes,
) -> Result<(), GalileoError> {
    cache.insert(&key, &data)
}

#[cfg(not(target_arch = "wasm32"))]
fn cache_io_semaphore() -> &'static Arc<tokio::sync::Semaphore> {
    static SEMAPHORE: std::sync::OnceLock<Arc<tokio::sync::Semaphore>> = std::sync::OnceLock::new();
    SEMAPHORE.get_or_init(|| Arc::new(tokio::sync::Semaphore::new(4)))
}

#[derive(Clone)]
enum TileState {
    Loading {
        request_id: u64,
        retry_count: u8,
        cancel: watch::Sender<bool>,
    },
    Loaded,
    Rendered(Arc<dyn PackedBundle>),
    Error {
        failed_at: Instant,
        retry_after: Duration,
        retry_count: u8,
    },
}

pub(crate) struct TileLoadRequest {
    pub(crate) request_id: u64,
    pub(crate) cancellation: watch::Receiver<bool>,
    _permit: ActiveLoadPermit,
}

struct ActiveLoadPermit {
    active_loads: Arc<AtomicUsize>,
    active_fallback_loads: Option<Arc<AtomicUsize>>,
}

impl Drop for ActiveLoadPermit {
    fn drop(&mut self) {
        self.active_loads.fetch_sub(1, Ordering::AcqRel);
        if let Some(active_fallback_loads) = &self.active_fallback_loads {
            active_fallback_loads.fetch_sub(1, Ordering::AcqRel);
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct ImageWeighter;

impl Weighter<TileIndex, Arc<DecodedImage>> for ImageWeighter {
    fn weight(&self, _key: &TileIndex, value: &Arc<DecodedImage>) -> u64 {
        value.byte_size().clamp(1, u32::MAX as usize) as u64
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct TileStateWeighter;

impl Weighter<WrappingTileIndex, TileState> for TileStateWeighter {
    fn weight(&self, _key: &WrappingTileIndex, value: &TileState) -> u64 {
        match value {
            TileState::Rendered(bundle) => bundle.memory_size_bytes().clamp(1, u32::MAX as u64),
            _ => 1,
        }
    }
}

#[derive(Debug)]
pub(crate) struct RasterTileProvider {
    tile_cache: Mutex<Cache<WrappingTileIndex, TileState, TileStateWeighter>>,
    tile_images: Mutex<Cache<TileIndex, Arc<DecodedImage>, ImageWeighter>>,
    active_loads: Arc<AtomicUsize>,
    active_fallback_loads: Arc<AtomicUsize>,
    next_request_id: AtomicU64,
    in_flight: Mutex<HashMap<WrappingTileIndex, (u64, watch::Sender<bool>)>>,
    tile_schema: TileSchema,
}

#[allow(missing_docs)]
#[derive(Debug, Clone, Copy, Default)]
pub struct RasterTileStats {
    pub tile_states: usize,
    pub tile_state_capacity: u64,
    pub rendered_tile_cache_bytes: u64,
    pub rendered_tile_cache_capacity_bytes: u64,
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
            tile_cache: Mutex::new(Cache::with_weighter(
                IMAGE_CACHE_SIZE,
                RENDERED_TILE_CACHE_BYTES,
                TileStateWeighter,
            )),
            tile_images: Mutex::new(Cache::with_weighter(
                IMAGE_CACHE_SIZE,
                image_cache_bytes,
                ImageWeighter,
            )),
            active_loads: Arc::new(AtomicUsize::new(0)),
            active_fallback_loads: Arc::new(AtomicUsize::new(0)),
            next_request_id: AtomicU64::new(1),
            in_flight: Mutex::new(HashMap::new()),
        }
    }

    pub(crate) fn stats(&self) -> RasterTileStats {
        let tile_cache = self.tile_cache.lock();
        let images = self.tile_images.lock();
        RasterTileStats {
            tile_states: tile_cache.len(),
            tile_state_capacity: IMAGE_CACHE_SIZE as u64,
            rendered_tile_cache_bytes: tile_cache.weight(),
            rendered_tile_cache_capacity_bytes: tile_cache.capacity(),
            image_count: images.len(),
            decoded_image_bytes: images.weight(),
            decoded_image_capacity_bytes: images.capacity(),
            active_loads: self.active_loads.load(Ordering::Acquire),
            displayed_tiles: 0,
        }
    }

    pub(crate) fn reset_renderer_cache(&self) {
        for (_, cancel) in self.in_flight.lock().values() {
            cancel.send_replace(true);
        }
        self.tile_cache.lock().clear();
        self.in_flight.lock().clear();
    }

    pub(crate) fn trim_memory(&self, aggressive: bool) {
        self.tile_images.lock().clear();
        if aggressive {
            for (_, cancel) in self.in_flight.lock().values() {
                cancel.send_replace(true);
            }
            self.tile_cache.lock().clear();
            self.in_flight.lock().clear();
        }
    }
}

impl RasterTileProvider {
    pub(crate) fn begin_load(
        &self,
        index: WrappingTileIndex,
        visible: bool,
    ) -> Option<TileLoadRequest> {
        let now = Instant::now();
        if !self.needs_load(index, now) {
            return None;
        }

        let active_fallback_loads = if visible {
            None
        } else {
            let active_fallback_loads = self.active_fallback_loads.clone();
            let started = increment_below(&active_fallback_loads, MAX_FALLBACK_TILE_LOADS);
            if !started {
                return None;
            }
            Some(active_fallback_loads)
        };

        let active_loads = self.active_loads.clone();
        let started = increment_below(&active_loads, MAX_CONCURRENT_TILE_LOADS);
        if !started {
            if let Some(active_fallback_loads) = &active_fallback_loads {
                active_fallback_loads.fetch_sub(1, Ordering::AcqRel);
            }
            return None;
        }
        let permit = ActiveLoadPermit {
            active_loads,
            active_fallback_loads,
        };
        let tiles = self.tile_cache.lock();

        match tiles.get(&index) {
            Some(TileState::Loading { cancel, .. }) => {
                if !*cancel.borrow() {
                    return None;
                }
            }
            Some(TileState::Loaded) => {
                if self
                    .tile_images
                    .lock()
                    .get(&TileIndex::from(index))
                    .is_some()
                {
                    return None;
                }
            }
            Some(TileState::Rendered(_)) => return None,
            Some(TileState::Error {
                failed_at,
                retry_after,
                ..
            }) => {
                if now.duration_since(failed_at) < retry_after {
                    return None;
                }
            }
            None => {}
        }

        let request_id = self.next_request_id.fetch_add(1, Ordering::Relaxed);
        let retry_count = match tiles.get(&index) {
            Some(TileState::Error { retry_count, .. }) => retry_count,
            _ => 0,
        };
        let (cancel, cancellation) = watch::channel(false);
        tiles.insert(
            index,
            TileState::Loading {
                request_id,
                retry_count,
                cancel: cancel.clone(),
            },
        );
        self.in_flight.lock().insert(index, (request_id, cancel));

        Some(TileLoadRequest {
            request_id,
            cancellation,
            _permit: permit,
        })
    }

    fn needs_load(&self, index: WrappingTileIndex, now: Instant) -> bool {
        let tiles = self.tile_cache.lock();
        if self
            .tile_images
            .lock()
            .get(&TileIndex::from(index))
            .is_some()
        {
            if matches!(tiles.get(&index), Some(TileState::Rendered(_))) {
                return false;
            }
            let loading = match tiles.get(&index) {
                Some(TileState::Loading {
                    request_id, cancel, ..
                }) => Some((request_id, cancel)),
                _ => None,
            };
            if let Some((request_id, cancel)) = loading {
                cancel.send_replace(true);
                self.remove_in_flight(index, request_id);
            }
            tiles.insert(index, TileState::Loaded);
            return false;
        }

        match tiles.get(&index) {
            Some(TileState::Loading { cancel, .. }) => *cancel.borrow(),
            Some(TileState::Loaded) => self
                .tile_images
                .lock()
                .get(&TileIndex::from(index))
                .is_none(),
            Some(TileState::Rendered(_)) => false,
            Some(TileState::Error {
                failed_at,
                retry_after,
                ..
            }) => now.duration_since(failed_at) >= retry_after,
            None => true,
        }
    }

    pub(crate) fn update_desired_tiles(&self, desired: &[WrappingTileIndex]) {
        let desired = desired
            .iter()
            .copied()
            .collect::<std::collections::HashSet<_>>();
        for (index, (_, cancel)) in self.in_flight.lock().iter() {
            if !desired.contains(index) {
                cancel.send_replace(true);
            }
        }
    }

    pub(crate) fn set_loaded(
        &self,
        index: WrappingTileIndex,
        request_id: u64,
        image: DecodedImage,
    ) -> bool {
        let tiles = self.tile_cache.lock();
        if !matches!(
            tiles.get(&index),
            Some(TileState::Loading { request_id: active_id, .. }) if active_id == request_id
        ) {
            self.remove_in_flight(index, request_id);
            return false;
        }
        self.tile_images
            .lock()
            .insert(index.into(), Arc::new(image));
        tiles.insert(index, TileState::Loaded);
        self.remove_in_flight(index, request_id);
        true
    }

    pub(crate) fn set_error(&self, index: WrappingTileIndex, request_id: u64) -> Option<Duration> {
        let tiles = self.tile_cache.lock();
        let retry_count = match tiles.get(&index) {
            Some(TileState::Loading {
                request_id: active_id,
                retry_count,
                ..
            }) if active_id == request_id => retry_count.saturating_add(1),
            _ => {
                self.remove_in_flight(index, request_id);
                return None;
            }
        };
        let retry_after = tile_retry_delay(retry_count);
        tiles.insert(
            index,
            TileState::Error {
                failed_at: Instant::now(),
                retry_after,
                retry_count,
            },
        );
        self.remove_in_flight(index, request_id);
        Some(retry_after)
    }

    pub(crate) fn set_cancelled(&self, index: WrappingTileIndex, request_id: u64) {
        let tiles = self.tile_cache.lock();
        if matches!(
            tiles.get(&index),
            Some(TileState::Loading { request_id: active_id, .. }) if active_id == request_id
        ) {
            tiles.remove(&index);
        }
        self.remove_in_flight(index, request_id);
    }

    fn remove_in_flight(&self, index: WrappingTileIndex, request_id: u64) {
        let mut in_flight = self.in_flight.lock();
        if matches!(in_flight.get(&index), Some((active_id, _)) if *active_id == request_id) {
            in_flight.remove(&index);
        }
    }

    pub(crate) fn image(&self, index: WrappingTileIndex) -> Option<Arc<DecodedImage>> {
        self.tile_images.lock().get(&TileIndex::from(index))
    }

    pub(crate) fn pack_tiles(&self, indices: &[WrappingTileIndex], canvas: &dyn Canvas) -> bool {
        let mut packed_this_frame = 0;

        for index in indices {
            if packed_this_frame >= MAX_TILE_PACKS_PER_FRAME {
                return true;
            }

            let image_and_bbox = {
                let tiles = self.tile_cache.lock();
                if !matches!(tiles.get(index), Some(TileState::Loaded)) {
                    continue;
                }
                let Some(tile_bbox) = self.tile_schema.tile_bbox(*index) else {
                    continue;
                };
                let images = self.tile_images.lock();
                let Some(image) = images.get(&TileIndex::from(*index)) else {
                    tiles.remove(index);
                    continue;
                };
                (image, tile_bbox)
            };

            let mut bundle = RenderBundle::default();
            bundle.add_image(
                image_and_bbox.0,
                image_and_bbox.1.into_quadrangle(),
                ImagePaint { opacity: 255 },
            );
            let started = Instant::now();
            let packed = canvas.pack_bundle(&bundle.for_globe());
            super::log_slow_tile_stage("gpu_pack", started.elapsed(), TileIndex::from(*index));

            let tiles = self.tile_cache.lock();
            if matches!(tiles.get(index), Some(TileState::Loaded)) {
                tiles.insert(*index, TileState::Rendered(packed.into()));
                packed_this_frame += 1;
                log::trace!("Tile GPU packed z={} x={} y={}", index.z, index.x, index.y);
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
}

impl TileProvider<()> for RasterTileProvider {
    fn get_tile(&self, index: WrappingTileIndex, _style_id: ()) -> Option<Arc<dyn PackedBundle>> {
        self.rendered_tile(index)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::{BundleToDraw, RenderOptions};
    use crate::tile_schema::TileSchemaBuilder;
    use galileo_types::cartesian::Size;

    #[test]
    fn evicted_decoded_image_can_be_loaded_again() {
        struct CanvasWithoutImages;
        impl Canvas for CanvasWithoutImages {
            fn size(&self) -> Size {
                Size::new(256.0, 256.0)
            }
            fn pack_bundle(&self, _: &RenderBundle) -> Box<dyn PackedBundle> {
                panic!("an evicted image must not be packed");
            }
            fn draw_bundles(&mut self, _: &[BundleToDraw<'_>], _: RenderOptions) {}
            fn draw_screen_sets(&mut self) -> bool {
                false
            }
        }
        let schema = TileSchemaBuilder::web_mercator(0..=3).build().unwrap();
        let provider = RasterTileProvider::new(schema, None);
        let index = WrappingTileIndex::new(1, 1, 2);
        provider.tile_cache.lock().insert(index, TileState::Loaded);
        provider.pack_tiles(&[index], &CanvasWithoutImages);
        assert!(provider.begin_load(index, true).is_some());
    }

    #[test]
    fn active_tile_requests_are_deduplicated_and_generation_safe() {
        let schema = TileSchemaBuilder::web_mercator(0..=3).build().unwrap();
        let provider = RasterTileProvider::new(schema, None);
        let index = WrappingTileIndex::new(1, 1, 2);

        let first = provider.begin_load(index, true).unwrap();
        assert!(provider.begin_load(index, true).is_none());

        provider.update_desired_tiles(&[]);
        assert!(*first.cancellation.borrow());

        let second = provider.begin_load(index, true).unwrap();
        provider.set_cancelled(index, first.request_id);
        assert!(provider.begin_load(index, true).is_none());

        provider.set_cancelled(index, second.request_id);
        assert!(provider.begin_load(index, true).is_some());
    }

    #[test]
    fn fallback_loads_leave_capacity_for_visible_tiles() {
        let schema = TileSchemaBuilder::web_mercator(0..=6).build().unwrap();
        let provider = RasterTileProvider::new(schema, None);
        let mut fallback_requests = (0..MAX_FALLBACK_TILE_LOADS as i32)
            .map(|x| {
                provider
                    .begin_load(WrappingTileIndex::new(x, 0, 5), false)
                    .unwrap()
            })
            .collect::<Vec<_>>();
        let visible_requests = (0..(MAX_CONCURRENT_TILE_LOADS - MAX_FALLBACK_TILE_LOADS) as i32)
            .map(|x| {
                provider
                    .begin_load(WrappingTileIndex::new(x, 0, 6), true)
                    .unwrap()
            })
            .collect::<Vec<_>>();

        assert!(
            provider
                .begin_load(WrappingTileIndex::new(50, 50, 6), true)
                .is_none()
        );
        assert!(
            fallback_requests
                .iter()
                .all(|request| !*request.cancellation.borrow())
        );
        drop(fallback_requests.remove(0));
        assert!(
            provider
                .begin_load(WrappingTileIndex::new(50, 50, 6), true)
                .is_some()
        );
        drop(visible_requests);
    }

    #[test]
    fn fallback_loads_are_limited_to_preserve_visible_tile_capacity() {
        let schema = TileSchemaBuilder::web_mercator(0..=6).build().unwrap();
        let provider = RasterTileProvider::new(schema, None);
        let fallback_requests = (0..MAX_FALLBACK_TILE_LOADS)
            .map(|x| {
                provider
                    .begin_load(WrappingTileIndex::new(x as i32, 0, 5), false)
                    .unwrap()
            })
            .collect::<Vec<_>>();

        assert!(
            provider
                .begin_load(WrappingTileIndex::new(99, 0, 5), false)
                .is_none()
        );
        assert!(
            provider
                .begin_load(WrappingTileIndex::new(0, 0, 6), true)
                .is_some()
        );
        drop(fallback_requests);
    }

    #[test]
    fn tile_retry_delay_grows_and_caps() {
        assert_eq!(tile_retry_delay(1), Duration::from_secs(2));
        assert_eq!(tile_retry_delay(2), Duration::from_secs(4));
        assert_eq!(tile_retry_delay(5), Duration::from_secs(30));
        assert_eq!(tile_retry_delay(u8::MAX), Duration::from_secs(30));
    }
}
