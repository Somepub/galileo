//! Raster tile layer and its providers

use std::any::Any;
use std::sync::Arc;
use std::sync::OnceLock;

use futures::future::join_all;
use galileo_types::cartesian::{CartesianPoint2d, CartesianPoint3d, Point2, Vector2};
use provider::MAX_CONCURRENT_TILE_LOADS;
use provider::{RasterTileProvider, TileLoadRequest};
use web_time::Duration;

use super::Layer;
use super::scene_layer::globe::Globe;
use super::tiles::{TileBundleSource, TilesContainer};
use crate::async_runtime;
use crate::decoded_image::DecodedImage;
use crate::error::GalileoError;
use crate::layer::attribution::Attribution;
use crate::messenger::Messenger;
use crate::render::render_bundle::{ImageVertex, RenderBundle};
use crate::render::{BundleToDraw, Canvas, PackedBundle, RenderOptions};
use crate::tile_schema::{TileIndex, TileSchema, WrappingTileIndex};
use crate::view::MapView;

fn log_slow_tile_stage(stage: &str, duration: Duration, index: TileIndex) {
    log::trace!(
        "Tile pipeline stage={} duration_ms={} z={} x={} y={}",
        stage,
        duration.as_millis(),
        index.z,
        index.x,
        index.y
    );

    let threshold = if stage == "gpu_pack" { 60 } else { 250 };
    if duration.as_millis() < threshold {
        return;
    }

    static LAST_LOG: OnceLock<parking_lot::Mutex<Option<web_time::Instant>>> = OnceLock::new();
    let now = web_time::Instant::now();
    let mut last_log = LAST_LOG
        .get_or_init(|| parking_lot::Mutex::new(None))
        .lock();
    if last_log.is_some_and(|last| now.duration_since(last) < Duration::from_secs(5)) {
        return;
    }

    *last_log = Some(now);
    log::warn!(
        "Tile pipeline slow stage={} duration_ms={} z={} x={} y={}",
        stage,
        duration.as_millis(),
        index.z,
        index.x,
        index.y
    );
}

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
    globe_cache: parking_lot::Mutex<Option<GlobeTileCache>>,
    terrain_texture_only: bool,
}

struct GlobeTileCache {
    projection: Globe,
    tiles: std::collections::HashMap<WrappingTileIndex, (Arc<DecodedImage>, Arc<dyn PackedBundle>)>,
}

/// A reusable source for the raster tiles of a layer.
#[derive(Clone)]
pub struct RasterTileSource {
    loader: Arc<dyn RasterTileLoader>,
    container: Arc<TilesContainer<(), RasterTileProvider>>,
    schema: TileSchema,
}

impl RasterTileSource {
    /// Returns the tile schema used by this source.
    pub fn schema(&self) -> &TileSchema {
        &self.schema
    }

    /// Loads a tile, reusing the layer's decoded image when available.
    pub async fn load(&self, index: TileIndex) -> Result<Arc<DecodedImage>, GalileoError> {
        if let Some(image) = self.container.tile_provider.image(index.into_wrapping()) {
            return Ok(image);
        }
        self.loader.load(index).await.map(Arc::new)
    }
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
            globe_cache: Default::default(),
            terrain_texture_only: false,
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
            globe_cache: Default::default(),
            terrain_texture_only: false,
        }
    }

    /// Sets fade in duration for newly loaded tiles.
    pub fn set_fade_in_duration(&mut self, duration: Duration) {
        self.tile_container.set_fade_in_duration(duration);
    }

    fn globe_projection(&self, view: &MapView) -> Globe {
        let bounds = self.tile_schema.world_bounds();
        let half = std::f64::consts::PI * 6_378_137.0;
        if (bounds.width() - 2.0 * half).abs() > 1.0
            || (bounds.height() - 2.0 * half).abs() > 1.0
            || bounds.x_min().abs() - half > 1.0
        {
            return Globe::default();
        }
        Globe::for_view(view)
    }

    fn visible_tile_indices(&self, view: &MapView) -> Vec<WrappingTileIndex> {
        if self.globe_projection(view).active() {
            if let Some((z, _)) = self
                .tile_schema
                .lods()
                .filter(|(z, _)| *z <= 2)
                .max_by_key(|(z, _)| *z)
            {
                let n = 1i32 << z;
                return (0..n)
                    .flat_map(|y| (0..n).map(move |x| WrappingTileIndex::new(x, y, z)))
                    .collect();
            }
        }

        let Some(tile_iter) = self.tile_schema.iter_tiles(view) else {
            return Vec::new();
        };

        tile_iter.collect()
    }

    fn prioritize_center_tiles(&self, indices: &mut [WrappingTileIndex], view: &MapView) {
        let Some(position) = view.projected_position() else {
            return;
        };
        let center = Point2::new(position.x(), position.y());
        let mut prioritized = indices
            .iter()
            .copied()
            .map(|index| {
                let distance = self
                    .tile_schema
                    .tile_bbox(index)
                    .map(|bbox| bbox.center().distance_sq(&center))
                    .unwrap_or(f64::INFINITY);
                (index, distance)
            })
            .collect::<Vec<_>>();
        prioritized.sort_by(|left, right| left.1.total_cmp(&right.1));
        for (index, (prioritized_index, _)) in indices.iter_mut().zip(prioritized) {
            *index = prioritized_index;
        }
    }

    fn fallback_z_levels(&self, exact_z: u32) -> Vec<u32> {
        let min_z = exact_z.saturating_sub(FALLBACK_LEVELS);
        (min_z..exact_z).rev().collect()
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

        let Some(position) = view.projected_position() else {
            return result;
        };
        let center = Point2::new(position.x(), position.y());
        let mut prioritized = result
            .into_iter()
            .map(|index| {
                let distance = self
                    .tile_schema
                    .tile_bbox(index)
                    .map(|bbox| bbox.center().distance_sq(&center))
                    .unwrap_or(f64::INFINITY);
                (index, distance)
            })
            .collect::<Vec<_>>();
        prioritized.sort_by(|left, right| {
            left.0
                .z
                .cmp(&right.0.z)
                .then_with(|| left.1.total_cmp(&right.1))
        });

        prioritized.into_iter().map(|(index, _)| index).collect()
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

    fn draw_globe(
        &self,
        canvas: &mut dyn Canvas,
        projection: Globe,
        indices: &[WrappingTileIndex],
    ) {
        let mut cache = self.globe_cache.lock();
        if cache.as_ref().is_none_or(|c| c.projection != projection) {
            *cache = Some(GlobeTileCache {
                projection,
                tiles: Default::default(),
            });
        }
        let cache = cache.as_mut().unwrap();
        cache.tiles.retain(|index, _| indices.contains(index));
        for &index in indices {
            let (image, uv_scale, uv_x, uv_y) =
                if let Some(image) = self.tile_container.tile_provider.image(index) {
                    (image, 1.0, 0.0, 0.0)
                } else if let Some(image) = self
                    .tile_container
                    .tile_provider
                    .image(WrappingTileIndex::new(0, 0, 0))
                {
                    let scale = 1.0 / (1u32 << index.z) as f32;
                    (image, scale, index.x as f32 * scale, index.y as f32 * scale)
                } else {
                    continue;
                };
            if cache
                .tiles
                .get(&index)
                .is_some_and(|(old, _)| Arc::ptr_eq(old, &image))
            {
                continue;
            }
            let Some(bounds) = self.tile_schema.tile_bbox(index) else {
                continue;
            };
            let mut vertices = Vec::new();
            let mut triangles = Vec::new();
            const N: u32 = 32;
            for row in 0..=N {
                for col in 0..=N {
                    let u = col as f64 / N as f64;
                    let v = row as f64 / N as f64;
                    vertices.push(ImageVertex {
                        position: projection.project([
                            (bounds.x_min() + u * bounds.width()) as f32,
                            (bounds.y_max() - v * bounds.height()) as f32,
                            0.0,
                        ]),
                        opacity: 1.0,
                        tex_coords: [uv_x + u as f32 * uv_scale, uv_y + v as f32 * uv_scale],
                        offset: [0.0; 2],
                    });
                }
            }
            for row in 0..N {
                for col in 0..N {
                    let a = row * (N + 1) + col;
                    let b = a + N + 1;
                    triangles.extend_from_slice(&[a, b, a + 1, a + 1, b, b + 1]);
                }
            }
            let mut bundle = RenderBundle::default();
            if bundle
                .add_image_mesh(image.clone(), vertices, triangles)
                .is_ok()
            {
                cache
                    .tiles
                    .insert(index, (image, canvas.pack_bundle(&bundle).into()));
            }
        }
        let bundles: Vec<_> = cache
            .tiles
            .values()
            .map(|(_, b)| BundleToDraw::new(b.as_ref(), 1.0, Vector2::default()))
            .collect();
        if !bundles.is_empty() {
            canvas.draw_bundles(&bundles, RenderOptions::default());
        }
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
        mut request: TileLoadRequest,
        scheduled_at: web_time::Instant,
        _guard: TileLoadGuard,
    ) {
        let started_at = web_time::Instant::now();
        log_slow_tile_stage(
            "task_queue",
            started_at.duration_since(scheduled_at),
            index.into(),
        );
        let request_id = request.request_id;
        let load_result = tokio::select! {
            _ = request.cancellation.changed() => {
                tiles.tile_provider.set_cancelled(index, request_id);
                if let Some(messenger) = &messenger {
                    messenger.request_redraw();
                }
                return;
            }
            result = load_tile_with_timeout(tile_loader, index.into()) => result,
        };

        log::trace!(
            "Tile load finished total_ms={} z={} x={} y={}",
            started_at.elapsed().as_millis(),
            index.z,
            index.x,
            index.y
        );

        if *request.cancellation.borrow() {
            tiles.tile_provider.set_cancelled(index, request_id);
            if let Some(messenger) = &messenger {
                messenger.request_redraw();
            }
            return;
        }

        match load_result {
            Ok(decoded_image) => {
                log::trace!(
                    "Tile decoded z={} x={} y={} bytes={}",
                    index.z,
                    index.x,
                    index.y,
                    decoded_image.byte_size()
                );
                tiles
                    .tile_provider
                    .set_loaded(index, request_id, decoded_image);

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
                let retry_after = tiles.tile_provider.set_error(index, request_id);

                if let Some(messenger) = messenger {
                    messenger.request_redraw();
                    if let Some(retry_after) = retry_after {
                        schedule_tile_retry(
                            messenger,
                            std::time::Duration::from_millis(retry_after.as_millis() as u64),
                        );
                    }
                }
            }
        }

        drop(request);
    }

    fn schedule_tile_load(
        index: WrappingTileIndex,
        visible: bool,
        tile_loader: Arc<dyn RasterTileLoader>,
        tiles: Arc<TilesContainer<(), RasterTileProvider>>,
        messenger: Option<Arc<dyn Messenger>>,
    ) {
        let Some(request) = tiles.tile_provider.begin_load(index, visible) else {
            return;
        };
        let scheduled_at = web_time::Instant::now();
        let guard = TileLoadGuard {
            index,
            request_id: request.request_id,
            tiles: tiles.clone(),
        };
        async_runtime::spawn(async move {
            Self::load_tile(
                index,
                tile_loader,
                tiles,
                messenger,
                request,
                scheduled_at,
                guard,
            )
            .await;
        });
    }

    /// Preload tiles for the given `view`.
    pub async fn load_tiles(&self, view: &MapView) {
        if let Some(iter) = self.tile_schema.iter_tiles(view) {
            let indices = iter.collect::<Vec<_>>();
            self.tile_container
                .tile_provider
                .update_desired_tiles(&indices);
            for batch in indices.chunks(MAX_CONCURRENT_TILE_LOADS) {
                let loads = batch
                    .iter()
                    .copied()
                    .filter_map(|index| {
                        let request = self.tile_container.tile_provider.begin_load(index, true)?;
                        let guard = TileLoadGuard {
                            index,
                            request_id: request.request_id,
                            tiles: self.tile_container.clone(),
                        };
                        Some(Self::load_tile(
                            index,
                            self.tile_loader.clone(),
                            self.tile_container.clone(),
                            self.messenger.clone(),
                            request,
                            web_time::Instant::now(),
                            guard,
                        ))
                    })
                    .collect::<Vec<_>>();
                join_all(loads).await;
            }
        }
    }

    /// Returns a reusable source for the layer's raster tiles.
    pub fn tile_source(&self) -> RasterTileSource {
        RasterTileSource {
            loader: self.tile_loader.clone(),
            container: self.tile_container.clone(),
            schema: self.tile_schema.clone(),
        }
    }

    /// Lets a terrain scene draw this layer's imagery as a texture in 3D.
    pub fn set_terrain_texture_only(&mut self, enabled: bool) {
        self.terrain_texture_only = enabled;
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
    fn render_with_terrain(
        &self,
        view: &MapView,
        canvas: &mut dyn Canvas,
        surface: Option<&Arc<crate::layer::scene_layer::TerrainSurface>>,
    ) {
        let Some(surface) = surface.filter(|_| self.terrain_texture_only) else {
            self.render(view, canvas);
            return;
        };
        let uncovered: Vec<_> = self
            .visible_tile_indices(view)
            .into_iter()
            .filter(|index| {
                self.tile_schema
                    .tile_bbox(*index)
                    .is_none_or(|bounds| !surface.covers_bounds(bounds))
            })
            .collect();
        if !uncovered.is_empty() {
            let pending = self
                .tile_container
                .tile_provider
                .pack_tiles(&uncovered, canvas);
            self.draw_tiles_by_indices(&uncovered, canvas);
            if pending {
                self.request_redraw();
            }
        }
    }

    fn render(&self, view: &MapView, canvas: &mut dyn Canvas) {
        let exact_indices = self.visible_tile_indices(view);

        if exact_indices.is_empty() {
            return;
        }

        let projection = self.globe_projection(view);
        if projection.active() {
            self.draw_globe(canvas, projection, &exact_indices);
            return;
        }

        let needs_more_exact_pack_frames = self
            .tile_container
            .tile_provider
            .pack_tiles(&exact_indices, canvas);

        let requires_redraw = self
            .tile_container
            .update_displayed_tiles(&exact_indices, ());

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
        canvas.draw_bundle_source(
            &TileBundleSource::new(&displayed_tiles),
            RenderOptions::default(),
        );

        if requires_redraw || needs_more_exact_pack_frames || needs_more_fallback_pack_frames {
            self.request_redraw();
        }
    }

    fn prepare(&self, view: &MapView) {
        let mut exact_indices = self.visible_tile_indices(view);

        if exact_indices.is_empty() {
            return;
        }

        let exact_z = exact_indices[0].z;
        let exact_missing = self.exact_tiles_missing(&exact_indices);
        if exact_missing {
            self.prioritize_center_tiles(&mut exact_indices, view);
        }

        let fallback_indices = if self.globe_projection(view).active() {
            if exact_z > 0 {
                vec![WrappingTileIndex::new(0, 0, 0)]
            } else {
                Vec::new()
            }
        } else if exact_missing {
            self.fallback_tile_indices(view, exact_z)
        } else {
            Vec::new()
        };
        let mut desired_indices = exact_indices.clone();
        for index in &fallback_indices {
            push_unique(&mut desired_indices, *index);
        }
        self.tile_container
            .tile_provider
            .update_desired_tiles(&desired_indices);

        for fallback_index in fallback_indices {
            Self::schedule_tile_load(
                fallback_index,
                false,
                self.tile_loader.clone(),
                self.tile_container.clone(),
                self.messenger.clone(),
            );
        }

        for index in exact_indices {
            Self::schedule_tile_load(
                index,
                true,
                self.tile_loader.clone(),
                self.tile_container.clone(),
                self.messenger.clone(),
            );
        }
    }

    fn set_messenger(&mut self, messenger: Arc<dyn Messenger>) {
        self.messenger = Some(messenger);
    }

    fn reset_renderer_cache(&mut self) {
        *self.globe_cache.lock() = None;
        self.tile_container.reset_renderer_cache();
        self.tile_container.tile_provider.reset_renderer_cache();
    }

    fn trim_memory(&mut self, aggressive: bool) {
        self.tile_container.tile_provider.trim_memory(aggressive);
        if aggressive {
            *self.globe_cache.lock() = None;
            self.tile_container.trim_memory();
        }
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

struct TileLoadGuard {
    index: WrappingTileIndex,
    request_id: u64,
    tiles: Arc<TilesContainer<(), RasterTileProvider>>,
}

impl Drop for TileLoadGuard {
    fn drop(&mut self) {
        self.tiles
            .tile_provider
            .set_cancelled(self.index, self.request_id);
    }
}

fn push_unique(indices: &mut Vec<WrappingTileIndex>, index: WrappingTileIndex) {
    if !indices.contains(&index) {
        indices.push(index);
    }
}

#[cfg(not(target_arch = "wasm32"))]
async fn load_tile_with_timeout(
    tile_loader: Arc<dyn RasterTileLoader>,
    index: TileIndex,
) -> Result<DecodedImage, GalileoError> {
    wait_for_tile(
        tile_loader.load(index),
        std::time::Duration::from_secs(30),
        index,
    )
    .await
}

#[cfg(not(target_arch = "wasm32"))]
async fn wait_for_tile(
    future: impl std::future::Future<Output = Result<DecodedImage, GalileoError>>,
    timeout: std::time::Duration,
    index: TileIndex,
) -> Result<DecodedImage, GalileoError> {
    let started = web_time::Instant::now();
    match tokio::time::timeout(timeout, future).await {
        Ok(result) => result,
        Err(_) => {
            log_slow_tile_stage("request_timeout", started.elapsed(), index);
            Err(GalileoError::Generic("tile request timed out".to_owned()))
        }
    }
}

#[cfg(target_arch = "wasm32")]
async fn load_tile_with_timeout(
    tile_loader: Arc<dyn RasterTileLoader>,
    index: TileIndex,
) -> Result<DecodedImage, GalileoError> {
    tile_loader.load(index).await
}

#[cfg(not(target_arch = "wasm32"))]
fn schedule_tile_retry(messenger: Arc<dyn Messenger>, retry_after: std::time::Duration) {
    async_runtime::spawn(async move {
        tokio::time::sleep(retry_after).await;
        messenger.request_redraw();
    });
}

#[cfg(target_arch = "wasm32")]
fn schedule_tile_retry(messenger: Arc<dyn Messenger>, retry_after: std::time::Duration) {
    use wasm_bindgen::JsCast;
    let Some(window) = web_sys::window() else {
        log::warn!("Cannot schedule raster tile retry without a browser window");
        return;
    };
    let callback = wasm_bindgen::closure::Closure::once(move || messenger.request_redraw());
    let delay = retry_after.as_millis().min(i32::MAX as u128) as i32;
    match window.set_timeout_with_callback_and_timeout_and_arguments_0(
        callback.as_ref().unchecked_ref(),
        delay,
    ) {
        Ok(_) => callback.forget(),
        Err(error) => log::warn!("Cannot schedule raster tile retry: {error:?}"),
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;

    #[tokio::test]
    async fn stalled_tile_load_is_timed_out() {
        let result = wait_for_tile(
            std::future::pending::<Result<DecodedImage, GalileoError>>(),
            std::time::Duration::from_millis(5),
            TileIndex::new(1, 1, 1),
        )
        .await;

        assert!(result.is_err());
    }
}
