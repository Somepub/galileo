use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
    time::Duration,
};

use galileo_types::cartesian::Vector2;

use super::VectorTileLayer;
use crate::{
    layer::scene_layer::{TerrainSurface, bounds_intersect},
    render::{BundleToDraw, Canvas, PackedBundle, RenderOptions},
    tile_schema::{TileIndex, WrappingTileIndex},
    view::MapView,
};

#[derive(Default)]
pub(super) struct TerrainCache {
    surface: Option<Arc<TerrainSurface>>,
    tiles: HashMap<WrappingTileIndex, Box<dyn PackedBundle>>,
}

impl TerrainCache {
    pub(super) fn has_surface(&self) -> bool {
        self.surface.is_some()
    }

    pub(super) fn clear(&mut self) {
        self.surface = None;
        self.tiles.clear();
    }
}

impl VectorTileLayer {
    pub(super) fn render_terrain(
        &self,
        view: &MapView,
        canvas: &mut dyn Canvas,
        surface: &Arc<TerrainSurface>,
    ) {
        let exact = self.visible_tile_indices(view);
        let missing = exact.iter().any(|index| {
            self.tile_provider
                .get_source(TileIndex::from(*index), self.style_id)
                .is_none()
        });
        let fallback = exact
            .first()
            .filter(|_| missing)
            .map(|index| self.fallback_tile_indices(view, index.z))
            .unwrap_or_default();
        let indices: Vec<_> = fallback.iter().chain(&exact).copied().collect();
        let needed: HashSet<_> = indices.iter().copied().collect();
        let mut cache = self.terrain_cache.lock();
        if let Some(previous) = &cache.surface {
            if !Arc::ptr_eq(previous, surface) {
                let changes = surface.changes_since(previous);
                cache.tiles.retain(|index, _| {
                    self.tile_schema.tile_bbox(*index).is_some_and(|bounds| {
                        !changes
                            .iter()
                            .any(|change| bounds_intersect(bounds, *change, true))
                    })
                });
            }
        } else {
            cache.tiles.clear();
        }
        cache.surface = Some(surface.clone());
        cache.tiles.retain(|index, _| needed.contains(index));
        let started = web_time::Instant::now();
        let mut uploads = 0;
        let mut pending = false;
        for index in &indices {
            if cache.tiles.contains_key(index) {
                continue;
            }
            let Some(source) = self
                .tile_provider
                .get_source(TileIndex::from(*index), self.style_id)
            else {
                continue;
            };
            let Some(bounds) = self.tile_schema.tile_bbox(*index) else {
                continue;
            };
            if uploads >= if cfg!(target_os = "android") { 3 } else { 8 }
                || (uploads > 0 && started.elapsed() >= Duration::from_millis(6))
            {
                pending = true;
                break;
            }
            let mut draped = (*source).clone();
            draped.drape_on_terrain_at(surface, [bounds.x_min(), bounds.y_max()]);
            cache.tiles.insert(*index, canvas.pack_bundle(&draped));
            uploads += 1;
        }
        let Some(background) = self.create_background_bundle(view, canvas) else {
            return;
        };
        let bundles: Vec<_> = std::iter::once(BundleToDraw::with_opacity(&*background, 1.0))
            .chain(indices.iter().filter_map(|index| {
                let bundle = cache.tiles.get(index)?;
                let bounds = self.tile_schema.tile_bbox(*index)?;
                Some(BundleToDraw::new(
                    &**bundle,
                    1.0,
                    Vector2::new(bounds.x_min() as f32, bounds.y_max() as f32),
                ))
            }))
            .collect();
        canvas.draw_bundles(&bundles, RenderOptions::default());
        if pending {
            self.tile_provider.request_redraw();
        }
    }
}
