//! [Vector tile layers](VectorTileLayer) load prepared vector tiles using a
//! [data provider](crate::layer::vector_tile_layer::tile_provider::VectorTileProvider) and draw them to the map with
//! the given [`VectorTileStyle`].

use std::any::Any;
use std::collections::HashSet;
use std::sync::Arc;
use web_time::Duration;

use galileo_mvt::{MvtFeature, MvtGeometry};
use galileo_types::MultiPolygon;
use galileo_types::cartesian::{CartesianPoint2d, CartesianPoint3d, Point2, Point3, Vector2};
use galileo_types::geometry::CartesianGeometry2d;
use galileo_types::impls::{ClosedContour, Polygon};
use parking_lot::Mutex;
pub use vector_tile::VectorTile;

use crate::Color;
use crate::expr::{ColorExpr, EmptyExprFeature, ExprView};
use crate::globe::Globe;
use crate::layer::Layer;
use crate::layer::attribution::Attribution;
use crate::layer::scene_layer::TerrainSurface;
use crate::layer::vector_tile_layer::style::VectorTileStyle;
use crate::layer::vector_tile_layer::tile_provider::{VectorTileProvider, VtStyleId};
use crate::messenger::Messenger;
use crate::render::render_bundle::RenderBundle;
use crate::render::{BundleToDraw, Canvas, PackedBundle, PolygonPaint, RenderOptions};
use crate::tile_schema::{TileIndex, TileSchema, WrappingTileIndex};
use crate::view::MapView;

mod builder;
pub mod style;
mod terrain;
pub mod tile_provider;
mod vector_tile;
pub use builder::VectorTileLayerBuilder;

use super::tiles::TilesContainer;

#[cfg(any(target_arch = "wasm32", target_os = "android"))]
const FALLBACK_LEVELS: u32 = 1;
#[cfg(not(any(target_arch = "wasm32", target_os = "android")))]
const FALLBACK_LEVELS: u32 = 3;

/// Vector tile layers use [tile providers](VectorTileProvider) to load prepared vector tiles, and then render them using
/// specified [styles](VectorTileStyle).
pub struct VectorTileLayer {
    tile_provider: VectorTileProvider,
    tile_schema: TileSchema,
    style_id: VtStyleId,
    displayed_tiles: TilesContainer<VtStyleId, VectorTileProvider>,
    prev_background: Mutex<Option<PreviousBackground>>,
    terrain_cache: Mutex<terrain::TerrainCache>,
    globe_background: Mutex<Option<(Color, Arc<dyn PackedBundle>)>>,
    attribution: Option<Attribution>,
}

impl Drop for VectorTileLayer {
    fn drop(&mut self) {
        self.tile_provider.drop_style(self.style_id);
    }
}

impl std::fmt::Debug for VectorTileLayer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RasterTileLayer")
            .field("tile_schema", &self.tile_schema)
            .field("style_id", &self.style_id)
            .finish()
    }
}

#[derive(Debug, Clone)]
struct PreviousBackground {
    color: ColorExpr,
    replaced_at: web_time::Instant,
}

impl Layer for VectorTileLayer {
    fn render(&self, view: &MapView, canvas: &mut dyn Canvas) {
        let exact_indices = self.visible_tile_indices(view);
        let exact_z = exact_indices.first().map(|index| index.z);
        let fallback_indices = exact_z
            .filter(|_| self.exact_tiles_missing(&exact_indices))
            .map(|z| self.fallback_tile_indices(view, z))
            .unwrap_or_default();

        let mut to_pack = Vec::new();
        let mut seen = HashSet::new();
        for index in fallback_indices.iter().chain(&exact_indices) {
            let index = TileIndex::from(*index);
            if seen.insert(index) {
                to_pack.push(index);
            }
        }
        let needs_redraw = self
            .tile_provider
            .pack_tiles(&to_pack, self.style_id, canvas);
        let requires_redraw = self
            .displayed_tiles
            .update_displayed_tiles(&exact_indices, self.style_id);

        let Some(background_bundle) = self.create_background_bundle(view, canvas) else {
            // View is impossible to render
            return;
        };

        let fallback_tiles: Vec<_> = fallback_indices
            .iter()
            .filter_map(|index| {
                let bundle = self
                    .tile_provider
                    .get_tile(TileIndex::from(*index), self.style_id)?;
                let bbox = self.tile_schema.tile_bbox(*index)?;
                Some((
                    bundle,
                    Vector2::new(bbox.x_min() as f32, bbox.y_max() as f32),
                ))
            })
            .collect();
        let displayed_tiles = self.displayed_tiles.tiles.lock();
        let to_render: Vec<_> =
            std::iter::once(BundleToDraw::with_opacity(&*background_bundle, 1.0))
                .chain(
                    fallback_tiles
                        .iter()
                        .map(|(bundle, position)| BundleToDraw::new(&**bundle, 1.0, *position)),
                )
                .chain(displayed_tiles.values().filter_map(|v| {
                    let bbox = self.tile_schema.tile_bbox(v.index)?;
                    Some(BundleToDraw::new(
                        &*v.bundle,
                        v.opacity,
                        Vector2::new(bbox.x_min() as f32, bbox.y_max() as f32),
                    ))
                }))
                .collect();

        canvas.draw_bundles(&to_render, RenderOptions::default());
        drop(displayed_tiles);
        if requires_redraw || needs_redraw {
            self.tile_provider.request_redraw();
        }
    }

    fn render_with_terrain(
        &self,
        view: &MapView,
        canvas: &mut dyn Canvas,
        surface: Option<&Arc<TerrainSurface>>,
    ) {
        if let Some(surface) = surface {
            self.render_terrain(view, canvas, surface);
        } else {
            self.terrain_cache.lock().clear();
            self.render(view, canvas);
        }
    }

    fn prepare(&self, view: &MapView) {
        let exact_indices = self.visible_tile_indices(view);
        if exact_indices.is_empty() {
            return;
        }

        let mut indices = Vec::new();
        let mut seen = HashSet::new();
        for index in &exact_indices {
            let index = TileIndex::from(*index);
            if seen.insert(index) {
                indices.push(index);
            }
        }
        let missing = if self.terrain_cache.lock().has_surface() {
            exact_indices.iter().any(|index| {
                self.tile_provider
                    .get_source(TileIndex::from(*index), self.style_id)
                    .is_none()
            })
        } else {
            self.exact_tiles_missing(&exact_indices)
        };
        if missing {
            for index in self.fallback_tile_indices(view, exact_indices[0].z) {
                let index = TileIndex::from(index);
                if seen.insert(index) {
                    indices.push(index);
                }
            }
        }
        self.tile_provider.prepare_tiles(&indices, self.style_id);
    }

    fn set_messenger(&mut self, messenger: Arc<dyn Messenger>) {
        self.tile_provider.set_messenger(messenger);
    }

    fn reset_renderer_cache(&mut self) {
        self.terrain_cache.lock().clear();
        *self.globe_background.lock() = None;
        self.displayed_tiles.reset_renderer_cache();
        self.tile_provider.reset_renderer_cache();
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

impl VectorTileLayer {
    /// Style of the layer.
    pub fn style(&self) -> Arc<VectorTileStyle> {
        self.tile_provider
            .get_style(self.style_id)
            .unwrap_or_default()
    }

    /// Creates a new layer with the given url source.
    pub fn new(
        mut tile_provider: VectorTileProvider,
        style: VectorTileStyle,
        tile_schema: TileSchema,
        attribution: Option<Attribution>,
    ) -> Self {
        let style_id = tile_provider.add_style(style);
        Self {
            tile_provider: tile_provider.clone(),
            tile_schema: tile_schema.clone(),
            style_id,
            displayed_tiles: TilesContainer::new(tile_schema, tile_provider),
            prev_background: Default::default(),
            terrain_cache: Default::default(),
            globe_background: Default::default(),
            attribution,
        }
    }

    fn visible_tile_indices(&self, view: &MapView) -> Vec<WrappingTileIndex> {
        self.tile_schema
            .iter_tiles(view)
            .map(Iterator::collect)
            .unwrap_or_default()
    }

    fn exact_tiles_missing(&self, indices: &[WrappingTileIndex]) -> bool {
        indices.iter().any(|index| {
            self.tile_provider
                .get_tile(TileIndex::from(*index), self.style_id)
                .is_none()
        })
    }

    fn fallback_tile_indices(&self, view: &MapView, exact_z: u32) -> Vec<WrappingTileIndex> {
        let min_z = exact_z.saturating_sub(FALLBACK_LEVELS);
        let mut result = Vec::new();
        let mut seen = HashSet::new();

        for z in min_z..exact_z {
            let Some(indices) = self.tile_schema.iter_tiles_at_z(view, z) else {
                continue;
            };
            for index in indices {
                if seen.insert(index) {
                    result.push(index);
                }
            }
        }

        let Some(position) = view.projected_position() else {
            return result;
        };
        let center = Point2::new(position.x(), position.y());
        result.sort_by(|left, right| {
            left.z.cmp(&right.z).then_with(|| {
                let left_distance = self
                    .tile_schema
                    .tile_bbox(*left)
                    .map(|bbox| bbox.center().distance_sq(&center))
                    .unwrap_or(f64::INFINITY);
                let right_distance = self
                    .tile_schema
                    .tile_bbox(*right)
                    .map(|bbox| bbox.center().distance_sq(&center))
                    .unwrap_or(f64::INFINITY);
                left_distance.total_cmp(&right_distance)
            })
        });
        result
    }

    fn fade_in_duration(&self) -> Duration {
        self.displayed_tiles.fade_in_duration()
    }

    fn set_fade_in_duration(&mut self, fade_in_duration: Duration) {
        self.displayed_tiles.set_fade_in_duration(fade_in_duration);
    }

    /// Change style of the layer and redraw it.
    pub fn update_style(&mut self, style: VectorTileStyle) {
        self.terrain_cache.lock().clear();
        let new_style_id = self.tile_provider.add_style(style);
        if let Some(curr_style) = self.tile_provider.get_style(self.style_id) {
            *self.prev_background.lock() = Some(PreviousBackground {
                color: curr_style.background.clone(),
                replaced_at: web_time::Instant::now(),
            });
        }
        self.tile_provider.drop_style(self.style_id);
        self.style_id = new_style_id;
    }

    /// Returns features, visible in the layer at the given point with the given map view.
    pub fn get_features_at(
        &self,
        point: &impl CartesianPoint2d<Num = f64>,
        view: &MapView,
    ) -> Vec<(String, MvtFeature)> {
        const PIXEL_TOLERANCE: f64 = 2.0;
        let view_resolution = view.resolution();
        let res_tolerance = view_resolution * PIXEL_TOLERANCE;

        let mut features = vec![];
        if let Some(iter) = self.tile_schema.iter_tiles(view) {
            for index in iter {
                let Some(tile_bbox) = self.tile_schema.tile_bbox(index) else {
                    continue;
                };

                if !tile_bbox.shrink(-res_tolerance).contains(point) {
                    continue;
                }

                let Some(lod_resolution) = self.tile_schema.lod_resolution(index.z) else {
                    continue;
                };

                let tile_resolution = lod_resolution * self.tile_schema.tile_width() as f64;

                let tile_point = Point2::new(
                    ((point.x() - tile_bbox.x_min()) / tile_resolution) as f32,
                    ((tile_bbox.y_max() - point.y()) / tile_resolution) as f32,
                );

                let tolerance = ((view.resolution() / tile_resolution) * PIXEL_TOLERANCE) as f32;

                if let Some(mvt_tile) = self.tile_provider.get_mvt_tile(index.into()) {
                    for layer in &mvt_tile.layers {
                        for feature in &layer.features {
                            match &feature.geometry {
                                MvtGeometry::Point(points) => {
                                    if points
                                        .iter()
                                        .any(|p| p.is_point_inside(&tile_point, tolerance))
                                    {
                                        features.push((layer.name.clone(), feature.clone()));
                                    }
                                }
                                MvtGeometry::LineString(contours) => {
                                    if contours.is_point_inside(&tile_point, tolerance) {
                                        features.push((layer.name.clone(), feature.clone()));
                                    }
                                }
                                MvtGeometry::Polygon(polygons) => {
                                    if polygons
                                        .polygons()
                                        .any(|p| p.is_point_inside(&tile_point, tolerance))
                                    {
                                        features.push((layer.name.clone(), feature.clone()));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        features
    }

    fn create_background_bundle(
        &self,
        view: &MapView,
        canvas: &mut dyn Canvas,
    ) -> Option<Arc<dyn PackedBundle>> {
        let mut bundle = RenderBundle::new(view.dpi_scale_factor());
        let globe = Globe::for_view(view).active();
        let bbox = if globe {
            self.tile_schema.world_bounds()
        } else {
            view.get_bbox()?
        };
        let bounds = Polygon::new(
            ClosedContour::new(vec![
                Point3::new(bbox.x_min(), bbox.y_min(), 0.0),
                Point3::new(bbox.x_min(), bbox.y_max(), 0.0),
                Point3::new(bbox.x_max(), bbox.y_max(), 0.0),
                Point3::new(bbox.x_max(), bbox.y_min(), 0.0),
            ]),
            vec![],
        );
        let style = self.tile_provider.get_style(self.style_id)?;

        let lod = self.tile_schema.select_lod(view.resolution())?;
        let expr_view = ExprView {
            resolution: lod.resolution,
            z_index: Some(lod.z_index),
        };

        let mut prev_background = self.prev_background.lock();
        let new_color = style.background.eval(&EmptyExprFeature, expr_view)?;
        let color = match &*prev_background {
            Some(prev) => {
                let k = web_time::Instant::now()
                    .duration_since(prev.replaced_at)
                    .as_secs_f32()
                    / self.fade_in_duration().as_secs_f32();

                if k >= 1.0 {
                    *prev_background = None;
                    new_color
                } else {
                    let prev_color = prev.color.eval(&EmptyExprFeature, expr_view)?;
                    prev_color.blend(new_color.with_alpha((new_color.a() as f32 * k) as u8))
                }
            }
            None => new_color,
        };

        // The background of the whole globe does not depend on the position of the view.
        let mut globe_background = self.globe_background.lock();
        if globe
            && let Some((cached_color, bundle)) = &*globe_background
            && *cached_color == color
        {
            return Some(bundle.clone());
        }

        bundle.add_polygon(&bounds, &PolygonPaint { color }, view.resolution());

        let packed: Arc<dyn PackedBundle> = canvas.pack_bundle(&bundle.for_globe()).into();
        *globe_background = globe.then(|| (color, packed.clone()));
        Some(packed)
    }

    /// Returns the reference to the layer's tile provider.
    pub fn provider(&self) -> &VectorTileProvider {
        &self.tile_provider
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::platform::native::vt_processor::ThreadVtProcessor;
    use crate::tests::TestTileLoader;
    use crate::tile_schema::TileSchemaBuilder;

    fn test_layer() -> VectorTileLayer {
        let tile_schema = TileSchemaBuilder::web_mercator(0..=18).build().unwrap();
        let mut provider = VectorTileProvider::new(
            Arc::new(TestTileLoader {}),
            Arc::new(ThreadVtProcessor::new(tile_schema.clone())),
        );

        let style_id = provider.add_style(VectorTileStyle::default());
        VectorTileLayer {
            tile_provider: provider.clone(),
            tile_schema: TileSchemaBuilder::web_mercator(0..18).build().unwrap(),
            style_id,
            displayed_tiles: TilesContainer::new(tile_schema, provider),
            prev_background: Default::default(),
            terrain_cache: Default::default(),
            globe_background: Default::default(),
            attribution: None,
        }
    }

    #[test]
    fn update_style_drops_previous_style() {
        let mut layer = test_layer();
        let style_id = layer.style_id;
        assert!(layer.tile_provider.get_style(style_id).is_some());

        layer.update_style(VectorTileStyle::default());
        let new_style_id = layer.style_id;
        assert!(layer.tile_provider.get_style(new_style_id).is_some());
        assert!(layer.tile_provider.get_style(style_id).is_none());
    }
}
