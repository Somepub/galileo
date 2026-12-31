use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use ahash::{HashMap, HashMapExt, HashSet, HashSetExt};
use galileo_types::cartesian::{Rect, Vector2};

use super::FeatureId;
use crate::layer::scene_layer::{TerrainSurface, bounds_intersect};
use crate::render::render_bundle::RenderBundle;
use crate::render::{BundleSource, Canvas, PackedBundle};

#[derive(Debug, Copy, Clone, Hash, PartialEq, Eq)]
pub(super) struct BundleId(u64);

static NEXT_ID: AtomicU64 = AtomicU64::new(0);

impl BundleId {
    fn next() -> Self {
        Self(NEXT_ID.fetch_add(1, Ordering::Relaxed))
    }
}

struct StoredBundle {
    bundle: RenderBundle,
    bounds: Option<Rect>,
}

pub(super) struct BundleStore {
    bundle_size_limit: usize,
    unpacked: Vec<(BundleId, RenderBundle)>,
    packed: HashMap<BundleId, Box<dyn PackedBundle>>,
    sources: HashMap<BundleId, StoredBundle>,
    surface: Option<Arc<TerrainSurface>>,
    repack: VecDeque<BundleId>,
    feature_to_bundle_map: HashMap<FeatureId, BundleId>,
    required_update: UpdateType,
}

#[derive(Debug, Default)]
pub(super) enum UpdateType {
    #[default]
    None,
    All,
    Selected(HashSet<FeatureId>),
}

impl UpdateType {
    fn update_all(&mut self) {
        *self = UpdateType::All;
    }

    fn update_feature(&mut self, id: FeatureId) {
        if matches!(self, UpdateType::All) {
            return;
        }

        if matches!(self, UpdateType::None) {
            *self = UpdateType::Selected(HashSet::new());
        }

        if let UpdateType::Selected(sel) = self {
            sel.insert(id);
        }
    }

    fn updated(&mut self) {
        *self = UpdateType::None
    }
}

impl BundleStore {
    pub(super) fn new(bundle_size_limit: usize) -> Self {
        Self {
            bundle_size_limit,
            unpacked: vec![],
            packed: HashMap::new(),
            sources: HashMap::new(),
            surface: None,
            repack: VecDeque::new(),
            feature_to_bundle_map: HashMap::new(),
            required_update: UpdateType::All,
        }
    }

    pub(super) fn set_surface(&mut self, surface: Option<&Arc<TerrainSurface>>) {
        let unchanged = match (&self.surface, surface) {
            (None, None) => true,
            (Some(old), Some(new)) => Arc::ptr_eq(old, new),
            _ => false,
        };
        if unchanged {
            return;
        }
        if let (Some(previous), Some(surface)) = (self.surface.as_ref(), surface) {
            let changes = surface.changes_since(previous);
            let mut pending: HashSet<_> = self.repack.drain(..).collect();
            for (&id, source) in &self.sources {
                if source.bounds.is_some_and(|bounds| {
                    changes
                        .iter()
                        .any(|change| bounds_intersect(bounds, *change, true))
                }) {
                    pending.insert(id);
                }
            }
            self.repack = pending.into_iter().collect();
        } else {
            self.clear();
        }
        self.surface = surface.cloned();
    }

    fn pack_source(&self, canvas: &dyn Canvas, bundle: &RenderBundle) -> Box<dyn PackedBundle> {
        if let Some(surface) = &self.surface {
            let mut draped = bundle.clone();
            draped.drape_on_terrain(surface);
            canvas.pack_bundle(&draped)
        } else {
            canvas.pack_bundle(&bundle.for_globe())
        }
    }

    pub(super) fn pack(&mut self, canvas: &dyn Canvas) -> bool {
        for (id, bundle) in std::mem::take(&mut self.unpacked) {
            self.packed.insert(id, self.pack_source(canvas, &bundle));
            if self.surface.is_some() {
                let bounds = bundle.terrain_bounds();
                self.sources.insert(id, StoredBundle { bundle, bounds });
            }
        }

        let started = web_time::Instant::now();
        while let Some(id) = self.repack.pop_front() {
            if let Some(source) = self.sources.get(&id) {
                let packed = self.pack_source(canvas, &source.bundle);
                self.packed.insert(id, packed);
            }
            if started.elapsed() >= std::time::Duration::from_millis(4) {
                break;
            }
        }
        self.required_update.updated();
        !self.repack.is_empty()
    }

    pub(super) fn set_bundle_size_limit(&mut self, limit: usize) {
        self.bundle_size_limit = limit;
    }

    pub(super) fn clear(&mut self) {
        self.unpacked.clear();
        self.packed.clear();
        self.sources.clear();
        self.repack.clear();
        self.feature_to_bundle_map.clear();
        self.required_update.update_all();
    }

    pub(super) fn with_bundle(
        &mut self,
        predicate: impl FnOnce(&mut RenderBundle) -> FeatureId,
        dpi_scale_factor: f32,
    ) {
        let (bundle_id, curr_bundle) = {
            let v = self.curr_bundle(dpi_scale_factor);
            (v.0, &mut v.1)
        };

        let feature_id = predicate(curr_bundle);

        self.reset_feature(feature_id);

        self.feature_to_bundle_map.insert(feature_id, bundle_id);
    }

    fn curr_bundle(&mut self, dpi_scale_factor: f32) -> &mut (BundleId, RenderBundle) {
        if self.last_bundle_is_full() {
            let new_id = BundleId::next();
            self.unpacked
                .push((new_id, RenderBundle::new(dpi_scale_factor)));
        }

        let idx = self.unpacked.len() - 1;
        &mut self.unpacked[idx]
    }

    fn last_bundle_is_full(&self) -> bool {
        self.unpacked
            .iter()
            .last()
            .map(|(_, last)| last.world_set.approx_buffer_size() >= self.bundle_size_limit)
            .unwrap_or(true)
    }

    pub(super) fn reset_feature(&mut self, feature_id: FeatureId) {
        self.required_update.update_feature(feature_id);

        let Some(&bundle_id) = self.feature_to_bundle_map.get(&feature_id) else {
            return;
        };

        self.sources.remove(&bundle_id);
        if self.packed.remove(&bundle_id).is_none() {
            self.unpacked.retain(|(id, _)| *id != bundle_id);
        }

        for (&feature_id, &id) in &self.feature_to_bundle_map {
            if id == bundle_id {
                self.required_update.update_feature(feature_id);
            }
        }
    }

    pub(super) fn required_update(&mut self) -> UpdateType {
        std::mem::take(&mut self.required_update)
    }

    pub(super) fn defer_updates(&mut self, ids: impl IntoIterator<Item = FeatureId>) {
        for id in ids {
            self.required_update.update_feature(id);
        }
    }
}

impl BundleSource for BundleStore {
    fn len(&self) -> usize {
        self.packed.len()
    }

    fn visit<'a>(&'a self, visitor: &mut dyn FnMut(&'a dyn PackedBundle, f32, Vector2<f32>)) {
        for bundle in self.packed.values() {
            visitor(&**bundle, 1.0, Vector2::default());
        }
    }
}

#[cfg(test)]
mod tests {
    use std::{any::Any, sync::Arc};

    use galileo_types::cartesian::{Point3, Rect, Size};

    use super::{BundleStore, FeatureId};
    use crate::layer::scene_layer::{TerrainGrid, TerrainSurface};
    use crate::render::render_bundle::RenderBundle;
    use crate::render::{BundleToDraw, Canvas, PackedBundle, RenderOptions};

    #[derive(Default)]
    struct TestCanvas(parking_lot::Mutex<Vec<f32>>);

    struct TestBundle;

    impl PackedBundle for TestBundle {
        fn as_any(&self) -> &dyn Any {
            self
        }
    }

    impl Canvas for TestCanvas {
        fn size(&self) -> Size {
            Size::new(100.0, 100.0)
        }

        fn pack_bundle(&self, bundle: &RenderBundle) -> Box<dyn PackedBundle> {
            self.0.lock().push(bundle.screen_sets[0].anchor_point[2]);
            Box::new(TestBundle)
        }

        fn draw_bundles(&mut self, _: &[BundleToDraw], _: RenderOptions) {}

        fn draw_screen_sets(&mut self) -> bool {
            false
        }
    }

    fn grid(bounds: Rect, height: f32) -> TerrainGrid {
        TerrainGrid::new(bounds, 2, 2, vec![height; 4]).unwrap()
    }

    #[test]
    fn repacks_only_bundles_affected_by_new_terrain() {
        let a = grid(Rect::new(90.0, 0.0, 110.0, 20.0), 10.0);
        let b = grid(Rect::new(0.0, 0.0, 20.0, 20.0), 20.0);
        let mut store = BundleStore::new(0);
        let canvas = TestCanvas::default();
        store.set_surface(Some(&Arc::new(TerrainSurface::new(vec![a.clone()]))));
        for x in [5.0, 100.0] {
            store.with_bundle(
                |bundle| {
                    bundle.add_screen_circle(
                        &Point3::new(x, 5.0, 0.0),
                        2.0,
                        [255; 4],
                        None,
                        Default::default(),
                        false,
                    );
                    FeatureId::next()
                },
                1.0,
            );
        }
        store.pack(&canvas);
        assert_eq!(&*canvas.0.lock(), &[0.0, 10.0]);
        canvas.0.lock().clear();
        store.set_surface(Some(&Arc::new(TerrainSurface::new(vec![a, b]))));
        while store.pack(&canvas) {}
        assert_eq!(&*canvas.0.lock(), &[20.0]);
    }
}
