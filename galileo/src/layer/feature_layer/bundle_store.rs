use std::collections::{BTreeMap, BTreeSet};
use std::ops::Bound;

use ahash::{HashMap, HashMapExt, HashSet};
use galileo_types::cartesian::Vector2;

use super::FeatureId;
use crate::render::render_bundle::RenderBundle;
use crate::render::{BundleSource, Canvas, PackedBundle};

#[derive(Debug, Copy, Clone, Hash, PartialEq, Eq, PartialOrd, Ord)]
struct BundleId(FeatureId);

struct UnpackedBundle {
    id: BundleId,
    dpi_scale_factor: f32,
    bundle: RenderBundle,
}

#[derive(Default)]
struct Rebuild {
    pending: BTreeSet<FeatureId>,
    replaced: HashSet<BundleId>,
    unpacked: Vec<UnpackedBundle>,
    packed: Vec<(BundleId, Box<dyn PackedBundle>)>,
    feature_to_bundle_map: HashMap<FeatureId, BundleId>,
}

pub(super) struct BundleStore {
    bundle_size_limit: usize,
    packed: BTreeMap<BundleId, Box<dyn PackedBundle>>,
    feature_to_bundle_map: HashMap<FeatureId, BundleId>,
    required_update: UpdateType,
    rebuild: Option<Rebuild>,
}

#[derive(Debug, Default)]
enum UpdateType {
    #[default]
    None,
    All,
    Selected(HashSet<FeatureId>),
}

impl UpdateType {
    fn update_feature(&mut self, id: FeatureId) {
        match self {
            UpdateType::All => {}
            UpdateType::None => *self = UpdateType::Selected(HashSet::from_iter([id])),
            UpdateType::Selected(selected) => {
                selected.insert(id);
            }
        }
    }
}

impl Rebuild {
    fn pack(&mut self, count: usize, canvas: &dyn Canvas) {
        for unpacked in self.unpacked.drain(..count) {
            let packed = canvas.pack_bundle(&unpacked.bundle);
            self.packed.push((unpacked.id, packed));
        }
    }
}

impl BundleStore {
    pub(super) fn new(bundle_size_limit: usize) -> Self {
        Self {
            bundle_size_limit,
            packed: BTreeMap::new(),
            feature_to_bundle_map: HashMap::new(),
            required_update: UpdateType::All,
            rebuild: None,
        }
    }

    pub(super) fn set_bundle_size_limit(&mut self, limit: usize) {
        self.bundle_size_limit = limit;
    }

    pub(super) fn clear(&mut self) {
        self.packed.clear();
        self.feature_to_bundle_map.clear();
        self.required_update = UpdateType::All;
        self.rebuild = None;
    }

    pub(super) fn reset_feature(&mut self, feature_id: FeatureId) {
        let already_pending = self
            .rebuild
            .as_ref()
            .is_some_and(|rebuild| rebuild.pending.contains(&feature_id));
        if !already_pending {
            self.required_update.update_feature(feature_id);
        }
    }

    pub(super) fn begin_rebuild(&mut self, all_features: impl Iterator<Item = FeatureId>) {
        if self.rebuild.is_some() {
            return;
        }

        let mut rebuild = Rebuild::default();
        match std::mem::take(&mut self.required_update) {
            UpdateType::None => return,
            UpdateType::All => rebuild.pending.extend(all_features),
            UpdateType::Selected(ids) => rebuild.pending.extend(ids),
        }

        rebuild.replaced = rebuild
            .pending
            .iter()
            .filter_map(|id| self.feature_to_bundle_map.get(id).copied())
            .collect();
        if !rebuild.replaced.is_empty() {
            rebuild.pending.extend(
                self.feature_to_bundle_map
                    .iter()
                    .filter(|(_, bundle_id)| rebuild.replaced.contains(bundle_id))
                    .map(|(feature_id, _)| *feature_id),
            );
        }

        self.rebuild = Some(rebuild);
    }

    pub(super) fn next_pending(&mut self) -> Option<FeatureId> {
        self.rebuild.as_mut()?.pending.pop_first()
    }

    pub(super) fn needs_rebuild(&self) -> bool {
        self.rebuild.is_some() || !matches!(self.required_update, UpdateType::None)
    }

    pub(super) fn render_feature(
        &mut self,
        feature_id: FeatureId,
        dpi_scale_factor: f32,
        render: impl FnOnce(&mut RenderBundle),
    ) {
        let bundle_size_limit = self.bundle_size_limit;
        let rebuild = self.rebuild.get_or_insert_default();

        let has_room = rebuild.unpacked.last().is_some_and(|last| {
            let between = (
                Bound::Excluded(last.id),
                Bound::Excluded(BundleId(feature_id)),
            );
            last.dpi_scale_factor == dpi_scale_factor
                && last.bundle.world_set.approx_buffer_size() < bundle_size_limit
                && self
                    .packed
                    .range(between)
                    .all(|(id, _)| rebuild.replaced.contains(id))
        });
        if !has_room {
            rebuild.unpacked.push(UnpackedBundle {
                id: BundleId(feature_id),
                dpi_scale_factor,
                bundle: RenderBundle::new(dpi_scale_factor),
            });
        }

        if let Some(current) = rebuild.unpacked.last_mut() {
            render(&mut current.bundle);
            rebuild.feature_to_bundle_map.insert(feature_id, current.id);
        }
    }

    pub(super) fn pack_full_bundles(&mut self, canvas: &dyn Canvas) {
        if let Some(rebuild) = &mut self.rebuild {
            rebuild.pack(rebuild.unpacked.len().saturating_sub(1), canvas);
        }
    }

    pub(super) fn pack(&mut self, canvas: &dyn Canvas) {
        let Some(rebuild) = &mut self.rebuild else {
            return;
        };

        let is_complete = rebuild.pending.is_empty();
        let can_show = is_complete || rebuild.replaced.is_empty();
        let still_open = usize::from(!can_show);
        let ready = rebuild.unpacked.len().saturating_sub(still_open);
        rebuild.pack(ready, canvas);

        if !can_show {
            return;
        }

        let replaced = std::mem::take(&mut rebuild.replaced);
        if !replaced.is_empty() {
            self.packed.retain(|id, _| !replaced.contains(id));
            self.feature_to_bundle_map
                .retain(|_, bundle_id| !replaced.contains(bundle_id));
        }
        self.packed.extend(rebuild.packed.drain(..));
        self.feature_to_bundle_map
            .extend(rebuild.feature_to_bundle_map.drain());

        if is_complete {
            self.rebuild = None;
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
