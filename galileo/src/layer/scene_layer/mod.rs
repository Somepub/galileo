//! Textured terrain and moving models sharing a depth-tested draw pass.
//!
//! Coordinates and heights must use the layer's projected CRS and map units.
//! Camera tilt is controlled separately through [`MapView`].

pub(crate) mod globe;
mod gltf;
mod model;
mod surface;
mod terrain;
#[cfg(test)]
mod upload_tests;

use globe::Globe;
use std::any::Any;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use galileo_types::geo::Crs;
use parking_lot::Mutex;

use super::Layer;
use crate::error::GalileoError;
use crate::layer::attribution::Attribution;
use crate::messenger::Messenger;
use crate::render::render_bundle::RenderBundle;
use crate::render::{BundleToDraw, Canvas, PackedBundle, RenderOptions};
use crate::view::MapView;

pub use gltf::load_gltf;
pub use model::{PoseFrame, PoseTrack, SceneModel, ScenePose};
pub use surface::TerrainSurface;
pub(crate) use surface::intersects as bounds_intersect;
pub use terrain::{TerrainGrid, TerrainTile};

/// Controls whether the scene uses elevation and full model orientation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SceneMode {
    /// Flatten terrain and models onto the map plane.
    Flat,
    /// Render terrain and models at their supplied elevations.
    #[default]
    Terrain,
    /// Curve Web Mercator meshes into a globe at world scale.
    Globe,
}

struct Instance {
    model: Arc<SceneModel>,
    pose: ScenePose,
}

struct SceneState {
    tiles: Vec<TerrainTile>,
    surface: Option<Arc<TerrainSurface>>,
    models: BTreeMap<u64, Instance>,
    mode: SceneMode,
    projection: Globe,
    terrain_cache: Option<Box<dyn PackedBundle>>,
    model_cache: BTreeMap<u64, Box<dyn PackedBundle>>,
    hidden: BTreeSet<u64>,
    terrain_visible: bool,
    messenger: Option<Arc<dyn Messenger>>,
}

/// A scene of supplied terrain tiles and model instances.
///
/// The scene is rendered in one draw batch so its terrain and models share depth.
/// Other layers retain their usual map ordering. Tiles and models are supplied by
/// the application; this layer does not download data or simulate vehicle dynamics.
#[derive(Clone)]
pub struct SceneLayer {
    crs: Crs,
    state: Arc<Mutex<SceneState>>,
}

impl SceneLayer {
    /// Creates an empty scene in the given projected CRS.
    pub fn new(crs: Crs) -> Self {
        Self {
            crs,
            state: Arc::new(Mutex::new(SceneState {
                tiles: Vec::new(),
                surface: None,
                models: BTreeMap::new(),
                mode: SceneMode::Terrain,
                projection: Globe::default(),
                terrain_cache: None,
                model_cache: BTreeMap::new(),
                hidden: BTreeSet::new(),
                terrain_visible: true,
                messenger: None,
            })),
        }
    }

    fn redraw(messenger: Option<Arc<dyn Messenger>>) {
        if let Some(messenger) = messenger {
            messenger.request_redraw();
        }
    }

    /// Replaces the terrain tiles. Adjacent grids should share edge samples.
    pub fn set_terrain(&self, tiles: Vec<TerrainTile>) {
        let messenger = {
            let mut state = self.state.lock();
            state.surface = (!tiles.is_empty()).then(|| {
                Arc::new(TerrainSurface::new(
                    tiles.iter().map(|tile| tile.grid().clone()).collect(),
                ))
            });
            state.tiles = tiles;
            state.terrain_cache = None;
            state.messenger.clone()
        };
        Self::redraw(messenger);
    }

    /// Changes the scene mode. The application controls the camera rotation.
    pub fn set_mode(&self, mode: SceneMode) {
        let messenger = {
            let mut state = self.state.lock();
            if state.mode == mode {
                return;
            }
            state.mode = mode;
            state.terrain_cache = None;
            state.model_cache.clear();
            state.messenger.clone()
        };
        Self::redraw(messenger);
    }

    /// Inserts or replaces a model instance.
    pub fn set_model(
        &self,
        id: u64,
        model: Arc<SceneModel>,
        pose: ScenePose,
    ) -> Result<(), GalileoError> {
        if !pose.is_valid() {
            return Err(GalileoError::Configuration("invalid scene pose".into()));
        }
        let messenger = {
            let mut state = self.state.lock();
            state.models.insert(id, Instance { model, pose });
            state.model_cache.remove(&id);
            state.messenger.clone()
        };
        Self::redraw(messenger);
        Ok(())
    }

    /// Updates an existing model pose. Returns false if the ID is unknown.
    pub fn set_pose(&self, id: u64, pose: ScenePose) -> Result<bool, GalileoError> {
        if !pose.is_valid() {
            return Err(GalileoError::Configuration("invalid scene pose".into()));
        }
        let messenger = {
            let mut state = self.state.lock();
            let Some(instance) = state.models.get_mut(&id) else {
                return Ok(false);
            };
            if instance.pose == pose {
                return Ok(true);
            }
            instance.pose = pose;
            state.model_cache.remove(&id);
            state.messenger.clone()
        };
        Self::redraw(messenger);
        Ok(true)
    }

    /// Removes a model instance.
    pub fn remove_model(&self, id: u64) -> bool {
        let messenger = {
            let mut state = self.state.lock();
            if state.models.remove(&id).is_none() {
                return false;
            }
            state.model_cache.remove(&id);
            state.messenger.clone()
        };
        Self::redraw(messenger);
        true
    }

    /// Controls visibility of an individual model without rebuilding its GPU resources.
    pub fn set_model_visible(&self, id: u64, visible: bool) {
        let messenger = {
            let mut state = self.state.lock();
            if visible {
                state.hidden.remove(&id);
            } else {
                state.hidden.insert(id);
            }
            state.messenger.clone()
        };
        Self::redraw(messenger);
    }

    /// Controls drawing of terrain textures while retaining elevation queries.
    pub fn set_terrain_visible(&self, visible: bool) {
        let messenger = {
            let mut state = self.state.lock();
            state.terrain_visible = visible;
            state.messenger.clone()
        };
        Self::redraw(messenger);
    }

    /// Returns the current immutable terrain surface.
    pub fn terrain_surface(&self) -> Option<Arc<TerrainSurface>> {
        self.state.lock().surface.clone()
    }

    /// Returns the first terrain elevation covering a projected position.
    pub fn elevation_at(&self, x: f64, y: f64) -> Option<f32> {
        self.state
            .lock()
            .tiles
            .iter()
            .find_map(|tile| tile.grid().elevation_at(x, y))
    }
}

struct UploadBudget {
    started: web_time::Instant,
    uploads: usize,
}

impl UploadBudget {
    fn new() -> Self {
        Self {
            started: web_time::Instant::now(),
            uploads: 0,
        }
    }

    fn take(&mut self) -> bool {
        let limit = if cfg!(target_os = "android") { 3 } else { 8 };
        if self.uploads >= limit
            || (self.uploads > 0 && self.started.elapsed() >= std::time::Duration::from_millis(6))
        {
            return false;
        }
        self.uploads += 1;
        true
    }
}

impl SceneState {
    fn update_projection(&mut self, view: &MapView) {
        let projection = if self.mode == SceneMode::Globe {
            Globe::for_view(view)
        } else {
            Globe::default()
        };
        if self.projection != projection {
            self.projection = projection;
            self.terrain_cache = None;
            self.model_cache.clear();
        }
    }

    fn upload_terrain(
        &mut self,
        view: &MapView,
        canvas: &dyn Canvas,
        budget: &mut UploadBudget,
    ) -> bool {
        if !self.terrain_visible || self.terrain_cache.is_some() || self.tiles.is_empty() {
            return false;
        }
        if !budget.take() {
            return true;
        }
        let mut bundle = RenderBundle::new(view.dpi_scale_factor());
        for tile in &self.tiles {
            if let Err(error) =
                tile.append(&mut bundle, self.mode == SceneMode::Flat, self.projection)
            {
                log::warn!("Failed to build terrain mesh: {error}");
                return false;
            }
        }
        self.terrain_cache = Some(canvas.pack_bundle(&bundle));
        false
    }

    fn upload_models(
        &mut self,
        view: &MapView,
        canvas: &dyn Canvas,
        budget: &mut UploadBudget,
    ) -> bool {
        let missing: Vec<_> = self
            .models
            .keys()
            .filter(|id| !self.hidden.contains(id) && !self.model_cache.contains_key(id))
            .copied()
            .collect();
        for id in missing {
            if !budget.take() {
                return true;
            }
            let instance = &self.models[&id];
            let mut bundle = RenderBundle::new(view.dpi_scale_factor());
            if let Err(error) = instance.model.append(
                &mut bundle,
                instance.pose,
                self.mode == SceneMode::Flat,
                self.projection,
            ) {
                log::warn!("Failed to build scene model: {error}");
                continue;
            }
            self.model_cache.insert(id, canvas.pack_bundle(&bundle));
        }
        false
    }
}

impl SceneLayer {
    /// Draws distinct scenes in one depth-tested pass.
    /// Returns true when uploads remain for a subsequent frame.
    pub fn render_many(scenes: &[&Self], view: &MapView, canvas: &mut dyn Canvas) -> bool {
        let mut scenes: Vec<_> = scenes
            .iter()
            .copied()
            .enumerate()
            .filter(|(_, scene)| view.crs() == &scene.crs)
            .collect();
        // Acquire locks consistently, then restore the caller's priority order.
        scenes.sort_unstable_by_key(|(index, scene)| (Arc::as_ptr(&scene.state) as usize, *index));
        scenes.dedup_by(|(_, a), (_, b)| Arc::ptr_eq(&a.state, &b.state));
        let mut states: Vec<_> = scenes
            .into_iter()
            .map(|(index, scene)| (index, scene.state.lock()))
            .collect();
        states.sort_unstable_by_key(|(index, _)| *index);
        let mut budget = UploadBudget::new();
        let mut pending = false;
        for (_, state) in &mut states {
            state.update_projection(view);
            pending |= state.upload_terrain(view, canvas, &mut budget);
        }
        for (_, state) in &mut states {
            pending |= state.upload_models(view, canvas, &mut budget);
        }
        let bundles: Vec<_> = states
            .iter()
            .filter(|(_, state)| state.terrain_visible)
            .filter_map(|(_, state)| state.terrain_cache.as_ref())
            .chain(states.iter().flat_map(|(_, state)| {
                state
                    .model_cache
                    .iter()
                    .filter(|(id, _)| !state.hidden.contains(id))
                    .map(|(_, bundle)| bundle)
            }))
            .map(|bundle| BundleToDraw::new(bundle.as_ref(), 1.0, Default::default()))
            .collect();
        if !bundles.is_empty() {
            canvas.draw_bundles(&bundles, RenderOptions::default());
        }
        pending
    }
}

impl Layer for SceneLayer {
    fn render(&self, view: &MapView, canvas: &mut dyn Canvas) {
        if Self::render_many(&[self], view, canvas) {
            Self::redraw(self.state.lock().messenger.clone());
        }
    }

    fn prepare(&self, _view: &MapView) {}

    fn elevation_at(&self, x: f64, y: f64) -> Option<f32> {
        SceneLayer::elevation_at(self, x, y)
    }

    fn terrain_surface(&self, crs: &Crs) -> Option<Arc<TerrainSurface>> {
        (crs == &self.crs)
            .then(|| SceneLayer::terrain_surface(self))
            .flatten()
    }

    fn set_messenger(&mut self, messenger: Arc<dyn Messenger>) {
        self.state.lock().messenger = Some(messenger);
    }

    fn reset_renderer_cache(&mut self) {
        let mut state = self.state.lock();
        state.terrain_cache = None;
        state.model_cache.clear();
    }

    fn trim_memory(&mut self, _aggressive: bool) {
        self.reset_renderer_cache();
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
    fn attribution(&self) -> Option<Attribution> {
        None
    }
}
