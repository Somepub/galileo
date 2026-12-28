//! Textured terrain and moving models sharing a depth-tested draw pass.
//!
//! Coordinates and heights must use the layer's projected CRS and map units.
//! Camera tilt is controlled separately through [`MapView`].

pub(crate) mod globe;
mod model;
mod terrain;

use globe::Globe;
use std::any::Any;
use std::collections::BTreeMap;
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

pub use model::{PoseFrame, PoseTrack, SceneModel, ScenePose};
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
    models: BTreeMap<u64, Instance>,
    mode: SceneMode,
    projection: Globe,
    terrain_cache: Option<Box<dyn PackedBundle>>,
    model_cache: Option<Box<dyn PackedBundle>>,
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
                models: BTreeMap::new(),
                mode: SceneMode::Terrain,
                projection: Globe::default(),
                terrain_cache: None,
                model_cache: None,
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
            state.model_cache = None;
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
            state.model_cache = None;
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
            instance.pose = pose;
            state.model_cache = None;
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
            state.model_cache = None;
            state.messenger.clone()
        };
        Self::redraw(messenger);
        true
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

impl Layer for SceneLayer {
    fn render(&self, view: &MapView, canvas: &mut dyn Canvas) {
        if view.crs() != &self.crs {
            return;
        }
        let mut state = self.state.lock();
        let flat = state.mode == SceneMode::Flat;
        let projection = if state.mode == SceneMode::Globe {
            Globe::for_view(view)
        } else {
            Globe::default()
        };
        if state.projection != projection {
            state.projection = projection;
            state.terrain_cache = None;
            state.model_cache = None;
        }
        if state.terrain_cache.is_none() && !state.tiles.is_empty() {
            let mut bundle = RenderBundle::new(view.dpi_scale_factor());
            for tile in &state.tiles {
                if let Err(error) = tile.append(&mut bundle, flat, projection) {
                    log::warn!("Failed to build terrain mesh: {error}");
                    return;
                }
            }
            state.terrain_cache = Some(canvas.pack_bundle(&bundle));
        }
        if state.model_cache.is_none() && !state.models.is_empty() {
            let mut bundle = RenderBundle::new(view.dpi_scale_factor());
            for instance in state.models.values() {
                if let Err(error) =
                    instance
                        .model
                        .append(&mut bundle, instance.pose, flat, projection)
                {
                    log::warn!("Failed to build scene model: {error}");
                    return;
                }
            }
            state.model_cache = Some(canvas.pack_bundle(&bundle));
        }
        let bundles: Vec<_> = state
            .terrain_cache
            .iter()
            .chain(state.model_cache.iter())
            .map(|bundle| BundleToDraw::new(bundle.as_ref(), 1.0, Default::default()))
            .collect();
        if !bundles.is_empty() {
            canvas.draw_bundles(&bundles, RenderOptions::default());
        }
    }

    fn prepare(&self, _view: &MapView) {}

    fn set_messenger(&mut self, messenger: Arc<dyn Messenger>) {
        self.state.lock().messenger = Some(messenger);
    }

    fn reset_renderer_cache(&mut self) {
        let mut state = self.state.lock();
        state.terrain_cache = None;
        state.model_cache = None;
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
