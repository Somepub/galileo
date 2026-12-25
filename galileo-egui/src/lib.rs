//! Integration between [Galileo](https://docs.rs/galileo/latest/galileo/) and
//! [EGUI](https://docs.rs/galileo/latest/egui).
//!
//! This crate provides a widget [`EguiMap`] for `egui` to render a Galileo map into egui
//! application.
//!
//! With `init` feature you else get an [`InitBuilder`] that can help you set up a simple
//! application with a map. This struct is mainly meant to be used in development environments or
//! for simple examples.

use galileo::render::HorizonOptions;

mod egui_map;
pub use egui_map::{EguiMap, EguiMapState};

#[cfg(feature = "init")]
mod init;
#[cfg(feature = "init")]
pub use init::InitBuilder;

/// Options of the map
pub struct EguiMapOptions {
    pub(crate) horizon_options: Option<HorizonOptions>,
    pub(crate) render_scale: f32,
    pub(crate) antialiasing: bool,
}

#[allow(missing_docs)]
impl EguiMapOptions {
    pub fn with_render_scale(mut self, render_scale: f32) -> Self {
        self.render_scale = render_scale.clamp(0.5, 1.0);
        self
    }

    pub fn with_antialiasing(mut self, antialiasing: bool) -> Self {
        self.antialiasing = antialiasing;
        self
    }
}

impl Default for EguiMapOptions {
    fn default() -> Self {
        #[cfg(target_os = "android")]
        {
            Self {
                horizon_options: Some(HorizonOptions::default()),
                render_scale: 0.8,
                antialiasing: false,
            }
        }

        #[cfg(not(target_os = "android"))]
        Self {
            horizon_options: Some(HorizonOptions::default()),
            render_scale: 1.0,
            antialiasing: true,
        }
    }
}
