//! Galileo map widget for EGUI framework. See [`EguiMap`].

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use egui::load::SizedTexture;
use egui::{Event, Image, ImageSource, Sense, TextureId, Ui, Vec2};
use egui_wgpu::RenderState;
use egui_wgpu::wgpu::{FilterMode, TextureView};
#[cfg(all(not(target_arch = "wasm32"), not(target_os = "android")))]
use galileo::control::MapControllerConfiguration;
use galileo::control::{
    EventProcessor, MapController, MouseButton, RawUserEvent, TouchEvent, UserEventHandler,
};
use galileo::galileo_types::cartesian::{Point2, Size};
use galileo::galileo_types::geo::impls::GeoPoint2d;
use galileo::layer::attribution::Attribution;
use galileo::layer::raster_tile_layer::RasterTileLayer;
use galileo::render::WgpuRenderer;
use galileo::{Map, MapReadGuard, MapView, MapWriteGuard, Messenger, SharedMap};

use crate::EguiMapOptions;

/// Galileo map widget for EGUI framework.
///
/// # Example
///
/// ```no_run
/// use galileo::layer::raster_tile_layer::RasterTileLayerBuilder;
/// use galileo::MapBuilder;
/// use galileo_egui::{EguiMap, EguiMapState, EguiMapOptions};
/// use galileo::galileo_types::latlon;
/// use galileo::galileo_types::geo::impls::GeoPoint2d;
///
/// struct MapApp {
///     pub map: EguiMapState,
///     pub position: GeoPoint2d,
///     pub resolution: f64,
/// }
///
/// impl eframe::App for MapApp {
///     fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
///         egui::CentralPanel::default().show_inside(ui, |ui| {
///             EguiMap::new(&mut self.map)
///                 .with_position(&mut self.position)
///                 .with_resolution(&mut self.resolution)
///                 .show_ui(ui);
///         });
///     }
/// }
///
/// let raster_layer = RasterTileLayerBuilder::new_osm()
///     .build()
///     .expect("failed to create layer");
///
/// let map = MapBuilder::default()
///     .with_layer(raster_layer)
///     .build();
///
/// let app_creator = move |cc: &eframe::CreationContext<'_>| {
///     let ctx = cc.egui_ctx.clone();
///     let render_state = cc
///         .wgpu_render_state
///         .clone()
///         .expect("failed to get wgpu context");
///     let egui_map_state = EguiMapState::new(map, ctx, render_state, [], EguiMapOptions::default());
///     let app: Box<dyn eframe::App> = Box::new(MapApp {
///         map: egui_map_state,
///         position: latlon!(55.0, 37.0),
///         resolution: 15000.0,
///     });
///
///     Ok(app)
/// };
///
/// eframe::run_native("Galileo Map in EGUI", eframe::NativeOptions::default(), Box::new(app_creator));
/// ```
pub struct EguiMap<'a> {
    state: &'a mut EguiMapState,
    position: Option<&'a mut GeoPoint2d>,
    resolution: Option<&'a mut f64>,
}

impl<'a> EguiMap<'a> {
    /// Creates a new instance of widget.
    pub fn new(state: &'a mut EguiMapState) -> Self {
        Self {
            state,
            position: None,
            resolution: None,
        }
    }

    /// Sets the position of the center of the map.
    ///
    /// If not specified, the center position will be controlled by the widget itself through user
    /// controls.
    pub fn with_position(&'a mut self, position: &'a mut GeoPoint2d) -> &'a mut Self {
        {
            let mut map = self.state.map.write();
            let curr_view = map.view().clone();

            if curr_view.position() != Some(*position) {
                map.set_view(curr_view.with_position(position));
            }
        }

        self.position = Some(position);
        self
    }

    /// Sets the resolution of the map.
    ///
    /// If not set, resolution will be controller by the user input.
    pub fn with_resolution(&'a mut self, resolution: &'a mut f64) -> &'a mut Self {
        {
            let mut map = self.state.map.write();
            let curr_view = map.view().clone();

            if curr_view.resolution() != *resolution {
                map.set_view(curr_view.with_resolution(*resolution));
            }
        }

        self.resolution = Some(resolution);
        self
    }

    /// Renders the map into the ui.
    ///
    /// The map will occupy all available space in the current panel.
    pub fn show_ui(&mut self, ui: &mut Ui) {
        self.state.render(ui);

        if let Some(updated_view) = self.state.map.try_read().map(|map| map.view().clone()) {
            if let Some(resolution) = &mut self.resolution {
                **resolution = updated_view.resolution();
            }

            if let Some(position) = &mut self.position
                && let Some(view_position) = updated_view.position()
            {
                **position = view_position;
            }
        }
    }
}

/// State of the map widget.
pub struct EguiMapState {
    map: SharedMap,
    egui_render_state: RenderState,
    renderer: WgpuRenderer,
    requires_redraw: Arc<AtomicBool>,
    texture_id: TextureId,
    texture_view: TextureView,
    event_processor: EventProcessor,
    messenger: MapStateMessenger,
    pending_events: Vec<egui::Event>,
    map_ready: bool,
    map_redraw_count: u64,
    last_rendered_view: Option<MapView>,
    last_physical_size: Option<[u32; 2]>,
    pending_physical_size: Option<[u32; 2]>,
    pending_size_streak: u8,
    touch_gesture_multitouch: bool,
    touch_positions: HashMap<u64, Point2>,
    render_scale: f32,
}

#[derive(Clone, Copy)]
struct MapInputViewport {
    rect: egui::Rect,
    width: f64,
    height: f64,
}

impl MapInputViewport {
    fn new(rect: egui::Rect, size: Size) -> Self {
        Self {
            rect,
            width: size.width(),
            height: size.height(),
        }
    }

    fn map_position(self, position: egui::Pos2) -> Point2 {
        Point2::new(
            f64::from((position.x - self.rect.left()) / self.rect.width().max(1.0)) * self.width,
            f64::from((position.y - self.rect.top()) / self.rect.height().max(1.0)) * self.height,
        )
    }
}

#[allow(missing_docs)]
#[derive(Debug, Clone, Copy, Default)]
pub struct EguiMapMemoryStats {
    pub layer_count: usize,
    pub raster_layers: usize,
    pub tile_states: usize,
    pub tile_state_capacity: u64,
    pub rendered_tile_cache_bytes: u64,
    pub rendered_tile_cache_capacity_bytes: u64,
    pub tile_images: usize,
    pub decoded_image_bytes: u64,
    pub decoded_image_capacity_bytes: u64,
    pub active_tile_loads: usize,
    pub displayed_tiles: usize,
    pub gpu_texture_entries: usize,
    pub gpu_live_texture_entries: usize,
    pub gpu_render_target_bytes: u64,
    pub gpu_image_bytes: u64,
    pub gpu_packed_bundles: usize,
    pub gpu_packed_buffer_bytes: u64,
}

const MIN_USABLE_PHYSICAL_SIZE: u32 = 2;

impl EguiMapState {
    /// Creates a new instance of the state.
    ///
    /// Only one instance of the state should be created for the same map, as it controls internal
    /// state of the map. Keep it inside your application state.
    ///
    /// You can add interactivity to the map by specifying event `handlers` the map will react to.
    pub fn new(
        map: Map,
        ctx: egui::Context,
        render_state: RenderState,
        handlers: impl IntoIterator<Item = Box<dyn UserEventHandler>>,
        options: EguiMapOptions,
    ) -> Self {
        Self::new_shared(map.into_shared(), ctx, render_state, handlers, options)
    }

    /// Creates a new instance of the state from an already shared map.
    ///
    /// Only one instance of the state should render the same map at a time, because this state owns
    /// the UI renderer, texture, event processor, and messenger wiring for egui.
    ///
    /// This is useful when the map is also owned by a runtime/background loop.
    pub fn new_shared(
        map: SharedMap,
        ctx: egui::Context,
        render_state: RenderState,
        handlers: impl IntoIterator<Item = Box<dyn UserEventHandler>>,
        options: EguiMapOptions,
    ) -> Self {
        Self::new_shared_with_initial_size(
            map,
            ctx,
            render_state,
            handlers,
            options,
            [1.0, 1.0],
            [1, 1],
        )
    }

    /// Creates shared map state with explicit initial logical and physical dimensions.
    ///
    /// The logical dimensions are used by Galileo's map view. The physical dimensions are used
    /// for the off-screen GPU render target before the first resize event arrives.
    pub fn new_shared_with_initial_size(
        map: SharedMap,
        ctx: egui::Context,
        render_state: RenderState,
        handlers: impl IntoIterator<Item = Box<dyn UserEventHandler>>,
        options: EguiMapOptions,
        initial_logical_size: [f64; 2],
        initial_physical_size: [u32; 2],
    ) -> Self {
        let requires_redraw = Arc::new(AtomicBool::new(true));
        let messenger = MapStateMessenger::new(ctx.clone(), requires_redraw.clone());

        {
            let mut map = map.write();

            map.set_messenger(Some(messenger.clone()));
            for layer in map.layers_mut().iter_mut() {
                layer.set_messenger(Arc::new(messenger.clone()));
            }

            let logical_size = Size::new(
                initial_logical_size[0].max(1.0),
                initial_logical_size[1].max(1.0),
            );
            map.set_size(logical_size);

            let view = map
                .view()
                .clone()
                .with_dpi_scale_factor(ctx.pixels_per_point());

            map.set_view(view);
        }

        let renderer_size = Size::new(
            initial_physical_size[0].max(1),
            initial_physical_size[1].max(1),
        );
        let mut renderer = WgpuRenderer::new_with_device_and_texture_and_antialiasing(
            render_state.device.clone(),
            render_state.queue.clone(),
            renderer_size,
            options.antialiasing,
        );
        let horizon = if cfg!(target_os = "android") {
            None
        } else {
            options.horizon_options
        };
        renderer.set_horizon_options(horizon);

        let texture = renderer
            .get_target_texture_view()
            .expect("failed to get map texture");
        let texture_id = render_state.renderer.write().register_native_texture(
            &render_state.device,
            &texture,
            FilterMode::Nearest,
        );

        let mut event_processor = EventProcessor::default();
        for handler in handlers {
            event_processor.add_handler_boxed(handler);
        }
        #[cfg(all(not(target_arch = "wasm32"), not(target_os = "android")))]
        let map_controller = MapController::new(
            MapControllerConfiguration::default()
                .with_zoom_speed(0.25)
                .with_zoom_duration(std::time::Duration::from_millis(120)),
        );
        #[cfg(any(target_arch = "wasm32", target_os = "android"))]
        let map_controller = MapController::default();
        event_processor.add_handler(map_controller);

        Self {
            map,
            egui_render_state: render_state,
            renderer,
            requires_redraw,
            texture_id,
            texture_view: texture,
            event_processor,
            messenger,
            pending_events: Vec::new(),
            map_ready: true,
            map_redraw_count: 0,
            last_rendered_view: None,
            last_physical_size: Some([renderer_size.width(), renderer_size.height()]),
            pending_physical_size: None,
            pending_size_streak: 0,
            touch_gesture_multitouch: false,
            touch_positions: HashMap::new(),
            render_scale: options.render_scale,
        }
    }

    /// Lets the map know that it should be rendered on the next render cycle.
    pub fn request_redraw(&self) {
        if let Some(map) = self.map.try_read() {
            map.redraw();
        }
    }

    #[allow(missing_docs)]
    pub fn map_redraw_count(&self) -> u64 {
        self.map_redraw_count
    }

    /// Renders the map into UI.
    pub fn render(&mut self, ui: &mut egui::Ui) {
        let map_handle = self.map.clone();

        let logical_size = ui.available_size().floor();
        let pixels_per_point = ui.ctx().pixels_per_point();

        let (rect, response) = ui.allocate_exact_size(logical_size, Sense::click_and_drag());

        let renderer_size = self.renderer.size().cast::<f32>();
        let (input_map_rect, aspect_mismatch) = fitted_map_rect(rect, renderer_size);
        if aspect_mismatch {
            self.map_ready = false;
        }

        let logical_for_resize = if cfg!(target_os = "android") {
            rect.size()
        } else {
            logical_size
        };

        let physical_w = (logical_for_resize.x * pixels_per_point * self.render_scale)
            .round()
            .max(1.0) as u32;
        let physical_h = (logical_for_resize.y * pixels_per_point * self.render_scale)
            .round()
            .max(1.0) as u32;

        if cfg!(target_os = "android") {
            log::trace!(
                "sizes: available={:?}, rect={:?}, ppp={}",
                logical_size,
                rect.size(),
                pixels_per_point
            );
        }

        let size_usable =
            physical_w >= MIN_USABLE_PHYSICAL_SIZE && physical_h >= MIN_USABLE_PHYSICAL_SIZE;

        // Android resizes every frame, so we need to check if the size has changed
        // This is probably a quick fix and need thorough testing to find out the root cause
        let needs_resize = if !size_usable {
            self.pending_physical_size = None;
            self.pending_size_streak = 0;
            false
        } else if cfg!(target_os = "android") {
            if aspect_mismatch {
                true
            } else {
                let new_size = [physical_w, physical_h];

                let big_enough = new_size[0] >= 200 && new_size[1] >= 200;

                if !big_enough {
                    self.pending_physical_size = None;
                    self.pending_size_streak = 0;
                    false
                } else {
                    if self.pending_physical_size == Some(new_size) {
                        self.pending_size_streak = self.pending_size_streak.saturating_add(1);
                    } else {
                        self.pending_physical_size = Some(new_size);
                        self.pending_size_streak = 1;
                    }

                    let stable = self.pending_size_streak >= 2;
                    let changed = self.last_physical_size != Some(new_size);

                    if stable && changed {
                        true
                    } else {
                        if changed {
                            ui.ctx()
                                .request_repaint_after(std::time::Duration::from_millis(16));
                        }
                        false
                    }
                }
            }
        } else {
            let renderer_size = self.renderer.size();

            renderer_size.width() as u32 != physical_w
                || renderer_size.height() as u32 != physical_h
        };

        // Fix desktop (win) beep problem with keyboard focus
        // Keep receiving events from a pointer press that began on the map even when the pointer
        // moves over another widget before the drag threshold is crossed. Otherwise its release
        // is dropped and Galileo keeps the mouse button stuck in the pressed state.
        if self.event_processor.is_dragging()
            || self.event_processor.is_pointer_down()
            || self.event_processor.has_active_touches()
            || response.contains_pointer()
            || !self.pending_events.is_empty()
        {
            let wants_kb = ui.ctx().egui_wants_keyboard_input();

            let events = ui.input(|input_state| {
                input_state
                    .events
                    .iter()
                    .filter(|e| {
                        if matches!(
                            e,
                            egui::Event::PointerMoved(_) | egui::Event::WindowFocused(false)
                        ) {
                            return true;
                        }

                        if wants_kb {
                            return matches!(
                                e,
                                egui::Event::PointerButton {
                                    button: egui::PointerButton::Primary,
                                    pressed: true,
                                    ..
                                } | egui::Event::PointerButton {
                                    button: egui::PointerButton::Primary,
                                    pressed: false,
                                    ..
                                } | egui::Event::Touch { .. }
                            );
                        }

                        matches!(
                            e,
                            egui::Event::PointerButton { .. }
                                | egui::Event::MouseWheel { .. }
                                | egui::Event::Touch { .. }
                        )
                    })
                    .cloned()
                    .collect::<Vec<_>>()
            });

            if wants_kb {
                surrender_focus_on_map_press(ui.ctx(), &events);
            }
            append_pending_events(&mut self.pending_events, events);

            if !self.pending_events.is_empty() && self.map_ready && !aspect_mismatch {
                let events = std::mem::take(&mut self.pending_events);
                if let Some(mut map) = map_handle.try_write() {
                    let input_viewport = MapInputViewport::new(input_map_rect, map.view().size());
                    self.process_events(&mut map, &events, input_viewport);
                } else {
                    self.pending_events = events;
                    ui.ctx().request_repaint();
                }
            } else if !self.pending_events.is_empty() {
                ui.ctx().request_repaint();
            }
        }

        if let Some(mut map) = map_handle.try_write() {
            map.animate();

            let view_size_lost = size_usable && map.view().size().is_zero();

            let dpi_changed = map.view().dpi_scale_factor() != pixels_per_point;
            if needs_resize || view_size_lost || (size_usable && dpi_changed) {
                self.map_ready = true;

                // This is the expensive call that:
                // - calls self.renderer.resize(...)
                // - creates a new TextureView
                // - calls register_native_texture(...)
                self.resize_map(&mut map, logical_for_resize, pixels_per_point);
            }

            if map.view().dpi_scale_factor() != pixels_per_point {
                let view = map.view().clone().with_dpi_scale_factor(pixels_per_point);
                map.set_view(view);
            }
        } else {
            ui.ctx().request_repaint();
        }

        let attributions = map_handle
            .try_read()
            .and_then(|map| self.collect_attributions(&map));

        if let Some(attributions) = attributions {
            egui::Window::new("Attributions")
                .collapsible(false)
                .title_bar(false)
                .anchor(egui::Align2::RIGHT_BOTTOM, [-10., -10.])
                .auto_sized() // Position bottom-right
                .show(ui.ctx(), |ui| {
                    self.show_attributions(ui, &attributions); // Render the attributions inside this window
                });
        }

        if self.requires_redraw.swap(false, Ordering::Relaxed) {
            if let Some(map) = map_handle.try_read() {
                if map.view().size().is_zero() {
                    self.requires_redraw.store(true, Ordering::Relaxed);
                } else {
                    self.draw(&map);
                }
            } else {
                self.requires_redraw.store(true, Ordering::Relaxed);
                ui.ctx().request_repaint();
            }
        }

        let renderer_size = self.renderer.size().cast::<f32>();
        let (map_rect, aspect_mismatch) = fitted_map_rect(rect, renderer_size);
        if self.map_ready && !aspect_mismatch {
            Image::new(ImageSource::Texture(SizedTexture::new(
                self.texture_id,
                Vec2::new(renderer_size.width(), renderer_size.height()),
            )))
            .paint_at(ui, map_rect);
        } else {
            ui.ctx().request_repaint();
        }
    }

    fn collect_attributions(&self, map: &Map) -> Option<Vec<Attribution>> {
        let mut all_layer: Vec<Attribution> = Vec::new();
        for credit in map.layers().iter().flat_map(|layer| layer.attributions()) {
            if !all_layer.iter().any(|existing| {
                existing.get_text() == credit.get_text() && existing.get_url() == credit.get_url()
            }) {
                all_layer.push(credit);
            }
        }

        if all_layer.is_empty() {
            None
        } else {
            Some(all_layer)
        }
    }

    fn add_attribution_entry(&self, ui: &mut egui::Ui, attribution: &Attribution) {
        if let Some(url) = attribution.get_url() {
            ui.hyperlink_to(attribution.get_text(), url);
        } else {
            ui.label(attribution.get_text());
        }
    }

    fn show_attributions(&self, ui: &mut egui::Ui, attributions: &[Attribution]) {
        ui.horizontal_wrapped(|ui| {
            for (index, attribution) in attributions.iter().enumerate() {
                if index > 0 {
                    ui.label("|");
                }
                self.add_attribution_entry(ui, attribution);
            }
        });
    }

    /// Returns the shared map instance.
    pub fn shared_map(&self) -> SharedMap {
        self.map.clone()
    }

    /// Returns a reference to the Galileo map instance.
    pub fn map(&self) -> MapReadGuard<'_> {
        self.map.read()
    }

    /// Tries to return a read guard for the Galileo map without waiting for another user.
    pub fn try_map(&self) -> Option<MapReadGuard<'_>> {
        self.map.try_read()
    }

    /// Returns a mutable reference to the Galileo map instance.
    pub fn map_mut(&self) -> MapWriteGuard<'_> {
        self.map.write()
    }

    /// Tries to return a mutable reference to the Galileo map instance.
    pub fn try_map_mut(&self) -> Option<MapWriteGuard<'_>> {
        self.map.try_write()
    }

    /// Returns event messenger that is used by the map.
    pub fn messenger(&self) -> impl Messenger + use<> {
        self.messenger.clone()
    }

    /// Returns a reference to the Galileo renderer.
    pub fn renderer(&self) -> &WgpuRenderer {
        &self.renderer
    }

    /// Returns the view used for the currently displayed map texture.
    pub fn last_rendered_view(&self) -> Option<&MapView> {
        self.last_rendered_view.as_ref()
    }

    /// Returns a mutable reference to the Galileo renderer.
    pub fn renderer_mut(&mut self) -> &mut WgpuRenderer {
        &mut self.renderer
    }

    #[allow(missing_docs)]
    pub fn trim_memory(&mut self, aggressive: bool) {
        let mut map = self.map.write();
        for layer in map.layers_mut().iter_mut() {
            layer.trim_memory(aggressive);
        }
        map.redraw();
        drop(map);
        self.renderer.trim_textures();
        self.requires_redraw.store(true, Ordering::Release);
    }

    /// Tries to release map and renderer caches without waiting for the map lock.
    ///
    /// Returns `false` when another thread currently holds the map.
    pub fn try_trim_memory(&mut self, aggressive: bool) -> bool {
        let Some(mut map) = self.map.try_write() else {
            return false;
        };
        for layer in map.layers_mut().iter_mut() {
            layer.trim_memory(aggressive);
        }
        map.redraw();
        drop(map);
        self.renderer.trim_textures();
        self.requires_redraw.store(true, Ordering::Release);
        true
    }

    #[allow(missing_docs)]
    pub fn memory_stats(&self) -> EguiMapMemoryStats {
        let map = self.map.read();
        self.memory_stats_for_map(&map)
    }

    /// Tries to collect map and renderer memory statistics without waiting for the map lock.
    pub fn try_memory_stats(&self) -> Option<EguiMapMemoryStats> {
        let map = self.map.try_read()?;
        Some(self.memory_stats_for_map(&map))
    }

    fn memory_stats_for_map(&self, map: &Map) -> EguiMapMemoryStats {
        let mut stats = EguiMapMemoryStats {
            layer_count: map.layers().len(),
            ..Default::default()
        };
        for layer in map.layers().iter() {
            if let Some(raster) = layer.as_any().downcast_ref::<RasterTileLayer>() {
                let tile_stats = raster.stats();
                stats.raster_layers += 1;
                stats.tile_states += tile_stats.tile_states;
                stats.tile_state_capacity += tile_stats.tile_state_capacity;
                stats.rendered_tile_cache_bytes += tile_stats.rendered_tile_cache_bytes;
                stats.rendered_tile_cache_capacity_bytes +=
                    tile_stats.rendered_tile_cache_capacity_bytes;
                stats.tile_images += tile_stats.image_count;
                stats.decoded_image_bytes += tile_stats.decoded_image_bytes;
                stats.decoded_image_capacity_bytes += tile_stats.decoded_image_capacity_bytes;
                stats.active_tile_loads += tile_stats.active_loads;
                stats.displayed_tiles += tile_stats.displayed_tiles;
            }
        }
        let renderer = self.renderer.stats();
        stats.gpu_texture_entries = renderer.texture_entries;
        stats.gpu_live_texture_entries = renderer.live_texture_entries;
        stats.gpu_render_target_bytes = renderer.render_target_bytes;
        stats.gpu_image_bytes = renderer.gpu_image_bytes;
        stats.gpu_packed_bundles = renderer.packed_bundles;
        stats.gpu_packed_buffer_bytes = renderer.packed_buffer_bytes;
        stats
    }

    fn resize_map(&mut self, map: &mut Map, logical_size: Vec2, pixels_per_point: f32) {
        log::trace!(
            "Resizing map to logical size: {logical_size:?}, pixels_per_point: {pixels_per_point}"
        );

        // Set the logical size for the map
        let logical_size_f64 = Size::new(logical_size.x as f64, logical_size.y as f64);
        map.set_size(logical_size_f64);

        // Resize the renderer to physical size (accounting for pixel density)
        // Not sure if this correct approach for Android
        let physical_size = Size::new(
            (logical_size.x * pixels_per_point * self.render_scale)
                .round()
                .max(1.0) as u32,
            (logical_size.y * pixels_per_point * self.render_scale)
                .round()
                .max(1.0) as u32,
        );

        if cfg!(target_os = "android") {
            log::trace!(
                "resize_map: logical={:?} ppp={} => physical={}x{} renderer_now={:?}",
                logical_size,
                pixels_per_point,
                physical_size.width(),
                physical_size.height(),
                self.renderer.size(),
            );
        }

        self.renderer.resize(physical_size);
        self.last_physical_size = Some([physical_size.width(), physical_size.height()]);

        let texture = self
            .renderer
            .get_target_texture_view()
            .expect("failed to get map texture");

        // Use Linear filtering for better quality on HiDPI displays
        let filter_mode = if pixels_per_point > 1.0 {
            FilterMode::Linear
        } else {
            FilterMode::Nearest
        };
        log::trace!("Using filter mode: {filter_mode:?}");

        self.egui_render_state
            .renderer
            .write()
            .update_egui_texture_from_wgpu_texture(
                &self.egui_render_state.device,
                &texture,
                filter_mode,
                self.texture_id,
            );

        self.texture_view = texture;

        map.redraw();
    }

    fn draw(&mut self, map: &Map) {
        log::trace!("Redrawing the map");
        map.load_layers();
        if self
            .renderer
            .render_to_texture_view(map, &self.texture_view)
        {
            self.map_redraw_count = self.map_redraw_count.saturating_add(1);
            self.last_rendered_view = Some(map.view().with_terrain_surface(map.terrain_surface()));
        }
    }

    fn process_events(&mut self, map: &mut Map, events: &[Event], viewport: MapInputViewport) {
        let touch_input = cfg!(target_arch = "wasm32") || cfg!(target_os = "android");
        let contains_touch = events
            .iter()
            .any(|event| matches!(event, Event::Touch { .. }));

        let starting_touches = events
            .iter()
            .filter(|event| {
                matches!(
                    event,
                    Event::Touch {
                        phase: egui::TouchPhase::Start,
                        ..
                    }
                )
            })
            .count();

        let transitioning_to_multitouch =
            self.event_processor.active_touch_count() + starting_touches >= 2
                && !self.touch_gesture_multitouch;

        if transitioning_to_multitouch {
            self.touch_gesture_multitouch = true;

            let tracked: Vec<TouchEvent> = self
                .touch_positions
                .iter()
                .map(|(touch_id, position)| TouchEvent {
                    touch_id: *touch_id,
                    position: *position,
                })
                .collect();
            self.event_processor.sync_touch_positions(&tracked);
        }
        let multitouch = self.touch_gesture_multitouch;

        let mut pending_touch_moves = Vec::new();

        for event in events {
            if let Event::Touch { id, phase, pos, .. } = event {
                match phase {
                    egui::TouchPhase::End | egui::TouchPhase::Cancel => {
                        self.touch_positions.remove(&id.0);
                    }
                    _ => {
                        self.touch_positions
                            .insert(id.0, viewport.map_position(*pos));
                    }
                }
            }

            // Browsers (including Android WebView) may emit a synthesized
            // pointer move one frame after a touch starts. Forwarding that
            // move alongside Galileo's touch stream causes a one-finger drag
            // to be applied again when the second finger lands. While any
            // direct touch is active, touch events are authoritative on every
            // platform; pointer events are only for mouse input.
            let suppress_synthesized_pointer =
                contains_touch || self.event_processor.has_active_touches() || multitouch;

            if let Event::Touch {
                id,
                phase: egui::TouchPhase::Move,
                pos,
                ..
            } = event
            {
                if !touch_input && !multitouch {
                    continue;
                }

                pending_touch_moves.push(TouchEvent {
                    touch_id: id.0,
                    position: viewport.map_position(*pos),
                });
                continue;
            }

            if matches!(
                event,
                Event::WindowFocused(false)
                    | Event::Touch {
                        phase: egui::TouchPhase::Cancel,
                        ..
                    }
            ) {
                pending_touch_moves.clear();
                self.event_processor.cancel_input();
                self.touch_positions.clear();
                self.touch_gesture_multitouch = false;
                continue;
            }

            if suppress_synthesized_pointer && !matches!(event, Event::Touch { .. }) {
                continue;
            }

            let registers_second_touch = transitioning_to_multitouch
                && matches!(
                    event,
                    Event::Touch {
                        phase: egui::TouchPhase::Start,
                        ..
                    }
                );

            if !pending_touch_moves.is_empty() && !registers_second_touch {
                self.event_processor.handle(
                    RawUserEvent::TouchMoveBatch(std::mem::take(&mut pending_touch_moves)),
                    map,
                );
            }

            // Egui includes the authoritative pointer position on button events, but does not
            // guarantee a separate PointerMoved event immediately before them. Keep Galileo's
            // pointer state in sync before changing the button state; otherwise a click after
            // moving the cursor can be interpreted as a drag from the previous click position.
            if let Event::PointerButton { pos, .. } = event {
                self.event_processor
                    .handle(RawUserEvent::PointerMoved(viewport.map_position(*pos)), map);
            }

            if let Some(raw_event) = Self::convert_event(event, viewport) {
                self.event_processor.handle(raw_event, map);
            }
        }

        if !pending_touch_moves.is_empty() {
            self.event_processor
                .handle(RawUserEvent::TouchMoveBatch(pending_touch_moves), map);
        }

        if !self.event_processor.has_active_touches() {
            self.touch_gesture_multitouch = false;
            self.touch_positions.clear();
        }

        if log::log_enabled!(log::Level::Debug) && !events.is_empty() {
            let summary = events
                .iter()
                .map(|event| match event {
                    Event::Touch { id, phase, .. } => format!("touch{}:{phase:?}", id.0),
                    Event::PointerMoved(_) => "ptrmove".to_owned(),
                    Event::PointerButton { pressed, .. } => {
                        format!("ptrbtn:{}", if *pressed { "down" } else { "up" })
                    }
                    Event::MouseWheel { .. } => "wheel".to_owned(),
                    other => format!("{other:?}"),
                })
                .collect::<Vec<_>>()
                .join(" ");
            let view = map.view();
            log::trace!(
                "input frame: contacts={} gesture_multitouch={multitouch} pointer_down={} events=[{summary}] resolution={:.3} size={}x{}",
                self.event_processor.active_touch_count(),
                self.event_processor.is_pointer_down(),
                view.resolution(),
                view.size().width(),
                view.size().height()
            );
        }
    }

    fn convert_event(event: &Event, viewport: MapInputViewport) -> Option<RawUserEvent> {
        match event {
            Event::PointerButton {
                button, pressed, ..
            } => {
                let button = match button {
                    egui::PointerButton::Primary => MouseButton::Left,
                    egui::PointerButton::Secondary => MouseButton::Right,
                    egui::PointerButton::Middle => MouseButton::Middle,
                    _ => MouseButton::Other,
                };

                Some(match pressed {
                    true => RawUserEvent::ButtonPressed(button),
                    false => RawUserEvent::ButtonReleased(button),
                })
            }
            Event::PointerMoved(position) => {
                Some(RawUserEvent::PointerMoved(viewport.map_position(*position)))
            }
            #[cfg(not(target_arch = "wasm32"))]
            Event::MouseWheel { delta, unit, .. } => {
                let zoom = match unit {
                    egui::MouseWheelUnit::Point => delta[1] as f64 / 40.0,
                    egui::MouseWheelUnit::Line => delta[1] as f64,
                    egui::MouseWheelUnit::Page => delta[1] as f64 * 3.0,
                };

                if zoom.abs() < 0.0001 {
                    return None;
                }

                Some(RawUserEvent::Scroll(zoom))
            }
            #[cfg(target_arch = "wasm32")]
            Event::MouseWheel { delta, unit, .. } => {
                // Winit produces different values in different browsers and they are all different
                // from native platforms. See ttps://github.com/rust-windowing/winit/issues/22
                //
                // This hack is based on manual tests and might break in future. But this is the
                // best I could come up with to mitigate the issue.
                let zoom = match unit {
                    egui::MouseWheelUnit::Point => delta[1] as f64 / 120.0,
                    egui::MouseWheelUnit::Line => delta[1] as f64 / 6.0,
                    egui::MouseWheelUnit::Page => delta[1] as f64,
                };

                if zoom.abs() < 0.0001 {
                    return None;
                }

                Some(RawUserEvent::Scroll(zoom))
            }
            Event::Touch {
                device_id: _,
                id,
                phase,
                pos,
                force: _,
            } => {
                let event = TouchEvent {
                    touch_id: id.0,
                    position: viewport.map_position(*pos),
                };

                match phase {
                    egui::TouchPhase::Start => Some(RawUserEvent::TouchStart(event)),
                    egui::TouchPhase::Move => Some(RawUserEvent::TouchMove(event)),
                    egui::TouchPhase::End => Some(RawUserEvent::TouchEnd(event)),
                    egui::TouchPhase::Cancel => None,
                }
            }

            _ => None,
        }
    }
}

fn surrender_focus_on_map_press(ctx: &egui::Context, events: &[Event]) {
    if events.iter().any(|e| {
        matches!(
            e,
            Event::PointerButton {
                button: egui::PointerButton::Primary,
                pressed: true,
                ..
            }
        )
    }) {
        ctx.memory_mut(|memory| {
            if let Some(id) = memory.focused() {
                memory.surrender_focus(id);
            }
        });
    }
}

fn append_pending_events(pending: &mut Vec<egui::Event>, events: Vec<egui::Event>) {
    for event in events {
        if let egui::Event::PointerMoved(position) = event {
            if let Some(egui::Event::PointerMoved(last_position)) = pending.last_mut() {
                *last_position = position;
            } else {
                pending.push(egui::Event::PointerMoved(position));
            }
        } else {
            pending.push(event);
        }
    }
}

fn fitted_map_rect(rect: egui::Rect, texture_size: Size<f32>) -> (egui::Rect, bool) {
    let texture_aspect = texture_size.width() / texture_size.height().max(1.0);
    let rect_aspect = rect.width() / rect.height().max(1.0);
    let aspect_mismatch =
        cfg!(target_os = "android") && (texture_aspect - rect_aspect).abs() > 0.005;
    if !aspect_mismatch {
        return (rect, false);
    }

    let size = if texture_aspect > rect_aspect {
        Vec2::new(rect.width(), rect.width() / texture_aspect)
    } else {
        Vec2::new(rect.height() * texture_aspect, rect.height())
    };
    (egui::Rect::from_center_size(rect.center(), size), true)
}

impl Drop for EguiMapState {
    fn drop(&mut self) {
        self.egui_render_state
            .renderer
            .write()
            .free_texture(&self.texture_id);
    }
}

/// Requests repaints without touching the egui context lock on the calling thread.
///
/// Galileo calls the messenger while the map is locked (`Map::redraw`, `animate_to`, layer
/// loads). The UI thread takes the map lock while inside an egui pass, so asking egui for a
/// repaint from a thread that holds the map lock deadlocks both. On native targets the repaint
/// is handed to a forwarder thread that holds no map lock.
#[derive(Debug, Clone)]
pub struct MapStateMessenger {
    pub requires_redraw: Arc<AtomicBool>,
    #[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
    pub context: egui::Context,
    #[cfg(not(target_arch = "wasm32"))]
    repaint: std::sync::mpsc::SyncSender<()>,
}

impl MapStateMessenger {
    pub fn new(context: egui::Context, requires_redraw: Arc<AtomicBool>) -> Self {
        #[cfg(not(target_arch = "wasm32"))]
        let repaint = {
            let (sender, receiver) = std::sync::mpsc::sync_channel::<()>(1);
            let repaint_context = context.clone();
            std::thread::Builder::new()
                .name("galileo-repaint".to_owned())
                .spawn(move || {
                    for () in receiver {
                        repaint_context.request_repaint();
                    }
                })
                .expect("failed to spawn the map repaint forwarder");
            sender
        };

        Self {
            requires_redraw,
            context,
            #[cfg(not(target_arch = "wasm32"))]
            repaint,
        }
    }
}

impl Messenger for MapStateMessenger {
    fn request_redraw(&self) {
        log::trace!("Redraw requested");
        if !self.requires_redraw.swap(true, Ordering::Relaxed) {
            #[cfg(not(target_arch = "wasm32"))]
            let _ = self.repaint.try_send(());
            #[cfg(target_arch = "wasm32")]
            self.context.request_repaint();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::MapStateMessenger;
    use galileo::Messenger;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::{Duration, Instant};

    #[test]
    fn cancelled_touch_is_never_translated_to_a_release() {
        use super::{EguiMapState, MapInputViewport, RawUserEvent, Size};
        use egui::{Event, Pos2, Rect, TouchDeviceId, TouchId, TouchPhase, Vec2};

        let viewport = MapInputViewport::new(
            Rect::from_min_size(Pos2::ZERO, Vec2::splat(100.0)),
            Size::new(200.0, 200.0),
        );
        let convert = |phase| {
            EguiMapState::convert_event(
                &Event::Touch {
                    device_id: TouchDeviceId(0),
                    id: TouchId(1),
                    phase,
                    pos: Pos2::new(50.0, 40.0),
                    force: None,
                },
                viewport,
            )
        };
        assert!(convert(TouchPhase::Cancel).is_none());
        assert!(matches!(
            convert(TouchPhase::End),
            Some(RawUserEvent::TouchEnd(_))
        ));
    }

    #[test]
    fn only_a_primary_map_press_releases_keyboard_focus() {
        use egui::{Event, PointerButton, Pos2};
        let ctx = egui::Context::default();
        let field = egui::Id::new("search");
        ctx.memory_mut(|m| m.request_focus(field));
        let button = |button, pressed| Event::PointerButton {
            pos: Pos2::ZERO,
            button,
            pressed,
            modifiers: Default::default(),
        };
        super::surrender_focus_on_map_press(
            &ctx,
            &[
                Event::PointerMoved(Pos2::ZERO),
                button(PointerButton::Secondary, true),
                button(PointerButton::Primary, false),
            ],
        );
        assert_eq!(ctx.memory(|m| m.focused()), Some(field));
        super::surrender_focus_on_map_press(&ctx, &[button(PointerButton::Primary, true)]);
        assert_eq!(ctx.memory(|m| m.focused()), None);
        ctx.memory_mut(|m| m.request_focus(field));
        assert_eq!(ctx.memory(|m| m.focused()), Some(field));
    }

    #[test]
    fn redraw_request_reaches_the_egui_context() {
        let messenger =
            MapStateMessenger::new(egui::Context::default(), Arc::new(AtomicBool::new(false)));

        messenger.request_redraw();

        assert!(messenger.requires_redraw.load(Ordering::Relaxed));
        let deadline = Instant::now() + Duration::from_secs(2);
        while !messenger.context.has_requested_repaint() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(messenger.context.has_requested_repaint());
    }

    #[test]
    fn redraw_request_does_not_wait_for_a_locked_egui_context() {
        let context = egui::Context::default();
        let messenger = MapStateMessenger::new(context.clone(), Arc::new(AtomicBool::new(false)));
        let (done_sender, done_receiver) = std::sync::mpsc::channel();

        context.memory_mut(|_| {
            let messenger = messenger.clone();
            std::thread::spawn(move || {
                messenger.request_redraw();
                let _ = done_sender.send(());
            });
            assert!(
                done_receiver.recv_timeout(Duration::from_secs(2)).is_ok(),
                "request_redraw blocked on the egui context lock"
            );
        });
    }
}

#[cfg(not(target_arch = "wasm32"))]
const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<EguiMapState>();
};
