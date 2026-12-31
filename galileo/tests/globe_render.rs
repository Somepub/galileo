//! GPU integration test for raster globe rendering.

use galileo::decoded_image::DecodedImage;
use galileo::error::GalileoError;
use galileo::layer::raster_tile_layer::{RasterTileLayerBuilder, RasterTileLoader};
use galileo::render::WgpuRenderer;
use galileo::tile_schema::TileIndex;
use galileo::{Color, MapBuilder};
use galileo_types::cartesian::Size;
use std::time::Duration;

struct TestTiles;

#[async_trait::async_trait]
impl RasterTileLoader for TestTiles {
    async fn load(&self, index: TileIndex) -> Result<DecodedImage, GalileoError> {
        let color = [220, 40 + (index.x % 7) as u8 * 30, 30, 255];
        DecodedImage::from_raw(color.repeat(256 * 256), Size::new(256, 256))
    }
}

#[tokio::test]
#[ignore = "requires a GPU or software Vulkan adapter"]
async fn renders_loaded_raster_tiles_on_globe() {
    let size = Size::new(512, 512);
    let mut renderer = WgpuRenderer::new_with_texture_rt(size)
        .await
        .expect("GPU adapter");
    renderer.set_background(Color::BLACK);
    renderer.set_horizon_options(None);
    let layer = RasterTileLayerBuilder::new_with_loader(TestTiles)
        .build()
        .unwrap();
    let mut map = MapBuilder::default()
        .with_latlon(0.0, 0.0)
        .with_resolution(30_000.0)
        .with_layer(layer)
        .build();
    map.set_size(Size::new(512.0, 512.0));
    for _ in 0..50 {
        map.load_layers();
        tokio::time::sleep(Duration::from_millis(20)).await;
        renderer.render(&map).unwrap();
    }
    let pixels = renderer.get_image().await.unwrap();
    let center = &pixels[(256 * 512 + 256) * 4..][..4];
    let corner = &pixels[..4];
    assert!(
        center[0] > 150 && center[0] > center[2] + 50,
        "center {center:?}"
    );
    assert!(
        corner[..3].iter().all(|&channel| channel < 10),
        "corner {corner:?}"
    );
    let flat = map.view().with_dimension(galileo::MapDimension::TwoD);
    map.set_view(flat);
    for _ in 0..10 {
        map.load_layers();
        tokio::time::sleep(Duration::from_millis(20)).await;
        renderer.render(&map).unwrap();
    }
    let pixels = renderer.get_image().await.unwrap();
    let corner = &pixels[..4];
    assert!(corner[0] > 150, "flat corner {corner:?}");
}

#[tokio::test]
#[ignore = "requires a GPU or software Vulkan adapter"]
async fn renders_terrain_and_updates_model_pose() {
    use galileo::layer::scene_layer::{
        SceneLayer, SceneModel, ScenePose, TerrainGrid, TerrainTile,
    };
    use galileo::{
        MapView, Messenger,
        layer::{Layer, attribution::Attribution},
        render::Canvas,
    };
    use galileo_types::{cartesian::Rect, geo::Crs};
    use std::any::Any;
    use std::sync::Arc;

    struct Combined {
        model: SceneLayer,
        terrain: SceneLayer,
    }

    impl Layer for Combined {
        fn render(&self, view: &MapView, canvas: &mut dyn Canvas) {
            SceneLayer::render_many(&[&self.model, &self.terrain, &self.model], view, canvas);
        }
        fn prepare(&self, _: &MapView) {}
        fn set_messenger(&mut self, _: Arc<dyn Messenger>) {}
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

    let size = Size::new(512, 512);
    let mut renderer = WgpuRenderer::new_with_texture_rt(size)
        .await
        .expect("GPU adapter");
    renderer.set_background(Color::BLACK);
    renderer.set_horizon_options(None);
    let scene = SceneLayer::new(Crs::EPSG3857);
    let texture = DecodedImage::from_raw([20, 40, 220, 255].repeat(4), Size::new(2, 2)).unwrap();
    let grid = TerrainGrid::new(
        Rect::new(-200_000., -200_000., 200_000., 200_000.),
        2,
        2,
        vec![0.; 4],
    )
    .unwrap();
    let terrain = SceneLayer::new(Crs::EPSG3857);
    terrain.set_terrain(vec![TerrainTile::new(grid, Arc::new(texture))]);
    let model = SceneModel::new(
        vec![
            [-50_000., -50_000., 0.],
            [50_000., -50_000., 0.],
            [0., 50_000., 0.],
        ],
        vec![0, 1, 2],
        Color::RED,
    )
    .unwrap();
    let pose = ScenePose {
        position: [0., 0., 20_000.],
        roll: 0.,
        pitch: 0.,
        yaw: 0.,
    };
    scene.set_model(1, Arc::new(model), pose).unwrap();
    let mut map = MapBuilder::default()
        .with_latlon(0., 0.)
        .with_resolution(1000.)
        .with_layer(Combined {
            model: scene.clone(),
            terrain,
        })
        .build();
    map.set_size(Size::new(512., 512.));
    renderer.render(&map).unwrap();
    let pixels = renderer.get_image().await.unwrap();
    let center = &pixels[(256 * 512 + 256) * 4..][..4];
    assert!(center[0] > 150 && center[2] < 100, "model {center:?}");
    scene
        .set_pose(
            1,
            ScenePose {
                position: [0., 0., -20_000.],
                ..pose
            },
        )
        .unwrap();
    renderer.render(&map).unwrap();
    let pixels = renderer.get_image().await.unwrap();
    let center = &pixels[(256 * 512 + 256) * 4..][..4];
    assert!(
        center[2] > 150 && center[0] < 100,
        "occluded model {center:?}"
    );
    scene
        .set_pose(
            1,
            ScenePose {
                position: [150_000., 0., 20_000.],
                ..pose
            },
        )
        .unwrap();
    renderer.render(&map).unwrap();
    let pixels = renderer.get_image().await.unwrap();
    let center = &pixels[(256 * 512 + 256) * 4..][..4];
    assert!(center[2] > 150 && center[0] < 100, "terrain {center:?}");
}

/// Features are projected by the GPU, labels and picking by the CPU. Both must give the same position at every scale.
#[tokio::test]
#[ignore = "requires a GPU or software Vulkan adapter"]
async fn markers_and_tiles_match_labels_while_zooming_and_panning() {
    use galileo::layer::FeatureLayer;
    use galileo::symbol::CirclePointSymbol;
    use galileo::{MapDimension, MapView};
    use galileo_types::cartesian::{CartesianPoint2d, Point2};
    use galileo_types::geo::Crs;
    use galileo_types::geometry_type::CartesianSpace2d;
    use galileo_types::latlon;

    const EARTH: f64 = 6_378_137.0;
    let size = Size::new(700u32, 500);
    let mut renderer = WgpuRenderer::new_with_texture_rt(size)
        .await
        .expect("GPU adapter");
    renderer.set_background(Color::BLACK);
    let markers: Vec<Point2> = [(59.4, 24.7), (30.0, 60.0), (-60.0, -150.0), (70.0, -40.0)]
        .iter()
        .map(|(lat, lon): &(f64, f64)| {
            Point2::new(
                lon.to_radians() * EARTH,
                lat.to_radians().tan().asinh() * EARTH,
            )
        })
        .collect();
    let layer: FeatureLayer<_, _, _, CartesianSpace2d> = FeatureLayer::new(
        markers.clone(),
        CirclePointSymbol::new(Color::rgba(0, 0, 255, 255), 12.0),
        Crs::EPSG3857,
    );
    let mut map = MapBuilder::default()
        .with_layer(
            RasterTileLayerBuilder::new_with_loader(TestTiles)
                .build()
                .unwrap(),
        )
        .with_layer(layer)
        .build();
    map.set_size(Size::new(700.0, 500.0));

    let is_blue = |pixel: &[u8]| pixel[2] > 180 && pixel[0] < 90;
    let mut compared = 0;
    for (lat, lon) in [(55.0, 20.0), (20.0, 50.0), (-50.0, 178.0)] {
        for span in [0.15, 0.25, 0.35, 0.5, 0.8, 1.3, 2.5] {
            for (tilt, dimension) in [(0.0, MapDimension::Auto), (0.5, MapDimension::ThreeD)] {
                let view = MapView::new(&latlon!(lat, lon), span * EARTH / 500.0)
                    .with_size(Size::new(700.0, 500.0))
                    .with_dimension(dimension)
                    .with_rotation(tilt, 0.3);
                map.set_view(view.clone());
                for _ in 0..15 {
                    map.load_layers();
                    tokio::time::sleep(Duration::from_millis(5)).await;
                    renderer.render(&map).unwrap();
                }
                let pixels = renderer.get_image().await.unwrap();
                let at = |x: i64, y: i64| &pixels[((y * 700 + x) * 4) as usize..][..4];
                let on_screen: Vec<_> = markers
                    .iter()
                    .filter_map(|marker| map.map_to_screen(*marker))
                    .collect();
                for screen in &on_screen {
                    let (x, y) = (screen.x().round() as i64, screen.y().round() as i64);
                    if !(8..692).contains(&x) || !(8..492).contains(&y) {
                        continue;
                    }
                    // Markers close to the horizon are seen from the side.
                    let (mut sum, mut count) = ((0, 0), 0);
                    for dy in -8..8 {
                        for dx in -8..8 {
                            if is_blue(at(x + dx, y + dy)) {
                                sum = (sum.0 + dx, sum.1 + dy);
                                count += 1;
                            }
                        }
                    }
                    if count < 20 {
                        continue;
                    }
                    let offset = (sum.0 as f64 / count as f64).hypot(sum.1 as f64 / count as f64);
                    assert!(offset < 2.0, "marker is {offset} px off in {view:?}");
                    compared += 1;
                }
                for y in 0..500 {
                    for x in 0..700 {
                        assert!(
                            !is_blue(at(x, y))
                                || on_screen.iter().any(|screen| {
                                    (screen.x() - x as f64).hypot(screen.y() - y as f64) < 14.0
                                }),
                            "marker without a label at {x}, {y} in {view:?}"
                        );
                    }
                }
                for y in (3..500).step_by(20) {
                    for x in (3..700).step_by(20) {
                        let screen = Point2::new(x as f64, y as f64);
                        let center = Point2::new(screen.x() + 3.0, screen.y());
                        let inside = [screen, center].iter().all(|screen| {
                            map.screen_to_map(*screen)
                                .is_some_and(|point| map.map_to_screen(point).is_some())
                        });
                        assert!(
                            !inside || at(x, y)[..3].iter().any(|channel| *channel > 60),
                            "hole in the globe at {x}, {y} in {view:?}"
                        );
                    }
                }
            }
        }
    }
    assert!(compared >= 25, "{compared}");
}

/// Stars and the atmosphere surround the globe, and never the flat map. They do not replace the background of the globe.
#[tokio::test]
#[ignore = "requires a GPU or software Vulkan adapter"]
async fn space_surrounds_the_globe_only() {
    use galileo::render::HorizonOptions;
    use galileo::{MapDimension, MapView};
    use galileo_types::latlon;

    const EARTH: f64 = 6_378_137.0;
    const GROUND: [u8; 4] = [90, 60, 30, 255];
    let size = Size::new(600u32, 400);
    let mut map = MapBuilder::default().build();
    map.set_size(Size::new(600.0, 400.0));

    for antialiasing in [true, false] {
        let mut renderer = WgpuRenderer::new_with_texture_rt(size)
            .await
            .expect("GPU adapter");
        renderer.set_antialiasing(antialiasing);
        renderer.set_background(Color::rgba(GROUND[0], GROUND[1], GROUND[2], 255));
        let mut images = Vec::new();
        for (lon, dimension, options) in [
            (0.0, MapDimension::Auto, Some(HorizonOptions::default())),
            (40.0, MapDimension::Auto, Some(HorizonOptions::default())),
            (0.0, MapDimension::TwoD, Some(HorizonOptions::default())),
            (0.0, MapDimension::Auto, None),
        ] {
            renderer.set_horizon_options(options);
            map.set_view(
                MapView::new(&latlon!(20.0, lon), 2.0 * EARTH / 400.0)
                    .with_size(Size::new(600.0, 400.0))
                    .with_dimension(dimension),
            );
            renderer.render(&map).unwrap();
            images.push(renderer.get_image().await.unwrap());
        }

        let near = |pixel: &[u8]| (0..3).all(|i| pixel[i].abs_diff(GROUND[i]) < 3);
        let space = |image: &[u8]| -> Vec<bool> {
            // The left part of the screen is far from the globe.
            (0..400 * 60)
                .map(|i| {
                    let at = (i / 60 * 600 + i % 60) * 4;
                    image[at..at + 3].iter().any(|channel| *channel > 40)
                })
                .collect()
        };
        for image in &images[..2] {
            assert!(near(&image[(200 * 600 + 300) * 4..][..4]), "ground");
            let stars = space(image).iter().filter(|star| **star).count();
            assert!((10..1200).contains(&stars), "{stars} pixels of stars");
            let rim = (0..300)
                .map(|x| &image[(200 * 600 + x) * 4..][..4])
                .any(|pixel| pixel[2] > 180 && pixel[2] > pixel[0]);
            assert!(rim, "no atmosphere");
        }
        assert_ne!(space(&images[0]), space(&images[1]), "stars did not turn");
        for image in &images[2..] {
            assert!(image.chunks(4).all(near), "space without a globe");
        }
    }
}
