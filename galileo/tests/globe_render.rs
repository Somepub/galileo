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
        let color = [220, 40 + (index.x as u8 * 30), 30, 255];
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
