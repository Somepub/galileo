//! Globe preview with an optional Web Mercator world PNG or JPEG.
use galileo::decoded_image::DecodedImage;
use galileo::layer::raster_tile_layer::RasterTileLayerBuilder;
use galileo::layer::scene_layer::{
    PoseFrame, PoseTrack, SceneLayer, SceneMode, SceneModel, ScenePose, TerrainGrid, TerrainTile,
};
use galileo::{Color, MapBuilder};
use galileo_egui::InitBuilder;
use galileo_types::cartesian::{Rect, Size};
use galileo_types::geo::Crs;
use std::sync::Arc;
use std::time::{Duration, Instant};

fn main() {
    let argument = std::env::args_os().nth(1);
    let online = argument.as_deref() == Some(std::ffi::OsStr::new("--osm"));
    let image = if let Some(path) = argument.filter(|_| !online) {
        DecodedImage::decode(&std::fs::read(path).unwrap()).unwrap()
    } else {
        let pixels: Vec<u8> = (0..512 * 512)
            .flat_map(|i| {
                if i % 32 == 0 || i / 512 % 32 == 0 {
                    [91, 180, 210, 255]
                } else {
                    [13, 54, 93, 255]
                }
            })
            .collect();
        DecodedImage::from_raw(pixels, Size::new(512, 512)).unwrap()
    };
    let scene = SceneLayer::new(Crs::EPSG3857);
    let r = 6_378_137.0 * std::f64::consts::PI;
    let heights = (0..193 * 193)
        .map(|i| {
            let x = (i % 193) as f32 - 96.;
            let y = (i / 193) as f32 - 96.;
            180_000.0 * (-(x * x + y * y) / 24.).exp()
        })
        .collect();
    let grid = TerrainGrid::new(Rect::new(-r, -r, r, r), 193, 193, heights).unwrap();
    if !online {
        scene.set_terrain(vec![TerrainTile::new(grid, Arc::new(image))]);
    }
    scene.set_mode(SceneMode::Globe);
    let model = SceneModel::new(
        vec![
            [-120000., -120000., 0.],
            [120000., -120000., 0.],
            [0., 120000., 0.],
            [0., 0., 220000.],
        ],
        vec![0, 1, 3, 1, 2, 3, 2, 0, 3, 0, 2, 1],
        Color::rgba(255, 170, 42, 255),
    )
    .unwrap();
    let frames = [-2e6, 2e6, -2e6]
        .into_iter()
        .enumerate()
        .map(|(i, x)| PoseFrame {
            time: i as f64 * 8.,
            pose: ScenePose {
                position: [x, 0., 300000.],
                roll: 0.,
                pitch: 0.,
                yaw: 0.,
            },
        })
        .collect();
    let track = PoseTrack::new(frames).unwrap();
    scene
        .set_model(1, Arc::new(model), track.sample(0.).unwrap())
        .unwrap();
    let mut builder = MapBuilder::default()
        .with_latlon(0., 0.)
        .with_resolution(19000.);
    if online {
        builder = builder.with_layer(RasterTileLayerBuilder::new_osm().build().unwrap());
    }
    let map = builder.with_layer(scene.clone()).build();
    std::thread::spawn(move || {
        let start = Instant::now();
        loop {
            let time = start.elapsed().as_secs_f64() % 16.;
            scene.set_pose(1, track.sample(time).unwrap()).unwrap();
            std::thread::sleep(Duration::from_millis(33));
        }
    });
    InitBuilder::new(map).init().unwrap();
}
