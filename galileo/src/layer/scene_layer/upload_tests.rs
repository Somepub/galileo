use std::{any::Any, sync::Arc};

use galileo_types::{
    cartesian::{Point2, Rect, Size},
    geo::Crs,
};

use super::{SceneLayer, SceneModel, ScenePose, TerrainGrid, TerrainTile};
use crate::{
    Color, MapView,
    decoded_image::DecodedImage,
    render::{BundleToDraw, Canvas, PackedBundle, RenderOptions, render_bundle::RenderBundle},
};

#[derive(Default)]
struct TestCanvas {
    uploads: usize,
}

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

    fn pack_bundle(&self, _: &RenderBundle) -> Box<dyn PackedBundle> {
        Box::new(TestBundle)
    }

    fn draw_bundles(&mut self, bundles: &[BundleToDraw], _: RenderOptions) {
        self.uploads = bundles.len();
    }

    fn draw_screen_sets(&mut self) -> bool {
        false
    }
}

#[test]
fn uploads_terrain_before_models_and_finishes_over_multiple_frames() {
    let scene = SceneLayer::new(Crs::EPSG3857);
    let grid = TerrainGrid::new(Rect::new(0.0, 0.0, 10.0, 10.0), 2, 2, vec![0.0; 4]).unwrap();
    let texture = DecodedImage::from_raw(vec![255; 4], Size::new(1, 1)).unwrap();
    scene.set_terrain(vec![TerrainTile::new(grid, Arc::new(texture))]);
    let model = Arc::new(
        SceneModel::new(
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            vec![0, 1, 2],
            Color::RED,
        )
        .unwrap(),
    );
    for id in 0..20 {
        scene
            .set_model(
                id,
                model.clone(),
                ScenePose {
                    position: [id as f64, 0.0, 1.0],
                    roll: 0.0,
                    pitch: 0.0,
                    yaw: 0.0,
                },
            )
            .unwrap();
    }
    let view =
        MapView::new_projected(&Point2::new(5.0, 5.0), 1.0).with_size(Size::new(100.0, 100.0));
    let mut canvas = TestCanvas::default();
    assert!(SceneLayer::render_many(
        &[&scene, &scene],
        &view,
        &mut canvas
    ));
    assert!(scene.state.lock().terrain_cache.is_some());
    assert!(canvas.uploads <= 8);
    for _ in 0..25 {
        if !SceneLayer::render_many(&[&scene], &view, &mut canvas) {
            assert_eq!(canvas.uploads, 21);
            return;
        }
    }
    panic!("uploads did not finish");
}
