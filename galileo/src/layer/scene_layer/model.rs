use super::Globe;
use std::sync::Arc;

use galileo_types::cartesian::Size;
use nalgebra::Rotation3;

use crate::Color;
use crate::decoded_image::DecodedImage;
use crate::error::GalileoError;
use crate::render::render_bundle::{ImageVertex, RenderBundle};

/// Indexed model geometry in local map units. The local axes are east, north and up.
#[derive(Clone)]
pub struct SceneModel {
    vertices: Vec<[f64; 3]>,
    indices: Vec<u32>,
    texture: Arc<DecodedImage>,
}

impl SceneModel {
    /// Creates a solid-colored model from local vertices and triangle indices.
    pub fn new(
        vertices: Vec<[f64; 3]>,
        indices: Vec<u32>,
        color: Color,
    ) -> Result<Self, GalileoError> {
        if vertices.is_empty()
            || indices.is_empty()
            || !indices.len().is_multiple_of(3)
            || vertices
                .iter()
                .flatten()
                .any(|v| !v.is_finite() || !(*v as f32).is_finite())
            || indices.iter().any(|&i| i as usize >= vertices.len())
        {
            return Err(GalileoError::Configuration("invalid scene model".into()));
        }
        let texture = DecodedImage::from_raw(color.to_u8_array().to_vec(), Size::new(1, 1))?;
        Ok(Self {
            vertices,
            indices,
            texture: Arc::new(texture),
        })
    }

    pub(super) fn append(
        &self,
        bundle: &mut RenderBundle,
        pose: ScenePose,
        flat: bool,
        projection: Globe,
    ) -> Result<(), GalileoError> {
        let [roll, pitch, yaw] = if flat {
            [0.0, 0.0, pose.yaw]
        } else {
            [pose.roll, pose.pitch, pose.yaw]
        };
        let rotation = Rotation3::from_euler_angles(roll, pitch, yaw);
        let vertices = self
            .vertices
            .iter()
            .map(|v| {
                let p = rotation * nalgebra::Vector3::new(v[0], v[1], v[2]);
                ImageVertex {
                    position: projection.project([
                        (pose.position[0] + p.x) as f32,
                        (pose.position[1] + p.y) as f32,
                        if flat {
                            0.0
                        } else {
                            (pose.position[2] + p.z) as f32
                        },
                    ]),
                    opacity: 1.0,
                    tex_coords: [0.5, 0.5],
                    offset: [0.0; 2],
                }
            })
            .collect();
        bundle.add_image_mesh(self.texture.clone(), vertices, self.indices.clone())
    }
}

/// A pose in projected map units and radians. Yaw rotates counterclockwise from east.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScenePose {
    /// Projected x, y and elevation.
    pub position: [f64; 3],
    /// Rotation about the local x axis.
    pub roll: f64,
    /// Rotation about the local y axis.
    pub pitch: f64,
    /// Rotation about the up axis.
    pub yaw: f64,
}

impl ScenePose {
    /// Projects a geographic position. Elevation uses the target CRS's map units.
    pub fn from_geographic(
        crs: &galileo_types::geo::Crs,
        position: &impl galileo_types::geo::GeoPoint<Num = f64>,
        elevation: f64,
    ) -> Result<Self, GalileoError> {
        use galileo_types::cartesian::{CartesianPoint2d, Point2};
        use galileo_types::geo::impls::GeoPoint2d;

        if !position.lat().is_finite()
            || position.lat().abs() >= 90.0
            || !position.lon().is_finite()
            || position.lon().abs() > 180.0
        {
            return Err(GalileoError::Configuration(
                "invalid geographic position".into(),
            ));
        }
        let point = crs
            .get_projection::<GeoPoint2d, Point2>()
            .and_then(|projection| projection.project(&GeoPoint2d::from(position)))
            .ok_or_else(|| GalileoError::Configuration("cannot project scene position".into()))?;
        let pose = Self {
            position: [point.x(), point.y(), elevation],
            roll: 0.0,
            pitch: 0.0,
            yaw: 0.0,
        };
        if !pose.is_valid() {
            return Err(GalileoError::Configuration("invalid scene pose".into()));
        }
        Ok(pose)
    }

    pub(super) fn is_valid(&self) -> bool {
        self.position
            .iter()
            .chain([&self.roll, &self.pitch, &self.yaw])
            .all(|v| v.is_finite() && (*v as f32).is_finite())
    }
}

/// A timestamped pose for visual playback of synthetic or recorded tracks.
#[derive(Clone, Copy, Debug)]
pub struct PoseFrame {
    /// Time in seconds from the start of the track.
    pub time: f64,
    /// Pose at this time.
    pub pose: ScenePose,
}

/// A sequence of poses for visualization.
#[derive(Clone, Debug)]
pub struct PoseTrack {
    frames: Vec<PoseFrame>,
}

impl PoseTrack {
    /// Creates a track with strictly increasing, finite timestamps.
    pub fn new(frames: Vec<PoseFrame>) -> Result<Self, GalileoError> {
        if frames.is_empty()
            || frames
                .iter()
                .any(|f| !f.time.is_finite() || !f.pose.is_valid())
            || frames.windows(2).any(|w| w[0].time >= w[1].time)
        {
            return Err(GalileoError::Configuration("invalid pose track".into()));
        }
        Ok(Self { frames })
    }

    /// Interpolates a pose, clamping times outside the track to its endpoints.
    pub fn sample(&self, time: f64) -> Option<ScenePose> {
        if !time.is_finite() {
            return None;
        }
        let upper = self.frames.partition_point(|f| f.time <= time);
        if upper == 0 {
            return Some(self.frames[0].pose);
        }
        if upper == self.frames.len() {
            return Some(self.frames[upper - 1].pose);
        }
        let a = self.frames[upper - 1];
        let b = self.frames[upper];
        let t = (time - a.time) / (b.time - a.time);
        let angle = |x: f64, y: f64| {
            x + ((y - x + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU)
                - std::f64::consts::PI)
                * t
        };
        Some(ScenePose {
            position: std::array::from_fn(|i| {
                a.pose.position[i] + (b.pose.position[i] - a.pose.position[i]) * t
            }),
            roll: angle(a.pose.roll, b.pose.roll),
            pitch: angle(a.pose.pitch, b.pose.pitch),
            yaw: angle(a.pose.yaw, b.pose.yaw),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{PoseFrame, PoseTrack, ScenePose};

    #[test]
    fn projects_geographic_poses_and_rejects_invalid_input() {
        use galileo_types::{geo::Crs, latlon};
        let pose = ScenePose::from_geographic(&Crs::EPSG3857, &latlon!(0.0, 0.0), 120.0).unwrap();
        assert!(pose.position[0].abs() < 1e-6 && pose.position[1].abs() < 1e-6);
        assert_eq!(pose.position[2], 120.0);
        assert!(ScenePose::from_geographic(&Crs::EPSG3857, &latlon!(90.0, 0.0), 0.0).is_err());
        assert!(ScenePose::from_geographic(&Crs::EPSG3857, &latlon!(0.0, 0.0), f64::NAN).is_err());
    }

    #[test]
    fn interpolates_shortest_rotation_and_clamps() {
        let pose = ScenePose {
            position: [0.0; 3],
            roll: 0.0,
            pitch: 0.0,
            yaw: 179_f64.to_radians(),
        };
        let end = ScenePose {
            position: [10.0, 0.0, 4.0],
            yaw: -179_f64.to_radians(),
            ..pose
        };
        let track = PoseTrack::new(vec![
            PoseFrame { time: 0.0, pose },
            PoseFrame {
                time: 2.0,
                pose: end,
            },
        ])
        .unwrap();
        let mid = track.sample(1.0).unwrap();
        assert_eq!(mid.position, [5.0, 0.0, 2.0]);
        assert!((mid.yaw - std::f64::consts::PI).abs() < 1e-10);
        assert_eq!(track.sample(-1.0), Some(pose));
        assert_eq!(track.sample(3.0), Some(end));
        assert_eq!(track.sample(f64::NAN), None);
    }
}
