use super::Globe;
use std::sync::Arc;

use galileo_types::cartesian::Rect;

use crate::decoded_image::DecodedImage;
use crate::error::GalileoError;
use crate::render::render_bundle::{ImageVertex, RenderBundle};

/// A regularly sampled elevation grid in the map's projected coordinate system.
/// Rows run north to south and columns west to east. Heights use projected map units.
#[derive(Clone, Debug)]
pub struct TerrainGrid {
    bounds: Rect,
    columns: usize,
    rows: usize,
    heights: Arc<[f32]>,
}

impl TerrainGrid {
    /// Constructs a grid including samples on all four tile edges.
    pub fn new(
        bounds: Rect,
        columns: usize,
        rows: usize,
        heights: Vec<f32>,
    ) -> Result<Self, GalileoError> {
        let count = columns.checked_mul(rows);
        if columns < 2
            || rows < 2
            || count != Some(heights.len())
            || heights.len() > 1_000_000
            || ![
                bounds.x_min(),
                bounds.x_max(),
                bounds.y_min(),
                bounds.y_max(),
            ]
            .iter()
            .all(|v| v.is_finite() && (*v as f32).is_finite())
            || bounds.width() <= 0.0
            || bounds.height() <= 0.0
            || heights.iter().any(|v| !v.is_finite())
        {
            return Err(GalileoError::Configuration("invalid terrain grid".into()));
        }
        Ok(Self {
            bounds,
            columns,
            rows,
            heights: heights.into(),
        })
    }

    pub(crate) fn bounds(&self) -> Rect {
        self.bounds
    }

    pub(crate) fn same_data(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.heights, &other.heights)
            && self.bounds.x_min() == other.bounds.x_min()
            && self.bounds.x_max() == other.bounds.x_max()
            && self.bounds.y_min() == other.bounds.y_min()
            && self.bounds.y_max() == other.bounds.y_max()
            && self.columns == other.columns
            && self.rows == other.rows
    }

    pub(crate) fn height_range(&self) -> (f32, f32) {
        self.heights
            .iter()
            .copied()
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(min, max), height| {
                (min.min(height), max.max(height))
            })
    }

    pub(crate) fn spacing(&self) -> f64 {
        (self.bounds.width() / (self.columns - 1) as f64)
            .min(self.bounds.height() / (self.rows - 1) as f64)
    }

    /// Interpolates the elevation at a projected position within the grid.
    pub fn elevation_at(&self, x: f64, y: f64) -> Option<f32> {
        if !x.is_finite()
            || !y.is_finite()
            || x < self.bounds.x_min()
            || x > self.bounds.x_max()
            || y < self.bounds.y_min()
            || y > self.bounds.y_max()
        {
            return None;
        }
        let u = (x - self.bounds.x_min()) / self.bounds.width() * (self.columns - 1) as f64;
        let v = (self.bounds.y_max() - y) / self.bounds.height() * (self.rows - 1) as f64;
        let col = (u.floor() as usize).min(self.columns - 2);
        let row = (v.floor() as usize).min(self.rows - 2);
        let a = (u - col as f64) as f32;
        let b = (v - row as f64) as f32;
        let at = |r: usize, c: usize| self.heights[r * self.columns + c];
        // Match the diagonal used by indices(), so queries lie on the rendered triangles.
        let nw = at(row, col);
        let ne = at(row, col + 1);
        let sw = at(row + 1, col);
        let se = at(row + 1, col + 1);
        Some(if a + b <= 1.0 {
            nw + a * (ne - nw) + b * (sw - nw)
        } else {
            se + (1.0 - a) * (sw - se) + (1.0 - b) * (ne - se)
        })
    }

    pub(crate) fn intersect_segment(&self, start: [f64; 3], end: [f64; 3]) -> Option<f64> {
        let delta: [f64; 3] = std::array::from_fn(|i| end[i] - start[i]);
        let mut enter: f64 = 0.0;
        let mut exit: f64 = 1.0;
        for (axis, low, high) in [
            (0, self.bounds.x_min(), self.bounds.x_max()),
            (1, self.bounds.y_min(), self.bounds.y_max()),
        ] {
            if delta[axis].abs() < 1e-12 {
                if start[axis] < low || start[axis] > high {
                    return None;
                }
            } else {
                let a = (low - start[axis]) / delta[axis];
                let b = (high - start[axis]) / delta[axis];
                enter = enter.max(a.min(b));
                exit = exit.min(a.max(b));
                if enter > exit {
                    return None;
                }
            }
        }
        let u = (start[0] - self.bounds.x_min()) / self.bounds.width() * (self.columns - 1) as f64;
        let v = (self.bounds.y_max() - start[1]) / self.bounds.height() * (self.rows - 1) as f64;
        let du = delta[0] / self.bounds.width() * (self.columns - 1) as f64;
        let dv = -delta[1] / self.bounds.height() * (self.rows - 1) as f64;
        let cell_range = |origin: f64, step: f64, count: usize| {
            let a = origin + step * enter;
            let b = origin + step * exit;
            let cell = |v: f64| (v.floor() as usize).min(count - 2);
            cell(a.min(b))..=cell(a.max(b))
        };
        let mut closest: Option<f64> = None;
        for row in cell_range(v, dv, self.rows) {
            for col in cell_range(u, du, self.columns) {
                let at = |r: usize, c: usize| f64::from(self.heights[r * self.columns + c]);
                let (nw, ne, sw, se) = (
                    at(row, col),
                    at(row, col + 1),
                    at(row + 1, col),
                    at(row + 1, col + 1),
                );
                let a = u - col as f64;
                let b = v - row as f64;
                for (first, base, sx, sy) in [
                    (true, nw, ne - nw, sw - nw),
                    (false, ne + sw - se, se - sw, se - ne),
                ] {
                    let denominator = delta[2] - sx * du - sy * dv;
                    let t = if denominator.abs() < 1e-12 {
                        if (start[2] - (base + sx * a + sy * b)).abs() > 1e-8 {
                            continue;
                        }
                        enter
                    } else {
                        (base + sx * a + sy * b - start[2]) / denominator
                    };
                    let (x, y) = (a + du * t, b + dv * t);
                    let eps = 1e-7;
                    if t >= enter - eps
                        && t <= exit + eps
                        && x >= -eps
                        && x <= 1.0 + eps
                        && y >= -eps
                        && y <= 1.0 + eps
                        && if first {
                            x + y <= 1.0 + eps
                        } else {
                            x + y >= 1.0 - eps
                        }
                    {
                        closest = Some(closest.map_or(t, |old| old.min(t)));
                    }
                }
            }
        }
        closest
    }

    fn vertices(&self, flat: bool, projection: Globe, region: [f32; 4]) -> Vec<ImageVertex> {
        let mut vertices = Vec::with_capacity(self.heights.len());
        for row in 0..self.rows {
            for col in 0..self.columns {
                let u = col as f64 / (self.columns - 1) as f64;
                let v = row as f64 / (self.rows - 1) as f64;
                vertices.push(ImageVertex {
                    position: projection.project([
                        (self.bounds.x_min() + u * self.bounds.width()) as f32,
                        (self.bounds.y_max() - v * self.bounds.height()) as f32,
                        if flat {
                            0.0
                        } else {
                            self.heights[row * self.columns + col]
                        },
                    ]),
                    opacity: 1.0,
                    tex_coords: [
                        region[0] + u as f32 * (region[2] - region[0]),
                        region[1] + v as f32 * (region[3] - region[1]),
                    ],
                    offset: [0.0; 2],
                });
            }
        }
        vertices
    }

    fn indices(&self) -> Vec<u32> {
        let mut indices = Vec::with_capacity((self.columns - 1) * (self.rows - 1) * 6);
        for row in 0..self.rows - 1 {
            for col in 0..self.columns - 1 {
                let nw = (row * self.columns + col) as u32;
                let ne = nw + 1;
                let sw = nw + self.columns as u32;
                let se = sw + 1;
                indices.extend_from_slice(&[nw, sw, ne, ne, sw, se]);
            }
        }
        indices
    }

    fn add_skirt(
        &self,
        vertices: &mut Vec<ImageVertex>,
        indices: &mut Vec<u32>,
        projection: Globe,
    ) {
        let perimeter: Vec<_> = (0..self.columns)
            .chain((1..self.rows).map(|row| row * self.columns + self.columns - 1))
            .chain(
                (0..self.columns - 1)
                    .rev()
                    .map(|col| (self.rows - 1) * self.columns + col),
            )
            .chain((1..self.rows - 1).rev().map(|row| row * self.columns))
            .collect();
        let base = vertices.len() as u32;
        let depth = (self.spacing() * 0.25).clamp(1.0, 1000.0) as f32;
        for &index in &perimeter {
            let row = index / self.columns;
            let col = index % self.columns;
            let mut vertex = vertices[index];
            vertex.position = projection.project([
                (self.bounds.x_min() + col as f64 / (self.columns - 1) as f64 * self.bounds.width())
                    as f32,
                (self.bounds.y_max() - row as f64 / (self.rows - 1) as f64 * self.bounds.height())
                    as f32,
                self.heights[index] - depth,
            ]);
            vertices.push(vertex);
        }
        for i in 0..perimeter.len() {
            let next = (i + 1) % perimeter.len();
            let (a, b) = (perimeter[i] as u32, perimeter[next] as u32);
            let (c, d) = (base + i as u32, base + next as u32);
            indices.extend([a, b, c, b, d, c]);
        }
    }
}

/// A terrain grid and its georeferenced map texture.
#[derive(Clone)]
pub struct TerrainTile {
    grid: TerrainGrid,
    texture: Arc<DecodedImage>,
    region: [f32; 4],
}

impl TerrainTile {
    /// The texture must cover exactly the grid bounds, with north at the top.
    pub fn new(grid: TerrainGrid, texture: Arc<DecodedImage>) -> Self {
        Self {
            grid,
            texture,
            region: [0.0, 0.0, 1.0, 1.0],
        }
    }

    /// Uses a subregion of a parent texture, in normalized north-west to south-east coordinates.
    pub fn with_texture_region(mut self, region: [f32; 4]) -> Result<Self, GalileoError> {
        if region
            .iter()
            .any(|v| !v.is_finite() || !(0.0..=1.0).contains(v))
            || region[0] >= region[2]
            || region[1] >= region[3]
        {
            return Err(GalileoError::Configuration(
                "invalid terrain texture region".into(),
            ));
        }
        self.region = region;
        Ok(self)
    }

    /// Returns the elevation grid.
    pub fn grid(&self) -> &TerrainGrid {
        &self.grid
    }

    pub(super) fn append(
        &self,
        bundle: &mut RenderBundle,
        flat: bool,
        projection: Globe,
    ) -> Result<(), GalileoError> {
        let mut vertices = self.grid.vertices(flat, projection, self.region);
        let mut indices = self.grid.indices();
        if !flat {
            self.grid.add_skirt(&mut vertices, &mut indices, projection);
        }
        bundle.add_image_mesh(self.texture.clone(), vertices, indices)
    }
}

#[cfg(test)]
mod tests {
    use super::{Globe, Rect, TerrainGrid, TerrainTile};
    use crate::decoded_image::DecodedImage;
    use galileo_types::cartesian::Size;
    use std::sync::Arc;

    #[test]
    fn interpolates_north_to_south_and_rejects_outside() {
        let grid = TerrainGrid::new(
            Rect::new(0.0, 0.0, 10.0, 10.0),
            2,
            2,
            vec![10.0, 20.0, 30.0, 40.0],
        )
        .unwrap();
        assert_eq!(grid.elevation_at(0.0, 10.0), Some(10.0));
        assert_eq!(grid.elevation_at(10.0, 0.0), Some(40.0));
        assert_eq!(grid.elevation_at(5.0, 5.0), Some(25.0));
        assert_eq!(grid.elevation_at(-1.0, 5.0), None);
        assert_eq!(grid.indices(), vec![0, 2, 1, 1, 2, 3]);
    }

    #[test]
    fn rejects_invalid_grids() {
        let bounds = Rect::new(0.0, 0.0, 1.0, 1.0);
        assert!(TerrainGrid::new(bounds, 2, 2, vec![0.0; 3]).is_err());
        assert!(TerrainGrid::new(bounds, 2, 2, vec![f32::NAN; 4]).is_err());
        assert!(TerrainGrid::new(bounds, usize::MAX, 2, vec![]).is_err());
    }

    #[test]
    fn intersects_the_nearest_triangle_along_a_ray() {
        let grid = TerrainGrid::new(
            Rect::new(0.0, 0.0, 3.0, 1.0),
            4,
            2,
            vec![0.0, 20.0, 0.0, 20.0, 0.0, 20.0, 0.0, 20.0],
        )
        .unwrap();
        let hit = grid
            .intersect_segment([0.0, 0.5, 15.0], [3.0, 0.5, -5.0])
            .unwrap();
        assert!((hit - 0.1875).abs() < 1e-8);
        assert!(
            grid.intersect_segment([0.0, 2.0, 15.0], [3.0, 2.0, -5.0])
                .is_none()
        );
    }

    #[test]
    fn intersects_a_flat_grid_at_a_single_point() {
        let grid = TerrainGrid::new(Rect::new(0.0, 0.0, 10.0, 10.0), 2, 2, vec![5.0; 4]).unwrap();
        assert_eq!(
            grid.intersect_segment([4.0, 6.0, 5.0], [4.0, 6.0, 5.0]),
            Some(0.0)
        );
    }

    #[test]
    fn skirt_keeps_edge_texture_coordinates_and_bounds() {
        let grid = TerrainGrid::new(Rect::new(0.0, 0.0, 10.0, 10.0), 2, 2, vec![5.0; 4]).unwrap();
        let image = DecodedImage::from_raw(vec![255; 4], Size::new(1, 1)).unwrap();
        let tile = TerrainTile::new(grid.clone(), Arc::new(image))
            .with_texture_region([0.25, 0.5, 0.5, 0.75])
            .unwrap();
        let mut vertices = grid.vertices(false, Globe::default(), tile.region);
        let mut indices = grid.indices();
        grid.add_skirt(&mut vertices, &mut indices, Globe::default());
        assert_eq!(vertices.len(), 8);
        assert_eq!(indices.len(), 30);
        assert_eq!(vertices[4].tex_coords, vertices[0].tex_coords);
        assert!(vertices[4].position[2] < vertices[0].position[2]);
        assert!(
            TerrainTile::new(grid, tile.texture)
                .with_texture_region([0.5, 0.0, 0.25, 1.0])
                .is_err()
        );
    }
}
