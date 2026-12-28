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
    heights: Vec<f32>,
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
            heights,
        })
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
        let north = at(row, col) * (1.0 - a) + at(row, col + 1) * a;
        let south = at(row + 1, col) * (1.0 - a) + at(row + 1, col + 1) * a;
        Some(north * (1.0 - b) + south * b)
    }

    fn vertices(&self, flat: bool, projection: Globe) -> Vec<ImageVertex> {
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
                    tex_coords: [u as f32, v as f32],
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
}

/// A terrain grid and its georeferenced map texture.
#[derive(Clone)]
pub struct TerrainTile {
    grid: TerrainGrid,
    texture: Arc<DecodedImage>,
}

impl TerrainTile {
    /// The texture must cover exactly the grid bounds, with north at the top.
    pub fn new(grid: TerrainGrid, texture: Arc<DecodedImage>) -> Self {
        Self { grid, texture }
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
        bundle.add_image_mesh(
            self.texture.clone(),
            self.grid.vertices(flat, projection),
            self.grid.indices(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::{Rect, TerrainGrid};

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
}
