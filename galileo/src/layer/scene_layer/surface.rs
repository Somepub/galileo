use super::TerrainGrid;
use galileo_types::cartesian::{Point2, Rect};

/// An immutable collection of terrain grids in one projected coordinate system.
#[derive(Clone, Debug)]
pub struct TerrainSurface {
    grids: Vec<TerrainGrid>,
    pub(crate) spacing: f64,
    range: Option<(f32, f32)>,
    overlapping: bool,
}

impl TerrainSurface {
    /// Creates a surface from grids. The first grid wins where bounds overlap.
    pub fn new(grids: Vec<TerrainGrid>) -> Self {
        let spacing = grids
            .iter()
            .map(TerrainGrid::spacing)
            .fold(f64::INFINITY, f64::min);
        let range = grids
            .iter()
            .map(TerrainGrid::height_range)
            .reduce(|a, b| (a.0.min(b.0), a.1.max(b.1)));
        let overlapping = grids.iter().enumerate().any(|(index, a)| {
            grids[index + 1..]
                .iter()
                .any(|b| intersects(a.bounds(), b.bounds(), false))
        });
        Self {
            grids,
            spacing,
            range,
            overlapping,
        }
    }

    /// Returns the minimum and maximum elevations of the surface.
    pub fn height_range(&self) -> Option<(f32, f32)> {
        self.range
    }

    /// Returns the grids making up this surface.
    pub fn grids(&self) -> &[TerrainGrid] {
        &self.grids
    }

    /// Returns whether the surface has no grids.
    pub fn is_empty(&self) -> bool {
        self.grids.is_empty()
    }

    /// Samples the rendered terrain triangle at a projected coordinate.
    pub fn elevation_at(&self, x: f64, y: f64) -> Option<f32> {
        self.sample_with_hint(x, y, &mut None)
    }

    /// Returns whether one grid fully covers the given projected bounds.
    pub fn covers_bounds(&self, bounds: Rect) -> bool {
        self.grids.iter().any(|grid| {
            let tile = grid.bounds();
            tile.x_min() <= bounds.x_min()
                && tile.x_max() >= bounds.x_max()
                && tile.y_min() <= bounds.y_min()
                && tile.y_max() >= bounds.y_max()
        })
    }

    pub(crate) fn intersect_segment(&self, start: [f64; 3], end: [f64; 3]) -> Option<Point2> {
        let t = self
            .grids
            .iter()
            .filter_map(|grid| grid.intersect_segment(start, end))
            .min_by(f64::total_cmp)?;
        Some(Point2::new(
            start[0] + (end[0] - start[0]) * t,
            start[1] + (end[1] - start[1]) * t,
        ))
    }

    pub(crate) fn intersects_bounds(&self, bounds: Rect) -> bool {
        self.grids
            .iter()
            .any(|grid| intersects(grid.bounds(), bounds, true))
    }

    pub(crate) fn changes_since(&self, previous: &Self) -> Vec<Rect> {
        if self.overlapping || previous.overlapping {
            return self
                .grids
                .iter()
                .chain(&previous.grids)
                .map(TerrainGrid::bounds)
                .collect();
        }
        let changed =
            |a: &&TerrainGrid, b: &[TerrainGrid]| !b.iter().any(|other| a.same_data(other));
        self.grids
            .iter()
            .filter(|grid| changed(grid, &previous.grids))
            .chain(
                previous
                    .grids
                    .iter()
                    .filter(|grid| changed(grid, &self.grids)),
            )
            .map(TerrainGrid::bounds)
            .collect()
    }

    pub(crate) fn sample_with_hint(&self, x: f64, y: f64, hint: &mut Option<usize>) -> Option<f32> {
        if !self.overlapping
            && let Some(index) = *hint
            && let Some(grid) = self.grids.get(index)
            && x > grid.bounds().x_min()
            && x < grid.bounds().x_max()
            && y > grid.bounds().y_min()
            && y < grid.bounds().y_max()
            && let Some(height) = grid.elevation_at(x, y)
        {
            return Some(height);
        }
        let result = self
            .grids
            .iter()
            .enumerate()
            .find_map(|(index, grid)| grid.elevation_at(x, y).map(|height| (index, height)));
        *hint = result.map(|(index, _)| index);
        result.map(|(_, height)| height)
    }
}

pub(crate) fn intersects(a: Rect, b: Rect, inclusive: bool) -> bool {
    if inclusive {
        a.x_min() <= b.x_max()
            && a.x_max() >= b.x_min()
            && a.y_min() <= b.y_max()
            && a.y_max() >= b.y_min()
    } else {
        a.x_min() < b.x_max()
            && a.x_max() > b.x_min()
            && a.y_min() < b.y_max()
            && a.y_max() > b.y_min()
    }
}

#[cfg(test)]
mod tests {
    use super::TerrainSurface;
    use crate::layer::scene_layer::TerrainGrid;
    use galileo_types::cartesian::Rect;

    fn grid(bounds: Rect, heights: Vec<f32>) -> TerrainGrid {
        TerrainGrid::new(bounds, 2, 2, heights).unwrap()
    }

    #[test]
    fn coverage_requires_a_complete_grid() {
        let surface =
            TerrainSurface::new(vec![grid(Rect::new(0.0, 0.0, 10.0, 10.0), vec![0.0; 4])]);
        assert!(surface.covers_bounds(Rect::new(0.0, 1.0, 10.0, 9.0)));
        assert!(!surface.covers_bounds(Rect::new(0.0, 1.0, 11.0, 9.0)));
    }

    #[test]
    fn samples_the_same_triangles_as_the_mesh() {
        let surface = TerrainSurface::new(vec![grid(
            Rect::new(0.0, 0.0, 10.0, 10.0),
            vec![0.0, 0.0, 0.0, 100.0],
        )]);
        assert_eq!(surface.elevation_at(5.0, 5.0), Some(0.0));
        assert_eq!(surface.elevation_at(7.5, 2.5), Some(50.0));
        assert_eq!(surface.height_range(), Some((0.0, 100.0)));
        assert_eq!(surface.elevation_at(f64::NAN, 1.0), None);
    }

    #[test]
    fn tracks_changed_tiles_and_preserves_overlap_order() {
        let a = grid(Rect::new(0.0, 0.0, 10.0, 10.0), vec![1.0; 4]);
        let b = grid(Rect::new(10.0, 0.0, 20.0, 10.0), vec![2.0; 4]);
        let old = TerrainSurface::new(vec![a.clone()]);
        let next = TerrainSurface::new(vec![a.clone(), b.clone()]);
        assert_eq!(next.changes_since(&old).len(), 1);
        assert!(next.changes_since(&next).is_empty());
        let overlap =
            TerrainSurface::new(vec![a, grid(Rect::new(5.0, 0.0, 15.0, 10.0), vec![3.0; 4])]);
        let mut hint = Some(1);
        assert_eq!(overlap.sample_with_hint(7.0, 5.0, &mut hint), Some(1.0));
        assert!(!overlap.changes_since(&next).is_empty());
    }
}
