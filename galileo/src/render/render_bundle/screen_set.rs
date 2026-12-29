use std::sync::Arc;

use galileo_types::cartesian::{CartesianPoint3d, Point2, Rect, Vector2};
use lyon::tessellation::VertexBuffers;
use num_traits::AsPrimitive;
use serde::{Deserialize, Serialize};
use web_time::{Duration, Instant};

use crate::decoded_image::DecodedImage;
use crate::render::point_paint::MarkerStyle;
use crate::render::text::{TextService, TextShaping, TextStyle};

use lyon::math::point;
use lyon::path::path::BuilderWithAttributes;
use lyon::tessellation::{
    BuffersBuilder, FillOptions, FillTessellator, StrokeOptions, StrokeTessellator,
};
use lyon::tessellation::{FillVertexConstructor, StrokeVertexConstructor};

#[derive(Debug, Clone, Copy)]
pub(crate) struct SegmentPlacement {
    pub endpoints: [[f64; 2]; 2],
    pub clearance: [f32; 2],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct ScreenRenderSet {
    pub(crate) animation_duration: Duration,
    #[serde(skip)]
    pub(crate) group: Option<Arc<str>>,
    pub(crate) anchor_point: [f32; 3],
    #[serde(skip)]
    pub(crate) segment: Option<SegmentPlacement>,
    pub(crate) bbox: Rect<f32>,
    pub(crate) hide_on_overlay: bool,
    pub(crate) data: ScreenSetData,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) enum ScreenSetData {
    Vertices(VertexBuffers<ScreenSetVertex, u32>),
    Image {
        vertices: [ScreenSetImageVertex; 4],
        bitmap: Arc<DecodedImage>,
    },
}

#[derive(Debug, Copy, Clone)]
pub(crate) enum RenderSetState {
    Hidden,
    FadingIn { start_time: Instant },
    Displayed,
    FadingOut { start_time: Instant },
}

impl RenderSetState {
    pub(crate) fn is_displayed(&self) -> bool {
        matches!(self, Self::FadingIn { .. } | Self::Displayed)
    }
}

#[derive(Debug, Copy, Clone, bytemuck::Pod, bytemuck::Zeroable, Serialize, Deserialize)]
#[repr(C)]
pub(crate) struct ScreenSetVertex {
    pub(crate) position: [f32; 2],
    pub(crate) color: [u8; 4],
    #[serde(skip)]
    pub(crate) segment: [f32; 4],
    #[serde(skip)]
    pub(crate) segment_height: f32,
}

#[derive(Debug, Copy, Clone, bytemuck::Pod, bytemuck::Zeroable, Serialize, Deserialize)]
#[repr(C)]
pub(crate) struct ScreenSetImageVertex {
    pub(crate) position: [f32; 2],
    pub(crate) tex_coords: [f32; 2],
}

#[derive(Clone, Copy)]
struct ScreenSetVertexConstructor {
    color: [u8; 4],
}

impl ScreenSetVertexConstructor {
    fn make_vertex(&self, pos: lyon::math::Point) -> ScreenSetVertex {
        ScreenSetVertex {
            position: [pos.x, pos.y],
            color: self.color,
            segment: [0.0; 4],
            segment_height: 0.0,
        }
    }
}

impl FillVertexConstructor<ScreenSetVertex> for ScreenSetVertexConstructor {
    fn new_vertex(&mut self, vertex: lyon::tessellation::FillVertex) -> ScreenSetVertex {
        self.make_vertex(vertex.position())
    }
}

impl StrokeVertexConstructor<ScreenSetVertex> for ScreenSetVertexConstructor {
    fn new_vertex(&mut self, vertex: lyon::tessellation::StrokeVertex) -> ScreenSetVertex {
        self.make_vertex(vertex.position())
    }
}

impl ScreenRenderSet {
    pub(crate) fn new_from_label<N, P>(
        position: &P,
        text: &str,
        style: &TextStyle,
        offset: Vector2<f32>,
        hide_on_overlay: bool,
        animation_on: Option<Duration>,
    ) -> Option<Self>
    where
        N: AsPrimitive<f32>,
        P: CartesianPoint3d<Num = N>,
    {
        match TextService::shape(text, style, offset, 1.0) {
            Ok(TextShaping::Tessellation { glyphs, .. }) => {
                let mut vertices = vec![];
                let mut indices = vec![];

                let mut bbox: Option<Rect<f32>> = None;

                for glyph in glyphs {
                    let vertices_start = vertices.len() as u32;

                    for vertex in glyph.vertices {
                        let vertex_bbox =
                            Rect::from_point(&Point2::new(vertex.position[0], vertex.position[1]));

                        bbox = match bbox {
                            Some(bbox) => Some(bbox.merge(vertex_bbox)),
                            None => Some(vertex_bbox),
                        };

                        vertices.push(ScreenSetVertex {
                            position: vertex.position,
                            color: vertex.color.to_u8_array(),
                            segment: [0.0; 4],
                            segment_height: 0.0,
                        });
                    }

                    for index in glyph.indices {
                        indices.push(index + vertices_start);
                    }
                }

                let Some(bbox) = bbox else {
                    return None;
                };

                Some(Self {
                    animation_duration: if animation_on.is_some() {
                        animation_on.unwrap()
                    } else {
                        Duration::from_millis(0)
                    },
                    group: None,
                    segment: None,
                    anchor_point: [position.x().as_(), position.y().as_(), position.z().as_()],
                    bbox,
                    hide_on_overlay,
                    data: ScreenSetData::Vertices(VertexBuffers { vertices, indices }),
                })
            }
            Err(err) => {
                log::error!("Error shaping text label: {err:?}");
                None
            }
            _ => {
                log::error!("Not supported font type");
                None
            }
        }
    }

    pub(crate) fn new_from_marker<N, P>(position: &P, style: &MarkerStyle) -> Option<Self>
    where
        N: AsPrimitive<f32>,
        P: CartesianPoint3d<Num = N>,
    {
        match style {
            MarkerStyle::Image {
                image,
                anchor,
                size,
            } => {
                let size = size.unwrap_or(image.size()).cast::<f32>();
                let anchor_px = *anchor * size;
                let bbox = Rect::new(
                    -anchor_px.dx(),
                    anchor_px.dy(),
                    size.width() - anchor_px.dx(),
                    anchor_px.dy() - size.height(),
                );

                let vertices = [
                    ScreenSetImageVertex {
                        position: [bbox.x_min(), bbox.y_min()],
                        tex_coords: [0.0, 1.0],
                    },
                    ScreenSetImageVertex {
                        position: [bbox.x_min(), bbox.y_max()],
                        tex_coords: [0.0, 0.0],
                    },
                    ScreenSetImageVertex {
                        position: [bbox.x_max(), bbox.y_min()],
                        tex_coords: [1.0, 1.0],
                    },
                    ScreenSetImageVertex {
                        position: [bbox.x_max(), bbox.y_max()],
                        tex_coords: [1.0, 0.0],
                    },
                ];

                Some(Self {
                    animation_duration: Duration::from_millis(0),
                    group: None,
                    segment: None,
                    anchor_point: [position.x().as_(), position.y().as_(), position.z().as_()],
                    bbox,
                    hide_on_overlay: false,
                    data: ScreenSetData::Image {
                        vertices,
                        bitmap: image.clone(),
                    },
                })
            }
        }
    }

    pub(crate) fn new_from_shape<N, P>(
        position: &P,
        shape: &[(f32, f32)],
        scale_px: f32,
        fill_rgba: [u8; 4],
        outline: Option<(f32, [u8; 4])>,
        offset: Vector2<f32>,
        hide_on_overlay: bool,
    ) -> Option<Self>
    where
        N: AsPrimitive<f32>,
        P: CartesianPoint3d<Num = N>,
    {
        if shape.len() < 3 || scale_px <= 0.0 {
            return None;
        }

        let ox = offset.dx();
        let oy = offset.dy();

        let mut path_builder = BuilderWithAttributes::new(0);

        let (x0, y0) = shape[0];
        let _ = path_builder.begin(point(ox + x0 * scale_px, oy + y0 * scale_px), &[]);

        for &(x, y) in &shape[1..] {
            let _ = path_builder.line_to(point(ox + x * scale_px, oy + y * scale_px), &[]);
        }

        path_builder.end(true);
        let path = path_builder.build();

        let mut tessellation: VertexBuffers<ScreenSetVertex, u32> = VertexBuffers::new();

        if let Some((outline_width_px, outline_rgba)) = outline {
            let vertex_constructor = ScreenSetVertexConstructor {
                color: outline_rgba,
            };
            let opts = StrokeOptions::DEFAULT.with_line_width(outline_width_px);
            if let Err(err) = StrokeTessellator::new().tessellate(
                &path,
                &opts,
                &mut BuffersBuilder::new(&mut tessellation, vertex_constructor),
            ) {
                log::warn!("Screen shape stroke tessellation failed: {err:?}");
                return None;
            }
        }

        let vertex_constructor = ScreenSetVertexConstructor { color: fill_rgba };
        if let Err(err) = FillTessellator::new().tessellate(
            &path,
            &FillOptions::DEFAULT,
            &mut BuffersBuilder::new(&mut tessellation, vertex_constructor),
        ) {
            log::warn!("Screen shape fill tessellation failed: {err:?}");
            return None;
        }

        let mut bbox: Option<Rect<f32>> = None;
        for v in &tessellation.vertices {
            let r = Rect::from_point(&Point2::new(v.position[0], v.position[1]));
            bbox = Some(match bbox {
                Some(b) => b.merge(r),
                None => r,
            });
        }

        Some(Self {
            animation_duration: Duration::from_millis(0),
            group: None,
            segment: None,
            anchor_point: [position.x().as_(), position.y().as_(), position.z().as_()],
            bbox: bbox.unwrap_or_default(),
            hide_on_overlay,
            data: ScreenSetData::Vertices(tessellation),
        })
    }

    pub(crate) fn new_from_circle<N, P>(
        position: &P,
        radius_px: f32,
        fill_rgba: [u8; 4],
        outline: Option<(f32, [u8; 4])>,
        offset: Vector2<f32>,
        hide_on_overlay: bool,
    ) -> Option<Self>
    where
        N: AsPrimitive<f32>,
        P: CartesianPoint3d<Num = N>,
    {
        if radius_px <= 0.0 {
            return None;
        }

        let ox = offset.dx();
        let oy = offset.dy();

        let mut path_builder = BuilderWithAttributes::new(0);

        let segments: usize = 32;
        let step = std::f32::consts::TAU / segments as f32;

        let x0 = ox + radius_px;
        let y0 = oy;
        let _ = path_builder.begin(point(x0, y0), &[]);

        for i in 1..segments {
            let a = i as f32 * step;
            let (s, c) = a.sin_cos();
            let x = ox + c * radius_px;
            let y = oy + s * radius_px;
            let _ = path_builder.line_to(point(x, y), &[]);
        }

        path_builder.end(true);
        let path = path_builder.build();

        let mut tessellation: VertexBuffers<ScreenSetVertex, u32> = VertexBuffers::new();

        if let Some((outline_width_px, outline_rgba)) = outline {
            let vertex_constructor = ScreenSetVertexConstructor {
                color: outline_rgba,
            };
            let opts = StrokeOptions::DEFAULT.with_line_width(outline_width_px);
            if let Err(err) = StrokeTessellator::new().tessellate(
                &path,
                &opts,
                &mut BuffersBuilder::new(&mut tessellation, vertex_constructor),
            ) {
                log::warn!("Screen circle stroke tessellation failed: {err:?}");
                return None;
            }
        }

        let vertex_constructor = ScreenSetVertexConstructor { color: fill_rgba };
        if let Err(err) = FillTessellator::new().tessellate(
            &path,
            &FillOptions::DEFAULT,
            &mut BuffersBuilder::new(&mut tessellation, vertex_constructor),
        ) {
            log::warn!("Screen circle fill tessellation failed: {err:?}");
            return None;
        }

        let mut bbox: Option<Rect<f32>> = None;
        for v in &tessellation.vertices {
            let r = Rect::from_point(&Point2::new(v.position[0], v.position[1]));
            bbox = Some(match bbox {
                Some(b) => b.merge(r),
                None => r,
            });
        }

        Some(Self {
            animation_duration: Duration::from_millis(0),
            group: None,
            segment: None,
            anchor_point: [position.x().as_(), position.y().as_(), position.z().as_()],
            bbox: bbox.unwrap_or_default(),
            hide_on_overlay,
            data: ScreenSetData::Vertices(tessellation),
        })
    }
}
