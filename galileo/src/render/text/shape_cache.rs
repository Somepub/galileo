use std::mem::size_of;
use std::sync::Arc;

use ahash::HashMap;
use galileo_types::cartesian::Vector2;

use crate::render::text::{GlyphVertex, TextShaping, TextStyle};

const GENERATION_SIZE_LIMIT: usize = 8_000_000;
const ENTRY_OVERHEAD: usize = 256;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(super) struct ShapeKey {
    text: String,
    font_family: Vec<String>,
    numbers: [u32; 5],
    colors: [[u8; 4]; 2],
    weight: u16,
    variants: [u8; 3],
}

impl ShapeKey {
    pub(super) fn new(
        text: &str,
        style: &TextStyle,
        offset: Vector2<f32>,
        dpi_scale_factor: f32,
    ) -> Self {
        let TextStyle {
            font_family,
            font_size,
            font_color,
            horizontal_alignment,
            vertical_alignment,
            weight,
            style,
            outline_width,
            outline_color,
        } = style;

        Self {
            text: text.to_owned(),
            font_family: font_family.clone(),
            numbers: [
                *font_size,
                *outline_width,
                offset.dx(),
                offset.dy(),
                dpi_scale_factor,
            ]
            .map(f32::to_bits),
            colors: [font_color.to_u8_array(), outline_color.to_u8_array()],
            weight: weight.0,
            variants: [
                *horizontal_alignment as u8,
                *vertical_alignment as u8,
                *style as u8,
            ],
        }
    }
}

#[derive(Default)]
struct Generation {
    entries: HashMap<ShapeKey, Arc<TextShaping>>,
    size: usize,
}

pub(super) struct ShapeCache {
    current: Generation,
    previous: Generation,
    size_limit: usize,
    fonts_version: u64,
}

impl Default for ShapeCache {
    fn default() -> Self {
        Self::with_size_limit(GENERATION_SIZE_LIMIT)
    }
}

impl ShapeCache {
    fn with_size_limit(size_limit: usize) -> Self {
        Self {
            current: Generation::default(),
            previous: Generation::default(),
            size_limit,
            fonts_version: 0,
        }
    }

    pub(super) fn fonts_version(&self) -> u64 {
        self.fonts_version
    }

    pub(super) fn fonts_changed(&mut self) {
        self.current = Generation::default();
        self.previous = Generation::default();
        self.fonts_version += 1;
    }

    pub(super) fn get(&mut self, key: &ShapeKey) -> Option<Arc<TextShaping>> {
        if let Some(shaping) = self.current.entries.get(key) {
            return Some(Arc::clone(shaping));
        }

        let shaping = self.previous.entries.get(key).cloned()?;
        self.insert(key.clone(), Arc::clone(&shaping), self.fonts_version);
        Some(shaping)
    }

    pub(super) fn insert(&mut self, key: ShapeKey, shaping: Arc<TextShaping>, fonts_version: u64) {
        if fonts_version != self.fonts_version {
            return;
        }

        let size = approx_size(&shaping);
        if size > self.size_limit {
            return;
        }
        if self.current.size + size > self.size_limit {
            self.previous = std::mem::take(&mut self.current);
        }
        if self.current.entries.insert(key, shaping).is_none() {
            self.current.size += size;
        }
    }
}

fn approx_size(shaping: &TextShaping) -> usize {
    let glyphs = match shaping {
        TextShaping::Tessellation { glyphs } => glyphs.as_slice(),
        TextShaping::Raster => &[],
    };
    ENTRY_OVERHEAD
        + glyphs
            .iter()
            .map(|glyph| {
                glyph.vertices.len() * size_of::<GlyphVertex>()
                    + glyph.indices.len() * size_of::<u32>()
            })
            .sum::<usize>()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Color;
    use crate::render::text::{
        FontStyle, FontWeight, HorizontalAlignment, TessellatedGlyph, VerticalAlignment,
    };

    fn style() -> TextStyle {
        TextStyle {
            font_family: vec!["Noto Sans".into()],
            font_size: 12.0,
            font_color: Color::BLACK,
            horizontal_alignment: HorizontalAlignment::Center,
            vertical_alignment: VerticalAlignment::Middle,
            weight: FontWeight::NORMAL,
            style: FontStyle::Normal,
            outline_width: 0.0,
            outline_color: Color::TRANSPARENT,
        }
    }

    fn key(text: &str) -> ShapeKey {
        ShapeKey::new(text, &style(), Vector2::new(0.0, 0.0), 1.0)
    }

    fn shaping(indices: usize) -> Arc<TextShaping> {
        Arc::new(TextShaping::Tessellation {
            glyphs: vec![TessellatedGlyph {
                vertices: vec![],
                indices: vec![0; indices],
            }],
        })
    }

    #[test]
    fn everything_that_changes_the_shape_is_part_of_the_key() {
        let base = key("A");
        let changes: [fn(&mut TextStyle); 9] = [
            |style| style.font_family = vec!["Other".into()],
            |style| style.font_size = 13.0,
            |style| style.font_color = Color::RED,
            |style| style.horizontal_alignment = HorizontalAlignment::Left,
            |style| style.vertical_alignment = VerticalAlignment::Top,
            |style| style.weight = FontWeight::BOLD,
            |style| style.style = FontStyle::Italic,
            |style| style.outline_width = 1.0,
            |style| style.outline_color = Color::WHITE,
        ];
        for change in changes {
            let mut changed = style();
            change(&mut changed);
            let changed = ShapeKey::new("A", &changed, Vector2::new(0.0, 0.0), 1.0);
            assert_ne!(base, changed);
        }

        let origin = Vector2::new(0.0, 0.0);
        assert_ne!(base, key("B"));
        assert_ne!(
            base,
            ShapeKey::new("A", &style(), Vector2::new(1.0, 0.0), 1.0)
        );
        assert_ne!(
            base,
            ShapeKey::new("A", &style(), Vector2::new(0.0, 1.0), 1.0)
        );
        assert_ne!(base, ShapeKey::new("A", &style(), origin, 2.0));
        assert_eq!(base, ShapeKey::new("A", &style(), origin, 1.0));
    }

    #[test]
    fn new_fonts_drop_every_shape_including_ones_still_being_made() {
        let mut cache = ShapeCache::default();
        cache.insert(key("A"), shaping(1), 0);
        assert!(cache.get(&key("A")).is_some());

        let started_with = cache.fonts_version();
        cache.fonts_changed();
        assert!(cache.get(&key("A")).is_none());

        cache.insert(key("B"), shaping(1), started_with);
        assert!(cache.get(&key("B")).is_none());
        cache.insert(key("B"), shaping(1), cache.fonts_version());
        assert!(cache.get(&key("B")).is_some());
    }

    #[test]
    fn memory_stays_bounded_and_labels_in_use_are_kept() {
        let entry = approx_size(&shaping(100));
        let mut cache = ShapeCache::with_size_limit(entry * 10);
        cache.insert(key("in use"), shaping(100), 0);
        for index in 0..200 {
            cache.insert(key(&index.to_string()), shaping(100), 0);
            assert!(cache.get(&key("in use")).is_some());
            assert!(cache.current.size <= entry * 10);
            assert!(cache.previous.size <= entry * 10);
        }
        assert!(cache.get(&key("0")).is_none());

        cache.insert(key("huge"), shaping(100_000), 0);
        assert!(cache.get(&key("huge")).is_none());
    }
}
