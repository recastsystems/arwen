//! Strokes kept as the pixels they touch: drawn once into a list, then laid over every map that shows them.
//!
//! A stroke costs a distance and a square root for every pixel near every one of its segments, and the base map of a
//! domain has tens of thousands of segments. What it leaves is a short list: this pixel, this colour, this much of it.
//! Laying the list over a map does the same blends in the same order at every pixel, so the map is the same to the bit.

use crate::color::Rgba;
use crate::draw;
use image::RgbaImage;

/// What a stroke is drawn on: a picture, or the list of what it would do to one.
pub(crate) trait Canvas {
    fn width(&self) -> u32;
    fn height(&self) -> u32;
    fn blend(&mut self, x: i32, y: i32, color: Rgba);
}

impl Canvas for RgbaImage {
    fn width(&self) -> u32 {
        RgbaImage::width(self)
    }
    fn height(&self) -> u32 {
        RgbaImage::height(self)
    }
    fn blend(&mut self, x: i32, y: i32, color: Rgba) {
        draw::blend_pixel(self, x, y, color);
    }
}

#[derive(Clone, Copy)]
struct Touch {
    /// The pixel's place in the picture, row by row.
    at: u32,
    color: [u8; 4],
}

/// Collects touches in drawing order.
pub(crate) struct InkRecorder {
    width: u32,
    height: u32,
    touches: Vec<Touch>,
}

impl InkRecorder {
    pub(crate) fn new(width: u32, height: u32) -> Self {
        Self { width, height, touches: Vec::new() }
    }

    pub(crate) fn finish(self) -> Ink {
        let Self { width, height, mut touches } = self;
        // By place, the order at each pixel kept: the pixels are visited along the rows of the picture.
        touches.sort_by_key(|touch| touch.at);
        // What an opaque touch covers is never seen.
        let mut kept: Vec<Touch> = Vec::with_capacity(touches.len());
        for touch in touches {
            if touch.color[3] == 255 {
                while kept.last().is_some_and(|below| below.at == touch.at) {
                    kept.pop();
                }
            }
            kept.push(touch);
        }
        kept.shrink_to_fit();
        Ink { width, height, touches: kept }
    }
}

impl Canvas for InkRecorder {
    fn width(&self) -> u32 {
        self.width
    }
    fn height(&self) -> u32 {
        self.height
    }
    fn blend(&mut self, x: i32, y: i32, color: Rgba) {
        if x < 0 || y < 0 || x as u32 >= self.width || y as u32 >= self.height || color.a == 0 {
            return;
        }
        self.touches.push(Touch { at: y as u32 * self.width + x as u32, color: [color.r, color.g, color.b, color.a] });
    }
}

/// Strokes ready to be laid over a picture of the size they were drawn for.
pub(crate) struct Ink {
    width: u32,
    height: u32,
    touches: Vec<Touch>,
}

impl Ink {
    pub(crate) fn lay_on(&self, img: &mut RgbaImage) {
        assert_eq!((img.width(), img.height()), (self.width, self.height), "strokes of another canvas");
        let pixels: &mut [u8] = img.as_mut();
        for touch in &self.touches {
            let at = touch.at as usize * 4;
            let pixel: &mut [u8; 4] = (&mut pixels[at..at + 4]).try_into().expect("four bytes");
            draw::blend_rgba(pixel, touch.color);
        }
    }

    #[cfg(test)]
    pub(crate) fn bytes(&self) -> usize {
        self.touches.len() * size_of::<Touch>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recorded_strokes_leave_the_picture_a_direct_draw_leaves() {
        let mut direct = RgbaImage::from_fn(97, 61, |x, y| image::Rgba([(x * 2) as u8, (y * 4) as u8, 77, 255]));
        let mut replayed = direct.clone();
        let mut recorder = InkRecorder::new(97, 61);
        let lines = [
            ((3.2, 4.1), (90.7, 50.3), Rgba::with_alpha(20, 30, 40, 90), 1),
            ((90.7, 50.3), (12.0, 58.0), Rgba::with_alpha(200, 30, 40, 210), 3),
            ((-20.0, 30.0), (200.0, 31.5), Rgba::new(1, 2, 3), 2),
            ((50.0, 5.0), (50.0, 5.0), Rgba::with_alpha(9, 200, 9, 160), 4),
            ((40.0, -9.0), (41.0, 80.0), Rgba::with_alpha(250, 250, 250, 120), 2),
        ];
        for (a, b, color, width) in lines {
            draw::draw_line_aa_width_in(&mut direct, a, b, color, width, (2, 2, 90, 57));
            draw::draw_line_aa_width_in(&mut recorder, a, b, color, width, (2, 2, 90, 57));
        }
        let ink = recorder.finish();
        assert!(ink.bytes() > 0);
        ink.lay_on(&mut replayed);
        assert!(direct == replayed);
    }
}
