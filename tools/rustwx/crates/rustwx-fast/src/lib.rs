//! A drawing engine for weather maps that every map style can sit on.
//!
//! The order of a map: a [`view::View`] says where each pixel lies on the earth; [`basemap::Pack`] gives land, water
//! and border lines for that view as coverage masks; [`field::Grid`] gives the value under each pixel; a
//! [`palette::Palette`] turns the range of values a pixel spans into one colour; [`text::Face`] sets type; and
//! [`png::encode`] writes the file. Each stage works on bands of rows on all cores.
//!
//! Rules the fills keep:
//! * a cell's own value is reached exactly at its centre, and nothing drawn between cells leaves the range of the
//!   cells around it (monotone interpolation; no overshoot, no smoothing pass);
//! * in cell mode every pixel has the value of the cell it lies in, and only pixels cut by a cell's edge are mixed;
//! * colour edges are smoothed by averaging the PALETTE over the values inside the pixel, never by blurring values.
pub mod basemap;
pub mod canvas;
pub mod field;
pub mod map;
pub mod pack;
pub mod palette;
pub mod png;
pub mod raster;
pub mod text;
pub mod view;

pub use canvas::{Canvas, Rgb, Rgba};
pub use field::{Grid, Mode};
pub use map::{Contours, Map, Row, Style, Vectors};
pub use palette::Palette;
pub use raster::{Mask, Seg};
pub use view::{Projection, View};
