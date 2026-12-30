//! The styles by name. All of them are one program: the same products, titles and page; a row here says what differs.
use rustwx_render::relief::look::{Rgb, hex};

/// Solid bars behind the title and the scale, with the colours written on them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bars { pub fill: Rgb, pub ink: Rgb, pub grey: Rgb, pub accent: Rgb }
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Manner {
    pub name: &'static str,
    /// Always dark or always light ground; `None` leaves it to the product.
    pub dark: Option<bool>,
    /// The model's own cells, for every field.
    pub cells: bool,
    /// Letters, lines and page, against the plain size.
    pub size: f32,
    /// How strongly the hills are lit, and how much of that light falls through the weather.
    pub hill: f32,
    pub light: f32,
    /// One colour of land and one of water instead of heights and depths.
    pub flat: Option<(Rgb, Rgb)>,
    pub bars: Option<Bars>,
    /// Colours held between the ticks of the scale.
    pub bands: bool,
    /// Plain words under the scale.
    pub words: bool,
    /// The page when no width and height are given.
    pub page: (usize, usize),
}
const PLAIN: Manner = Manner { name: "atlas", dark: None, cells: false, size: 1.0, hill: 1.0, light: 1.0, flat: None, bars: None, bands: false, words: false, page: (1600, 1200) };
pub const NAMES: [&str; 7] = ["next", "atlas", "relief", "radar-screen", "tv", "phone", "cells"];
impl Default for Manner { fn default() -> Self { PLAIN } }
pub fn manner(name: &str) -> Option<Manner> {
    Some(match name {
        "next" => Manner { name: "next", dark: Some(false), ..PLAIN },
        "atlas" => PLAIN,
        "relief" => Manner { name: "relief", dark: Some(false), hill: 1.35, light: 2.4, ..PLAIN },
        "radar-screen" => Manner { name: "radar-screen", dark: Some(true), cells: true, ..PLAIN },
        "tv" => Manner {
            name: "tv", dark: Some(false), size: 1.22, hill: 0.0, light: 0.0, flat: Some((hex("#b9bdb4"), hex("#6f8aa6"))), bands: true, page: (1920, 1080),
            bars: Some(Bars { fill: hex("#123a78"), ink: hex("#ffffff"), grey: hex("#d3e0f2"), accent: hex("#ffd84d") }), ..PLAIN
        },
        "phone" => Manner { name: "phone", dark: Some(false), size: 1.3, hill: 0.6, light: 0.5, words: true, page: (1080, 1350), ..PLAIN },
        "cells" => Manner { name: "cells", cells: true, ..PLAIN },
        _ => return None,
    })
}
#[cfg(test)]
mod tests {
    #[test]
    fn every_name_has_its_own_style() { for n in super::NAMES { assert_eq!(super::manner(n).unwrap().name, n) } assert!(super::manner("matplotlib").is_none()) }
}
