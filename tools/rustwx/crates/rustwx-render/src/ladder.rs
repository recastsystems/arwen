//! A product's colour bar chosen by the user: a fixed value range, a colour
//! ladder, or both.
//!
//! THE BREAKAGE THIS PREVENTS: a map could not be drawn to match a reference
//! figure.  Reflectivity always came out on the renderer's own 10-85 dBZ bar,
//! and no file could hand it the figure's 5-75 dBZ ladder, so two maps of the
//! same storm could not be put side by side on one scale.
//!
//! Both are rows of the theme (`colormaps.ranges`, `colormaps.ladders`), so
//! they reach every product through the one door a theme's colours already
//! take (`RenderTheme::product_scale_override`).  `rw_wrfbatch --range` and
//! `--ladder` write the same rows from the command line.
//!
//! ## A range
//!
//! `LOW:HIGH` or `LOW:HIGH:STEP` (in a theme: `[LOW, HIGH]` or
//! `[LOW, HIGH, STEP]`).  On the command line it is in the units its map shows;
//! in a theme, in the theme's units (`colormaps.units`).  The bar runs from
//! LOW to HIGH.  Each value keeps the colour the product's own bar gives it;
//! a value the product's own bar did not reach takes that bar's end colour.
//! With a STEP, a band edge sits every STEP; without one, the bar keeps as
//! many bands as the product's own.  To recolour as well, name a ladder.
//!
//! Where the product's own bar follows the field drawn, its colours are taken
//! from what is the same on every map instead ([`RangeColours`]), so one range
//! gives one value one colour on every map.
//!
//! ## A ladder file
//!
//! Plain text, one row per line, `#` starts a comment:
//!
//! ```text
//! # value  colour      (the colour fills from this value up to the next row)
//! 5    #04e9e7
//! 10   #019ff4
//! ...
//! 70   #9854c6
//! 75                    (the last row gives only the top of the bar)
//! ```
//!
//! Values rise strictly.  Colours are `#rrggbb` or `#rrggbbaa`.  Commas,
//! tabs and spaces all separate.  A ladder given with a range is spread over
//! the range instead of its own values.
//!
//! Values below the bottom of the bar are left clear when the product's own
//! bar leaves low values clear (reflectivity does); otherwise they take the
//! product's own below-the-bar rule.
//!
//! The built-in ladders are tables in `ladders/` beside this crate, compiled
//! in: adding one is adding a file and a row in [`BUILTIN_LADDERS`].

use std::path::Path;

use crate::map_units::{MapUnits, StepUnits, steps_on_map};
use crate::request::{Color, DiscreteColorScale, ExtendMode};

/// What a range takes its colours from: the part of a product's bar that is the same on every map.
///
/// THE BREAKAGE THIS PREVENTS: `--range var:WSPD@50m=0:70:5` drew a bar from 0 to 70 on two maps, but each value's
/// colour was read off the bar the map would have had without a range, and that bar ended at the largest value of its
/// own field. Yellow began at 44 m/s on one map and at 54 on the other, under two bars with the same numbers.
#[derive(Debug, Clone, PartialEq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RangeColours {
    /// The bar is the same on every map: each value keeps the colour it gives.
    #[default]
    OfTheBar,
    /// The bar is a row of colours laid from the field's lowest value to its highest: the row is laid over the range.
    Ramp,
    /// The bar is a row of colours laid evenly about zero, as far as the field reaches: it is laid as far as the end of
    /// the range that is further from zero, so zero stays in the middle colour.
    RampAboutZero,
    /// The bar is a piece of this one, cut to the field drawn: each value keeps the colour it has here.
    CutFrom(DiscreteColorScale),
}

impl RangeColours {
    /// Whether the bar is the same on every map.
    pub fn is_of_the_bar(&self) -> bool {
        *self == Self::OfTheBar
    }

    /// The bands of a range given without a step: as many as the product's own bar has, or, where that number follows
    /// the field, bands as wide as those of the bar it is cut from.
    fn bands(&self, scale: &DiscreteColorScale, low: f64, high: f64) -> usize {
        match self {
            Self::CutFrom(bar) if bar.levels.len() > 1 && bar.levels[1] > bar.levels[0] => {
                (((high - low) / (bar.levels[1] - bar.levels[0])).round() as usize).clamp(10, 200)
            }
            _ => scale.colors.len().max(1),
        }
    }

    /// One colour for each band of `levels`.
    fn on(&self, scale: &DiscreteColorScale, levels: &[f64]) -> Vec<Color> {
        let of_each_band = |colour: &dyn Fn(f64) -> Color| -> Vec<Color> {
            levels.windows(2).map(|edges| colour(0.5 * (edges[0] + edges[1]))).collect()
        };
        match self {
            Self::OfTheBar => of_each_band(&|value| colour_at(scale, value)),
            Self::Ramp => spread(&scale.colors, levels.len() - 1),
            Self::RampAboutZero => {
                let reach = levels[0].abs().max(levels[levels.len() - 1].abs());
                let bands = scale.colors.len().max(1);
                let even = DiscreteColorScale {
                    levels: (0..=bands).map(|edge| reach * (2.0 * edge as f64 / bands as f64 - 1.0)).collect(),
                    ..scale.clone()
                };
                of_each_band(&|value| colour_at(&even, value))
            }
            Self::CutFrom(bar) => of_each_band(&|value| mixed_colour_at(bar, value)),
        }
    }
}

/// The named built-in ladders: `(name, table text)`.
pub const BUILTIN_LADDERS: &[(&str, &str)] = &[
    ("nws-reflectivity", include_str!("../ladders/nws-reflectivity.txt")),
    ("velocity", include_str!("../ladders/velocity.txt")),
    ("gray-reflectivity", include_str!("../ladders/gray-reflectivity.txt")),
];

/// The built-in ladder names, for help text and refusals.
pub fn builtin_ladder_names() -> Vec<&'static str> {
    BUILTIN_LADDERS.iter().map(|(name, _)| *name).collect()
}

/// A colour ladder: `levels.len() == colors.len() + 1`, levels rising.
#[derive(Debug, Clone, PartialEq)]
pub struct ColorLadder {
    /// What the user named: a built-in name or the file path.
    pub name: String,
    pub levels: Vec<f64>,
    pub colors: Vec<Color>,
}

/// A fixed value range for a product's bar.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ValueRange {
    pub low: f64,
    pub high: f64,
    pub step: Option<f64>,
}

/// The most bands a range or ladder may ask for.
const MAX_BANDS: usize = 4096;

fn parse_hex_color(text: &str) -> Result<Color, String> {
    let hex = text.trim().trim_start_matches('#');
    let byte = |index: usize| {
        u8::from_str_radix(hex.get(index..index + 2).unwrap_or("zz"), 16)
            .map_err(|_| format!("{text:?} is not a #rrggbb or #rrggbbaa colour"))
    };
    match hex.len() {
        6 => Ok(Color::rgba(byte(0)?, byte(2)?, byte(4)?, 255)),
        8 => Ok(Color::rgba(byte(0)?, byte(2)?, byte(4)?, byte(6)?)),
        _ => Err(format!("{text:?} is not a #rrggbb or #rrggbbaa colour")),
    }
}

impl ColorLadder {
    /// Read a ladder table (see the module documentation).  `name` is used in
    /// messages and kept on the ladder.
    pub fn parse(name: &str, text: &str) -> Result<Self, String> {
        let mut levels = Vec::new();
        let mut colors = Vec::new();
        let mut top_seen = false;
        // A colour is '#' and hex digits; any other word starting with '#'
        // starts a comment.
        let is_colour = |field: &str| {
            field.len() > 1 && field.starts_with('#') && field[1..].chars().all(|c| c.is_ascii_hexdigit())
        };
        for (number, raw) in text.lines().enumerate() {
            let mut fields: Vec<&str> = raw
                .split(|c: char| c == ',' || c.is_whitespace())
                .filter(|field| !field.is_empty())
                .collect();
            if let Some(comment) = fields.iter().skip(1).position(|f| f.starts_with('#') && !is_colour(f)) {
                fields.truncate(comment + 1);
            }
            let Some(first) = fields.first() else { continue };
            if first.starts_with('#') {
                continue;
            }
            let row = number + 1;
            if top_seen {
                return Err(format!(
                    "ladder {name}: line {row}: a row follows the top row (the row with no colour)"
                ));
            }
            let value: f64 = first
                .parse()
                .ok()
                .filter(|value: &f64| value.is_finite())
                .ok_or_else(|| format!("ladder {name}: line {row}: {raw:?} does not start with a number"))?;
            if levels.last().is_some_and(|last| value <= *last) {
                return Err(format!("ladder {name}: line {row}: values must rise strictly"));
            }
            levels.push(value);
            if fields.len() > 2 {
                return Err(format!("ladder {name}: line {row}: expected a value and a colour, got {raw:?}"));
            }
            match fields.get(1) {
                Some(colour) if is_colour(colour) => {
                    colors.push(parse_hex_color(colour).map_err(|err| format!("ladder {name}: line {row}: {err}"))?);
                }
                Some(other) => {
                    return Err(format!("ladder {name}: line {row}: {other:?} is not a #rrggbb colour"));
                }
                None => top_seen = true,
            }
        }
        if !top_seen {
            return Err(format!(
                "ladder {name}: the last row must give only the top value of the bar (no colour)"
            ));
        }
        if colors.is_empty() {
            return Err(format!("ladder {name}: needs at least one coloured row and the top row"));
        }
        if colors.len() > MAX_BANDS {
            return Err(format!("ladder {name}: more than {MAX_BANDS} bands"));
        }
        Ok(Self { name: name.to_string(), levels, colors })
    }

    /// A built-in ladder by name.
    pub fn builtin(name: &str) -> Option<Self> {
        BUILTIN_LADDERS
            .iter()
            .find(|(builtin, _)| *builtin == name.trim())
            .map(|(builtin, text)| {
                Self::parse(builtin, text).expect("a built-in ladder table parses (tested)")
            })
    }

    /// A built-in name, or a ladder file (a relative path is taken from
    /// `base` when given, else from the working directory).
    pub fn resolve(spec: &str, base: Option<&Path>) -> Result<Self, String> {
        let spec = spec.trim();
        if let Some(ladder) = Self::builtin(spec) {
            return Ok(ladder);
        }
        let path = Path::new(spec);
        let path = match (path.is_absolute(), base) {
            (false, Some(base)) => base.join(path),
            _ => path.to_path_buf(),
        };
        if !path.is_file() {
            return Err(format!(
                "ladder {spec:?} is not a built-in ({}) and not a readable file",
                builtin_ladder_names().join(", ")
            ));
        }
        let text = std::fs::read_to_string(&path)
            .map_err(|err| format!("ladder {}: {err}", path.display()))?;
        Self::parse(spec, &text)
    }
}

impl ValueRange {
    /// `LOW:HIGH` or `LOW:HIGH:STEP`.
    pub fn parse(text: &str) -> Result<Self, String> {
        let values: Result<Vec<f64>, _> = text.split(':').map(|part| part.trim().parse::<f64>()).collect();
        let values = values.map_err(|_| format!("range {text:?} is not LOW:HIGH or LOW:HIGH:STEP"))?;
        Self::from_values(&values).map_err(|err| format!("range {text:?}: {err}"))
    }

    /// `[low, high]` or `[low, high, step]`.
    pub fn from_values(values: &[f64]) -> Result<Self, String> {
        let (low, high, step) = match values {
            [low, high] => (*low, *high, None),
            [low, high, step] => (*low, *high, Some(*step)),
            _ => return Err("give LOW and HIGH, and optionally a STEP".into()),
        };
        if !(low.is_finite() && high.is_finite() && low < high) {
            return Err("LOW must be below HIGH, both finite".into());
        }
        if let Some(step) = step {
            if !(step.is_finite() && step > 0.0) {
                return Err("STEP must be a positive number".into());
            }
            if (high - low) / step > MAX_BANDS as f64 {
                return Err(format!("more than {MAX_BANDS} bands"));
            }
        }
        Ok(Self { low, high, step })
    }

    /// The band edges: every STEP from LOW (HIGH always the last edge), or
    /// `bands` equal bands.
    pub fn levels(&self, bands: usize) -> Vec<f64> {
        match self.step {
            Some(step) => {
                let mut levels = Vec::new();
                let mut index = 0usize;
                loop {
                    let value = self.low + step * index as f64;
                    // A float step that lands within a millionth of a band of
                    // HIGH is HIGH: 0.1 steps must not add a sliver band.
                    if value >= self.high - step * 1.0e-6 {
                        break;
                    }
                    levels.push(value);
                    index += 1;
                }
                levels.push(self.high);
                levels
            }
            None => {
                let bands = bands.clamp(1, MAX_BANDS);
                (0..=bands)
                    .map(|index| self.low + (self.high - self.low) * index as f64 / bands as f64)
                    .collect()
            }
        }
    }
}

/// The colour `scale` gives `value`: the band holding it, or the end colour
/// past either end.
fn colour_at(scale: &DiscreteColorScale, value: f64) -> Color {
    let last = scale.colors.len().saturating_sub(1);
    let band = scale
        .levels
        .windows(2)
        .position(|edges| value < edges[1])
        .unwrap_or(last)
        .min(last);
    scale.colors.get(band).copied().unwrap_or(Color::BLACK)
}

/// The colour `scale` gives `value`, mixed between the two bands whose middles are on either side of it, as a bar cut
/// from `scale` in finer bands has it; past the first and last middle, the end colour.
fn mixed_colour_at(scale: &DiscreteColorScale, value: f64) -> Color {
    let bands = scale.levels.len().saturating_sub(1).min(scale.colors.len());
    let middle = |band: usize| 0.5 * (scale.levels[band] + scale.levels[band + 1]);
    let Some(above) = (0..bands).find(|band| middle(*band) >= value) else {
        return colour_at(scale, value);
    };
    if above == 0 {
        return scale.colors[0];
    }
    let part = (value - middle(above - 1)) / (middle(above) - middle(above - 1));
    let (a, b) = (scale.colors[above - 1], scale.colors[above]);
    let mix = |x: u8, y: u8| (f64::from(x) + (f64::from(y) - f64::from(x)) * part).round() as u8;
    Color::rgba(mix(a.r, b.r), mix(a.g, b.g), mix(a.b, b.b), mix(a.a, b.a))
}

/// Colours spread through a ladder's colours as anchors.
fn spread(colors: &[Color], bands: usize) -> Vec<Color> {
    let anchors: Vec<crate::color::Rgba> = colors.iter().map(|c| (*c).into()).collect();
    crate::theme::resample(&anchors, bands)
}

/// `scale` with a user range and/or ladder applied (see the module
/// documentation).  Neither given returns `scale` unchanged.
///
/// `scale` is in the units of `map`; each row says what units it is written in. `colours`: what a range takes its
/// colours from.
pub fn apply_override(
    scale: &DiscreteColorScale,
    colours: &RangeColours,
    range: Option<(&ValueRange, StepUnits)>,
    ladder: Option<(&ColorLadder, StepUnits)>,
    map: Option<MapUnits>,
) -> DiscreteColorScale {
    let mut out = scale.clone();
    match (range, ladder) {
        (None, None) => return out,
        (None, Some((ladder, written))) => {
            out.levels = steps_on_map(ladder.levels.clone(), written, map);
            out.colors = ladder.colors.clone();
        }
        (Some((range, written)), Some((ladder, _))) => {
            let levels = steps_on_map(range.levels(ladder.colors.len()), written, map);
            out.colors = spread(&ladder.colors, levels.len() - 1);
            out.levels = levels;
        }
        (Some((range, written)), None) => {
            let ends = steps_on_map(vec![range.low, range.high], written, map);
            let levels = steps_on_map(range.levels(colours.bands(scale, ends[0], ends[1])), written, map);
            out.colors = colours.on(scale, &levels);
            out.levels = levels;
            // A bar laid over its own field has nothing past its ends; laid over a range it has.
            if matches!(colours, RangeColours::Ramp | RangeColours::RampAboutZero) {
                out.extend = ExtendMode::Both;
            }
        }
    }
    // A bar that left low values clear still does, from its new bottom. A floor below every number only keeps cells
    // without a value blank (open water).
    if out.mask_below.is_some_and(|floor| floor > -f64::from(f32::MAX)) {
        out.mask_below = out.levels.first().copied();
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::request::ExtendMode;

    fn scale() -> DiscreteColorScale {
        DiscreteColorScale {
            levels: vec![10.0, 20.0, 30.0, 40.0],
            colors: vec![Color::rgba(1, 0, 0, 255), Color::rgba(2, 0, 0, 255), Color::rgba(3, 0, 0, 255)],
            extend: ExtendMode::Max,
            mask_below: Some(10.0),
        }
    }

    #[test]
    fn every_built_in_ladder_parses_and_the_nws_one_runs_5_to_75() {
        for name in builtin_ladder_names() {
            let ladder = ColorLadder::builtin(name).expect(name);
            assert_eq!(ladder.levels.len(), ladder.colors.len() + 1, "{name}");
        }
        let nws = ColorLadder::builtin("nws-reflectivity").unwrap();
        assert_eq!(nws.levels.first(), Some(&5.0));
        assert_eq!(nws.levels.last(), Some(&75.0));
        assert_eq!(nws.colors.len(), 14);
    }

    #[test]
    fn a_ladder_file_reads_commas_tabs_comments_and_a_top_row() {
        let ladder = ColorLadder::parse("probe", "# my ladder\n0,#000000\n10\t#ffffff  # white\n20\n").unwrap();
        assert_eq!(ladder.levels, vec![0.0, 10.0, 20.0]);
        assert_eq!(ladder.colors, vec![Color::rgba(0, 0, 0, 255), Color::rgba(255, 255, 255, 255)]);
    }

    #[test]
    fn a_bad_ladder_is_refused_with_its_line() {
        for (text, want) in [
            ("0 #000000\n10 #ffffff\n", "last row"),
            ("0 #000000\n0 #ffffff\n5\n", "rise strictly"),
            ("0 #00000\n5\n", "colour"),
            ("0 red\n5\n", "not a #rrggbb"),
            ("0 #000000\n5\n6 #ffffff\n", "follows the top row"),
        ] {
            let err = ColorLadder::parse("probe", text).unwrap_err();
            assert!(err.contains(want), "{text:?}: {err}");
        }
        assert!(ColorLadder::resolve("no-such-ladder", None).unwrap_err().contains("nws-reflectivity"));
    }

    #[test]
    fn a_range_parses_and_makes_its_edges() {
        let range = ValueRange::parse("5:75").unwrap();
        assert_eq!(range.levels(7), vec![5.0, 15.0, 25.0, 35.0, 45.0, 55.0, 65.0, 75.0]);
        let stepped = ValueRange::parse("5:75:5").unwrap();
        let levels = stepped.levels(0);
        assert_eq!(levels.len(), 15);
        assert_eq!((levels[0], levels[14]), (5.0, 75.0));
        assert_eq!(ValueRange::parse("0:1:0.1").unwrap().levels(0).len(), 11);
        assert_eq!(ValueRange::parse("0:10:4").unwrap().levels(0), vec![0.0, 4.0, 8.0, 10.0]);
        for bad in ["75:5", "5", "a:b", "0:10:0", "0:10:-1"] {
            assert!(ValueRange::parse(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn a_range_keeps_each_values_colour_and_moves_the_clear_floor() {
        let out = apply_override(&scale(), &RangeColours::OfTheBar, Some((&ValueRange::parse("5:45:10").unwrap(), StepUnits::Shown)), None, None);
        assert_eq!(out.levels, vec![5.0, 15.0, 25.0, 35.0, 45.0]);
        // 10 (below the old floor) takes the first colour; 40 (past the old
        // top) takes the last.
        let reds: Vec<u8> = out.colors.iter().map(|c| c.r).collect();
        assert_eq!(reds, vec![1, 2, 3, 3]);
        assert_eq!(out.mask_below, Some(5.0));
        assert_eq!(out.extend, ExtendMode::Max);
    }

    #[test]
    fn a_ladder_replaces_the_bar_and_a_range_spreads_it() {
        let nws = ColorLadder::builtin("nws-reflectivity").unwrap();
        let bar = RangeColours::OfTheBar;
        let out = apply_override(&scale(), &bar, None, Some((&nws, StepUnits::Us)), None);
        assert_eq!(out.levels, nws.levels);
        assert_eq!(out.colors, nws.colors);
        assert_eq!(out.mask_below, Some(5.0));
        let spread_out = apply_override(&scale(), &bar, Some((&ValueRange::parse("0:70").unwrap(), StepUnits::Shown)), Some((&nws, StepUnits::Us)), None);
        assert_eq!(spread_out.levels.len(), nws.colors.len() + 1);
        assert_eq!((spread_out.levels[0], *spread_out.levels.last().unwrap()), (0.0, 70.0));
        assert_eq!(spread_out.colors.first(), nws.colors.first());
        assert_eq!(spread_out.colors.last(), nws.colors.last());
        let unmasked = DiscreteColorScale { mask_below: None, ..scale() };
        assert_eq!(apply_override(&unmasked, &bar, None, Some((&nws, StepUnits::Us)), None).mask_below, None);
    }

    fn on(scale: &DiscreteColorScale, colours: &RangeColours, range: &str) -> DiscreteColorScale {
        apply_override(scale, colours, Some((&ValueRange::parse(range).unwrap(), StepUnits::Shown)), None, None)
    }

    /// Two maps of one field with other maxima, each with the bar laid over its own values: one range, one table.
    #[test]
    fn a_bar_laid_over_its_field_gives_one_table_for_one_range() {
        let grey = |k: u8| Color::rgba(20 * k, 20 * k, 20 * k, 255);
        let bar = |low: f64, high: f64| DiscreteColorScale {
            levels: (0..=9).map(|k| low + (high - low) * f64::from(k) / 9.0).collect(),
            colors: (1..=9).map(grey).collect(),
            extend: ExtendMode::Neither,
            mask_below: None,
        };
        for range in ["0:70:5", "0:70"] {
            let calm = on(&bar(0.4, 44.0), &RangeColours::Ramp, range);
            let strong = on(&bar(3.0, 61.0), &RangeColours::Ramp, range);
            assert_eq!(calm, strong, "{range}");
            assert_eq!((calm.colors[0], *calm.colors.last().unwrap()), (grey(1), grey(9)), "the whole row is used");
            assert_eq!(calm.extend, ExtendMode::Both, "a value past the range takes an end colour, it is no hole");
        }
        // About zero: the middle stays the middle also under a lopsided range.
        let signed = |reach: f64| DiscreteColorScale {
            levels: (0..=8).map(|k| reach * (f64::from(k) / 4.0 - 1.0)).collect(),
            colors: (1..=8).map(grey).collect(),
            extend: ExtendMode::Both,
            mask_below: None,
        };
        let (small, large) = (on(&signed(2.0), &RangeColours::RampAboutZero, "-4:8:1"), on(&signed(30.0), &RangeColours::RampAboutZero, "-4:8:1"));
        assert_eq!(small, large);
        assert_eq!((small.colors[3], small.colors[4]), (grey(4), grey(5)), "-1..0 and 0..1 are the two middle colours");
    }

    /// A bar cut from a longer one to fit its field: the range reads the longer one, on every map.
    #[test]
    fn a_bar_cut_to_its_field_gives_one_table_for_one_range() {
        let whole = DiscreteColorScale {
            levels: (0..=20).map(|k| f64::from(k) * 10.0).collect(),
            colors: (0..20).map(|k| Color::rgba(k * 10, 0, 0, 255)).collect(),
            extend: ExtendMode::Both,
            mask_below: None,
        };
        let cut = |from: usize, to: usize| DiscreteColorScale {
            levels: whole.levels[from..=to].to_vec(),
            colors: whole.colors[from..to].to_vec(),
            ..whole.clone()
        };
        let colours = RangeColours::CutFrom(whole.clone());
        for range in ["20:180:5", "20:180"] {
            assert_eq!(on(&cut(2, 6), &colours, range), on(&cut(7, 15), &colours, range), "{range}");
        }
        // Each value keeps its colour of the longer bar.
        let out = on(&cut(2, 6), &colours, "20:180:10");
        assert_eq!(out.colors, whole.colors[2..18].to_vec());
        // The bar's own table alone would have ended at the field's end.
        assert_ne!(on(&cut(2, 6), &RangeColours::OfTheBar, "20:180:10"), out);
    }
}
