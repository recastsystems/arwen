//! Scales whose hue changes at a value a forecaster reads off the map: the dewpoint, relative humidity and simulated
//! infrared ladders.
//!
//! The 2 m dewpoint table lists one colour for each degree F from -40 to 90, a hue for every ten degrees from 40 F up,
//! and its hues are read as limits: green from 40, dark green from 50, blue from 60, violet from 70, pink from 80.
//! Relative humidity turns from brown to green at 40 % and to blue at 90 %; the infrared table is violet under -80 C,
//! white and grey to -70 C, coloured to -20 C and grey above. The general way of colouring a scale does not keep such a
//! limit. It takes a colour by its share of the whole range, from a row of shades mixed between every two listed
//! colours, so:
//!
//! * the change from one hue to the next was drawn as four to sixteen mixed shades over a whole band, and
//! * the row of shades is one shorter than the bands are many, so the change came later the higher it stood: the pink of
//!   80 F was reached at 80.9 F.
//!
//! Here a band's colour is found by the band's number. Within a hue the shades run on from a band's own colour, at its
//! lower edge, to the next band's; the last band of a hue keeps its own colour to its upper edge. A map and its bar
//! change hue on the limit itself.
//!
//! Scales drawn as listed classes (`LegendMode::Thresholds`, `FlatSteps`, `Categories`) take one listed colour a band
//! already and are left as they are.

use std::sync::OnceLock;

use crate::color::{Rgba, lerp_rgba};
use crate::colormap::LeveledColormap;
use crate::colormaps;

/// A table of listed colours in order, each with the number of its hue, and the fewest bands a ladder of it has: a
/// table with whites and greys is not told from another by a few of them.
struct Table {
    colors: Vec<(Rgba, usize)>,
    least_bands: usize,
}

fn tables() -> &'static [Table] {
    static TABLES: OnceLock<Vec<Table>> = OnceLock::new();
    TABLES.get_or_init(|| {
        [(colormaps::dewpoint_hues(), 2), (colormaps::rh_hues(), 20), (colormaps::sim_ir_hues(), 20)]
            .into_iter()
            .map(|(hues, least_bands)| Table {
                colors: hues.into_iter().enumerate()
                    .flat_map(|(number, colors)| colors.into_iter().map(move |color| (color, number)))
                    .collect(),
                least_bands,
            })
            .collect()
    })
}

/// The hue of each band of `colors` when it is a ladder of one of the [`tables`] with one colour a band: more than half
/// of its colours are the table's own, in the table's order. A colour that is not (a dewpoint ladder widened past -40 or
/// 90 F has some at its ends) has no hue and runs on from its neighbours without a limit.
pub(crate) fn hues_of(levels: &[f64], colors: &[Rgba]) -> Option<Vec<Option<usize>>> {
    if colors.len() < 2 || levels.len() != colors.len() + 1 {
        return None;
    }
    tables().iter().filter(|table| colors.len() >= table.least_bands).find_map(|table| {
        let mut from = 0;
        let hues: Vec<Option<usize>> = colors
            .iter()
            .map(|color| {
                let at = from + table.colors[from..].iter().position(|(listed, _)| listed == color)?;
                from = at;
                Some(table.colors[at].1)
            })
            .collect();
        (hues.iter().flatten().count() * 2 > colors.len()).then_some(hues)
    })
}

/// Colour `cmap`, built from the one-colour-per-band `palette`, whose bands have the hues `hues`, so that it changes
/// hue on the band edges alone.
pub(crate) fn settle(cmap: &mut LeveledColormap, palette: &[Rgba], hues: &[Option<usize>]) {
    let colors = |levels: usize| {
        let parts = levels.saturating_sub(1);
        // Every band is cut in the same number of parts, so a part's band is known by its number.
        (parts > 0 && parts % palette.len() == 0).then(|| shades(palette, hues, parts / palette.len()))
    };
    if let Some(fill) = colors(cmap.levels.len()) {
        cmap.colors = fill;
        cmap.under_color = cmap.under_color.and(palette.first().copied());
        cmap.over_color = cmap.over_color.and(palette.last().copied());
    }
    if let Some(legend) = colors(cmap.legend_levels.len()) {
        cmap.legend_colors = legend;
    }
}

/// `parts` shades for each band of `palette`, each the colour at its lower edge.
fn shades(palette: &[Rgba], hues: &[Option<usize>], parts: usize) -> Vec<Rgba> {
    let mut shades = Vec::with_capacity(palette.len() * parts);
    for (band, &own) in palette.iter().enumerate() {
        let next = palette.get(band + 1).copied().unwrap_or(own);
        let limit = matches!((hues[band], hues.get(band + 1)), (Some(a), Some(Some(b))) if a != *b);
        if limit {
            shades.extend(std::iter::repeat_n(own, parts));
        } else {
            shades.extend(lerp_rgba(&[own, next], parts + 1).into_iter().take(parts));
        }
    }
    shades
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::request::{Color, ColorScale, DiscreteColorScale, ExtendMode};
    use crate::{ColormapBuildOptions, LegendControls, LevelDensity, RenderDensity, build_colormap};

    fn drawn(levels: Vec<f64>, colors: Vec<Color>, multiplier: usize) -> LeveledColormap {
        build_colormap(
            &ColorScale::Discrete(DiscreteColorScale { levels, colors, extend: ExtendMode::Both, mask_below: None }),
            ColormapBuildOptions {
                render_density: RenderDensity {
                    fill: LevelDensity { multiplier, min_source_level_count: 2 },
                    palette_multiplier: multiplier,
                },
                legend: LegendControls::default(),
            },
        )
    }

    /// Each table is known by its own colours, and each of its bands by its hue.
    #[test]
    fn a_table_is_known_by_its_colours() {
        for hues in [colormaps::dewpoint_hues(), colormaps::rh_hues(), colormaps::sim_ir_hues()] {
            let colors = hues.concat();
            let levels: Vec<f64> = (0..=colors.len()).map(|level| level as f64).collect();
            let found = hues_of(&levels, &colors).expect("known");
            assert!(found.windows(2).all(|pair| pair[0] <= pair[1]), "{found:?}");
            let mut first = 0;
            for (number, hue) in hues.iter().enumerate() {
                // The table ends in black for the last degrees of the ground and for all above it: no limit lies there.
                let same = number > 0 && hue.iter().all(|color| Some(color) == hues[number - 1].last());
                assert_eq!(found[first + hue.len() / 2], Some(if same { number - 1 } else { number }));
                first += hue.len();
            }
        }
    }

    /// Every degree F from -40 to 89 is drawn in the colour listed for it, whatever the shades between, and a value a
    /// hair under a limit is still in the hue below.
    #[test]
    fn a_dewpoint_ladder_is_drawn_in_its_listed_colours_on_the_degree() {
        let listed: Vec<Color> = crate::weather::surface_dewpoint_palette();
        assert_eq!(listed.len(), 130);
        let levels: Vec<f64> = (-40..=90).map(f64::from).collect();
        for multiplier in [1, 4, 8, 16] {
            let cmap = drawn(levels.clone(), listed.clone(), multiplier);
            for (band, color) in listed.iter().enumerate() {
                assert_eq!(cmap.map(band as f64 - 40.0), Rgba::from(*color), "{} F, {multiplier}", band as f64 - 40.0);
            }
            for limit in [0.0, 40.0, 50.0, 60.0, 70.0, 80.0] {
                let below = listed[(limit + 39.0) as usize];
                assert_eq!(cmap.map(limit - 0.001), Rgba::from(below), "just under {limit} F, {multiplier}");
            }
            assert_eq!(cmap.under_color, Some(Rgba::from(listed[0])));
            assert_eq!(cmap.over_color, Some(Rgba::from(listed[129])));
        }
    }

    /// No other table of the library is taken for one of these.
    #[test]
    fn the_other_tables_are_not_taken_for_one_of_these() {
        use crate::WeatherPalette as P;
        for palette in [
            P::Cape, P::ThreeCape, P::Ncape, P::Cin, P::Scp, P::Ehi, P::Srh, P::Stp, P::LapseRate, P::Uh, P::MlMetric,
            P::Reflectivity, P::Winds, P::Temperature, P::RelVort, P::Advection, P::GeopotAnomaly,
            P::Precip, P::SupercooledWater, P::Hydrometeor, P::IsothermHeight, P::HeightAgl, P::EquilibriumLevel,
        ] {
            let colors: Vec<Rgba> = crate::weather::weather_palette(palette).into_iter().map(Into::into).collect();
            let levels: Vec<f64> = (0..=colors.len()).map(|level| level as f64).collect();
            assert!(hues_of(&levels, &colors).is_none(), "{palette:?}");
        }
    }
}
