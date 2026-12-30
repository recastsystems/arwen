//! The rows `--range` and `--ladder` give, from the command line and the environment, laid over the theme: one reading for
//! every door that draws a map.

use rustwx_render::RenderTheme;
use rustwx_render::ladder::{ColorLadder, ValueRange};

/// Product names and their ranges, in the order given.
pub type RangeRows = Vec<(String, ValueRange)>;
/// Product names and their ladders, in the order given.
pub type LadderRows = Vec<(String, ColorLadder)>;

/// `--range` rows from the environment, `;`-separated: `1km_reflectivity=5:75;...`.
const RANGES_ENV: &str = "RUSTWX_RANGES";
/// `--ladder` rows from the environment, `;`-separated.
const LADDERS_ENV: &str = "RUSTWX_LADDERS";

/// One `--range PRODUCT=LOW:HIGH[:STEP]` or `--ladder PRODUCT=NAME|FILE`.
pub fn scale_override_entry(
    flag: &str,
    value: &str,
    ranges: &mut RangeRows,
    ladders: &mut LadderRows,
) -> Result<(), String> {
    let (product, spec) = value
        .split_once('=')
        .map(|(product, spec)| (product.trim(), spec.trim()))
        .filter(|(product, spec)| !product.is_empty() && !spec.is_empty())
        .ok_or_else(|| {
            format!(
                "{flag} {value:?} is not PRODUCT=VALUE (for example 1km_reflectivity=5:75 or 1km_reflectivity=nws-reflectivity)"
            )
        })?;
    if flag == "--range" {
        let range = ValueRange::parse(spec)
            .map_err(|error| format!("--range {product}: {error}"))?;
        ranges.push((product.to_string(), range));
    } else {
        let ladder = ColorLadder::resolve(spec, None)
            .map_err(|error| format!("--ladder {product}: {error}"))?;
        ladders.push((product.to_string(), ladder));
    }
    Ok(())
}

/// The theme with the command line's `--range`/`--ladder` rows laid over it,
/// and every colour override keyed by a product's slug also keyed by the
/// field name the renderer draws that product's scale under.
///
/// THE BREAKAGE THIS PREVENTS: a theme's `colormaps.levels` named
/// `1km_reflectivity` changed nothing, because a direct product's scale is
/// keyed by its field (`radar_reflectivity_1km_agl`), a name a user never
/// sees.  No overrides and no theme returns `None`: the renderer's own look,
/// byte for byte.
pub fn with_scale_overrides(
    theme: Option<RenderTheme>,
    ranges: RangeRows,
    ladders: LadderRows,
) -> Option<RenderTheme> {
    if theme.is_none() && ranges.is_empty() && ladders.is_empty() {
        return None;
    }
    let mut theme = theme.unwrap_or_else(RenderTheme::default_theme);
    for (product, range) in ranges {
        theme.set_range(&product, range);
    }
    for (product, ladder) in ladders {
        theme.set_ladder(&product, ladder);
    }
    for name in theme.scale_override_names() {
        // A `var:NAME` product's scale is keyed by the generic lane's own
        // spelling of NAME (`var:W@1500m` is `var_-57-401500m`).
        if let Some(variable) = name.strip_prefix("var:") {
            theme.alias_scale_overrides(
                &name,
                &rusty_weather::render_all::store_render::generic_variable_output_slug(variable),
            );
        }
        if let Some(recipe) = rustwx_models::plot_recipe(&name) {
            theme.alias_scale_overrides(&name, recipe.filled.key);
            if let Some(selector) = recipe.filled.selector {
                theme.alias_scale_overrides(&name, &selector.key());
            }
        }
    }
    Some(theme)
}

/// The rows of [`RANGES_ENV`] and [`LADDERS_ENV`], or what is wrong with them.
pub fn rows_from_the_environment() -> Result<(RangeRows, LadderRows), String> {
    let (mut ranges, mut ladders) = (Vec::new(), Vec::new());
    for (variable, flag) in [(RANGES_ENV, "--range"), (LADDERS_ENV, "--ladder")] {
        if let Ok(value) = std::env::var(variable) {
            for entry in value.split(';').map(str::trim).filter(|entry| !entry.is_empty()) {
                scale_override_entry(flag, entry, &mut ranges, &mut ladders)
                    .map_err(|error| format!("{variable}: {error}"))?;
            }
        }
    }
    Ok((ranges, ladders))
}
