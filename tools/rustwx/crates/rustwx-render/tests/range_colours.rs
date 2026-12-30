//! One `--range` gives one table, on the map and on its bar, whatever the field holds.
//!
//! THE BREAKAGE THIS PREVENTS: `--range var:WSPD@50m=0:70:5` drew a bar from 0 to 70 on two maps, and yellow began at
//! 44 m/s on one and at 54 on the other: the colours were read off the bar each map would have had by itself.
use rustwx_render::ladder::{RangeColours, ValueRange};
use rustwx_render::{
    Color, ColorScale, ColormapBuildOptions, DiscreteColorScale, ExtendMode, Field2D, GridShape, LatLonGrid, MapRenderRequest, ProductKey,
    RenderTheme, build_colormap,
};

fn row_of_colours() -> Vec<Color> {
    (0..9u8).map(|k| Color::rgba(25 * k, 200 - 20 * k, 90, 255)).collect()
}

/// A field from 0 to `top` with its bar laid over its own values.
fn map(product: &str, low: f64, top: f64, colours: RangeColours) -> MapRenderRequest {
    let grid = LatLonGrid::new(GridShape::new(2, 2).unwrap(), vec![36.0, 36.0, 37.0, 37.0], vec![-86.0, -85.0, -86.0, -85.0]).unwrap();
    let field = Field2D::new(ProductKey::named(product), "m s-1", grid, vec![low as f32, 1.0, 2.0, top as f32]).unwrap();
    let mut request = MapRenderRequest::new(field, ColorScale::Discrete(DiscreteColorScale {
        levels: (0..=9).map(|k| low + (top - low) * f64::from(k) / 9.0).collect(),
        colors: row_of_colours(),
        extend: ExtendMode::Neither,
        mask_below: None,
    }));
    request.range_colours = colours;
    request
}

#[test]
fn a_range_gives_every_map_the_table_its_bar_shows() {
    let mut theme = RenderTheme::default_theme();
    theme.set_range("wind", ValueRange::parse("0:70:5").unwrap());
    theme.set_range("change", ValueRange::parse("-12:12:2").unwrap());
    let table = |request: &MapRenderRequest| {
        let changed = theme.product_scale_override_from(&request.field.product, &request.scale, &request.range_colours, None);
        let options = ColormapBuildOptions { render_density: request.render_density, legend: request.legend };
        let cmap = build_colormap(changed.as_ref().unwrap_or(&request.scale), options);
        // Each swatch of the bar stands for its band: its colour lies between the map's colours at the band's two edges.
        assert_eq!(cmap.legend_colors.len() + 1, cmap.legend_levels.len());
        for (edges, colour) in cmap.legend_levels.windows(2).zip(&cmap.legend_colors) {
            let (foot, top) = (cmap.map(edges[0]), cmap.map(edges[1] - 1.0e-6));
            for (a, b, c) in [(foot.r, top.r, colour.r), (foot.g, top.g, colour.g), (foot.b, top.b, colour.b)] {
                assert!((a.min(b)..=a.max(b)).contains(&c), "{edges:?}: {foot:?} to {top:?} on the map, {colour:?} on the bar");
            }
        }
        (cmap.levels.clone(), cmap.colors.clone(), cmap.legend_levels.clone(), cmap.legend_colors.clone())
    };
    let calm = table(&map("wind", 0.0, 24.0, RangeColours::Ramp));
    assert_eq!(calm, table(&map("wind", 3.0, 61.0, RangeColours::Ramp)));
    assert_eq!((calm.2[0], *calm.2.last().unwrap()), (0.0, 70.0));
    // The last colour is the range's, not the field's.
    let last: rustwx_render::Rgba = row_of_colours()[8].into();
    assert_eq!(calm.1.last(), Some(&last));
    let change = |reach: f64| table(&map("change", -reach, reach, RangeColours::RampAboutZero));
    assert_eq!(change(0.7), change(31.0));
    // No range for this product: its own bar, as ever.
    assert_ne!(table(&map("other", 0.0, 24.0, RangeColours::Ramp)), table(&map("other", 0.0, 61.0, RangeColours::Ramp)));
}
