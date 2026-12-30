//! Where a finished map lies on the earth, in the words every other map of this program uses
//! (`rustwx.panel-georeference/v1`): a click on the picture becomes a latitude and longitude, and a site can lay it on its own map.
use rustwx_fast::{Projection, View};
use rustwx_render::{PanelGeoReference, PlotRect, ProjectedExtent, ResolvedProjection};

/// The same projection with its parallels, or `None` for the globe and the whole earth with rounded sides, which that record cannot name.
fn named(view: &View, b: [f64; 4]) -> Option<ResolvedProjection> {
    Some(match view.proj {
        Projection::Lambert { n, lon0, .. } => {
            // `Projection::for_bounds` puts the parallels a sixth of the height inside the asked box.
            let d = (b[3] - b[2]) / 6.0;
            let (p, q) = (b[2] + d, b[3] - d);
            match Projection::lambert(p, q, lon0) { Projection::Lambert { n: m, .. } if (m - n).abs() < 1e-9 => {} _ => return None }
            ResolvedProjection::LambertConformal { standard_parallel_1_deg: p, standard_parallel_2_deg: q, central_meridian_deg: lon0, reference_latitude_deg: (b[2] + b[3]) * 0.5 }
        }
        Projection::Mercator { lon0 } => ResolvedProjection::Mercator { latitude_of_true_scale_deg: 0.0, central_meridian_deg: lon0 },
        Projection::Geographic { lon0 } => ResolvedProjection::Geographic { central_meridian_deg: lon0 },
        Projection::Polar { south, lon0 } => ResolvedProjection::PolarStereographic { true_latitude_deg: 90.0, central_meridian_deg: lon0, south_pole_on_projection_plane: south },
        Projection::Globe { .. } | Projection::EqualEarth { .. } | Projection::Aeqd { .. } => return None,
    })
}
/// A projection of the present maps in this style's own words. Those it does not draw give `None`.
pub fn taken(p: &ResolvedProjection) -> Option<Projection> {
    Some(match *p {
        ResolvedProjection::LambertConformal { standard_parallel_1_deg: a, standard_parallel_2_deg: b, central_meridian_deg: lon0, .. } if a.abs() > 1.0 && a * b > 0.0 => Projection::lambert(a, b, lon0),
        ResolvedProjection::Mercator { central_meridian_deg: lon0, .. } => Projection::Mercator { lon0 },
        ResolvedProjection::PolarStereographic { central_meridian_deg: lon0, south_pole_on_projection_plane: south, .. } => Projection::Polar { south, lon0 },
        _ => return None,
    })
}
/// `rect` is where the map stands in a picture of `page` pixels; `bounds` the box that was asked for.
pub fn reference(view: &View, bounds: [f64; 4], page: (usize, usize), rect: [usize; 4]) -> Option<PanelGeoReference> {
    let p = named(view, bounds)?;
    by(view, p, bounds, page, rect)
}
/// The same where the projection has its name already.
pub fn by(view: &View, p: ResolvedProjection, bounds: [f64; 4], page: (usize, usize), rect: [usize; 4]) -> Option<PanelGeoReference> {
    // Straight in both: two places give the scale and the shift of each axis.
    let (w, h) = (view.w as f64, view.h as f64);
    let at = |x: f64, y: f64| { let (d, la) = view.inverse(x, y)?; let q = p.project(la, view.proj.lon0() + d); let s = view.forward(d, la); Some((s.0, s.1, q.0, q.1)) };
    let (a, b) = (at(w * 0.3, h * 0.3)?, at(w * 0.7, h * 0.7)?);
    let (kx, ky) = ((b.2 - a.2) / (b.0 - a.0), (b.3 - a.3) / (b.1 - a.1));
    let (x, y) = (|s: f64| a.2 + (s - a.0) * kx, |s: f64| a.3 + (s - a.1) * ky);
    // The record counts from the middle of the first pixel to the middle of the last.
    let extent = ProjectedExtent { x_min: x(0.5), x_max: x(w - 0.5), y_min: y(h - 0.5), y_max: y(0.5) };
    let n = |v: usize| v as u32;
    Some(PanelGeoReference::new(n(page.0), n(page.1), PlotRect { x: n(rect[0]), y: n(rect[1]), width: n(rect[2]), height: n(rect[3]) }, p, extent, (bounds[0], bounds[1], bounds[2], bounds[3])))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_place_lies_on_the_same_pixel_in_both() {
        for b in [[-84.9, -79.0, 25.0, 31.0], [-125.0, -66.0, 23.5, 50.5], [-60.0, -40.0, -8.0, 9.0], [150.0, 170.0, -44.0, -30.0], [-180.0, 180.0, -80.0, 80.0]] {
            let v = View::new(Projection::for_bounds(b), b, 1571, 1023).unwrap();
            let g = reference(&v, b, (1600, 1200), [14, 98, 1571, 1023]).unwrap();
            for i in 1..8 { for j in 1..8 {
                let (lon, lat) = (b[0] + (b[1] - b[0]) * f64::from(i) / 8.0, b[2] + (b[3] - b[2]) * f64::from(j) / 8.0);
                let (p, q) = (v.place(lon, lat).unwrap(), g.lonlat_to_pixel(lat, lon).unwrap());
                assert!((p.0 + 13.5 - q.0).abs() < 0.02 && (p.1 + 97.5 - q.1).abs() < 0.02, "{b:?} {lon} {lat} {p:?} {q:?}");
            } }
        }
        let globe = View::new(Projection::Globe { lat0: 30.0, lon0: -90.0 }, [-180.0, 180.0, -90.0, 90.0], 900, 900).unwrap();
        assert!(reference(&globe, [-180.0, 180.0, -90.0, 90.0], (900, 900), [0, 0, 900, 900]).is_none());
    }
}
