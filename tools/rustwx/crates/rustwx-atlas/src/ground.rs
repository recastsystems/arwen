//! What a map stands on when no ground pack is at hand: the shores and borders that ship with this program, and the
//! terrain of the model run itself.
use rayon::prelude::*;
use rustwx_fast::field::Placed;
use rustwx_fast::{Grid, View};
use rustwx_render::relief::pack::{self, Piece};
use rustwx_render::{basemap_folder, checked_in_natural_earth_10m_root, checked_in_us_counties_5m_root, load_lines_from_shapefile, load_polygons_from_shapefile};
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

/// The small pack that ships beside the base map.
pub fn shipped() -> Option<PathBuf> { basemap_folder("ground").filter(|p| p.join("ground.bin").is_file()) }

/// The model's own terrain: metres above the sea at every cell.
pub struct Terrain { grid: Grid, metres: Vec<f32>, middle: (f64, f64), pub key: u64 }
impl Terrain {
    pub fn new(nx: usize, ny: usize, lat: &[f32], lon: &[f32], metres: Vec<f32>) -> Result<Self, String> {
        if metres.len() != nx * ny { return Err("the terrain does not lie on its grid".into()) }
        let k = ny / 2 * nx + nx / 2;
        let key = [lat[0], lon[0], lat[k], lon[k], metres[k], nx as f32].iter().fold(0u64, |h, v| h.rotate_left(11) ^ u64::from(v.to_bits()));
        Ok(Self { middle: (lon[k].into(), lat[k].into()), grid: Grid::rows(nx, ny, lat.to_vec(), lon.to_vec())?, metres, key })
    }
    pub fn far(&self, lon: f64, lat: f64) -> f64 { (self.middle.0 - lon).hypot(self.middle.1 - lat) }
    /// Kilometres from cell to cell.
    pub fn km(&self) -> f64 {
        let Grid::Rows { nx, ny, .. } = &self.grid else { return f64::MAX };
        let k = ny / 2 * nx + nx / 2;
        let (a, b) = (self.grid.centre(k), self.grid.centre(k + 1));
        ((a.0 - b.0) * a.1.to_radians().cos()).hypot(a.1 - b.1) * 111.195
    }
    /// Metres under every pixel; NaN off the grid.
    pub fn under(&self, view: &View) -> Vec<f32> { Placed::new(&self.grid, view).raster(&self.metres) }
}

/// The shipped shores and borders of the wanted kinds that touch the box, thinned to `res` degrees. They are read once.
pub fn lines(wanted: &[u8], res: f64, w: f64, e: f64, s: f64, n: f64) -> Vec<Piece> {
    type Kept = Vec<(u8, [f64; 4], Vec<[f64; 2]>)>;
    static ALL: OnceLock<Arc<Kept>> = OnceLock::new();
    let all = ALL.get_or_init(|| {
        let mut out: Kept = Vec::new();
        let mut add = |class: u8, points: Vec<[f64; 2]>| if points.len() > 1 {
            let b = points.iter().fold([f64::MAX, f64::MIN, f64::MAX, f64::MIN], |b, p| [b[0].min(p[0]), b[1].max(p[0]), b[2].min(p[1]), b[3].max(p[1])]);
            out.push((class, b, points));
        };
        let of = |l: Vec<(f64, f64)>| -> Vec<[f64; 2]> { l.into_iter().map(|p| [p.0, p.1]).collect() };
        if let Some(r) = checked_in_natural_earth_10m_root() {
            for (file, class) in [("land", pack::LAND), ("lakes", pack::LAKE)] {
                for p in load_polygons_from_shapefile(&r.join(format!("ne_10m_{file}.shp"))).unwrap_or_default() { for ring in p {
                    let ring = of(ring);
                    if class == pack::LAKE { add(pack::SHORE, ring.clone()) }
                    add(class, ring);
                } }
            }
            for (file, class) in [("coastline", pack::COAST), ("admin_0_boundary_lines_land", pack::COUNTRY), ("admin_1_states_provinces_lines", pack::STATE)] {
                for l in load_lines_from_shapefile(&r.join(format!("ne_10m_{file}.shp"))).unwrap_or_default() { add(class, of(l)) }
            }
        }
        if let Some(r) = checked_in_us_counties_5m_root() {
            for p in load_polygons_from_shapefile(&r.join("cb_2023_us_county_5m.shp")).unwrap_or_default() { for ring in p { add(pack::COUNTY, of(ring)) } }
        }
        Arc::new(out)
    });
    all.par_iter().filter(|(c, b, _)| wanted.contains(c) && b[0] <= e && b[1] >= w && b[2] <= n && b[3] >= s).map(|(class, _, l)| {
        let mut points = vec![l[0]];
        for p in &l[1..] { let q = points[points.len() - 1]; if (p[0] - q[0]).abs().max((p[1] - q[1]).abs()) >= res { points.push(*p) } }
        if points[points.len() - 1] != l[l.len() - 1] { points.push(l[l.len() - 1]) }
        Piece { class: *class, points }
    }).filter(|p| p.points.len() > 1).collect()
}
