//! The ground of a map: lit hills and sea bed, shores, borders, roads and towns, by day or by night. It is made once for
//! a view and serves every field, every time of a loop and every map of a pair.
use crate::{Assets, ground};
use crate::manner::Manner;
use rayon::prelude::*;
use rustwx_fast::view::Lattice;
use rustwx_fast::{Projection, View};
use rustwx_radarscreen::geo::Layer;
use rustwx_render::relief::look::{Rgb, hex};
use rustwx_render::relief::{ink, pack};

pub fn mix(a: Rgb, b: Rgb, t: f32) -> Rgb { [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t] }
pub fn smooth(a: f32, b: f32, x: f32) -> f32 { let t = ((x - a) / (b - a)).clamp(0.0, 1.0); t * t * (3.0 - 2.0 * t) }
/// The light on a colour: 1 leaves it as it is, less goes to a cool shadow, more to a warm white.
pub fn lit(c: Rgb, s: f32) -> Rgb {
    if s <= 1.0 {
        let k = 1.0 - s;
        [c[0] * (1.0 - k * 1.06), c[1] * (1.0 - k), c[2] * (1.0 - k * 0.86)]
    } else {
        let k = (s - 1.0) * 0.9;
        [c[0] + (1.0 - c[0]) * k, c[1] + (0.995 - c[1]) * k, c[2] + (0.97 - c[2]) * k]
    }
}

/// Every colour that is not weather.
#[derive(Clone, Copy)]
pub struct Theme {
    pub manner: Manner,
    pub dark: bool,
    pub page: Rgb, pub ink: Rgb, pub soft: Rgb, pub grey: Rgb, pub halo: Rgb, pub accent: Rgb,
    pub line: Rgb, pub shore: Rgb, pub road: [Rgb; 3], pub road_case: Rgb, pub veil: Rgb, pub empty: Rgb,
}
impl Theme {
    pub fn day() -> Self {
        Self {
            manner: Manner::default(), dark: false, page: hex("#fbfcfd"), ink: hex("#111a24"), soft: hex("#25313e"), grey: hex("#4b5867"), halo: hex("#ffffff"), accent: hex("#b4470a"),
            line: hex("#1c2733"), shore: hex("#1c2733"), road: [hex("#a5714a"), hex("#a08870"), hex("#b3a596")], road_case: hex("#ffffff"), veil: hex("#8d969e"), empty: hex("#edeedd"),
        }
    }
    pub fn of(manner: Manner, dark: bool) -> Self { let t = if dark { Self::night() } else { Self::day() }; Self { manner, page: manner.bars.map_or(t.page, |b| b.fill), ..t } }
    /// The colours on the solid bars of a page that has them.
    pub fn on_bars(&self) -> Self { self.manner.bars.map_or(*self, |b| Self { page: b.fill, ink: b.ink, grey: b.grey, accent: b.accent, ..*self }) }
    pub fn night() -> Self {
        Self {
            manner: Manner::default(), dark: true, page: hex("#0b0e13"), ink: hex("#f4f7fa"), soft: hex("#ffce54"), grey: hex("#a3aebb"), halo: hex("#06080b"), accent: hex("#ffce54"),
            line: hex("#c3cbd4"), shore: hex("#7d9db5"), road: [hex("#c0935f"), hex("#8f7860"), hex("#655c54")], road_case: hex("#08090c"), veil: hex("#4a5058"), empty: hex("#2a3038"),
        }
    }
}
type Stops = [(f32, &'static str)];
fn table(rows: &Stops, top: f32) -> Vec<Rgb> {
    (0..1024).map(|k| {
        let x = k as f32 / 1023.0 * top;
        let i = rows.partition_point(|r| r.0 <= x).clamp(1, rows.len() - 1);
        mix(hex(rows[i - 1].1), hex(rows[i].1), ((x - rows[i - 1].0) / (rows[i].0 - rows[i - 1].0)).clamp(0.0, 1.0))
    }).collect()
}
/// Ground by the square root of its height in metres, water by the logarithm of its depth.
const GROUND: &Stops = &[(0.0, "#eef1e6"), (4.0, "#edeedd"), (8.0, "#eae8d1"), (14.0, "#e5dfc2"), (22.0, "#dfd3b2"), (32.0, "#d5c3a0"), (45.0, "#c8b293"), (56.0, "#d3c8bd"), (66.0, "#f6f5f3")];
const WATER: &Stops = &[(0.0, "#d3e8f0"), (1.0, "#c3dfeb"), (1.6, "#b2d5e6"), (2.3, "#98c3db"), (3.0, "#74a8ca"), (3.5, "#5a90b9"), (3.75, "#467da8"), (4.0, "#356994")];
const QUIET: &Stops = &[(0.0, "#dfe7ea"), (1.6, "#d3dde2"), (2.6, "#c6d1d8"), (3.4, "#b4c1c9"), (4.0, "#9fafb9")];
const NIGHT: &Stops = &[(0.0, "#1e2328"), (14.0, "#22272c"), (32.0, "#2a2f34"), (66.0, "#4a4f54")];
const NIGHT_SEA: &Stops = &[(0.0, "#14283a"), (1.6, "#122334"), (3.0, "#0e1b29"), (4.0, "#0a131d")];

/// The level the water of the Great Lakes stands at, so that their beds read as depths.
fn lake_level(lon: f32, lat: f32) -> f32 {
    if !(-92.5..=-76.0).contains(&lon) || !(41.0..=49.1).contains(&lat) { 0.0 }
    else if lat > 46.45 && lon < -84.4 { 183.0 }
    else if lon < -82.3 && lat > 41.5 || lat > 43.0 && lon < -79.7 { 176.0 }
    else if lat < 42.95 && lon < -78.8 { 174.0 }
    else if lat > 43.1 && lon > -79.9 { 75.0 }
    else { 0.0 }
}

/// Points put in where two lie more than half a degree apart along a parallel, so that no side is a chord.
fn bend(l: &mut Vec<[f64; 2]>) {
    let many = |a: &[f64; 2], b: &[f64; 2]| if (a[1] - b[1]).abs() < 0.2 && (a[0] - b[0]).abs() < 90.0 { ((a[0] - b[0]).abs() / 0.5).ceil().max(1.0) as usize } else { 1 };
    if l.windows(2).all(|w| many(&w[0], &w[1]) == 1) { return } let mut o = Vec::with_capacity(l.len() * 2);
    for w in l.windows(2) { let n = many(&w[0], &w[1]); for i in 0..n { let t = i as f64 / n as f64; o.push([w[0][0] + (w[1][0] - w[0][0]) * t, w[0][1] + (w[1][1] - w[0][1]) * t]) } } if let Some(e) = l.last() { o.push(*e) } *l = o;
}
type Line = Vec<(f32, f32)>;
/// The longer side of the box round a line, in pixels.
fn extent(l: &Line) -> f32 { let b = l.iter().fold([f32::MAX, f32::MIN, f32::MAX, f32::MIN], |b, p| [b[0].min(p.0), b[1].max(p.0), b[2].min(p.1), b[3].max(p.1)]); (b[1] - b[0]).max(b[3] - b[2]) }
pub struct Drawn { pub mask: Vec<u8>, pub color: Rgb, pub alpha: f32 }
pub struct Shield { pub x: f32, pub y: f32, pub label: String, pub interstate: bool }

pub struct Scene {
    pub view: View,
    /// The size every length and letter follows.
    pub u: f32,
    pub theme: Theme,
    pub km: f64,
    /// Degrees of latitude across the map.
    pub span: f64,
    pub world: bool,
    pub places: Vec<[f32; 2]>,
    pub under: Vec<Rgb>,
    pub water: Vec<f32>,
    pub lake: Vec<f32>,
    pub sun: Vec<f32>,
    /// Metres above the sea; under water the bed.
    pub high: Vec<f32>,
    pub lines: Vec<Drawn>,
    pub towns: Vec<pack::Place>,
    pub shields: Vec<Shield>,
    pub zone: String,
}
/// What a product asks of the ground.
#[derive(Clone, Copy, Default)]
pub struct Wish { pub quiet: bool, pub town_scale: bool, pub flat_sea: bool }

impl Scene {
    pub fn new(assets: &Assets, proj: Projection, bounds: [f64; 4], nx: usize, ny: usize, u: f32, theme: Theme, wish: Wish) -> Result<Self, String> {
        Self::on(assets, View::new(proj, bounds, nx, ny)?, u, theme, wish, None)
    }
    /// The same on a view that is already made.
    pub fn on(assets: &Assets, view: View, u: f32, theme: Theme, wish: Wish, own: Option<&ground::Terrain>) -> Result<Self, String> {
        let (proj, nx, ny) = (view.proj, view.w, view.h);
        let world = matches!(proj, Projection::Globe { .. } | Projection::EqualEarth { .. });
        let lon0 = proj.lon0();
        let res = if world { (1.0 / view.k).to_degrees() } else { view.degrees() };
        let km = res * 111.195;
        let span = nx as f64 * res;
        let mut places = vec![[f32::NAN; 2]; nx * ny];
        let at = |x: f64, y: f64| view.inverse(x, y).map(|p| [p.0, p.1]);
        let net = Lattice::new(nx, ny, res * 0.02, 90.0, at);
        places.par_chunks_mut(nx).enumerate().for_each(|(y, row)| {
            net.row(y, 0.5, 0.5, row, at);
            for p in row { p[0] += lon0 as f32; if p[0] > 180.0 { p[0] -= 360.0 } else if p[0] < -180.0 { p[0] += 360.0 } }
        });
        let r = view.reach;
        // A box over the date line is asked for as the whole circle; the lines themselves know where they are.
        let (mut bw, mut be) = (r[0] + lon0, r[1] + lon0);
        if bw < -180.0 || be > 180.0 { (bw, be) = (-180.0, 180.0) }
        let (bs, bn) = (r[2].max(-90.0), r[3].min(90.0));

        // ---- heights ----
        let windows = match &assets.ground {
            Some(g) => { let g = pack::Pack::open(g)?; g.choose(res, bw, be, bs, bn).iter().map(|l| g.window(l, bw, be, bs, bn)).collect::<Result<Vec<_>, _>>()? }
            None => Vec::new(),
        };
        let mut z = vec![0f32; nx * ny];
        z.par_iter_mut().zip(&places).for_each(|(o, p)| {
            if p[0].is_nan() { return }
            for w in &windows {
                if let Some((v, inside)) = w.at(p[0].into(), p[1].into()) { *o += (v - *o) * smooth(0.0, 0.25f32.max(w.level.res as f32 * 8.0), inside as f32) }
            }
        });

        // The run's own terrain where it is finer than the pack: it fits any place on earth.
        let held = windows.last().map_or(f64::MAX, |w| w.level.res * 111.195);
        if let Some(t) = own.filter(|t| t.km() < held * 0.8) {
            let m = t.under(&view);
            let there: Vec<f32> = m.par_iter().map(|v| f32::from(u8::from(v.is_finite()))).collect();
            let there = ink::blur(&there, nx, ny, (nx / 90).max(3));
            z.par_iter_mut().zip(&m).zip(&there).for_each(|((o, m), t)| if m.is_finite() { *o += (m - *o) * smooth(0.5, 0.95, *t) });
        }

        // ---- map lines ----
        let mut wanted = vec![pack::LAND, pack::LAKE, pack::COAST, pack::SHORE, pack::COUNTRY, pack::STATE];
        if span < 13.0 { wanted.push(pack::COUNTY) }
        let brooks = span < 30.0 && km > 0.15;
        if brooks { wanted.push(pack::RIVER) }
        let streets = span < 1.6 || wish.town_scale && span < 3.5;
        if streets { wanted.push(pack::ROAD); if span < 1.6 { wanted.push(pack::ROAD2) } }
        // A long straight side (the 49th parallel from Vancouver to Winnipeg) is a curve on most maps: with its two ends alone it would leave a strip of sea between two countries.
        let mut pieces = match &assets.ground { Some(g) => pack::lines(g, &wanted, res * 0.6, bw, be, bs, bn)?, None => ground::lines(&wanted, res * 0.6, bw, be, bs, bn) }; pieces.par_iter_mut().for_each(|p| bend(&mut p.points));
        let put = |p: [f64; 2]| { let (x, y, front) = view.forward((p[0] - lon0 + 180.0).rem_euclid(360.0) - 180.0, p[1]); ((x as f32, y as f32), front) };
        // A ring keeps its far side, laid on the rim of the globe; a line stops at the rim.
        let ring = |c: u8| -> Vec<Line> { pieces.par_iter().filter(|p| p.class == c).map(|p| p.points.iter().map(|q| {
            // A ring that touches the date line stays on its own side of it.
            let d = p.points[0][0] - lon0;
            let turn = (d / 360.0).round() * 360.0;
            let (x, y, _) = view.forward(q[0] - lon0 - turn, q[1]);
            (x as f32, y as f32)
        }).collect()).collect() };
        let cut = |points: &[[f64; 2]]| -> Vec<Line> {
            let (mut out, mut run): (Vec<Line>, Line) = (Vec::new(), Vec::new());
            for q in points {
                let (p, front) = put(*q);
                if !front || run.last().is_some_and(|l| (l.0 - p.0).abs() > nx as f32 * 0.4) { if run.len() > 1 { out.push(std::mem::take(&mut run)) } run.clear(); }
                if front { run.push(p) }
            }
            if run.len() > 1 { out.push(run) }
            out
        };
        let of = |c: u8| -> Vec<Line> { pieces.par_iter().filter(|p| p.class == c).flat_map_iter(|p| cut(&p.points)).collect() };
        let (land, lake) = rayon::join(|| ink::fill(&ring(pack::LAND), nx, ny), || {
            // From far off a pond of a few pixels would be a speck in the weather.
            let far = km > 0.25;
            ink::fill(&ring(pack::LAKE).into_iter().filter(|l| !far || extent(l) > 7.0 * u).collect::<Vec<_>>(), nx, ny)
        });
        // Without any map lines at hand the run's terrain tells the land from the sea.
        let land = if pieces.is_empty() && own.is_some() { z.par_iter().map(|z| f32::from(u8::from(*z > 0.5))).collect() } else { land };
        let water: Vec<f32> = land.par_iter().zip(&lake).map(|(a, b)| (1.0 - a).max(*b)).collect();
        // Under water the plane goes on as sea bed; the step from beach to bed is kept out of the light.
        let relief: Vec<f32> = z.par_iter().zip(&water).zip(&lake).map(|((z, w), l)| if *l > 0.5 { *z } else if *w > 0.5 { z.min(0.0) } else { z.max(0.0) }).collect();
        let sun = shade(&relief, &water, nx, ny, (km * 1000.0) as f32);

        // ---- colours of the bare ground ----
        let (g, d) = if theme.dark { (table(NIGHT, 66.0), table(NIGHT_SEA, 4.0)) } else { (table(GROUND, 66.0), table(if wish.quiet { QUIET } else { WATER }, 4.0)) };
        let rivers = if brooks { ink::stroke(&of(pack::RIVER), 1.3 * u, 1.0, nx, ny) } else { Vec::new() };
        let (hill, bed) = match (theme.dark, wish.flat_sea) { (true, _) => (0.3, 0.2), (false, true) => (0.52, 0.0), (false, false) => (0.52, 0.4) };
        let (hill, bed) = (hill * theme.manner.hill, bed * theme.manner.hill);
        let brook = if theme.dark { hex("#31506a") } else { hex("#7fb2d3") };
        let mut under = vec![[0f32; 3]; nx * ny];
        under.par_iter_mut().enumerate().for_each(|(k, o)| {
            let p = places[k];
            if p[0].is_nan() { *o = theme.page; return }
            let level = lake_level(p[0], p[1]);
            let depth = if lake[k] > 0.5 && level == 0.0 { 3.0 } else { (level - z[k]).max(0.0) };
            let dry = g[((z[k].max(0.0).sqrt() / 66.0 * 1023.0) as usize).min(1023)];
            let wet = d[(((1.0 + depth).log10() / 4.0 * 1023.0) as usize).min(1023)];
            let (dry, wet) = theme.manner.flat.unwrap_or((dry, wet));
            // An inland lake lies level.
            let s = (sun[k] - 1.0) * if level == 0.0 { 1.0 - lake[k] } else { 1.0 };
            let mut c = mix(lit(dry, 1.0 + s * hill), lit(wet, 1.0 + s * bed), water[k]);
            if !rivers.is_empty() { c = mix(c, brook, f32::from(rivers[k]) / 255.0 * 0.75 * (1.0 - water[k])) }
            *o = c;
        });

        // ---- lines, in the order they are laid over the weather ----
        let mut lines: Vec<Drawn> = Vec::new();
        let mut lay = |l: &[Line], width: f32, soft: f32, color: Rgb, alpha: f32| if !l.is_empty() { lines.push(Drawn { mask: ink::stroke(l, width, soft, nx, ny), color, alpha }) };
        let mut shields = Vec::new();
        let long = |l: &Line, least: f32| extent(l) > least;
        // On a map of a few miles the county lines say where it is.
        let small = wish.town_scale && span < 2.5;
        lay(&of(pack::COUNTY), if small { 1.2 } else { 0.8 } * u, 1.0, theme.line, if theme.dark { 0.3 } else if small { 0.62 } else if span < 5.0 { 0.34 } else { 0.2 });
        // The fine road lines of a town come from the pack; from farther off the numbered roads of the storm map.
        if let Some(geo) = assets.roads.as_ref().filter(|_| span < 9.0) {
            let b = [bw, bs, be, bn];
            for (i, l) in [Layer::StateRoad, Layer::Highway, Layer::Interstate].into_iter().enumerate() {
                let i = 2 - i;
                let from = [9.0, 3.6, 1.8][i];
                if span >= from { continue }
                let list = geo.lines(l, b);
                let mut drawn = Vec::new();
                for (label, points) in &list {
                    let parts = cut(points);
                    if i < 2 && !label.is_empty() {
                        // A scrap of a road has no number.
                        for p in parts.iter().filter(|p| extent(p) > 60.0 * u) { if let Some(m) = p.iter().filter(|m| m.0 > 30.0 && m.1 > 30.0 && m.0 < nx as f32 - 30.0 && m.1 < ny as f32 - 30.0).nth(p.len() / 3) { shields.push(Shield { x: m.0, y: m.1, label: (*label).to_owned(), interstate: i == 0 }) } }
                    }
                    if !streets { drawn.extend(parts) }
                }
                let w = [2.0, 1.4, 1.0][i] * u;
                lay(&drawn, w + 1.8 * u, 1.0, theme.road_case, 0.4);
                lay(&drawn, w, 1.0, theme.road[i], [0.95, 0.85, 0.8][i]);
            }
        }
        if streets {
            let roads = [of(pack::ROAD), of(pack::ROAD2)].concat();
            lay(&roads, 3.0 * u, 1.0, theme.road_case, 0.55);
            lay(&roads, 1.3 * u, 1.0, hex("#7d6a5c"), 0.85);
        }
        // The outline of a pond of a few pixels would be a speck; its water stays. In a town the canals' banks give way.
        let near = km < 0.08;
        let shores: Vec<Line> = of(pack::SHORE).into_iter().filter(|l| long(l, if near { 60.0 } else { 14.0 } * u)).collect();
        lay(&shores, 0.8 * u, 1.0, theme.shore, if near { 0.3 } else { 0.45 });
        let borders = of(pack::STATE);
        let thin = if span > 45.0 { 0.75 } else { 1.0 };
        if !world {
            if span < 40.0 { lay(&borders, 3.6 * u, 2.0 * u, theme.halo, 0.35) }
            lay(&borders, 1.35 * u * thin, 1.0, theme.line, if theme.dark { 0.85 } else { 0.72 });
        }
        // An islet or a gap of a few pixels keeps its colour but gets no line of its own: a hundred of them would be black.
        let coast: Vec<Line> = of(pack::COAST).into_iter().filter(|l| { let closed = l.len() > 2 && l[0] == l[l.len() - 1]; !closed || long(l, if near { 40.0 } else { 6.0 } * u) }).collect();
        if !world && !near { lay(&coast, 3.4 * u, 2.6 * u, theme.halo, 0.42) }
        lay(&coast, if near { 0.9 } else { 1.45 * thin } * u, 1.0, theme.shore, if world { 0.75 } else if near { 0.5 } else { 0.92 });
        lay(&of(pack::COUNTRY), if world { 0.9 } else { 1.9 * thin } * u, 1.0, theme.line, if world { 0.45 } else { 0.85 });

        let mut towns = match &assets.ground { Some(g) => pack::places(g, bw.max(-180.0), be.min(180.0), bs, bn)?, None => Vec::new() };
        let zone = view.inverse(nx as f64 * 0.5, ny as f64 * 0.5).map_or(String::new(), |(dx, cy)| {
            let cx = dx + lon0;
            let far = |p: &pack::Place| ((p.lon - cx) * cy.to_radians().cos()).powi(2) + (p.lat - cy).powi(2);
            towns.iter().filter(|p| !p.zone.is_empty()).min_by(|a, b| far(a).total_cmp(&far(b))).map_or(String::new(), |p| p.zone.clone())
        });
        towns.truncate(6000);
        Ok(Self { view, u, theme, km, span, world, places, under, water, lake, sun, high: relief, lines, towns, shields, zone })
    }
    pub fn px(&self, lon: f64, lat: f64) -> Option<(f32, f32)> {
        let (x, y) = self.view.place(lon, lat)?;
        let (x, y) = (x as f32, y as f32);
        (x >= 0.0 && y >= 0.0 && x < self.view.w as f32 && y < self.view.h as f32).then_some((x, y))
    }
}

/// Light from the north-west on a plane of heights. Slopes are stretched so that this picture's ground reads, more
/// where it is flat, and soft-limited so that a cliff does not go black. Level ground is exactly 1.
fn shade(z: &[f32], water: &[f32], nx: usize, ny: usize, meters: f32) -> Vec<f32> {
    let wide = ink::blur(z, nx, ny, (nx / 500).max(2));
    let slope = |z: &[f32], x: usize, y: usize| {
        let at = |x: usize, y: usize| z[y * nx + x];
        let (l, r) = (x.saturating_sub(1), (x + 1).min(nx - 1));
        let (u, d) = (y.saturating_sub(1), (y + 1).min(ny - 1));
        let gx = (at(r, u) + 2.0 * at(r, y) + at(r, d) - at(l, u) - 2.0 * at(l, y) - at(l, d)) / 8.0 / meters;
        let gy = (at(l, d) + 2.0 * at(x, d) + at(r, d) - at(l, u) - 2.0 * at(x, u) - at(r, u)) / 8.0 / meters;
        (gx, gy)
    };
    let mut steep = [Vec::new(), Vec::new()];
    for y in (2..ny.saturating_sub(2)).step_by(5) { for x in (2..nx.saturating_sub(2)).step_by(5) {
        let (g, k) = (slope(&wide, x, y), water[y * nx + x]);
        if !(0.01..=0.99).contains(&k) { steep[usize::from(k > 0.5)].push(g.0.hypot(g.1)) }
    } }
    let mut factor = [1f32; 2];
    for (k, s) in steep.iter_mut().enumerate() {
        if s.len() > 50 {
            let n = s.len() * 93 / 100;
            let (_, v, _) = s.select_nth_unstable_by(n, f32::total_cmp);
            factor[k] = (0.42 / v.max(1e-6)).clamp(0.8, if k == 0 { 110.0 } else { 60.0 });
        }
    }
    let sun = (-0.5f32, -0.5f32, 0.7071f32);
    let mut out = vec![1f32; nx * ny];
    out.par_chunks_mut(nx).enumerate().for_each(|(y, row)| for (x, o) in row.iter_mut().enumerate() {
        let (a, b, w) = (slope(z, x, y), slope(&wide, x, y), water[y * nx + x]);
        let s = factor[0] * (1.0 - w) + factor[1] * w;
        // The wide forms carry the picture, the fine ones the grain.
        let (fine, broad) = if w > 0.5 { (0.15, 0.85) } else { (0.42, 0.58) };
        let g = ((a.0 * fine + b.0 * broad) * s, (a.1 * fine + b.1 * broad) * s);
        let m = g.0.hypot(g.1);
        let soft = if m > 1e-6 { (m / 1.1).tanh() * 1.1 / m } else { 1.0 };
        let g = (g.0 * soft, g.1 * soft);
        *o = (-g.0 * sun.0 - g.1 * sun.1 + sun.2) / (1.0 + g.0 * g.0 + g.1 * g.1).sqrt() / sun.2;
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn level_ground_leaves_a_colour_alone() {
        assert_eq!(lit([0.2, 0.5, 0.7], 1.0), [0.2, 0.5, 0.7]);
        assert!(shade(&vec![30.0; 400], &vec![0.0; 400], 20, 20, 1000.0).iter().all(|v| (v - 1.0).abs() < 1e-5));
    }
}
