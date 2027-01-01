//! The style behind every other door: a finished map of the product table is handed here just before it is drawn.
use crate::draw::{Arrows, Cells, Field, Lines, Marks, Name, Panel, Pool, Trace};
use crate::ground::Terrain;
use crate::hold::{Hold, Spot};
use crate::look::{self, Look, Scale};
use crate::manner::Manner;
use crate::page::{self, Plan, Words};
use crate::scene::{Scene, Theme, Wish};
use crate::{Assets, when};
use image::RgbaImage;
use rustwx_fast::field::Fit as Placing;
use rustwx_fields::fit::{Fit, dusted, says_something};
use rustwx_fields::auto;
use rustwx_fast::{Mode, Projection, View};
use rustwx_render::{MapRenderRequest, ResolvedProjection, atlas_hook::{Painter, SheetWords}};
use std::sync::{Arc, Mutex, OnceLock};

/// Things made once and used by many maps. Whoever comes while one is being made waits for it.
struct Kept<T> { most: usize, list: Mutex<Vec<(String, Slot<T>)>> }
type Slot<T> = Arc<OnceLock<Result<Arc<T>, String>>>;
impl<T: Send + Sync> Kept<T> {
    fn new(most: usize) -> Self { Self { most, list: Mutex::new(Vec::new()) } }
    fn get(&self, key: String, make: impl FnOnce() -> Result<T, String> + Send) -> Result<Arc<T>, String> {
        let slot = {
            let mut l = self.list.lock().map_err(|e| e.to_string())?;
            if let Some(k) = l.iter().position(|s| s.0 == key) { let s = l.remove(k); l.push(s) } else {
                if l.len() >= self.most { l.remove(0); }
                l.push((key, Slot::default()));
            }
            l[l.len() - 1].1.clone()
        };
        slot.get_or_init(|| apart(make).map(Arc::new)).clone()
    }
}
/// Work that others wait for runs on threads of its own: a waiting thread of the common pool can neither help nor hold it up.
fn apart<T: Send>(work: impl FnOnce() -> Result<T, String> + Send) -> Result<T, String> {
    static POOL: OnceLock<Option<rayon::ThreadPool>> = OnceLock::new();
    let n = rayon::current_num_threads();
    let Some(pool) = POOL.get_or_init(|| rayon::ThreadPoolBuilder::new().num_threads(n).build().ok()) else { return work() };
    std::thread::scope(|s| s.spawn(|| pool.install(work)).join()).map_err(|_| "the ground of a map could not be made".to_owned())?
}
/// A grid on a map, worked out once for all fields on it.
struct Stand { cells: Cells, fit: Placing }

pub struct Door {
    pub assets: Assets,
    pub manner: Manner,
    pub dark: Option<bool>,
    pub cells: bool,
    pub safe: bool,
    /// Only these products take the look, by name; all of them when it is empty.
    pub only: Vec<String>,
    /// These keep the ordinary maps: the user set their scale; and `none` leaves all of them.
    pub plain: Vec<String>,
    pub none: bool,
    /// The page has the size that was asked for; else its width is the style's and its height follows the region.
    pub fixed: bool,
    /// The scales a run has taken so far, for rows without levels of their own.
    pub hold: Hold,
    /// Lines and names for every map.
    pub traces: Vec<Trace>,
    /// What the maps are of, in place of the model's name: a storm.
    pub run: Option<String>,
    pub names: Vec<Name>,
    /// Towns for maps without a ground pack, most people first, and what says in words where a place (latitude,
    /// longitude) is: a map of a few miles often has no town of its own.
    pub towns: Vec<rustwx_render::relief::pack::Place>,
    pub whereabouts: Option<fn(f64, f64) -> Option<String>>,
    scenes: Kept<Scene>,
    stands: Kept<Stand>,
    ground: Mutex<Vec<Arc<Terrain>>>,
}
impl Door {
    pub fn new(assets: Assets, manner: Manner, dark: Option<bool>, cells: Option<bool>) -> Self {
        Self { assets, manner, dark: dark.or(manner.dark), cells: cells.unwrap_or(manner.cells), safe: false, only: Vec::new(), plain: Vec::new(), none: false, fixed: false, hold: Hold::default(), traces: Vec::new(), names: Vec::new(), run: None, towns: Vec::new(), whereabouts: None, scenes: Kept::new(5), stands: Kept::new(4), ground: Mutex::default() }
    }
    /// One ground serves all maps of the same view.
    #[allow(clippy::too_many_arguments)]
    pub fn scene(&self, proj: Projection, bounds: [f64; 4], w: usize, h: usize, u: f32, dark: bool, wish: Wish) -> Result<Arc<Scene>, String> {
        self.on(View::new(proj, bounds, w, h)?, u, dark, wish)
    }
    fn on(&self, view: View, u: f32, dark: bool, wish: Wish) -> Result<Arc<Scene>, String> {
        // Of the terrains told so far the one that lies nearest.
        let mid = view.inverse(view.w as f64 * 0.5, view.h as f64 * 0.5).map(|p| (p.0 + view.proj.lon0(), p.1));
        let own = mid.and_then(|m| self.ground.lock().ok()?.iter().rev().min_by(|a, b| a.far(m.0, m.1).total_cmp(&b.far(m.0, m.1))).cloned());
        let key = format!("{:?} {:?} {} {} {u} {dark} {} {} {} {:?}", view.proj, view.corner(), view.w, view.h, wish.quiet, wish.town_scale, wish.flat_sea, own.as_ref().map(|t| t.key));
        self.scenes.get(key, || {
            let mut scene = Scene::on(&self.assets, view, u, Theme::of(self.manner, dark), wish, own.as_deref())?;
            if scene.towns.is_empty() { scene.towns = self.towns.iter().filter(|p| scene.px(p.lon, p.lat).is_some()).cloned().collect() }
            Ok(scene)
        })
    }
}
/// The page and the view of a finished map: the region it shows, whole, in the projection of the model.
fn layout(r: &MapRenderRequest, n: usize, bounds: [f64; 4], m: &Manner, fixed: bool) -> Result<(Plan, View, Option<ResolvedProjection>), String> {
    let (gw, gh) = (r.width as usize, r.height as usize);
    if let Some((p, proj, b)) = region(r) {
        let (dx, dy) = (b[1] - b[0], b[3] - b[2]);
        let plan = if fixed { Plan::sized(gw, gh, n, n > 1, true, m.words, m.size)? } else if m.page.0 > m.page.1 { Plan::row(m.page.0, dy / dx, n, m.words, m.size)? } else { Plan::sized(m.page.0, m.page.1, n, n > 1, true, m.words, m.size)? };
        let [_, _, w, h] = plan.maps[0];
        let k = (w as f64 / dx).min(h as f64 / dy);
        let corner = [(b[0] + b[1]) * 0.5 - w as f64 * 0.5 / k, (b[2] + b[3]) * 0.5 + h as f64 * 0.5 / k];
        return Ok((plan, View::exact(proj, corner, k, w, h), Some(p)));
    }
    let proj = if bounds[1] - bounds[0] > 300.0 { Projection::EqualEarth { lon0: (bounds[0] + bounds[1]) * 0.5 } } else { Projection::for_bounds(bounds) };
    let (pw, ph) = if fixed { (gw, gh) } else { m.page };
    let plan = Plan::sized(pw, ph, n, n > 1, true, m.words, m.size)?;
    let [_, _, w, h] = plan.maps[0];
    Ok((plan, View::new(proj, bounds, w, h)?, None))
}
/// The model's projection and the box of its plane (west, east, south, north, in earth radii) that the map shows.
fn region(r: &MapRenderRequest) -> Option<(ResolvedProjection, Projection, [f64; 4])> {
    let p = r.resolved_projection?;
    let proj = crate::place::taken(&p)?;
    let g = &r.field.grid;
    let (nx, ny) = (g.shape.nx, g.shape.ny);
    let on = |k: usize| {
        let (la, lo) = (f64::from(g.lat_deg[k]), f64::from(g.lon_deg[k]));
        let q = proj.forward((lo - proj.lon0() + 180.0).rem_euclid(360.0) - 180.0, la);
        (la.is_finite() && lo.is_finite()).then_some((q.0, q.1))
    };
    let rim = (0..nx).flat_map(|i| [i, (ny - 1) * nx + i]).chain((0..ny).flat_map(|j| [j * nx, j * nx + nx - 1]));
    let mut b = rim.filter_map(on).fold([f64::MAX, f64::MIN, f64::MAX, f64::MIN], |b, q| [b[0].min(q.0), b[1].max(q.0), b[2].min(q.1), b[3].max(q.1)]);
    // The cells of the rim are shown whole.
    let half = ((b[1] - b[0]) / (nx - 1) as f64 * 0.5, (b[3] - b[2]) / (ny - 1) as f64 * 0.5);
    b = [b[0] - half.0, b[1] + half.0, b[2] - half.1, b[3] + half.1];
    // A part of the grid that was asked for: the frame of the present map, which counts in the same plane by other measures.
    if let Some(d) = r.projected_domain.as_ref().filter(|d| d.x.len() == nx * ny) {
        let (i, j) = (0, nx * ny - 1);
        let (s, t) = (on(i)?, on(j)?);
        let (kx, ky) = ((t.0 - s.0) / (d.x[j] - d.x[i]), (t.1 - s.1) / (d.y[j] - d.y[i]));
        let (x, y) = (|v: f64| s.0 + (v - d.x[i]) * kx, |v: f64| s.1 + (v - d.y[i]) * ky);
        let c = [b[0].max(x(d.extent.x_min)), b[1].min(x(d.extent.x_max)), b[2].max(y(d.extent.y_min)), b[3].min(y(d.extent.y_max))];
        if c.iter().all(|v| v.is_finite()) && c[1] > c[0] && c[3] > c[2] { b = c }
    }
    (b.iter().all(|v| v.is_finite()) && b[1] > b[0] && b[3] > b[2] && b[1] - b[0] < 3.0 && b[3] - b[2] < 3.0).then_some((p, proj, b))
}
pub fn wish(l: &Look) -> Wish { Wish { quiet: l.quiet, town_scale: l.town_scale, flat_sea: l.opaque && !l.sea } }
fn unit(u: &str) -> &str { match u { "degF" => "°F", "degC" => "°C", "in" => "inches", "ft" => "feet", u => u } }

/// The colours of today's table for a product that has no row of its own.
fn borrowed(r: &MapRenderRequest) -> Result<(Look, Scale), String> {
    let c = rustwx_render::build_colormap(&r.scale, rustwx_render::ColormapBuildOptions { render_density: r.render_density, legend: r.legend });
    let hexed = |c: &rustwx_render::Rgba| format!("#{:02x}{:02x}{:02x}", c.r, c.g, c.b);
    let mut stops: Vec<(f32, String)> = Vec::new();
    for (k, col) in c.colors.iter().enumerate() { let v = c.levels[k] as f32; if stops.last().is_none_or(|s| v > s.0) { stops.push((v, hexed(col))) } }
    let end = c.levels[c.colors.len()] as f32;
    if let Some(l) = stops.last().cloned() { if end > l.0 { stops.push((end, l.1)) } }
    // Six to a dozen round numbers over the levels; where they are far from even, the levels themselves.
    let (a, b) = (stops[0].0, stops[stops.len() - 1].0);
    let step = [0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 25.0, 50.0, 100.0, 200.0, 250.0, 500.0, 1000.0, 2000.0, 5000.0].into_iter().find(|s| (b - a) / s <= 12.0).unwrap_or(b - a);
    let gaps = stops.windows(2).map(|w| w[1].0 - w[0].0).fold((f32::MAX, 0f32), |g, d| (g.0.min(d), g.1.max(d)));
    let ticks: Vec<f32> = if gaps.1 > gaps.0 * 3.0 { Vec::new() } else { (0..13).map(|k| (a / step).ceil() * step + k as f32 * step).filter(|v| *v <= b).collect() };
    let l = Look {
        unit: unit(&r.field.units).to_owned(), steps: true, ticks,
        clear: c.mask_below.map(|v| v as f32), solid: c.mask_below.map(|v| v as f32), opaque: c.mask_below.is_none(), ..Look::default()
    };
    let s = Scale::new(&l_with(&l, stops.clone()))?;
    Ok((l_with(&l, stops), s))
}
/// The ordinary maps count a stored variable in thousandths or millions by the largest value of the frame and say so in
/// its unit, "1e-9 mm": the power, and the unit without it. Undone, all frames of a run have one unit.
fn power(units: &str) -> (i32, &str) {
    let (first, rest) = units.trim().split_once(' ').unwrap_or((units.trim(), ""));
    first.strip_prefix("1e").and_then(|p| p.parse().ok()).map_or((0, units), |p| (p, rest))
}
/// "flashes km^-2 (5 min)^-1" as people write it; an index has no unit.
fn said(units: &str) -> String {
    match units { "flashes km^-2 (5 min)^-1" => "flashes/km²/5 min", "flashes s^-1 cell^-1" => "flashes/s", "index" | "hPa m s^-1" => "", u => u }.to_owned()
}
/// The row for a map of the product list, by its name or by the first words of its title, and what its values are
/// multiplied by, and what is added then, to stand in the row's unit.
fn row(slug: &str, title: &str, units: &str) -> Option<(Look, (f64, f64))> {
    const TITLES: [(&str, &str); 13] = [
        ("2 m temperature", "temperature_2m"), ("2 m dew", "dewpoint_2m"), ("composite reflectivity", "radar_echo"), ("1 km", "radar_echo"), ("snow depth", "snow_depth"),
        ("total snowfall", "snowfall"), ("total qpf", "rain_total"), ("total precip", "rain_total"), ("10 m wind speed", "wind10"), ("10 m wind gust", "wind_gust"),
        ("precipitable water", "precipitable_water"), ("2-5 km updraft helicity", "updraft_helicity"), ("significant wave height", "waves"),
    ];
    let title = title.to_lowercase();
    let l = look::look(slug).or_else(|_| look::look(&name_of(&title))).ok().or_else(|| TITLES.iter().find(|t| title.starts_with(t.0)).and_then(|t| look::look(t.1).ok()))?;
    let units = units.split(',').next().unwrap_or("").trim();
    let k = f64::from(l.factor.unwrap_or(1.0));
    match look::table().ok()?.units.turn(units, &l.unit, l.difference) {
        Some(by) => Some((l, (by.0 * k, by.1))),
        // A row that names no unit takes the numbers as they come; the unit is said if it says something.
        None if l.unit.is_empty() && !l.loose() => Some((Look { unit: if l.classes.is_empty() { said(units) } else { String::new() }, ..l }, (k, 0.0))),
        None => None,
    }
}
/// A title as the name of a product: "500 hPa Height / Winds" is `500mb_height_winds`.
fn name_of(title: &str) -> String {
    let plain = title.split(" (").next().unwrap_or("").to_lowercase().replace("hpa", "mb");
    let mut out = String::new();
    for w in plain.split(|c: char| !c.is_ascii_alphanumeric()).filter(|w| !w.is_empty()) {
        if !out.is_empty() && !(matches!(w, "m" | "km" | "mb") && out.ends_with(|c: char| c.is_ascii_digit())) { out.push('_') }
        out.push_str(w);
    }
    out
}
/// What stands over the map: the field that has the colours, with its own unit, and what the lines are.
fn heading(title: &str, l: &Look, known: bool, lines: &[f64]) -> String {
    let with = |t: &str| match l.short_unit() { "" | "1" => t.to_owned(), u if t.ends_with(&format!("({u})")) => t.to_owned(), u => format!("{t} ({u})") };
    if title.is_empty() { return with(&l.title) }
    // Hours a window or a total runs over stand in the title of the map alone.
    let hours = |t: &str| t.split_whitespace().zip(t.split_whitespace().skip(1)).any(|(a, b)| a.ends_with(|c: char| c.is_ascii_digit()) && b.trim_matches(|c: char| !c.is_alphanumeric()) == "h") || t.contains("since") || t.contains("Since");
    let own = known && l.products.len() == 1 && !l.title.is_empty() && !hours(title);
    let low = title.to_lowercase();
    // Lines between 850 and 1100 are the pressure at the sea, whatever the title says of them.
    let sea = !lines.is_empty() && lines.iter().all(|v| (850.0..=1100.0).contains(v)) && !low.contains("height");
    let more = if lines.is_empty() { "" } else if low.contains("helicity") && title.contains('/') { ", Rotation Outlined" } else if low.contains("height") && title.contains('/') { ", Height Lines (dam)" } else if sea { ", Pressure Lines (mb)" } else if lines == [40.0] { ", 40 dBZ Echo Outlined" } else { "" };
    let name = if !title.contains('/') { with(&if own { l.title.clone() } else { plain(title) }) } else if known {
        // "1 km Reflectivity / Updraft Helicity" shares its colours with other maps and keeps its own name; the colours of "Height / Winds" are the wind.
        let part = plain(title.split('/').next().unwrap_or(title));
        let word = l.title.split(" (").next().unwrap_or("").rsplit(' ').next().unwrap_or("");
        with(if l.products.len() > 1 && !word.is_empty() && part.ends_with(word) { &part } else { &l.title })
    } else { return title.replace("hPa", "mb") };
    format!("{name}{more}")
}
/// A title of the present maps without its unit and in the words of this style.
fn plain(title: &str) -> String {
    let unit = |t: &str| t.len() < 24 && !t.contains("experimental") && !t.chars().next().is_some_and(|c| c.is_ascii_digit());
    let t = match (title.rfind(" ("), title.ends_with(')')) { (Some(k), true) if unit(&title[k + 2..title.len() - 1]) => &title[..k], _ => title };
    t.replace("hPa", "mb").replace("Dewpoint", "Dew Point").replace(" AGL", "").replace("Winds", "Wind").replace(" (max since last frame)", ", Highest since the Last Map").trim().to_owned()
}
/// "500 hPa Height (hex 6.9-3 km)" as the field and the model in brackets.
fn apart_from_model(title: &str) -> (String, String) {
    match (title.find(" ("), title.find(')')) {
        (Some(a), Some(b)) if b > a && title[a..b].contains("km") => (format!("{}{}", &title[..a], &title[b + 1..]), title[a + 2..b].to_owned()),
        _ => (title.to_owned(), String::new()),
    }
}
fn l_with(l: &Look, stops: Vec<(f32, String)>) -> Look { Look { stops, ..l.clone() } }

fn by_kelvin(units: &str) -> bool { units.split(',').next().is_some_and(|u| u.trim() == "K") }
/// What a steady bar shows of these values: between two of its ticks, with a fifth of their span more below and above.
fn room(l: &Look, values: &[f32]) -> Vec<f32> {
    let (a, b) = values.iter().filter(|v| v.is_finite()).fold((f32::MAX, f32::MIN), |e, v| (e.0.min(*v), e.1.max(*v)));
    let (Some(first), Some(last)) = (l.stops.first(), l.stops.last()) else { return Vec::new() };
    if a > b { return vec![first.0, last.0] }
    let more = ((b - a) * 0.2).max(l.tick.unwrap_or(0.0) * 0.5);
    let step = l.tick.unwrap_or((last.0 - first.0) / 20.0);
    vec![(((a - more) / step).floor() * step).clamp(first.0, last.0), (((b + more) / step).ceil() * step).clamp(first.0, last.0)]
}
/// The row of a map, its colours fitted to these values, and what the values are in its unit. The rows come from the
/// field table; a variable without one gets a row from its own values, a product without one the colours it has today.
fn dressed(r: &MapRenderRequest, slug: &str, title: &str, hold: &Hold) -> Result<(Look, Option<Vec<f32>>, bool), String> {
    let table = look::table()?;
    let g = &r.field.grid;
    // A map without a name of its own is known by its title.
    let name = if slug.is_empty() { name_of(title) } else { slug.to_owned() };
    let at = Spot { name: &name, lat: &g.lat_deg, lon: &g.lon_deg, nx: g.shape.nx, ny: g.shape.ny };
    let (tenth, units) = power(&r.field.units);
    let counted: Option<Vec<f32>> = (tenth != 0).then(|| { let k = 10f64.powi(tenth); r.field.values.iter().map(|v| (f64::from(*v) * k) as f32).collect() });
    let values = counted.as_deref().unwrap_or(&r.field.values);
    // Where the file is silent the table knows the unit: `PRECIPFR [mm]`.
    let given = table.product(slug).filter(|_| table.units.silent(units)).and_then(|l| l.given.values().next()).map(|g| g.unit.as_str());
    let units = given.unwrap_or(units);
    // A temperature of 0 K is a place the model left empty, not 460 below zero.
    let empty = |v: f32| by_kelvin(units) && v == 0.0;
    let turned = |by: (f64, f64)| (tenth != 0 || by != (1.0, 0.0)).then(|| values.iter().map(|v| if by.1 != 0.0 && empty(*v) { f32::NAN } else { (f64::from(*v) * by.0 + by.1) as f32 }).collect::<Vec<f32>>());
    let size = |l: &Look, v: Option<Vec<f32>>| if l.magnitude { Some(v.unwrap_or_else(|| values.to_vec()).into_iter().map(f32::abs).collect()) } else { v };
    let kinds = |l: &Look| l.classes.is_empty() && l.loose() && l.ramp == "codes";
    if let Some(l) = table.product(slug).filter(|l| kinds(l)) {
        if let Some(classes) = numbered(values) { return Ok((Look { classes, ramp: String::new(), opaque: true, ..l.clone() }.finished(table)?, None, true)) }
    }
    if let Some((l, by)) = row(slug, title, units) {
        // A row that leaves unit and levels open is finished from the values, thousandths counted as such.
        if !(l.unit.is_empty() && l.loose() && !matches!(units, "" | "1")) {
            let v = size(&l, turned(by));
            if !l.loose() {
                let l = if l.steady && l.range.is_none() {
                    let f = hold.fit(&at, "the range of the bar", v.as_deref().unwrap_or(values), false, |x| Ok(Fit { by: (1.0, 0.0), levels: room(&l, x), ..Fit::default() }))?;
                    Look { range: f.levels.first().copied().zip(f.levels.last().copied()).filter(|r| r.0 < r.1), ..l }
                } else { l };
                return Ok((l, v, true));
            }
            let shown = v.as_deref().unwrap_or(values);
            let f = hold.fit(&at, &format!("{units} as {} {}", l.unit, l.ramp), shown, !says_something(shown, l.least), |x| Ok(Fit::of(&l.fitted(table, x)?, "", (1.0, 0.0))))?;
            return Ok((f.onto(&l, table)?, v, true));
        }
    }
    if slug.starts_with("var_") || table.product(slug).is_some_and(|l| l.unit.is_empty() && l.loose()) {
        let named = table.product(slug);
        let words = named.map_or(title, |l| l.title.as_str());
        let words = if words.is_empty() { slug.trim_start_matches("var_") } else { words };
        let units = said(units.split(',').next().unwrap_or(""));
        let least = named.and_then(|n| n.least);
        let f = hold.fit(&at, &units, values, !says_something(values, least), |x| {
            let (mut l, by) = auto::row(table, &auto::Unknown { name: slug, unit: &units, long: words, change: false }, &dusted(x, least))?;
            if let Some(n) = named.filter(|n| !n.ramp.is_empty() && l.two_sided.is_empty() && l.classes.is_empty()) { l.ramp = n.ramp.clone() }
            // Dust is not drawn either: the bar begins above it.
            if let (Some(x), [a, b, ..]) = (least.map(|x| (f64::from(x) * by.0) as f32), &mut l.levels[..]) { if l.clear.is_some() && *a < x && x < *b { *a = x; l.clear = Some(x) } }
            Ok(Fit::of(&l, "", by))
        })?;
        let l = Look { products: vec![slug.to_owned()], title: words.to_owned(), dark: named.is_some_and(|n| n.dark && f.two_sided.is_empty() && f.classes.is_empty()), ..Look::default() };
        return Ok((f.onto(&l, table)?, turned(f.by), true));
    }
    let (l, _) = borrowed(r)?;
    eprintln!("look: no row for {slug} in {:?}; it has the colors of the ordinary map", r.field.units);
    Ok((l, None, false))
}
/// Classes for whole numbers that stand for kinds: a colour each, and the number as its name.
fn numbered(values: &[f32]) -> Option<Vec<(f32, String, String)>> {
    const COLORS: [&str; 24] = [
        "#2f8f4e", "#e0a83a", "#4f8fe0", "#d0503a", "#8f5fc0", "#66bfae", "#b9a26a", "#e07ab0", "#5a6a3a", "#f0e07a",
        "#35507a", "#a8d47a", "#9a4a2a", "#a8c8f0", "#c8b4e0", "#1f7f8f", "#f0b48a", "#7a7a7a", "#6a2a4a", "#d8d8c8",
        "#ffffff", "#6fb7e8", "#b0c4a0", "#c03a6a",
    ];
    if values.iter().any(|v| v.is_finite() && (*v != v.round() || v.abs() > 1000.0)) { return None }
    let (a, b) = values.iter().filter(|v| v.is_finite()).fold((i32::MAX, i32::MIN), |e, v| (e.0.min(*v as i32), e.1.max(*v as i32)));
    if a > b || b - a > 60 { return None }
    // The colour hangs on the number, so that two times of a run agree; the bar names those that are there.
    Some((a..=b).map(|v| (v as f32, COLORS[v.rem_euclid(24) as usize].to_owned(), v.to_string())).collect())
}

impl Painter for Door {
    fn wants_terrain(&self) -> bool { true }
    fn terrain(&self, nx: usize, ny: usize, lat: &[f32], lon: &[f32], metres: Vec<f32>) {
        match (Terrain::new(nx, ny, lat, lon, metres), self.ground.lock()) {
            (Ok(t), Ok(mut l)) => if !l.iter().any(|o| o.key == t.key) { if l.len() > 7 { l.remove(0); } l.push(Arc::new(t)) },
            (Err(e), _) => eprintln!("look: maps are drawn without the run's own terrain: {e}"),
            _ => {}
        }
    }
    fn word(&self, slug: &str) -> Option<String> { self.takes(slug).then(|| self.manner.name.to_owned()) }
    fn paint(&self, r: &MapRenderRequest) -> Result<Option<Picture>, String> {
        let slug = r.drawn_as.as_deref().or(r.field.product.as_named()).unwrap_or("").to_owned();
        if !self.takes(&slug) { return Ok(None) }
        let g = &r.field.grid;
        if r.rgba_grid.is_some() || r.mesh_cells.is_some() || r.member_plan.is_some() || g.lat_deg.is_empty() || g.shape.nx < 2 || g.shape.ny < 2 {
            eprintln!("look: {slug} is a sheet or a picture of colours; it keeps the ordinary style");
            return Ok(None);
        }
        let said: Vec<&str> = [&r.subtitle_left, &r.subtitle_center, &r.subtitle_right].into_iter().flatten().map(String::as_str).collect();
        self.draw(&[&slug], &[r], r.title.as_deref().unwrap_or(""), &said, Vec::new()).map(Some)
    }
    /// The kinds of precipitation are one map of kinds; layers of clouds stand side by side.
    fn sheet(&self, slug: &str, members: &[MapRenderRequest], words: SheetWords<'_>) -> Result<Option<Picture>, String> {
        if !self.takes(slug) || members.is_empty() { return Ok(None) }
        let said = [words.left, words.right];
        if slug == "precipitation_type" {
            // The codes of the row: 1 rain, 2 snow, 3 sleet, 4 freezing rain; the one that matters most wins a cell.
            let mut one = members[0].clone();
            one.field.values.iter_mut().for_each(|v| if v.is_finite() { *v = 0.0 });
            for (name, code) in [("rain", 1.0), ("snow", 2.0), ("ice_pellets", 3.0), ("freezing_rain", 4.0)] {
                let Some(m) = words.slugs.iter().position(|p| *p == format!("categorical_{name}")).and_then(|k| members.get(k)) else { return Ok(None) };
                for (o, v) in one.field.values.iter_mut().zip(&m.field.values) { if *v >= 0.5 { *o = code } }
            }
            one.field.units = String::new();
            one.contours.clear();
            one.wind_barbs.clear();
            return self.draw(&[slug], &[&one], "Precipitation Type", &said, Vec::new()).map(Some);
        }
        if members.len() > 3 || words.slugs.len() != members.len() { return Ok(None) }
        self.draw(words.slugs, &members.iter().collect::<Vec<_>>(), words.title, &said, words.labels.to_vec()).map(Some)
    }
}
type Picture = (RgbaImage, Option<rustwx_render::PanelGeoReference>);
impl Door {
    fn takes(&self, slug: &str) -> bool { !self.none && !self.plain.iter().any(|n| n == slug) && (self.only.is_empty() || self.only.iter().any(|n| n == slug)) }
    /// One to three maps of one region on a page.
    fn draw(&self, slugs: &[&str], maps: &[&MapRenderRequest], full: &str, said: &[&str], captions: Vec<String>) -> Result<Picture, String> {
        let r = maps[0];
        let g = &r.field.grid;
        let mut dress = Vec::with_capacity(maps.len());
        for (m, slug) in maps.iter().zip(slugs) {
            let (look, turned, known) = dressed(m, slug, full, &self.hold)?;
            let mut look = look.on(self.dark.unwrap_or(look.dark));
            if self.safe { look = look::safe(&look) }
            if self.manner.bands { look = look::banded(&look)? }
            let scale = Scale::new(&look)?;
            dress.push((look, scale, turned, known));
        }
        let first = &dress[0].0;
        let dark = self.dark.unwrap_or(first.dark);
        let bounds = match r.geographic_bounds {
            Some(b) => [b.0, b.1, b.2, b.3],
            None => {
                let e = |v: &[f32]| v.iter().filter(|x| x.is_finite()).fold((f64::MAX, f64::MIN), |e, x| (e.0.min(f64::from(*x)), e.1.max(f64::from(*x))));
                let (lo, la) = (e(&g.lon_deg), e(&g.lat_deg));
                [lo.0, lo.1, la.0, la.1]
            }
        };
        let (plan, view, projection) = layout(r, maps.len(), bounds, &self.manner, self.fixed)?;
        let scene = self.on(view, plan.u, dark, wish(first))?;
        let (n, mid) = (g.lat_deg.len(), g.lat_deg.len() / 2);
        let place = |k: usize| (g.lat_deg[k].to_bits(), g.lon_deg[k].to_bits());
        // The grid's place follows the view, not the ground's colours.
        let at = format!("{:?} {:?} {} {} {} {} {:?}", scene.view.proj, scene.view.corner(), scene.view.w, scene.view.h, g.shape.nx, g.shape.ny, [place(0), place(mid), place(n - 1), place(g.shape.nx - 1)]);
        let stand = self.stands.get(at, || {
            let cells = Cells::rows(&scene, g.shape.nx, g.shape.ny, &g.lat_deg, &g.lon_deg, Pool::Mean)?;
            let fit = cells.place(&scene).fit();
            Ok(Stand { cells, fit })
        })?;
        let grids: Vec<Cells> = dress.iter().map(|d| stand.cells.taking(if d.0.classes.is_empty() { Pool::of(&d.0) } else { Pool::Max })).collect();
        let placed: Vec<_> = grids.iter().map(|c| c.place_again(&scene, &stand.fit)).collect();
        let paint = |c: &rustwx_render::Color| [f32::from(c.r) / 255.0, f32::from(c.g) / 255.0, f32::from(c.b) / 255.0];
        let panels: Vec<Panel> = maps.iter().enumerate().map(|(k, m)| {
            let (look, scale, turned, _) = &dress[k];
            let (cells, placed) = (&grids[k], &placed[k]);
            let lines = m.contours.iter().map(|c| {
                // Dark lines of today's table would drown in a dark ground.
                let mut ink = paint(&c.color);
                if scene.theme.dark && ink.iter().sum::<f32>() < 1.2 { ink = scene.theme.ink }
                // On the storm's own map the outline lies over the strongest colours of the echo.
                let (ink, width) = if slugs[k] == "nest_reflectivity" { ([0.05, 0.07, 0.10], 3.4) } else { (ink, (c.width as f32).clamp(1.0, 3.0)) };
                Lines { placed, values: cells.mean(&c.data), levels: c.levels.iter().map(|v| *v as f32).collect(), step: 0.0, every: 1, color: ink, width, centres: false }
            }).collect();
            let arrows = m.wind_barbs.first().map(|b| Arrows { placed, u: cells.mean(&b.u), v: cells.mean(&b.v), least: 3.0, full: 45.0 });
            Panel {
                field: Field::Cells { cells, placed, values: cells.values(turned.as_deref().unwrap_or(&m.field.values)) }, look, scale,
                mode: if self.cells || look.cells { Mode::Cells } else { Mode::Smooth }, lines, arrows, marks: Marks { traces: self.traces.clone(), names: self.names.clone(), ..Marks::default() },
            }
        }).collect();
        let (field, model) = apart_from_model(full);
        let t = when::Read::of(said);
        // "d01 3 km" says what the grid spacing beside it says.
        let domain = model.strip_prefix('d').is_some_and(|m| m.split_whitespace().next().is_some_and(|n| !n.is_empty() && n.bytes().all(|c| c.is_ascii_digit())));
        let mut run = if domain { Vec::new() } else { vec![model] };
        run.extend(t.words(&scene.zone));
        // "WRF, 300 m grid": the grid stays.
        if let (Some(name), Some(first)) = (&self.run, run.iter_mut().find(|w| !w.is_empty())) { *first = first.split_once(", ").map_or(name.clone(), |(_, grid)| format!("{name}, {grid}")) }
        if let (Some(told), Some(mid), Some(first)) = (self.whereabouts, scene.view.inverse(scene.view.w as f64 * 0.5, scene.view.h as f64 * 0.5), run.iter_mut().find(|w| !w.is_empty())) {
            if let Some(at) = told(mid.1, (mid.0 + scene.view.proj.lon0() + 540.0).rem_euclid(360.0) - 180.0) { first.push_str(&format!(", around {}", at.strip_prefix("at ").unwrap_or(&at))) }
        }
        let words = Words {
            since: None,
            title: heading(&t.title(&field, &scene.zone), first, dress[0].3 && maps.len() == 1, &r.contours.first().map_or(Vec::new(), |c| c.levels.clone())), run, captions,
            when: if t.valid.is_none() { t.spoken.clone() } else { None }, valid: t.valid.unwrap_or(i64::MIN), ..Words::default()
        };
        let geo = if maps.len() > 1 { None } else {
            match projection { Some(p) => crate::place::by(&scene.view, p, bounds, (plan.w, plan.h), plan.maps[0]), None => crate::place::reference(&scene.view, bounds, (plan.w, plan.h), plan.maps[0]) }
        };
        let scenes: Vec<&Scene> = maps.iter().map(|_| &*scene).collect();
        Ok((page::compose(&plan, &words, &scenes, &panels).0, geo))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn map(name: &str, units: &str, values: Vec<f32>) -> MapRenderRequest {
        use rustwx_render::*;
        let n = values.len();
        let grid = LatLonGrid::new(GridShape::new(n, 1).unwrap(), vec![40.0; n], (0..n).map(|k| -90.0 + k as f32 * 0.01).collect()).unwrap();
        let scale = DiscreteColorScale { levels: vec![0.0, 1.0], colors: vec![Color::rgba(9, 9, 9, 255)], extend: ExtendMode::Both, mask_below: None };
        MapRenderRequest::new(Field2D::new(ProductKey::Named(name.into()), units, grid, values).unwrap(), ColorScale::Discrete(scale))
    }
    fn ramp(a: f32, b: f32) -> Vec<f32> { (0..1000).map(|k| a + (b - a) * k as f32 / 999.0).collect() }
    fn worn(name: &str, units: &str, values: Vec<f32>, hold: &Hold) -> (Look, Vec<f32>) {
        let (l, v, _) = dressed(&map(name, units, values.clone()), name, name, hold).unwrap();
        (l, v.unwrap_or(values))
    }
    fn run() -> Hold { Hold::on(Box::new(crate::hold::tests::Shared::default())) }
    #[test]
    fn two_frames_of_a_run_have_one_scale_for_every_kind_of_row() {
        // A row of the list without levels, a variable whose row has no unit, a variable without a row, and one that has both signs.
        for (name, units, a, b) in [
            ("var_geopotential_height_850hpa", "gpm", (1390.0, 1450.0), (1402.0, 1462.0)), ("var_wrf_ltg3_max", "flashes km-2 5min-1", (0.0, 2.0), (0.0, 2.9)),
            ("var_wrf_nobody_knows", "kg m-2", (3.0, 4.0), (3.3, 4.4)), ("var_wrf_nobody_knows", "m s-1", (-3.0, 4.0), (-2.0, 5.5)),
        ] {
            let hold = run();
            let (one, _) = worn(name, units, ramp(a.0, a.1), &hold);
            let (two, _) = worn(name, units, ramp(b.0, b.1), &hold);
            assert_eq!((&one.stops, &one.unit, &one.ticks), (&two.stops, &two.unit, &two.ticks), "{name} {units}");
            let (alone, _) = worn(name, units, ramp(b.0, b.1), &run());
            assert_ne!(one.stops, alone.stops, "{name} {units}: the frames of this test are too much alike");
        }
    }
    #[test]
    fn temperature_and_dew_point_aloft_have_one_scale_whatever_the_frame() {
        for (p, k) in [("temperature", 287.0), ("dewpoint", 280.0)] { for mb in [1000, 925, 850, 700, 500, 300, 250, 200, 100] {
            if p == "dewpoint" && mb < 500 { continue }
            let name = format!("{mb}mb_{p}_height_winds");
            // Not even a hold is needed: the levels stand in the table.
            let of = |d: f32| worn(&name, "K", ramp(k + d, k + d + 3.0), &Hold::default()).0;
            assert_eq!(of(0.0).stops, of(-40.0).stops, "{name}");
            assert!(of(0.0).title.starts_with(&format!("{mb} mb")) && of(0.0).unit == "°C" && of(0.0).opaque, "{name}");
        } }
    }
    #[test]
    fn lightning_is_drawn_only_where_there_is_some() {
        // What the storm frame of 18:00 held: at most 2e-17 flashes a second.
        let paint = |v: Vec<f32>| { let (l, v) = worn("pr92_flash_rate", "flashes s^-1 cell^-1", v, &run()); let p = Scale::new(&l).unwrap().palette; (l.unit, v.iter().map(|v| p.at(*v)[3]).collect::<Vec<_>>()) };
        let (unit, dust) = paint(vec![0.0, 1e-20, 2.25e-17, 9e-8]);
        assert_eq!((unit.as_str(), dust), ("10⁻⁶ flashes/s", vec![0.0; 4]));
        assert!(paint(vec![1.1e-7, 3e-5, 0.5]).1.iter().all(|a| *a > 0.0));
        // The rows whose levels come from the values have a floor too.
        let (l, _) = worn("var_wrf_smoke", "ug kg-1", ramp(0.0, 1e-5), &run());
        assert!(l.clear.unwrap() >= 0.1, "{l:?}");
        let (l, _) = worn("var_wrf_ltg3_max", "flashes km-2 5min-1", ramp(0.0, 1e-18), &run());
        assert!(l.clear.unwrap() >= 1e-7 && l.unit.contains("flashes"), "{l:?}");
    }
    #[test]
    fn a_field_counted_in_thousandths_by_its_frame_has_one_unit_for_the_run() {
        // The renderer hands the same quantity over in millionths at one time and in thousandths at the next.
        let hold = run();
        let (one, a) = worn("var_wrf_nobody_knows", "1e-6 m2 s-1", ramp(200.0, 900.0), &hold);
        let (two, b) = worn("var_wrf_nobody_knows", "1e-3 m2 s-1", ramp(0.3, 1.1), &hold);
        assert_eq!((&one.unit, &one.stops), (&two.unit, &two.stops));
        assert_eq!(one.unit, "10⁻⁶ m²/s");
        assert!((a[0] - 200.0).abs() < 0.01 && (b[0] - 300.0).abs() < 0.01, "{} {}", a[0], b[0]);
        // 350 billionths of a millimetre of snow, from a file that names no unit: bare ground, on the bar of snowfall.
        let (l, v) = worn("var_wrf_snowfallac", "1e-9", ramp(0.0, 350.0), &hold);
        assert!(l.unit == "inches" && v.iter().all(|v| *v < l.clear.unwrap()), "{l:?}");
        let (l, v) = worn("var_wrf_precipfr", "1e-9", ramp(0.0, 12.0), &hold);
        assert!(l.unit == "inches" && v.iter().all(|v| *v < l.clear.unwrap()), "{l:?}");
    }
    #[test]
    fn a_small_hole_in_a_field_is_grey_like_a_large_one() {
        // Water vapor transport of the storm nest: 40 cells without a value showed bare ground, as if it were dry there.
        let map = |hole: std::ops::Range<usize>| {
            use rustwx_render::*;
            let n = 120;
            let (lat, lon) = ((0..n * n).map(|k| 40.0 + (k / n) as f32 * 0.02).collect(), (0..n * n).map(|k| -95.0 + (k % n) as f32 * 0.026).collect());
            let v = (0..n * n).map(|k| if hole.contains(&(k / n)) && hole.contains(&(k % n)) { f32::NAN } else { 500.0 }).collect();
            let scale = DiscreteColorScale { levels: vec![0.0, 1.0], colors: vec![Color::rgba(9, 9, 9, 255)], extend: ExtendMode::Both, mask_below: None };
            let mut r = MapRenderRequest::new(Field2D::new(ProductKey::Named("ivt_column".into()), "kg/m/s", LatLonGrid::new(GridShape::new(n, n).unwrap(), lat, lon).unwrap(), v).unwrap(), ColorScale::Discrete(scale));
            r.title = Some("Water Vapor Transport, Whole Column (kg/m/s)".into());
            r
        };
        let door = Door::new(Assets { ground: None, roads: None }, crate::manner::manner("next").unwrap(), None, None);
        let at = |hole| { let p = door.paint(&map(hole)).unwrap().unwrap().0; *p.get_pixel(p.width() / 2, p.height() / 2) };
        let (none, small, large) = (at(0..0), at(58..62), at(30..90));
        assert_eq!(small, large);
        assert_ne!(small, none);
        assert_eq!((door.word("ivt_column").as_deref(), door.word("")), (Some("next"), Some("next".into())));
        let some = Door { only: vec!["sbcape".into()], ..door };
        assert_eq!((some.word("sbcape").as_deref(), some.word("ivt_column")), (Some("next"), None));
    }
    #[test]
    fn a_direction_in_degrees_is_drawn_by_its_name() {
        let (l, v) = worn("var_wrf_wdir10", "degrees", vec![0.0, 90.0, 180.0, 350.0], &run());
        let at = |v: f32| l.classes.iter().find(|c| (c.0 - v).abs() < 0.5).unwrap().2.clone();
        assert_eq!(v.iter().map(|v| at(*v)).collect::<Vec<_>>(), ["north", "east", "south", "north"]);
        assert_eq!(l.unit, "");
    }
    #[test]
    fn numbers_that_stand_for_kinds_keep_their_colour() {
        let a = numbered(&[1.0, 17.0, 1.0, f32::NAN]).unwrap();
        assert_eq!((a.len(), a[16].2.as_str()), (17, "17"));
        assert_eq!(a[16], numbered(&[17.0]).unwrap()[0]);
        assert!(numbered(&[0.5]).is_none());
    }
    #[test]
    fn a_title_and_a_second_line_come_apart() {
        assert_eq!(apart_from_model("2 m Temperature (hex 6.9-3 km)"), ("2 m Temperature".into(), "hex 6.9-3 km".into()));
        assert_eq!(apart_from_model("Rain (in)").1, "");
    }
    #[test]
    fn knots_become_miles_an_hour_and_a_strange_unit_has_no_row() {
        assert_eq!((power("1e-9 mm"), power("1e6"), power("mm"), power("")), ((-9, "mm"), (6, ""), (0, "mm"), (0, "")));
        assert!(by_kelvin("K") && by_kelvin("K, dam") && !by_kelvin("kg"));
        assert!(row("lightning_jump", "Lightning Jump", "standard deviations").is_some());
        assert!((row("", "10 m Wind Speed and Direction", "kt").unwrap().1.0 - 1.1508).abs() < 1e-3);
        let (_, by) = row("", "2 m Temperature", "K").unwrap();
        assert!((300.0 * by.0 + by.1 - 80.33).abs() < 0.01);
        assert!(row("", "2 m Temperature", "kt").is_none());
        // The colours of "Height / Winds" are the wind; its lines are the height.
        let (l, by) = row("", "500 hPa Height / Winds", "kt").unwrap();
        assert!((by.0 - 1.1508).abs() < 1e-3);
        assert_eq!(heading("500 hPa Height / Winds", &l, true, &[552.0]), "500 mb Wind Speed (mph), Height Lines (dam)");
        assert_eq!(plain("2 m Dewpoint (°F)"), "2 m Dew Point");
        assert_eq!(row("", "Visibility (m, 1600 = 1 mi)", "m, 1600 = 1 mi").unwrap().0.unit, "miles");
    }
}
