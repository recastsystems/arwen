//! From the numbers of a field to its picture. Every worker keeps one map of the grid: the ground, the lines and the place
//! of each cell stay, and a further picture only brings its values, its colours and its words.
use super::frame::Net;
use super::table::{Bands, Field, Table};
use crate::panel::{PLANNED, PanelRequest, kept_map};
use rayon::prelude::*;
use rustwx_core::{CanonicalField, FieldSelector, ModelId};
use rustwx_products::plot_design::{qpf_window_legend_mode, qpf_window_scale, operational_fill_scale_for_recipe, reflectivity_dbz_scale_for};
use rustwx_products::viewer::{StoreVariableStyle, curated_bar_names, curated_style_for_store_variable, operational_style_for_store_variable};
use rustwx_render::{Color, ColorScale, DiscreteColorScale, EmptyNote, ExtendMode, LayoutMode, LegendControls, LegendMode, MapRenderRequest, PngCompressionMode, PngWriteOptions, RasterSampleMode, RenderDensity, SizeClass, WindBarbLayer};
use serde_json::{Value, json};
use std::path::Path;
use std::sync::Mutex;

/// The colours of a field and how its bar is written.
#[derive(Clone)]
pub struct Look { pub scale: ColorScale, legend: LegendControls, density: RenderDensity, tick: Option<f64>, names: Vec<(f64, String)> }

/// "#2f9b50" and the like; a wrong one names itself.
fn color(s: &str) -> Result<Color, String> {
    let n = s.strip_prefix('#').filter(|h| h.len() == 6).and_then(|h| u32::from_str_radix(h, 16).ok()).ok_or_else(|| format!("the quick table: {s} is no colour"))?;
    Ok(Color::rgba((n >> 16) as u8, (n >> 8) as u8, n as u8, 255))
}

impl Look {
    fn bands(b: &Bands, clear: Option<f64>) -> Result<Self, String> {
        let scale = DiscreteColorScale { levels: b.levels.clone(), colors: b.colors.iter().map(|c| color(c)).collect::<Result<_, _>>()?, extend: if clear.is_some() { ExtendMode::Max } else { ExtendMode::Both }, mask_below: clear };
        Ok(Self::plain(scale, LegendMode::Thresholds))
    }
    fn plain(scale: DiscreteColorScale, mode: LegendMode) -> Self {
        Self { scale: ColorScale::Discrete(scale), legend: LegendControls { mode, ..Default::default() }, density: RenderDensity::default(), tick: None, names: Vec::new() }
    }
    fn stored(s: StoreVariableStyle, names: Vec<(f64, String)>) -> Self {
        Self { legend: LegendControls { mode: s.legend_mode, ..s.colormap_options.legend }, density: s.colormap_options.render_density, tick: s.cbar_tick_step, names, scale: s.scale }
    }
    /// The colours the ordinary maps give the field; bands of the table where they have none for its unit.
    pub fn of(f: &Field, t: &Table) -> Result<Self, String> {
        let canonical = |field| -> Result<Self, String> {
            let s = serde_json::to_value(FieldSelector::height_agl(field, 2)).map_err(|e| e.to_string())?;
            let s = operational_style_for_store_variable(&f.name, &s, "K", ModelId::WrfGdex).ok_or_else(|| format!("no ordinary colours for {}", f.name))?;
            Ok(Self::stored(s, Vec::new()))
        };
        match f.style.as_str() {
            "" => Self::bands(&Bands { levels: f.levels.clone(), colors: f.colors.clone() }, f.clear),
            "reflectivity" => Ok(Self::plain(reflectivity_dbz_scale_for(rustwx_render::RadarColorSet::Standard), LegendMode::SmoothRamp)),
            "rain_total" => Ok(Self::plain(qpf_window_scale(24), qpf_window_legend_mode())),
            "snow_total" => {
                // the ladder of the ordinary snowfall maps
                let r = rustwx_models::plot_recipe("snow_accumulation_liquid").ok_or("no ordinary colours for snow")?;
                let s = operational_fill_scale_for_recipe(r, FieldSelector::surface(CanonicalField::GridScaleSnowAccumulation));
                Ok(Self::plain(s.resolved_discrete(), qpf_window_legend_mode()))
            }
            "temperature" => canonical(CanonicalField::Temperature),
            "dew_point" => canonical(CanonicalField::Dewpoint),
            "precipitation_type" => {
                let s = curated_style_for_store_variable("wrf_precip_type_rate", &json!({ "derived": "wrf_precip_type_rate" }), "1", ModelId::WrfGdex).ok_or("no ordinary colours for the precipitation type")?;
                let names = curated_bar_names("wrf_precip_type_rate", &s);
                Ok(Self::stored(s, names))
            }
            other => t.styles.get(other).ok_or_else(|| format!("the quick table has no style {other}")).and_then(|b| Self::bands(b, f.clear)),
        }
    }
    /// The colours for a page: the edges, the colour from each edge up to the next, and names where bands are kinds.
    pub fn legend(&self) -> Value {
        let s = self.scale.resolved_discrete();
        let mut v = json!({ "levels": s.levels, "colors": s.colors.iter().map(|c| format!("#{:02x}{:02x}{:02x}", c.r, c.g, c.b)).collect::<Vec<_>>() });
        if let Some(m) = s.mask_below { v["clear_below"] = m.into() }
        if !self.names.is_empty() { v["names"] = self.names.iter().map(|(at, n)| json!({ "at": at, "name": n })).collect() }
        v
    }
}

/// A finished map: its size in pixels and the milliseconds of its pieces.
pub struct Drawn { pub size: [u32; 2], pub pieces: Value }
/// The size in the head of a PNG file: a look chosen by name plans its own page.
fn png_size(p: &Path) -> Result<[u32; 2], String> {
    use std::io::Read;
    let mut b = [0u8; 24];
    std::fs::File::open(p).and_then(|mut f| f.read_exact(&mut b)).map_err(|e| format!("{}: {e}", p.display()))?;
    Ok([16, 20].map(|i| u32::from_be_bytes(b[i..i + 4].try_into().unwrap())))
}

/// The words round a map.
pub struct Words { pub title: String, pub left: String, pub right: String, pub none: String }

/// The workers, each with its own map of the grid.
pub struct Easel { workers: Vec<(rayon::ThreadPool, Mutex<MapRenderRequest>)>, stride: usize, pub width: u32, pub height: u32 }

impl Easel {
    /// A map of the whole grid at least `width` pixels wide, for `threads` pictures at a time.
    pub fn new(net: &Net, width: u32, threads: usize) -> Result<Self, String> {
        let plan = |scale: f64| rustwx_render::set_layout_mode(LayoutMode::Auto { class: SizeClass::Standard, scale });
        // the canvas grows with the scale; a thinned grid of the same shape is enough to find the scale
        let thin = (net.ny.min(net.nx) / 60).max(1);
        let pick = |n: usize| -> Vec<usize> { let mut l: Vec<usize> = (0..n).step_by(thin).collect(); if l.last() != Some(&(n - 1)) { l.push(n - 1) } l };
        let (rows, columns) = (pick(net.ny), pick(net.nx));
        let few = Net { ny: rows.len(), nx: columns.len(), lat: rows.iter().flat_map(|j| columns.iter().map(move |i| net.lat[j * net.nx + i])).collect(), lon: rows.iter().flat_map(|j| columns.iter().map(move |i| net.lon[j * net.nx + i])).collect(), projection: net.projection.clone(), name: String::new(), clock: String::new() };
        plan(1.0);
        let mut scale = f64::from(width) / f64::from(blank(&few)?.width);
        let mut map = None;
        for _ in 0..4 {
            plan(scale);
            let m = blank(net)?;
            let wide = m.width;
            map = Some(m);
            if wide >= width { break }
            scale *= 1.003 * f64::from(width) / f64::from(wide);
        }
        let map = map.ok_or("no map")?;
        let (width, height) = (map.width, map.height);
        let mut workers = Vec::new();
        for k in 0..threads.max(1) {
            let pool = rustwx_render::threads::pool_builder().num_threads(1).thread_name(move |_| format!("quick-{k}")).build().map_err(|e| e.to_string())?;
            workers.push((pool, Mutex::new(map.clone())));
        }
        Ok(Self { workers, stride: (net.nx.max(net.ny) as f64 / (f64::from(width.max(height)) / 52.0)).ceil().max(1.0) as usize, width, height })
    }
    /// Does the jobs, the first ones first, each on the next free worker.
    pub fn each<J: Send + Sync, R: Send>(&self, jobs: &[J], work: impl Fn(&J, &mut MapRenderRequest) -> R + Sync) -> Vec<R> {
        let next = std::sync::atomic::AtomicUsize::new(0);
        let out: Mutex<Vec<Option<R>>> = Mutex::new(jobs.iter().map(|_| None).collect());
        std::thread::scope(|s| for (pool, map) in self.workers.iter().take(jobs.len()) {
            let (next, out, work) = (&next, &out, &work);
            s.spawn(move || pool.install(|| {
                let mut map = map.lock().unwrap_or_else(|e| e.into_inner());
                loop {
                    let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(j) = jobs.get(k) else { break };
                    let r = work(j, &mut map);
                    out.lock().unwrap()[k] = Some(r);
                }
            }));
        });
        out.into_inner().unwrap().into_iter().flatten().collect()
    }
    /// Puts the values, the colours and the words of a field on the kept map and saves it at once under its name.
    pub fn draw(&self, map: &mut MapRenderRequest, f: &Field, look: &Look, words: &Words, values: Vec<f32>, wind: Option<[Vec<f32>; 2]>, path: &Path) -> Result<Drawn, String> {
        map.field.product = rustwx_render::ProductKey::named(if f.look.is_empty() { &f.name } else { &f.look }.clone());
        map.field.units = f.unit.clone();
        map.field.values = values;
        map.scale = look.scale.clone();
        map.legend = look.legend;
        map.render_density = look.density;
        map.cbar_tick_step = look.tick;
        map.cbar_names = look.names.clone();
        map.raster_sample_mode = if f.cells { RasterSampleMode::Nearest } else { RasterSampleMode::Linear };
        map.title = Some(words.title.clone());
        map.subtitle_left = Some(words.left.clone());
        map.subtitle_right = Some(words.right.clone()).filter(|w| !w.is_empty());
        map.empty_note = Some(&words.none).filter(|n| !n.is_empty()).map(|n| EmptyNote::Always(n.clone()));
        map.wind_barbs = wind.map(|[u, v]| WindBarbLayer { direction_arrows: true, u, v, stride_x: self.stride, stride_y: self.stride, spacing_px: 0.0, color: Color::rgba(30, 34, 40, 255), halo_color: Color::WHITE, halo_width: 1, width: 1, length_px: 20.0, quiver: None }).into_iter().collect();
        if let Some(d) = path.parent() { std::fs::create_dir_all(d).map_err(|e| format!("{}: {e}", d.display()))? }
        let part = path.with_file_name(format!(".{}.{}.part.png", path.file_stem().and_then(|n| n.to_str()).unwrap_or("map"), std::process::id()));
        let done = rustwx_render::save_png_profile_with_options(map, &part, &PngWriteOptions { compression: PngCompressionMode::Fast }).map_err(|e| e.to_string())
            .and_then(|t| { let size = png_size(&part)?; std::fs::rename(&part, path).map_err(|e| format!("{}: {e}", path.display()))?; Ok(Drawn { size, pieces: serde_json::to_value(&t).unwrap_or_default() }) });
        if done.is_err() { let _ = std::fs::remove_file(&part); }
        done
    }
}

/// The empty map of a grid.
fn blank(net: &Net) -> Result<MapRenderRequest, String> {
    let values = vec![f32::NAN; net.ny * net.nx];
    kept_map(PanelRequest {
        lat_deg: &net.lat, lon_deg: &net.lon, projection: net.projection.as_ref(), ny: net.ny, nx: net.nx, values, product_slug: "quick".into(), title: String::new(), display_units: String::new(),
        scale: ColorScale::Discrete(qpf_window_scale(24)), cbar_tick_step: None, legend: LegendControls::default(), render_density: RenderDensity::default(), subtitle_left: String::new(), subtitle_center: None, subtitle_right: String::new(),
        width: PLANNED, height: PLANNED, contours: Vec::new(), colorbar: true, overlays: None, annotations: None, out_path: "quick.png".into(),
    }, false)
}

/// The range of the values, for the index.
pub fn range(v: &[f32]) -> Option<(f32, f32)> {
    let (a, b) = v.par_chunks(1 << 16).map(|c| c.iter().filter(|v| v.is_finite()).fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), v| (a.min(*v), b.max(*v)))).reduce(|| (f32::INFINITY, f32::NEG_INFINITY), |x, y| (x.0.min(y.0), x.1.max(y.1)));
    (a <= b).then_some((a, b))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn every_field_of_the_table_has_its_colours() {
        let t = Table::builtin().unwrap();
        for f in &t.fields {
            let l = Look::of(f, &t).unwrap_or_else(|e| panic!("{}: {e}", f.name));
            let s = l.scale.resolved_discrete();
            assert!(s.levels.len() == s.colors.len() + 1 && s.levels.windows(2).all(|w| w[0] < w[1]), "{}", f.name);
            assert_eq!(f.name == "precipitation_type", !l.names.is_empty());
        }
        // In another look too: the same steps of the scale, the same title, and every kind of precipitation in three strengths.
        let rows = rustwx_fields::table().unwrap();
        let row = |name: &str| { let f = t.fields.iter().find(|f| f.name == name).unwrap(); (f, rows.product(&f.look).unwrap_or_else(|| panic!("{name}: no row {}", f.look))) };
        for f in &t.fields { row(&f.name); }
        let (f, r) = row("lightning");
        assert_eq!(r.levels, f.levels.iter().map(|v| *v as f32).collect::<Vec<_>>());
        assert_eq!((&r.title, r.unit.as_str()), (&f.title, ""));
        let (f, r) = row("precipitation_type");
        let ordinary = Look::of(f, &t).unwrap().scale.resolved_discrete();
        for code in 0..15 {
            let (_, ink, name) = r.classes.iter().find(|c| c.0 == code as f32).unwrap();
            let band = ordinary.levels.iter().rposition(|l| *l <= f64::from(code)).unwrap();
            assert_eq!(color(ink).unwrap(), ordinary.colors[band], "{code}: {name}");
        }
        assert!(color("#12345").is_err() && color("2f9b50").is_err());
    }
}
