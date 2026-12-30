//! The colours of a row of the field table, ready for the map and for the bar. The rows themselves are data: see the
//! crate `rustwx-fields`, whose table every style shares.
use rustwx_fast::{Palette, Rgba};
use rustwx_render::relief::look::{Ramp, Rgb, hex};
pub use rustwx_fields::{Row as Look, table};

/// The row of a product, by its name in the table or by a variable's.
pub fn look(product: &str) -> Result<Look, String> {
    let t = table()?;
    t.product_at(product).ok_or_else(|| format!("the field table ({}) has no row {product}", t.source))
}

/// The row in colours a reader who does not tell red from green can follow. A row without a second set already is one.
pub fn safe(l: &Look) -> Look { if l.safe.is_empty() { l.clone() } else { Look { stops: l.safe.clone(), ..l.clone() } } }

/// The same colours held between the ticks of the scale and halfway between them, for a picture read at a glance.
pub fn banded(l: &Look) -> Result<Look, String> {
    if l.steps || l.ticks.len() < 2 && l.tick.is_none() { return Ok(l.clone()) }
    let ramp = Scale::new(l)?;
    let (a, b) = ramp.ends();
    let ticks: Vec<f32> = match l.tick { Some(s) => (0..=((b - a) / s) as i32 + 1).map(|k| (a / s).ceil() * s + k as f32 * s).filter(|v| *v <= b).collect(), None => l.ticks.clone() };
    let mut edges = vec![a];
    for w in ticks.windows(2) { edges.push(w[0]);
        // Halfway only where the bar can write the number as it is: 37.5 would stand there as 38.
        let m = (w[0] + w[1]) * 0.5;
        if rustwx_render::relief::number(m).parse::<f32>().is_ok_and(|n| (n - m).abs() < 1e-4) { edges.push(m) }
    }
    edges.extend(ticks.last().copied()); edges.extend(l.clear); edges.push(b);
    edges.sort_by(f32::total_cmp);
    edges.dedup_by(|a, b| (*a - *b).abs() < 1e-4);
    let stops = edges.iter().enumerate().map(|(k, v)| {
        let c = ramp.at(ramp.place(edges.get(k + 1).map_or(*v, |n| (v + n) * 0.5))).0.map(|c| (c * 255.0).round().clamp(0.0, 255.0) as u8);
        (*v, format!("#{:02x}{:02x}{:02x}", c[0], c[1], c[2]))
    }).collect();
    Ok(Look { stops, steps: true, tick: None, ticks: Vec::new(), solid: l.clear.or(l.middle), ..l.clone() })
}
/// The colours of a row, ready for the map and for the bar.
pub struct Scale {
    pub palette: Palette,
    levels: Vec<f32>,
    colors: Vec<Rgb>,
    ramp: Option<Ramp>,
}
impl Scale {
    pub fn new(l: &Look) -> Result<Self, String> {
        let stops: Vec<(f32, Rgb)> = l.stops.iter().map(|s| (s.0, hex(&s.1))).collect();
        if stops.len() < 2 || stops.windows(2).any(|w| w[0].0 >= w[1].0) { return Err(format!("the colours of {} do not rise", l.products.first().map_or("a row", |p| p))) }
        let levels: Vec<f32> = stops.iter().map(|s| s.0).collect();
        let colors: Vec<Rgb> = stops.iter().map(|s| s.1).collect();
        let ramp = (!l.steps).then(|| Ramp::new(&stops, l.even || l.tick.is_some()));
        let bare: Vec<bool> = l.stops.iter().map(|s| s.1.is_empty()).collect();
        let strength = |v: f32| match (l.opaque, l.clear) {
            _ if l.bare_from.is_some_and(|b| v >= b) => 0.0,
            // Colours to both sides of zero and nothing in between.
            _ if l.middle.is_some() => {
                let (v, c) = (v.abs(), l.middle.unwrap_or(0.0));
                let s = l.solid.unwrap_or(c);
                if v < c { 0.0 } else if s <= c { 1.0 } else { let t = ((v - c) / (s - c)).clamp(0.0, 1.0); 0.6 + 0.4 * t * t * (3.0 - 2.0 * t) }
            }
            (false, Some(c)) => { let s = l.solid.unwrap_or(c); if s <= c { 1.0 } else { let t = ((v - c) / (s - c)).clamp(0.0, 1.0); 0.35 + 0.65 * t * t * (3.0 - 2.0 * t) } }
            _ => 1.0,
        };
        let paint = |c: Rgb, a: f32| Rgba(c[0] * 255.0, c[1] * 255.0, c[2] * 255.0, a);
        let n = if ramp.is_some() { 24 } else { 6 };
        let (mut lv, mut cv) = (vec![levels[0]], Vec::new());
        for k in 1..levels.len() {
            let (a, b) = (levels[k - 1], levels[k]);
            for i in 0..n {
                let mid = a + (b - a) * (i as f32 + 0.5) / n as f32;
                let c = ramp.as_ref().map_or(colors[k - 1], |r| r.color(mid));
                let top = a + (b - a) * (i + 1) as f32 / n as f32;
                if top > lv[lv.len() - 1] { lv.push(top); cv.push(paint(c, if bare[k - 1] { 0.0 } else { strength(mid) })) }
            }
        }
        let (first, last) = (cv[0], paint(if l.steps { colors[colors.len() - 1] } else { ramp.as_ref().map_or(colors[0], |r| r.color(levels[levels.len() - 1])) }, if l.bare_from.is_some() || bare[bare.len() - 1] { 0.0 } else { 1.0 }));
        let palette = Palette::new(lv, cv, if l.opaque { None } else { l.clear }, l.clear.is_none().then_some(first), Some(last), false)?;
        Ok(Self { palette, levels, colors, ramp })
    }
    pub fn ends(&self) -> (f32, f32) { (self.levels[0], self.levels[self.levels.len() - 1]) }
    /// Where a value stands on the whole bar, 0 to 1.
    pub fn place(&self, v: f32) -> f32 {
        if let Some(r) = &self.ramp { return r.place(v) }
        let n = self.levels.len() - 1;
        let k = self.levels.partition_point(|l| *l <= v).clamp(1, n) - 1;
        ((k as f32 + (v - self.levels[k]) / (self.levels[k + 1] - self.levels[k])) / n as f32).clamp(0.0, 1.0)
    }
    /// Colour and strength at a place of the bar.
    pub fn at(&self, p: f32) -> (Rgb, f32) {
        let v = if self.ramp.is_some() {
            let (mut l, mut h) = self.ends();
            for _ in 0..24 { let m = (l + h) * 0.5; if self.place(m) < p { l = m } else { h = m } }
            h
        } else {
            let n = self.levels.len() - 1;
            let x = p.clamp(0.0, 1.0) * n as f32;
            let k = (x as usize).min(n - 1);
            self.levels[k] + (self.levels[k + 1] - self.levels[k]) * (x - k as f32)
        };
        let c = self.palette.at(v.max(self.levels[0]));
        let a = c[3].max(1e-3);
        (if self.ramp.is_none() { self.colors[(self.levels.partition_point(|l| *l <= v).max(1) - 1).min(self.colors.len() - 1)] } else { [c[0] / a / 255.0, c[1] / a / 255.0, c[2] / a / 255.0] }, c[3])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn rows() -> Vec<Look> { let t = table().unwrap(); t.rows.iter().map(|r| r.fitted(t, &[1.0, 5.0, 9.0]).unwrap()).collect() }
    #[test]
    fn every_row_makes_a_scale_by_day_by_night_and_in_bands() {
        let t = table().unwrap();
        for r in rows() {
            for l in [r.on(false), r.on(true), r.changed(t, &[1.0, -3.0]), r.changed(t, &[]).on(true)] {
                let s = Scale::new(&l).unwrap_or_else(|e| panic!("{:?}: {e}", r.products));
                assert!((s.place(s.ends().1) - 1.0).abs() < 1e-3, "{:?}", r.products);
                Scale::new(&banded(&l).unwrap()).unwrap_or_else(|e| panic!("{:?} in bands: {e}", r.products));
            }
        }
    }
    #[test]
    fn the_map_and_the_bar_have_one_colour() {
        for name in ["rain_total", "radar_echo", "temperature_2m", "flood_depth", "waves"] {
            let l = look(name).unwrap();
            let s = Scale::new(&l).unwrap();
            for (v, _) in &l.stops[1..l.stops.len() - 1] {
                let v = v + 0.001;
                let (map, (bar, a)) = (s.palette.at(v), s.at(s.place(v)));
                assert!((map[3] - a).abs() < 0.05 && (0..3).all(|k| (map[k] / map[3].max(1e-3) / 255.0 - bar[k]).abs() < 0.08), "{name} {v} {map:?} {bar:?}");
            }
        }
    }
    #[test]
    fn bands_rise_and_keep_the_colour_of_their_middle() {
        for r in rows() {
            let (b, s) = (banded(&r).unwrap(), Scale::new(&r).unwrap());
            let t = Scale::new(&b).unwrap();
            if r.steps { continue }
            for w in b.stops.windows(2) { let m = (w[0].0 + w[1].0) * 0.5; if r.clear.is_some_and(|c| m < c) || r.middle.is_some_and(|c| m.abs() < c) || r.bare_from.is_some_and(|c| m >= c) { continue } let (x, y) = (s.at(s.place(m)).0, t.at(t.place(m)).0); assert!((0..3).all(|k| (x[k] - y[k]).abs() < 0.02), "{:?} {m}", r.products) }
        }
    }
    #[test]
    fn nothing_is_drawn_near_zero_of_a_change_nor_where_visibility_is_good_nor_for_a_bare_code() {
        let a = |l: &Look, v: f32| Scale::new(l).unwrap().palette.at(v)[3];
        let t = table().unwrap();
        let l = look("temperature_2m").unwrap().changed(t, &[]);
        assert!(a(&l, 0.3) == 0.0 && a(&l, -0.9) == 0.0 && a(&l, 2.5) > 0.9 && a(&l, -2.5) > 0.9 && a(&l, -50.0) > 0.9);
        let (c, w) = (Scale::new(&l).unwrap().palette.at(-6.0), Scale::new(&l).unwrap().palette.at(6.0));
        assert!(c[2] > c[0] && w[0] > w[2], "less is blue, more is red");
        let l = look("visibility").unwrap();
        assert!(a(&l, 0.2) > 0.9 && a(&l, 10.5) == 0.0 && a(&l, 40.0) == 0.0);
        let l = look("flight_category").unwrap();
        assert!(a(&l, 0.0) > 0.9 && a(&l, 2.0) > 0.9 && a(&l, 3.0) == 0.0);
        let l = look("precipitation_type").unwrap();
        assert!(a(&l, 0.0) == 0.0 && a(&l, 5.0) > 0.9);
    }
    #[test]
    fn the_safe_colours_make_scales_too() {
        let mut n = 0;
        for r in &table().unwrap().rows { if !r.safe.is_empty() { n += 1; let s = safe(r); Scale::new(&s).unwrap(); Scale::new(&banded(&s).unwrap()).unwrap(); assert_eq!(s.stops[0].0, r.stops[0].0) } }
        assert!(n >= 3);
    }
    #[test]
    fn three_feet_of_flood_water_is_not_drawn_calm() {
        let l = look("flood_depth").unwrap();
        let c = Scale::new(&l).unwrap().palette.at(1.5);
        assert!(c[0] > c[2] + 80.0);
    }
}
