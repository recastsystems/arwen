//! The page round the maps: title and run on the left, valid time on the right, one bar for maps that share it.
use crate::draw::{self, Panel, Seen};
use crate::look::{Look, Scale};
use crate::scene::{Scene, Theme, mix};
use image::RgbaImage;
use rayon::prelude::*;
use rustwx_render::relief::look::{Rgb, hex};
use rustwx_render::relief::{clock, letters, number};

/// Where everything stands on a page of a given size with one to three maps.
#[derive(Clone, Debug)]
pub struct Plan { pub w: usize, pub h: usize, pub u: f32, pub head: usize, pub sub: usize, pub foot: usize, pub maps: Vec<[usize; 4]>, pub shared: bool, words: bool }
impl Plan {
    pub fn new(w: usize, h: usize, n: usize, captions: bool, shared: bool, words: bool) -> Result<Self, String> { Self::sized(w, h, n, captions, shared, words, 1.0) }
    /// `size` makes letters and lines larger than the page alone would.
    pub fn sized(w: usize, h: usize, n: usize, captions: bool, shared: bool, words: bool, size: f32) -> Result<Self, String> {
        if !(1..=3).contains(&n) { return Err(format!("a picture holds one to three maps, not {n}")) }
        let u = if h > w { w as f32 / 1050.0 } else { (w as f32 / 1600.0).min(h as f32 / 1050.0) }.max(0.45) * size;
        let head = (98.0 * u) as usize;
        let sub = if captions { (36.0 * u) as usize } else { 0 };
        let foot = ((if words { 104.0 } else { 78.0 }) * u) as usize;
        let (edge, gap) = ((14.0 * u) as usize, (12.0 * u) as usize);
        let (tall, room) = (h > w, h.checked_sub(head + foot).filter(|r| *r > 200).ok_or("the picture is too low for a map")?);
        let maps = if tall && n > 1 {
            // One above the other on an upright page.
            let each = room / n;
            (0..n).map(|k| [edge, head + k * each + sub, w - 2 * edge, each - sub - if k + 1 < n { gap } else { 0 }]).collect()
        } else {
            let each = (w - 2 * edge - (n - 1) * gap) / n;
            (0..n).map(|k| [edge + k * (each + gap), head + sub, each, room - sub]).collect()
        };
        Ok(Self { w, h, u, head, sub, foot, maps, shared: shared || (tall && n > 1), words })
    }
}
impl Plan {
    /// A page of `w` pixels whose one map has the shape of what it shows: `aspect` is height over width. A very long or tall
    /// region gets a page that still reads as one, with more of the land round it.
    pub fn fitted(w: usize, aspect: f64, words: bool, size: f32) -> Result<Self, String> { Self::row(w, aspect, 1, words, size) }
    /// The same with one to three maps side by side, captioned when there are several.
    pub fn row(w: usize, aspect: f64, n: usize, words: bool, size: f32) -> Result<Self, String> {
        if !(1..=3).contains(&n) { return Err(format!("a picture holds one to three maps, not {n}")) }
        let u = (w as f32 / 1600.0).max(0.45) * size;
        let (head, foot, edge) = ((98.0 * u) as usize, ((if words { 104.0 } else { 78.0 }) * u) as usize, (14.0 * u) as usize);
        let (gap, sub) = ((12.0 * u) as usize, if n > 1 { (36.0 * u) as usize } else { 0 });
        let mw = (w - 2 * edge - (n - 1) * gap) / n;
        let mh = (mw as f64 * aspect.clamp(0.42, 1.25)).round() as usize;
        Ok(Self { w, h: head + sub + mh + foot, u, head, sub, foot, maps: (0..n).map(|k| [edge + k * (mw + gap), head + sub, mw, mh]).collect(), shared: n > 1, words })
    }
}
/// The words of a page.
#[derive(Clone, Debug, Default)]
pub struct Words {
    pub title: String,
    /// Model, start and forecast hour, or what else the maps are.
    pub run: Vec<String>,
    pub valid: i64,
    pub note: String,
    pub captions: Vec<String>,
    /// In place of the clock: a large and a small line, for the highest of a whole run or storm.
    pub when: Option<(String, String)>,
    /// The map holds what was since this time: the clock says from when to when.
    pub since: Option<i64>,
    /// The bar's ends, held through a loop.
    pub bar: Option<(f32, f32)>,
}

pub fn compose(plan: &Plan, words: &Words, scenes: &[&Scene], panels: &[Panel]) -> (RgbaImage, Vec<Seen>) {
    let theme = scenes[0].theme;
    let mut img = blank(plan, &theme);
    let on = theme.on_bars();
    head(&mut img, plan, words, &on, &scenes[0].zone);
    let mut all = Vec::new();
    let drawn: Vec<_> = scenes.par_iter().zip(panels).map(|(s, p)| draw::paint(s, p)).collect();
    for (k, ((rgb, mut seen, labels), (scene, panel))) in drawn.into_iter().zip(scenes.iter().zip(panels)).enumerate() {
        let [x, y, w, h] = plan.maps[k];
        put(&mut img, x, y, w, &rgb);
        draw::write(&mut img, x, y, scene, panel, &mut seen, &labels);
        if !scene.world { frame(&mut img, x, y, w, h, mix(theme.page, theme.grey, 0.75)) }
        if let Some(c) = words.captions.get(k) { caption(&mut img, plan, k, c, &on) }
        all.push(seen);
    }
    // One bar under maps that share their colours, over what all of them show.
    let span = all.iter().filter_map(|s| s.range).reduce(|a, b| (a.0.min(b.0), a.1.max(b.1)));
    let veiled = all.iter().any(|s| s.veiled);
    for k in 0..if plan.shared { 1 } else { panels.len() } {
        let [x, _, w, _] = plan.maps[k];
        let (x0, x1) = if plan.shared { (x, plan.w - x) } else { (x, x + w) };
        let same = panels.iter().all(|p| p.look.shares(panels[k].look));
        let seen = if same { span } else { all[k].range };
        // A number that is not the value under the town says so.
        let near = panels[k].look.towns == "most" && if same { all.iter().any(|s| s.towns.iter().any(|t| t.1.is_some())) } else { all[k].towns.iter().any(|t| t.1.is_some()) };
        let own = if words.note.is_empty() { &panels[k].look.note } else { &words.note };
        let note = [own.as_str(), if near { "City numbers: the most within 10 miles" } else { "" }].into_iter().filter(|s| !s.is_empty()).collect::<Vec<_>>().join(". ");
        // Of a field of codes only those on the maps are named.
        let named = |c: f32| all.iter().enumerate().any(|(j, s)| (same || j == k) && s.codes.contains(&(c.round() as i32)));
        // The shades of one name stay together.
        let there: Vec<&str> = panels[k].look.classes.iter().filter(|c| named(c.0)).map(|c| c.2.as_str()).collect();
        let only = Look { classes: panels[k].look.classes.iter().filter(|c| c.1.is_empty() || there.contains(&c.2.as_str())).cloned().collect(), ..panels[k].look.clone() };
        let look = if only.classes.iter().any(|c| !c.1.is_empty()) { &only } else { panels[k].look };
        bar(&mut img, plan, (x0 as f32, x1 as f32), look, panels[k].scale, words.bar.or(seen), if same { veiled } else { all[k].veiled }, &note, &on);
    }
    (img, all)
}
/// The page about a finished picture that is not a map, such as a storm in three dimensions.
pub fn around(plan: &Plan, words: &Words, theme: &Theme, zone: &str, look: &Look, scale: &Scale, picture: &RgbaImage) -> RgbaImage {
    let mut img = blank(plan, theme);
    head(&mut img, plan, words, theme, zone);
    let [x, y, w, h] = plan.maps[0];
    let rgb: Vec<Rgb> = picture.pixels().map(|p| [f32::from(p.0[0]) / 255.0, f32::from(p.0[1]) / 255.0, f32::from(p.0[2]) / 255.0]).collect();
    put(&mut img, x, y, w, &rgb);
    frame(&mut img, x, y, w, h, mix(theme.page, theme.grey, 0.75));
    bar(&mut img, plan, (x as f32, (x + w) as f32), look, scale, words.bar, false, &words.note, theme);
    img
}
pub fn blank(plan: &Plan, t: &Theme) -> RgbaImage {
    let c = t.page.map(|v| (v * 255.0).round() as u8);
    RgbaImage::from_pixel(plan.w as u32, plan.h as u32, image::Rgba([c[0], c[1], c[2], 255]))
}
fn put(img: &mut RgbaImage, x: usize, y: usize, w: usize, rgb: &[Rgb]) {
    let cw = img.width() as usize;
    let raw: &mut [u8] = img;
    raw.par_chunks_mut(cw * 4).skip(y).zip(rgb.par_chunks(w)).for_each(|(row, c)| for (p, c) in row[x * 4..(x + w) * 4].chunks_mut(4).zip(c) { for n in 0..3 { p[n] = (c[n] * 255.0 + 0.5).clamp(0.0, 255.0) as u8 } });
}
fn frame(img: &mut RgbaImage, x: usize, y: usize, w: usize, h: usize, c: Rgb) {
    let (x, y, w, h) = (x as i32, y as i32, w as i32, h as i32);
    for i in x..x + w { letters::dot(img, i, y, c, 1.0); letters::dot(img, i, y + h - 1, c, 1.0) }
    for j in y..y + h { letters::dot(img, x, j, c, 1.0); letters::dot(img, x + w - 1, j, c, 1.0) }
}
pub fn caption(img: &mut RgbaImage, plan: &Plan, k: usize, text: &str, t: &Theme) {
    let [x, y, w, _] = plan.maps[k];
    let px = fit(text, 23.0 * plan.u, true, w as f32 - 8.0);
    letters::put(img, text, x as f32 + 3.0 * plan.u, y as f32 - plan.sub as f32 + 2.0 * plan.u, px, true, t.ink, None);
}
fn fit(text: &str, px: f32, bold: bool, room: f32) -> f32 { let w = letters::width(text, px, bold); if w > room { px * room / w } else { px } }

/// "October 10, 2024" as "Oct 10".
fn short(day: &str) -> String { let mut p = day.split([' ', ',']); format!("{} {}", p.next().unwrap_or("").chars().take(3).collect::<String>(), p.next().unwrap_or("")) }

/// Title and run on the left; the hour and the day on the right.
pub fn head(img: &mut RgbaImage, plan: &Plan, words: &Words, t: &Theme, zone: &str) {
    let u = plan.u;
    let edge = plan.maps[0][0] as f32 + 2.0 * u;
    let wide = plan.w as f32;
    // A finished map of the product list says its time in its own words.
    let (local, utc) = if words.valid == i64::MIN || words.when.is_some() { (String::new(), String::new()) } else { clock(words.valid, zone) };
    let (big, small, below) = if let Some(w) = &words.when { (w.0.clone(), String::new(), w.1.clone()) } else if utc.is_empty() {
        let mut p: Vec<&str> = local.split(", ").collect();
        let hour = p.pop().unwrap_or("").to_owned();
        (hour, String::new(), p.join(", "))
    } else {
        let mut p: Vec<&str> = local.split(", ").collect();
        let hour = p.pop().unwrap_or("");
        let (hour, zone) = hour.rsplit_once(' ').unwrap_or((hour, ""));
        let zulu = utc.split(' ').take(2).collect::<Vec<_>>().join(" ");
        // The day in London may be another one.
        let day = utc.split(' ').skip(2).collect::<Vec<_>>().join(" ");
        let zulu = if p.join(", ").ends_with(&day) { zulu } else { format!("{zulu} {}", short(&day)) };
        (hour.to_owned(), zone.to_owned(), format!("{}   {zulu}", p.join(", ")))
    };
    let (big, below) = match words.since.filter(|_| words.when.is_none() && !small.is_empty()) {
        Some(from) => {
            let (l, z) = clock(from, zone);
            let hour = l.rsplit(", ").next().and_then(|h| h.rsplit_once(' ')).map_or("", |h| h.0);
            // One AM or PM where both have the same.
            let first = match (hour.rsplit_once(' '), big.rsplit_once(' ')) { (Some(a), Some(b)) if a.1 == b.1 => a.0, _ => hour };
            let zulu = z.split(' ').next().unwrap_or("");
            (format!("{first} to {big}"), below.replacen("   ", &format!("   {zulu} to "), 1))
        }
        None => (big, below),
    };
    let (bx, sx, dx) = (39.0 * u, 21.0 * u, 20.0 * u);
    let sw = letters::width(&small, sx, false);
    let bw = letters::width(&big, bx, true);
    let gap = if small.is_empty() { 0.0 } else { 9.0 * u };
    letters::put(img, &small, wide - edge - sw, 26.0 * u, sx, false, t.grey, None);
    letters::put(img, &big, wide - edge - sw - gap - bw, 9.0 * u, bx, true, t.accent, None);
    let dw = letters::width(&below, dx, false);
    letters::put(img, &below, wide - edge - dw, 60.0 * u, dx, false, t.grey, None);
    let right = (sw + gap + bw).max(0.0);
    let px = fit(&words.title, 37.0 * u, true, wide - 2.0 * edge - right - 30.0 * u);
    letters::put(img, &words.title, edge, 12.0 * u + (37.0 * u - px) * 0.6, px, true, t.ink, None);
    let run = words.run.iter().filter(|s| !s.is_empty()).cloned().collect::<Vec<_>>().join("   |   ");
    let px = fit(&run, 21.0 * u, false, wide - 2.0 * edge - dw - 24.0 * u);
    letters::put(img, &run, edge, 59.0 * u, px, false, t.grey, None);
}

/// The bar shows the part of the colours that the map uses, with the unit beside it.
#[allow(clippy::too_many_arguments)]
pub fn bar(img: &mut RgbaImage, plan: &Plan, (left, right): (f32, f32), look: &Look, scale: &Scale, seen: Option<(f32, f32)>, veiled: bool, note: &str, t: &Theme) {
    let u = plan.u;
    let y0 = (plan.h - plan.foot) as f32;
    if !look.classes.is_empty() { return names(img, plan, (left, right), look, veiled, note, t) }
    let (a, b) = scale.ends();
    let mut ticks: Vec<f32> = match look.tick {
        Some(s) => (0..=((b - a) / s).ceil() as i32).map(|k| (a / s).ceil() * s + k as f32 * s).filter(|v| *v <= b).collect(),
        None if look.steps && look.ticks.len() < 2 => look.stops.iter().map(|s| s.0).collect(),
        None => look.ticks.clone(),
    };
    if ticks.len() < 2 { ticks = vec![a, b] }
    let (p0, p1) = if let Some((lo, hi)) = look.range {
        (scale.place(lo), scale.place(hi))
    } else {
        let (mut lo, hi) = seen.filter(|s| s.0 <= s.1).unwrap_or((a, b));
        let mut hi = hi;
        // Both sides of zero alike; else the bar begins where colours do.
        if look.middle.is_some() { let m = lo.abs().max(hi.abs()); (lo, hi) = (-m, m) } else if look.clear.is_some() || !look.opaque { lo = a }
        let mut first = ticks.iter().rposition(|t| *t <= lo).unwrap_or(0);
        let mut last = ticks.iter().position(|t| *t >= hi).unwrap_or(ticks.len() - 1);
        while last - first < 4.min(ticks.len() - 1) { if last + 1 < ticks.len() { last += 1 } else { first -= 1 } }
        ticks = ticks[first..=last].to_vec();
        (scale.place(ticks[0]), scale.place(ticks[ticks.len() - 1]))
    };
    let unit = &look.unit;
    let (upx, npx) = (20.0 * u, 17.0 * u);
    let uw = letters::width(unit, upx, true);
    let note = noted(look, note, veiled);
    let (x0, x1) = (left + 2.0 * u, right - uw - 14.0 * u);
    let (top, h) = (y0 + 11.0 * u, 20.0 * u);
    letters::put(img, unit, right - uw, top - 1.0 * u, upx, true, t.ink, None);
    let (i0, i1, j0, j1) = (x0 as i32, x1 as i32, top as i32, (top + h) as i32);
    let rim = mix(t.page, t.ink, 0.45);
    for i in i0..=i1 {
        let p = p0 + (p1 - p0) * (i - i0) as f32 / (i1 - i0) as f32;
        // The bar ends inside its last class: a map that stops at 9 feet shows no sliver of the class that begins there.
        let (c, a) = scale.at(p.min(p1 - (p1 - p0) * 0.006));
        let c = mix(t.empty, c, a);
        for j in j0..=j1 { letters::dot(img, i, j, if i == i0 || i == i1 || j == j0 || j == j1 { rim } else { c }, 1.0) }
    }
    let tx = 20.0 * u;
    let mut free = f32::MIN;
    let digits = rustwx_fields::auto::digits(&ticks);
    for v in &ticks {
        let p = scale.place(*v);
        if p < p0 - 1e-4 || p > p1 + 1e-4 { continue }
        let x = x0 + (p - p0) / (p1 - p0) * (x1 - x0);
        let (v, end) = (if look.unsigned { v.abs() } else { *v }, *v);
        // Thousandths, and halves above ten, keep the digits that tell them apart.
        let mut s = if digits > 2 || v.abs() >= 10.0 && v.fract() != 0.0 { format!("{v:.digits$}") } else { number(v) };
        // Which side of a two-sided bar is which stands with its last number.
        if look.unsigned && end == ticks[0] { s += " toward radar" } else if look.unsigned && end == ticks[ticks.len() - 1] { s += " away" }
        let w = letters::width(&s, tx, false);
        if x - w * 0.5 < free { continue }
        for j in j1..=j1 + (4.0 * u) as i32 { letters::dot(img, x.round() as i32, j, t.ink, 0.8) }
        let at = (x - w * 0.5).max(left).min(right - w);
        letters::put(img, &s, at, top + h + 4.0 * u, tx, false, t.ink, None);
        free = at + w + 9.0 * u;
    }
    let ny = top + h + 27.0 * u;
    let mut end = left;
    if plan.words {
        for (v, s) in &look.words {
            let x = x0 + ((scale.place(*v) - p0) / (p1 - p0)) * (x1 - x0);
            let w = letters::width(s, npx, false);
            if x < x0 || x > x1 || x - w * 0.5 < end { continue }
            letters::put(img, s, x - w * 0.5, ny, npx, false, t.grey, None);
            end = x + w * 0.5 + 12.0 * u;
        }
    }
    let ny = if plan.words { ny + 22.0 * u } else { ny - 1.0 * u };
    if !note.is_empty() {
        let px = fit(&note, npx, false, right - left);
        letters::put(img, &note, left + 2.0 * u, ny, px, false, t.grey, None);
    }
}

fn noted(look: &Look, note: &str, veiled: bool) -> String {
    let mut notes: Vec<&str> = Vec::new();
    if !note.is_empty() { notes.push(note) } else if !look.note.is_empty() { notes.push(&look.note) }
    if veiled { notes.push("Gray: no data") }
    notes.join(". ")
}
/// The bar of a field of codes: one box a code, its name inside or under it.
fn names(img: &mut RgbaImage, plan: &Plan, (left, right): (f32, f32), look: &Look, veiled: bool, note: &str, t: &Theme) {
    let u = plan.u;
    let y0 = (plan.h - plan.foot) as f32 + 11.0 * u;
    // Codes that leave the ground bare need no box.
    let mut list: Vec<(&str, Vec<&str>)> = Vec::new();
    // One name after another with the same word is one box in several shades.
    for c in look.classes.iter().filter(|c| !c.1.is_empty()) { match list.last_mut() { Some(l) if l.0 == c.2 => l.1.push(&c.1), _ => list.push((&c.2, vec![&c.1])) } }
    let (gap, h) = (10.0 * u, 26.0 * u);
    let w = ((right - left - gap * (list.len().max(1) - 1) as f32) / list.len().max(1) as f32).min(230.0 * u);
    let px = list.iter().map(|c| fit(c.0, 20.0 * u, true, w - 12.0 * u)).fold(20.0 * u, f32::min);
    let mut x = left;
    for (name, colors) in list {
        for j in y0 as i32..=(y0 + h) as i32 { for i in x as i32..=(x + w) as i32 { letters::dot(img, i, j, hex(colors[(((i as f32 - x) / w * colors.len() as f32) as usize).min(colors.len() - 1)]), 1.0) } }
        let c = hex(colors[colors.len() / 2]);
        let light = c[0] * 0.3 + c[1] * 0.6 + c[2] * 0.1;
        letters::put(img, name, x + (w - letters::width(name, px, true)) * 0.5, y0 + h * 0.5 - px * 0.52, px, true, if light > 0.55 { hex("#101418") } else { hex("#ffffff") }, (colors.len() > 1).then_some((c, 3.0 * u)));
        x += w + gap;
    }
    let bare = look.classes.iter().filter(|c| c.1.is_empty()).map(|c| c.2.as_str()).collect::<Vec<_>>().join(", ");
    let own = noted(look, note, veiled);
    let all = [if bare.is_empty() || matches!(bare.as_str(), "none" | "no" | "0") { String::new() } else { format!("No color: {bare}") }, own].into_iter().filter(|s| !s.is_empty()).collect::<Vec<_>>().join(". ");
    if !all.is_empty() { letters::put(img, &all, left + 2.0 * u, y0 + h + 9.0 * u, fit(&all, 17.0 * u, false, right - left), false, t.grey, None) }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_second_date_is_short() { assert_eq!(short("October 10, 2024"), "Oct 10") }
    #[test]
    fn maps_stay_on_the_page_and_apart() {
        for (w, h) in [(1600, 1200), (2000, 1160), (1080, 1920), (1280, 720)] { for n in 1..=3 {
            let p = Plan::new(w, h, n, true, true, false).unwrap();
            for (k, m) in p.maps.iter().enumerate() {
                assert!(m[0] + m[2] <= w && m[1] >= p.head && m[1] + m[3] <= h - p.foot);
                for o in &p.maps[k + 1..] { assert!(m[0] + m[2] <= o[0] || m[1] + m[3] <= o[1]) }
            }
        } }
        assert!(Plan::new(1600, 1200, 4, false, true, false).is_err());
    }
}
