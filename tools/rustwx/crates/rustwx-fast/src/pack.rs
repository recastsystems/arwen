//! Makes the one map line file from the bundled public-domain shapes (Natural Earth 1:10 million, US Census counties
//! 1:5 million). The county file gives the United States its own finer shore, its state lines and its county lines, so
//! no shore or border is drawn twice from two sources that disagree by a mile.
use crate::basemap::{Kind, Piece, LEVELS, MAGIC, TILES};
use crate::raster::{Mask, Seg};
use rayon::prelude::*;
use shapefile::Shape;
use std::collections::HashMap;
use std::path::Path;

type P = [f64; 2];
type Line = Vec<P>;

fn read(path: &Path) -> Result<Vec<Vec<Line>>, String> {
    let shapes = shapefile::ShapeReader::from_path(path).map_err(|e| format!("{}: {e}", path.display()))?
        .read().map_err(|e| format!("{}: {e}", path.display()))?;
    let line = |p: &[shapefile::Point]| p.iter().map(|p| [p.x, p.y]).collect::<Line>();
    Ok(shapes.iter().map(|s| match s {
        Shape::Polyline(l) => l.parts().iter().map(|p| line(p)).collect(),
        Shape::Polygon(g) => g.rings().iter().map(|r| line(r.points())).collect(),
        _ => Vec::new(),
    }).collect())
}

/// The two letters or digits of the first field (STATEFP) of every row of the table beside a shape file.
fn state_codes(shp: &Path, rows: usize) -> Option<Vec<[u8; 2]>> {
    let b = std::fs::read(shp.with_extension("dbf")).ok()?;
    let n = u32::from_le_bytes(b.get(4..8)?.try_into().ok()?) as usize;
    let (head, len) = (u16::from_le_bytes(b.get(8..10)?.try_into().ok()?) as usize, u16::from_le_bytes(b.get(10..12)?.try_into().ok()?) as usize);
    if n != rows || !b.get(32..64)?.starts_with(b"STATEFP\0") { return None }
    (0..n).map(|k| b.get(head + k * len + 1..head + k * len + 3)?.try_into().ok()).collect()
}

/// Points by quarter-degree square, for distances up to about 15 miles.
struct Near { bins: HashMap<(i32, i32), Vec<P>> }
const BIN: f64 = 0.25;
impl Near {
    fn new<'a>(lines: impl Iterator<Item = &'a [P]>) -> Self {
        let mut bins: HashMap<(i32, i32), Vec<P>> = HashMap::new();
        for l in lines { for p in dense(l, 0.008) { bins.entry(Self::bin(p)).or_default().push(p) } }
        Self { bins }
    }
    fn bin(p: P) -> (i32, i32) { ((p[0] / BIN).floor() as i32, (p[1] / BIN).floor() as i32) }
    /// Kilometres to the nearest point, infinite beyond the squares around.
    fn km(&self, p: P) -> f64 {
        let (i, j) = Self::bin(p);
        let c = p[1].to_radians().cos();
        let mut best = f64::INFINITY;
        for a in i - 1..=i + 1 { for b in j - 1..=j + 1 { if let Some(v) = self.bins.get(&(a, b)) {
            for q in v { best = best.min(((q[0] - p[0]) * c).powi(2) + (q[1] - p[1]).powi(2)) }
        } } }
        best.sqrt() * 111.195
    }
}
fn dense(l: &[P], step: f64) -> Line {
    let mut out = Vec::new();
    for p in l.windows(2) {
        let n = ((p[1][0] - p[0][0]).hypot(p[1][1] - p[0][1]) / step).ceil().max(1.0) as usize;
        for k in 0..n { let t = k as f64 / n as f64; out.push([p[0][0] + (p[1][0] - p[0][0]) * t, p[0][1] + (p[1][1] - p[0][1]) * t]) }
    }
    out.extend(l.last());
    out
}

/// Fewer points, none of the left-out ones farther than `tol` degrees (of latitude) from the line that is left.
fn thin(l: &[P], tol: f64) -> Line {
    if tol <= 0.0 || l.len() < 3 { return l.to_vec() }
    let mut keep = vec![false; l.len()];
    keep[0] = true;
    keep[l.len() - 1] = true;
    let mut todo = vec![(0, l.len() - 1)];
    if l[0] == l[l.len() - 1] {
        // A ring has no ends: it is held at the point farthest from its first.
        let far = (1..l.len() - 1).max_by(|&a, &b| { let d = |k: usize| (l[k][0] - l[0][0]).hypot(l[k][1] - l[0][1]); d(a).total_cmp(&d(b)) }).unwrap_or(0);
        keep[far] = true;
        todo = vec![(0, far), (far, l.len() - 1)];
    }
    while let Some((a, b)) = todo.pop() {
        if b < a + 2 { continue }
        let c = l[a][1].to_radians().cos().max(0.05);
        let (dx, dy) = ((l[b][0] - l[a][0]) * c, l[b][1] - l[a][1]);
        let n = dx * dx + dy * dy;
        let (mut far, mut at) = (0.0, a);
        for k in a + 1..b {
            let (x, y) = ((l[k][0] - l[a][0]) * c, l[k][1] - l[a][1]);
            let t = if n > 0.0 { ((x * dx + y * dy) / n).clamp(0.0, 1.0) } else { 0.0 };
            let d = (x - dx * t).hypot(y - dy * t);
            if d > far { far = d; at = k }
        }
        if far > tol { keep[at] = true; todo.push((a, at)); todo.push((at, b)) }
    }
    l.iter().zip(keep).filter(|(_, k)| *k).map(|(p, _)| *p).collect()
}

/// A closed ring (first point not repeated) cut to the squares of `size` degrees.
fn cut(ring: Line, size: f64, out: &mut Vec<Line>) {
    let lim = |e: usize| ring.iter().map(|p| p[e]).fold((f64::INFINITY, f64::NEG_INFINITY), |a, v| (a.0.min(v), a.1.max(v)));
    for e in 0..2 {
        let (lo, hi) = lim(e);
        let (a, b) = ((lo / size).floor(), (hi / size).ceil());
        if b - a > 1.0 {
            let at = ((a + b) * 0.5).floor().max(a + 1.0) * size;
            for side in [-1.0, 1.0] {
                let mut part: Line = Vec::new();
                for k in 0..ring.len() {
                    let (p, q) = (ring[k], ring[(k + 1) % ring.len()]);
                    let (dp, dq) = ((p[e] - at) * side, (q[e] - at) * side);
                    if dp >= 0.0 { part.push(p) }
                    if (dp > 0.0 && dq < 0.0) || (dp < 0.0 && dq > 0.0) {
                        let t = dp / (dp - dq);
                        let mut m = [p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t];
                        m[e] = at;
                        part.push(m);
                    }
                }
                part.dedup();
                if part.len() > 2 { cut(part, size, out) }
            }
            return;
        }
    }
    out.push(ring);
}

/// Runs of consecutive points for which `keep` holds on the stretch between them.
fn runs(l: &[P], keep: impl Fn(P) -> bool) -> Vec<Line> {
    let mut out: Vec<Line> = Vec::new();
    let mut open = false;
    for p in l.windows(2) {
        // A long stretch is judged piece by piece.
        for q in dense(p, 0.05).windows(2) {
            if keep([(q[0][0] + q[1][0]) * 0.5, (q[0][1] + q[1][1]) * 0.5]) {
                if open { out.last_mut().unwrap().push(q[1]) } else { out.push(q.to_vec()); open = true }
            } else { open = false }
        }
    }
    out
}

struct Us { outline: Vec<Line>, shore: Vec<Line>, border: Vec<Line>, state: Vec<Line>, county: Vec<Line>, inside: Mask, near: Near }
const BOX: [f64; 4] = [-180.0, -60.0, 15.0, 73.0];
const PX: f64 = 0.01;

impl Us {
    fn holds(&self, p: P) -> bool {
        let (x, y) = ((p[0] - BOX[0]) / PX, (p[1] - BOX[2]) / PX);
        x >= 0.0 && y >= 0.0 && (x as usize) < self.inside.w && (y as usize) < self.inside.h && self.inside.data[y as usize * self.inside.w + x as usize] > 127
    }
}

fn united_states(counties: Vec<Vec<Line>>, codes: Option<Vec<[u8; 2]>>, states: &Near, countries: &Near) -> Us {
    let key = |p: P| ((p[0] * 1e6).round() as i64, (p[1] * 1e6).round() as i64);
    let mut owner: HashMap<((i64, i64), (i64, i64)), u32> = HashMap::new();
    for (c, rings) in counties.iter().enumerate() { for r in rings { for e in r.windows(2) { owner.insert((key(e[0]), key(e[1])), c as u32); } } }
    let none = u32::MAX;
    // Each county's outline in stretches that have one neighbour each.
    let mut stretches: Vec<(u32, u32, Line)> = Vec::new();
    for (c, rings) in counties.iter().enumerate() {
        for r in rings {
            let n = r.len() - 1;
            if n < 3 { continue }
            let who: Vec<u32> = (0..n).map(|k| owner.get(&(key(r[k + 1]), key(r[k]))).copied().unwrap_or(none)).collect();
            let first = (0..n).find(|&k| who[k] != who[(k + n - 1) % n]).unwrap_or(0);
            let mut line = vec![r[first]];
            for s in 0..n {
                let k = (first + s) % n;
                line.push(r[k + 1]);
                if s + 1 == n || who[(k + 1) % n] != who[k] {
                    stretches.push((c as u32, who[k], std::mem::replace(&mut line, vec![r[k + 1]])));
                }
            }
        }
    }
    // Which counties are one state: the table beside the shapes says so. Without the table: Two neighbours are in one state when their common
    // line strays more than 7 km from every state line of the coarser world file.
    let mut root: Vec<u32> = (0..counties.len() as u32).collect();
    fn find(r: &mut [u32], mut k: u32) -> u32 { while r[k as usize] != k { r[k as usize] = r[r[k as usize] as usize]; k = r[k as usize] } k }
    if let Some(codes) = &codes {
        let mut first: HashMap<[u8; 2], u32> = HashMap::new();
        for (k, c) in codes.iter().enumerate() { root[k] = *first.entry(*c).or_insert(k as u32) }
    }
    let shared: Vec<&(u32, u32, Line)> = stretches.iter().filter(|s| s.1 != none && s.0 < s.1).collect();
    let away: Vec<(f64, f64)> = shared.par_iter().map(|s| {
        let d: Vec<f64> = dense(&s.2, 0.01).into_iter().map(|p| states.km(p).min(countries.km(p)).min(40.0)).collect();
        (d.iter().copied().fold(0.0, f64::max), d.iter().sum::<f64>() / d.len() as f64)
    }).collect();
    if codes.is_none() { for (s, a) in shared.iter().zip(&away) { if a.0 > 7.0 { let (x, y) = (find(&mut root, s.0), find(&mut root, s.1)); root[x as usize] = y } } }
    // Small places wholly beside a state line (independent cities) join the neighbour whose common line lies farthest off.
    let mut order: Vec<usize> = (0..shared.len()).collect();
    order.sort_by(|&a, &b| away[b].1.total_cmp(&away[a].1));
    for k in order {
        if codes.is_some() { break }
        if away[k].1 < 1.6 { break }
        let (x, y) = (find(&mut root, shared[k].0), find(&mut root, shared[k].1));
        if x == y { continue }
        let size = |r: &mut Vec<u32>, t: u32| (0..r.len() as u32).filter(|&c| find(r, c) == t).count();
        if size(&mut root, x).min(size(&mut root, y)) < 3 { root[x as usize] = y }
    }
    let mut sizes: HashMap<u32, usize> = HashMap::new();
    for c in 0..counties.len() as u32 { *sizes.entry(find(&mut root, c)).or_default() += 1 }
    eprintln!("counties {} in {} groups, {} of them with three or more", counties.len(), sizes.len(), sizes.values().filter(|n| **n > 2).count());
    let (mut state, mut county) = (Vec::new(), Vec::new());
    for s in &shared { if find(&mut root, s.0) == find(&mut root, s.1) { county.push(s.2.clone()) } else { state.push(s.2.clone()) } }

    let outer: Vec<Line> = stretches.iter().filter(|s| s.1 == none).map(|s| s.2.clone()).collect();
    let near_all = Near::new(outer.iter().map(|l| l.as_slice()));
    let (mut shore, mut border) = (Vec::new(), Vec::new());
    for l in &outer {
        shore.extend(runs(l, |p| countries.km(p) > 3.5));
        border.extend(runs(l, |p| countries.km(p) <= 3.5));
    }
    let outline = join(outer);
    let mut inside = Mask::new(((BOX[1] - BOX[0]) / PX) as usize, ((BOX[3] - BOX[2]) / PX) as usize);
    let segs: Vec<Seg> = outline.iter().flat_map(|r| r.windows(2)).map(|e| {
        let f = |p: P| [((p[0] - BOX[0]) / PX) as f32, ((p[1] - BOX[2]) / PX) as f32];
        let (a, b) = (f(e[0]), f(e[1]));
        [a[0], a[1], b[0], b[1]]
    }).collect();
    inside.fill(&segs);
    Us { outline, shore: join(shore), border: join(border), state: join(state), county: join(county), inside, near: near_all }
}

/// Lines put end to end where one starts at the point another stops.
fn join(lines: Vec<Line>) -> Vec<Line> {
    let key = |p: P| (p[0].to_bits(), p[1].to_bits());
    let mut by: HashMap<(u64, u64), Vec<usize>> = HashMap::new();
    for (k, l) in lines.iter().enumerate() { by.entry(key(l[0])).or_default().push(k) }
    let ends: std::collections::HashSet<(u64, u64)> = lines.iter().map(|l| key(l[l.len() - 1])).collect();
    let mut used = vec![false; lines.len()];
    let mut out = Vec::new();
    // Open lines start where nothing stops; what is left after them are rings.
    let mut order: Vec<usize> = (0..lines.len()).collect();
    order.sort_by_key(|&k| ends.contains(&key(lines[k][0])));
    for k in order {
        if used[k] { continue }
        used[k] = true;
        let mut l = lines[k].clone();
        while l[0] != l[l.len() - 1] {
            let Some(n) = by.get(&key(l[l.len() - 1])).and_then(|v| v.iter().copied().find(|n| !used[*n])) else { break };
            used[n] = true;
            l.extend(&lines[n][1..]);
        }
        out.push(l);
    }
    out
}

/// Read the bundled shapes under `dir` and write the map line file.
pub fn build(dir: &Path, county_file: &Path, out: &Path) -> Result<(), String> {
    let ne = |n: &str| read(&dir.join("natural_earth_10m").join(format!("ne_10m_{n}.shp")));
    let flat = |v: Vec<Vec<Line>>| v.into_iter().flatten().filter(|l| l.len() > 1).collect::<Vec<Line>>();
    let (land, lakes) = (flat(ne("land")?), flat(ne("lakes")?));
    // The shore is the edge of the land itself, so no island is filled without a line round it; the straight cuts of the
    // file at the date line and the south pole are no shore.
    let coast: Vec<Line> = land.iter().flat_map(|l| runs(l, |p| p[0].abs() < 179.999 && p[1] > -89.9)).collect();
    let (country, state) = (flat(ne("admin_0_boundary_lines_land")?), flat(ne("admin_1_states_provinces_lines")?));
    let counties = read(county_file)?;
    let codes = state_codes(county_file, counties.len());
    let america = |l: &&[P]| l.iter().any(|p| p[0] < -60.0 && p[1] > 15.0);
    let near_state = Near::new(state.iter().map(|l| l.as_slice()).filter(america));
    let near_country = Near::new(country.iter().map(|l| l.as_slice()).filter(america));
    let us = united_states(counties, codes, &near_state, &near_country);

    // What the county shores replace: world shores close to them or inside them.
    let ours = |p: P| p[0] < -60.0 && p[1] > 15.0 && (us.near.km(p) < 6.5 || us.holds(p));
    let mut items: Vec<(Kind, Vec<Line>)> = Vec::new();
    items.push((Kind::Land, land));
    items.push((Kind::UsLand, us.outline.clone()));
    let (mut outer, mut inner, mut shores, mut big) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for l in lakes {
        let part = l.iter().filter(|p| us.holds(**p)).count() as f64 / l.len() as f64;
        if part < 0.9 && l.iter().any(|p| us.near.km(*p) < 6.5) {
            big.extend(runs(&l, |p| !ours(p)));
            outer.push(l);
        } else { shores.push(l.clone()); inner.push(l) }
    }
    // The far shore of a lake the United States ends at is drawn like the near one.
    items.push((Kind::Coast, big));
    items.push((Kind::OuterLake, outer));
    items.push((Kind::Lake, inner));
    items.push((Kind::Coast, coast.par_iter().flat_map_iter(|l| if l.iter().any(|p| p[0] < -60.0) { runs(l, |p| !ours(p)) } else { vec![l.clone()] }).collect()));
    items.push((Kind::UsCoast, us.shore.clone()));
    items.push((Kind::LakeShore, shores));
    items.push((Kind::Country, country.iter().flat_map(|l| runs(l, |p| !(p[0] < -60.0 && us.near.km(p) < 6.5))).collect()));
    items.push((Kind::State, us.state.clone()));
    items.push((Kind::State, state.par_iter().flat_map_iter(|l| if l.iter().any(|p| p[0] < -60.0) { runs(l, |p| !(us.near.km(p) < 9.0 || us.holds(p))) } else { vec![l.clone()] }).collect()));
    items.push((Kind::County, us.county.clone()));
    items.push((Kind::UsBorder, us.border.clone()));

    let made: Vec<(Kind, u8, Line)> = items.par_iter().flat_map_iter(|(kind, lines)| (0..LEVELS.len()).flat_map(move |level| {
        let mut made = Vec::new();
        for l in lines {
            let mut l = thin(l, LEVELS[level]);
            if (*kind as u8) < 4 {
                if l[0] == l[l.len() - 1] { l.pop(); }
                if l.len() < 3 { continue }
                let mut parts = Vec::new();
                cut(l, TILES[level], &mut parts);
                made.extend(parts.into_iter().map(|p| (*kind, level as u8, p)));
            } else {
                // Rings smaller than the level can show are left out.
                if l.len() < 2 { continue }
                let mut k = 0;
                while k + 1 < l.len() { let e = (k + 48).min(l.len() - 1); made.push((*kind, level as u8, l[k..=e].to_vec())); k = e }
            }
        }
        made
    })).collect();
    let mut order: Vec<usize> = (0..made.len()).collect();
    // Pieces used together lie together.
    order.sort_by_key(|&k| { let (kind, level, l) = &made[k]; (*level, *kind as u8, (l[0][1] / 4.0).floor() as i64, (l[0][0] / 4.0).floor() as i64) });
    let (mut head, mut body) = (Vec::new(), Vec::new());
    let mut start = 0u32;
    for k in order {
        let (kind, level, l) = &made[k];
        let q: Vec<[f32; 2]> = l.iter().map(|p| [p[0] as f32, p[1] as f32]).collect();
        let b = q.iter().fold([f32::INFINITY, f32::NEG_INFINITY, f32::INFINITY, f32::NEG_INFINITY], |b, p| [b[0].min(p[0]), b[1].max(p[0]), b[2].min(p[1]), b[3].max(p[1])]);
        head.push(Piece { bbox: b, start, n: q.len() as u32, kind: *kind as u8, level: *level, tile: 0, pad: 0 });
        start += q.len() as u32;
        body.extend(q);
    }
    let mut bytes = Vec::with_capacity(32 + head.len() * 32 + body.len() * 8);
    bytes.extend(MAGIC);
    bytes.extend((head.len() as u64).to_le_bytes());
    bytes.extend((body.len() as u64).to_le_bytes());
    bytes.extend([0u8; 8]);
    for p in &head {
        for v in p.bbox { bytes.extend(v.to_le_bytes()) }
        bytes.extend(p.start.to_le_bytes());
        bytes.extend(p.n.to_le_bytes());
        bytes.extend([p.kind, p.level, 0, 0, 0, 0, 0, 0]);
    }
    for p in &body { bytes.extend(p[0].to_le_bytes()); bytes.extend(p[1].to_le_bytes()) }
    let tmp = out.with_extension(format!("tmp{}", std::process::id()));
    std::fs::write(&tmp, &bytes).and_then(|()| std::fs::rename(&tmp, out)).map_err(|e| format!("{}: {e}", out.display()))?;
    eprintln!("{} pieces, {} points, {:.1} MB", head.len(), body.len(), bytes.len() as f64 / 1e6);
    Ok(())
}
