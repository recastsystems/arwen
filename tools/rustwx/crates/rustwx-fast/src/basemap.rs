//! Land, water and border lines, ready to draw: one file made once from the bundled map data (see `pack`), mapped into
//! memory, of which a map touches only the pieces inside it.
use crate::raster::{mul, Mask, Seg};
use crate::view::View;
use rayon::prelude::*;
use std::path::Path;

/// What a piece of the basemap is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Kind {
    /// Filled: the world's land; the United States from its county shores; lakes the county shores already leave out;
    /// lakes inside land.
    Land = 0, UsLand = 1, OuterLake = 2, Lake = 3,
    /// Lines: shore of the world's land, of the United States, of lakes; borders of countries, states and counties.
    Coast = 4, UsCoast = 5, LakeShore = 6, Country = 7, State = 8, County = 9,
    /// The part of the United States' outline that is a land border.
    UsBorder = 10,
}

/// One closed ring or open line: 32 bytes.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct Piece { pub bbox: [f32; 4], pub start: u32, pub n: u32, pub kind: u8, pub level: u8, pub tile: u16, pub pad: u32 }
pub const MAGIC: &[u8; 8] = b"RWFMAP05";
/// How far, in degrees, the lines of each level may lie from the source.
pub const LEVELS: [f64; 5] = [0.0004, 0.003, 0.012, 0.045, 0.16];
/// Edge of the squares filled shapes are cut in, degrees, for each level.
pub const TILES: [f64; 5] = [2.0, 4.0, 8.0, 15.0, 30.0];

pub struct Pack { map: memmap2::Mmap, pieces: usize, points: usize }

/// Coverage masks of one view.
pub struct Ground { pub land: Mask, pub coast: Mask, pub shore: Mask, pub country: Mask, pub state: Mask, pub county: Mask }

impl Pack {
    pub fn open(path: &Path) -> Result<Self, String> {
        let file = std::fs::File::open(path).map_err(|e| format!("map lines {}: {e}", path.display()))?;
        // The file is only ever replaced whole, by a rename, so a mapped one does not change underneath.
        let map = unsafe { memmap2::Mmap::map(&file) }.map_err(|e| format!("map lines {}: {e}", path.display()))?;
        if map.len() < 32 || &map[..8] != MAGIC { return Err(format!("{} is not a map line file of this version; make it again with: rw_fastmap pack", path.display())) }
        let n = |k: usize| u64::from_le_bytes(map[k..k + 8].try_into().unwrap()) as usize;
        let (pieces, points) = (n(8), n(16));
        if map.len() != 32 + pieces * std::mem::size_of::<Piece>() + points * 8 { return Err(format!("{} is cut short", path.display())) }
        Ok(Self { map, pieces, points })
    }
    fn pieces(&self) -> &[Piece] {
        // Length checked in `open`; the header is 32 bytes, so both tables are aligned.
        unsafe { std::slice::from_raw_parts(self.map.as_ptr().add(32).cast(), self.pieces) }
    }
    fn points(&self) -> &[[f32; 2]] {
        unsafe { std::slice::from_raw_parts(self.map.as_ptr().add(32 + self.pieces * std::mem::size_of::<Piece>()).cast(), self.points) }
    }

    /// The pieces of one kind inside the view, as line pieces in pixels.
    pub fn segments(&self, view: &View, kind: Kind) -> Vec<Seg> {
        let want = view.degrees() * 0.3;
        let level = LEVELS.iter().rposition(|t| *t <= want).unwrap_or(0) as u8;
        let closed = (kind as u8) < 4;
        let lon0 = view.proj.lon0();
        let r = view.reach;
        let points = self.points();
                let tile = TILES[level as usize] / 16.0;
        let found: Vec<(Piece, f64)> = self.pieces().iter().filter(|p| p.kind == kind as u8 && p.level == level && f64::from(p.bbox[2]) <= r[3] && f64::from(p.bbox[3]) >= r[2])
            .flat_map(|p| [-720.0, -360.0, 0.0, 360.0].map(|turn| (*p, turn - lon0)))
            .filter(|(p, s)| f64::from(p.bbox[0]) + s <= r[1] && f64::from(p.bbox[1]) + s >= r[0] && p.bbox[0] as f64 + s < 180.0 && p.bbox[1] as f64 + s > -180.0)
            .collect();
        let (w, h) = (view.w as f64, view.h as f64);
        found.par_iter().with_min_len(16).fold(Vec::new, |mut out: Vec<Seg>, (p, shift)| {
            let ring = &points[p.start as usize..(p.start + p.n) as usize];
            let mut last: Option<([f64; 2], (f64, f64, bool))> = None;
            let mut put = |a: (f64, f64, bool), b: (f64, f64, bool)| {
                if closed {
                    // Edges right of, over or under the map add nothing; those left of it do.
                    if a.0.min(b.0) > w || a.1.max(b.1) < 0.0 || a.1.min(b.1) > h { return }
                    out.push([a.0.max(-9e4) as f32, a.1 as f32, b.0.max(-9e4) as f32, b.1 as f32]);
                } else {
                    if !a.2 || !b.2 || a.0.max(b.0) < -8.0 || a.0.min(b.0) > w + 8.0 || a.1.max(b.1) < -8.0 || a.1.min(b.1) > h + 8.0 { return }
                    out.push([a.0 as f32, a.1 as f32, b.0 as f32, b.1 as f32]);
                }
            };
            for k in 0..ring.len() + usize::from(closed) {
                let q = ring[k % ring.len()];
                let q = [f64::from(q[0]), f64::from(q[1])];
                if let Some((a, pa)) = last {
                    // The straight sides of a cut run along a meridian or parallel, which a map may bend: both
                    // neighbours put their extra points at the same places, so no gap opens between them.
                    let side = if closed && a[0] == q[0] { 1 } else if closed && a[1] == q[1] { 0 } else { 2 };
                    let mut from = pa;
                    if side < 2 && (q[side] - a[side]).abs() > tile {
                        let (lo, hi) = (a[side].min(q[side]), a[side].max(q[side]));
                        let mut marks: Vec<f64> = ((lo / tile).floor() as i64 + 1..).map(|m| m as f64 * tile).take_while(|m| *m < hi).collect();
                        if q[side] < a[side] { marks.reverse() }
                        for m in marks {
                            let e = if side == 0 { [m, a[1]] } else { [a[0], m] };
                            let to = view.forward(e[0] + shift, e[1]);
                            put(from, to);
                            from = to;
                        }
                    }
                    let to = view.forward(q[0] + shift, q[1]);
                    put(from, to);
                    last = Some((q, to));
                } else {
                    last = Some((q, view.forward(q[0] + shift, q[1])));
                }
            }
            out
        }).reduce(Vec::new, |mut a, b| { a.extend(b); a })
    }

    /// Land and lines of a view. Widths in pixels: coast, lake shore, country, state, county; zero leaves a line out.
    pub fn ground(&self, view: &View, widths: [f32; 5]) -> Ground {
        let (w, h) = (view.w, view.h);
        let km = view.km() as f32;
        // Close up, the finer county shores stand for the United States and the coarse world shore near them goes.
        let fine = km < 4.0;
        let kinds = [Kind::Land, Kind::UsLand, Kind::OuterLake, Kind::Lake, Kind::Coast, Kind::UsCoast, Kind::LakeShore, Kind::Country, Kind::State, Kind::County, Kind::UsBorder];
        let s: Vec<Vec<Seg>> = kinds.par_iter().map(|&k| {
            let off = match k { Kind::County => widths[4] <= 0.0, Kind::State => widths[3] <= 0.0, _ => false };
            if off { Vec::new() } else { self.segments(view, k) }
        }).collect();
        let get = |k: Kind| s[k as usize].as_slice();
        let fill = |k: Kind| { let mut m = Mask::new(w, h); m.fill(get(k)); m };
        let line = |k: &[Kind], width: f32| { let mut m = Mask::new(w, h); if width > 0.0 { for k in k { m.stroke(get(*k), width) } } m };
        let ((land, lakes), (coast, (shore, (country, (state, county))))) = rayon::join(
            || rayon::join(|| {
                let mut land = fill(Kind::Land);
                if !get(Kind::UsBorder).is_empty() { land.stroke(get(Kind::UsBorder), 8.0 / km) }
                if !get(Kind::OuterLake).is_empty() { land.each(&fill(Kind::OuterLake), |a, b| mul(a, 255 - b)) }
                if fine && !get(Kind::UsCoast).is_empty() {
                    let mut near = Mask::new(w, h);
                    near.stroke(get(Kind::UsCoast), 12.0 / km);
                    land.each(&near, |a, b| mul(a, 255 - b));
                }
                if !get(Kind::UsLand).is_empty() { land.each(&fill(Kind::UsLand), |a, b| a.max(b)) }
                land
            }, || fill(Kind::Lake)),
            || rayon::join(|| line(&[Kind::Coast, Kind::UsCoast], widths[0]),
                || rayon::join(|| line(&[Kind::LakeShore], widths[1]),
                    || rayon::join(|| line(&[Kind::Country, Kind::UsBorder], widths[2]),
                        || rayon::join(|| line(&[Kind::State], widths[3]), || line(&[Kind::County], widths[4]))))));
        let mut g = Ground { land, coast, shore, country, state, county };
        if !get(Kind::Lake).is_empty() { g.land.each(&lakes, |a, b| mul(a, 255 - b)) }
        // Borders are drawn on land only: none crosses a lake or runs out to sea.
        for m in [&mut g.country, &mut g.state, &mut g.county] { m.each(&g.land, mul) }
        g
    }
}
