use crate::color::Rgba;
use crate::colormap::{ColorLookup, LeveledColormap};
use crate::overlay::MapExtent;
use crate::projection::ProjectionProjector;
use crate::request::{GeographicClipBounds, RasterSampleMode};
use image::RgbaImage;
use rayon::prelude::*;
use std::cell::Cell;

fn projected_pixel_to_f64(point: (f32, f32)) -> (f64, f64) {
    (point.0 as f64, point.1 as f64)
}

pub fn cuda_rasterize_stats() -> [(&'static str, usize); 2] {
    #[cfg(any(windows, target_os = "linux"))]
    {
        crate::rasterize_cuda::stats()
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        [
            ("structured raster CUDA OK", 0),
            ("structured raster CUDA failed", 0),
        ]
    }
}

pub fn print_cuda_rasterize_stats_if_enabled() {
    if std::env::var_os("RUSTWX_CUDA_RASTERIZE_DEBUG").is_some() {
        for (name, count) in cuda_rasterize_stats() {
            eprintln!("{name}: {count}");
        }
    }
}

/// Rasterize a 2D grid into an RGBA image using bilinear sampling.
///
/// `data` is row-major `[ny][nx]`. The image maps grid row 0 to the
/// bottom of the image (geographic convention: south at bottom).
pub fn rasterize_grid(
    data: &[f64],
    ny: usize,
    nx: usize,
    cmap: &LeveledColormap,
    sample_mode: RasterSampleMode,
    img_w: u32,
    img_h: u32,
) -> RgbaImage {
    #[cfg(any(windows, target_os = "linux"))]
    if let Some(img) =
        crate::rasterize_cuda::render(data, ny, nx, cmap, sample_mode, img_w, img_h, None)
    {
        return img;
    }
    rasterize_grid_cpu(data, ny, nx, cmap, sample_mode, img_w, img_h)
}

fn rasterize_grid_cpu(
    data: &[f64],
    ny: usize,
    nx: usize,
    cmap: &LeveledColormap,
    sample_mode: RasterSampleMode,
    img_w: u32,
    img_h: u32,
) -> RgbaImage {
    let mut img = RgbaImage::new(img_w, img_h);

    if ny == 0 || nx == 0 {
        return img;
    }

    let x_den = img_w.saturating_sub(1).max(1) as f64;
    let y_den = img_h.saturating_sub(1).max(1) as f64;
    let gx_den = nx.saturating_sub(1).max(1) as f64;
    let gy_den = ny.saturating_sub(1).max(1) as f64;

    img.as_mut()
        .par_chunks_mut((img_w as usize * 4).max(1))
        .enumerate()
        .for_each(|(py, row)| {
            let py = py as u32;
            for px in 0..img_w {
                let gx = px as f64 / x_den * gx_den;
                let gy = (img_h.saturating_sub(1) - py) as f64 / y_den * gy_den;

                let value = match sample_mode {
                    RasterSampleMode::Nearest => {
                        let i = (gx.round() as usize).min(nx - 1);
                        let j = (gy.round() as usize).min(ny - 1);
                        data[j * nx + i]
                    }
                    RasterSampleMode::Linear => {
                        let i0 = gx.floor() as usize;
                        let j0 = gy.floor() as usize;
                        let i1 = (i0 + 1).min(nx - 1);
                        let j1 = (j0 + 1).min(ny - 1);
                        let fx = gx - i0 as f64;
                        let fy = gy - j0 as f64;

                        let v00 = data[j0 * nx + i0];
                        let v10 = data[j0 * nx + i1];
                        let v01 = data[j1 * nx + i0];
                        let v11 = data[j1 * nx + i1];

                        bilinear(v00, v10, v01, v11, fx, fy)
                    }
                };
                let color = cmap.map(value);
                row[px as usize * 4..px as usize * 4 + 4].copy_from_slice(&color.to_image_rgba().0);
            }
        });

    img
}

/// Rasterize a 2D grid on a projected mesh.
///
/// `pixel_points` contains local image coordinates in map space, one per grid
/// point, or `None` when the projected point falls outside the valid extent.
///
/// `sample_mode` decides what a pixel between grid points shows: the
/// interpolated value, or the value of the nearest grid point. Nearest is
/// what a category field needs, because a value between two codes is not a
/// code, so both the rectilinear and the projected path honour it. The
/// interpolated value is the bilinear one of the four grid points around the
/// pixel on both paths, so no direction on the map is drawn differently from
/// another.
pub fn rasterize_projected_grid(
    data: &[f64],
    ny: usize,
    nx: usize,
    pixel_points: &[Option<(f32, f32)>],
    cmap: &LeveledColormap,
    sample_mode: RasterSampleMode,
    img_w: u32,
    img_h: u32,
) -> RgbaImage {
    if let Some(img) = rasterize_rectilinear_projected_grid(
        data,
        ny,
        nx,
        pixel_points,
        cmap,
        sample_mode,
        img_w,
        img_h,
    ) {
        return img;
    }

    let mut img = RgbaImage::new(img_w, img_h);

    if ny < 2 || nx < 2 || pixel_points.len() != ny * nx {
        return img;
    }

    if img_w == 0 || img_h == 0 {
        return img;
    }
    let steps = ColourSteps::new(cmap);
    draw_squares(
        &mut img,
        ny,
        nx,
        pixel_points,
        Brush::new,
        |pixels, origin, cell, brush| {
            rasterize_square_rows(
                pixels,
                img_w,
                origin,
                data,
                nx,
                pixel_points,
                cell,
                cmap,
                sample_mode,
                &steps,
                brush,
            );
        },
    );
    feather_projected_raster_edges(&mut img);
    img
}

/// Call `draw` for every grid square whose four corners are on the map, in
/// grid order, on several threads. It is given the rows of the picture it may
/// write, the first of them, the square and what its worker keeps from square
/// to square (`keep` makes one).
fn draw_squares<K>(
    img: &mut RgbaImage,
    ny: usize,
    nx: usize,
    pixel_points: &[Option<(f32, f32)>],
    keep: impl Fn() -> K + Sync,
    draw: impl Fn(&mut [u8], usize, usize, &mut K) + Sync,
) {
    let (img_w, img_h) = img.dimensions();
    // Each stripe owns only its rows of ONE output image. Its cell list is
    // in the original traversal order, so shared sides and masked cells keep
    // the same writer whatever the number of stripes. No image per worker
    // and no blending reduction.
    const STRIPE_ROWS: usize = 64;
    let stripes = (img_h as usize).div_ceil(STRIPE_ROWS);
    let mut cells = vec![Vec::<usize>::new(); stripes];
    let max_references = (ny - 1).saturating_mul(nx - 1).saturating_mul(2);
    let mut references = 0usize;
    let mut bounded = true;
    'bins: for j in 0..ny - 1 {
        for i in 0..nx - 1 {
            let cell = j * nx + i;
            let points = [
                pixel_points[cell],
                pixel_points[cell + 1],
                pixel_points[cell + nx],
                pixel_points[cell + nx + 1],
            ];
            let [Some(a), Some(b), Some(c), Some(d)] = points else {
                continue;
            };
            let lo = (a.1 as f64)
                .min(b.1 as f64)
                .min(c.1 as f64)
                .min(d.1 as f64)
                .floor()
                .max(0.0) as usize;
            let hi = (a.1 as f64)
                .max(b.1 as f64)
                .max(c.1 as f64)
                .max(d.1 as f64)
                .ceil()
                .min(img_h as f64 - 1.0)
                .max(0.0) as usize;
            if lo > hi || lo >= img_h as usize {
                continue;
            }
            let (first, last) = (lo / STRIPE_ROWS, hi / STRIPE_ROWS);
            references = references.saturating_add(last - first + 1);
            if references > max_references {
                bounded = false;
                break 'bins;
            }
            for stripe in &mut cells[first..=last] {
                stripe.push(cell);
            }
        }
    }
    if bounded {
        let row_bytes = img_w as usize * 4;
        img.as_mut()
            .par_chunks_mut(row_bytes * STRIPE_ROWS)
            .enumerate()
            .for_each(|(stripe, bytes)| {
                let origin = stripe * STRIPE_ROWS;
                let mut kept = keep();
                for &cell in &cells[stripe] {
                    draw(bytes, origin, cell, &mut kept);
                }
            });
    } else {
        // Pathological folded cells can cross every stripe. Bound the index
        // storage to two references per cell instead of multiplying by height.
        drop(cells);
        let mut kept = keep();
        for j in 0..(ny - 1) {
            for i in 0..(nx - 1) {
                draw(img.as_mut(), 0, j * nx + i, &mut kept);
            }
        }
    }
}

/// Draw the grid square whose first corner is grid point `cell` into the
/// image rows `pixels` holds, the first of them row `origin`. The stripes
/// and the serial loop both draw through here, so they give the same bytes.
///
/// An interpolated square takes the bilinear value of its four corners. It
/// used to be drawn as two triangles, always split along the p00-p11
/// diagonal: a band one to three squares wide that ran across that diagonal
/// broke up into beads, and the same band mirrored was smooth.
///
/// The triangles still draw what has no such value: a category or
/// cell-by-cell map (`Nearest`), which keeps whole cells and blends nothing;
/// a square with a missing corner, which draws the half whose three corners
/// hold values and nothing where p00 or p11 is the missing one; and a
/// square that is folded, bent inwards or has no area.
fn rasterize_square_rows(
    pixels: &mut [u8],
    width: u32,
    origin: usize,
    data: &[f64],
    nx: usize,
    pixel_points: &[Option<(f32, f32)>],
    cell: usize,
    cmap: &LeveledColormap,
    sample_mode: RasterSampleMode,
    steps: &ColourSteps,
    brush: &mut Brush,
) {
    let corners = [cell, cell + 1, cell + nx, cell + nx + 1];
    let [Some(p00), Some(p10), Some(p01), Some(p11)] = corners.map(|corner| pixel_points[corner])
    else {
        return;
    };
    let points = [p00, p10, p01, p11].map(projected_pixel_to_f64);
    let values = corners.map(|corner| data[corner]);
    if matches!(sample_mode, RasterSampleMode::Linear)
        && values.iter().all(|value| value.is_finite())
        && rasterize_bilinear_square_rows(pixels, width, origin, points, values, steps, brush)
    {
        return;
    }
    let [p00, p10, p01, p11] = points;
    let [v00, v10, v01, v11] = values;
    rasterize_triangle_rows(
        pixels, width, origin, p00, v00, p10, v10, p11, v11, cmap, sample_mode,
    );
    rasterize_triangle_rows(
        pixels, width, origin, p00, v00, p11, v11, p01, v01, cmap, sample_mode,
    );
}

/// The colormap laid out for the raster: `colours[k]` is the colour of the
/// values from `breaks[k - 1]` up to but not including `breaks[k]`. A map
/// has a few hundred colours and most pixels take the colour of the one
/// before or one beside it, so a search starts from there.
struct ColourSteps {
    breaks: Vec<f64>,
    colours: Vec<[u8; 4]>,
}

impl ColourSteps {
    fn new(cmap: &LeveledColormap) -> Self {
        // The colour changes at the levels and at the display floor, and is
        // the colormap's own answer for the lowest value of each step.
        let mut breaks = cmap.levels.clone();
        if let Some(floor) = cmap.mask_below {
            breaks.insert(breaks.partition_point(|level| *level <= floor), floor);
        }
        let colours = std::iter::once(f64::NEG_INFINITY)
            .chain(breaks.iter().copied())
            .map(|value| cmap.map(value).to_image_rgba().0)
            .collect();
        Self { breaks, colours }
    }

    /// The step a finite `value` is in, looked for from step `near`.
    fn step(&self, value: f64, near: usize) -> usize {
        let mut step = near;
        for _ in 0..6 {
            if step > 0 && value < self.breaks[step - 1] {
                step -= 1;
            } else if step < self.breaks.len() && value >= self.breaks[step] {
                step += 1;
            } else {
                return step;
            }
        }
        self.breaks.partition_point(|level| *level <= value)
    }
}

/// Pixels of one row that are worked out together.
const RUN: usize = 32;

/// The places in their square of a run of pixels, and what the square holds there.
struct Run<V> {
    places: [[f64; 2]; RUN],
    values: [V; RUN],
}

impl<V: Copy> Run<V> {
    fn new(value: V) -> Self {
        Self { places: [[0.0; 2]; RUN], values: [value; RUN] }
    }
}

/// What one worker keeps from square to square: the colour step of the last
/// pixel, and room for the places and values of a run of pixels.
struct Brush {
    step: usize,
    run: Run<f64>,
}

impl Brush {
    fn new() -> Self {
        Self { step: 0, run: Run::new(0.0) }
    }
}

/// The first and last pixel whose centre lies from `low` to `high`, of
/// pixels `first` to `end - 1`; first after last where there is none.
fn pixel_centres(low: f64, high: f64, first: usize, end: usize) -> (usize, usize) {
    // Whole numbers by cast: on a grid with a square for every pixel the
    // library's floor and ceil were a visible part of the time.
    let low = (low - 0.5).max(first as f64);
    let from = low as usize + usize::from((low as usize as f64) < low);
    let high = (high - 0.5).min(end as f64 - 1.0);
    if high < from as f64 {
        return (1, 0);
    }
    (from, high as usize)
}

fn cross(a: (f64, f64), b: (f64, f64)) -> f64 {
    a.0 * b.1 - a.1 * b.0
}

/// A fraction of the way along a side. One that rounding left a hair off an
/// end is the end, so a grid point under a pixel centre shows its own value.
fn side_fraction(t: f64) -> f64 {
    if t < 1.0e-9 {
        0.0
    } else if t > 1.0 - 1.0e-9 {
        1.0
    } else {
        t
    }
}

/// Draw one grid square with the bilinear value of its corners, and say
/// whether it is a square this can draw. `points` and `values` are in the
/// order p00, p10, p01, p11, all of them finite values.
fn rasterize_bilinear_square_rows(
    pixels: &mut [u8],
    width: u32,
    origin: usize,
    points: [(f64, f64); 4],
    values: [f64; 4],
    steps: &ColourSteps,
    brush: &mut Brush,
) -> bool {
    let [v00, v10, v01, v11] = values;
    let (lowest, highest) = (low(v00, v10, v01, v11), high(v00, v10, v01, v11));
    let step = Cell::new(brush.step);
    let colour = |value: f64| {
        step.set(steps.step(value, step.get()));
        steps.colours[step.get()]
    };
    let drawn = bilinear_square_rows(
        pixels,
        width,
        origin,
        points,
        &mut brush.run,
        || {
            let colour = colour(lowest);
            let next = steps.breaks.get(step.get());
            next.is_none_or(|next| highest < *next).then_some(colour)
        },
        |place| value_in_square(values, (lowest, highest), place),
        colour,
    );
    brush.step = step.get();
    drawn
}

/// Fill the pixels of one grid square by their place (u, v) in it, and say
/// whether it is a square this can fill. `whole` answers with the colour of a
/// square that has only one, `at` with what the square holds at a place and
/// `colour` with the colour of that. `run` has room for a run of pixels.
///
/// A place in the square is p00 + u*bottom + v*left + u*v*twist, with u and
/// v from 0 to 1, and its value is the bilinear one at (u, v). Along a side
/// that is the straight line between the side's two values, the same from
/// both squares that share it, so the picture has no seam.
///
/// A pixel belongs to the square its centre is in. Both squares at a side
/// compute the centre's distance from it out of the same numbers in the same
/// order and get opposite signs, so no pixel is left out and none is drawn
/// twice. A centre exactly on a side is drawn by the first square that gives
/// it a colour.
fn bilinear_square_rows<V: Copy>(
    pixels: &mut [u8],
    width: u32,
    origin: usize,
    points: [(f64, f64); 4],
    run: &mut Run<V>,
    whole: impl FnOnce() -> Option<[u8; 4]>,
    at: impl Fn([f64; 2]) -> V,
    colour: impl Fn(V) -> [u8; 4],
) -> bool {
    let rows = pixels.len() / (width as usize * 4).max(1);
    let square = match Square::new(points, width as usize, origin..origin + rows) {
        SquareKind::Bent => return false,
        SquareKind::HoldsNoPixel => return true,
        SquareKind::Bilinear(square) => square,
    };
    let one_colour = whole();
    if one_colour.is_some_and(|colour| colour[3] == 0) {
        return true;
    }
    let Run { places, values } = run;
    for py in square.rows.0..=square.rows.1 {
        let Some((start, end, on_a_side)) = square.run(py) else {
            continue;
        };
        let row = (py - origin) * width as usize * 4;
        let pixels = &mut pixels[row + start * 4..row + end * 4 + 4];
        if let Some(colour) = one_colour {
            for pixel in pixels.chunks_exact_mut(4) {
                if !on_a_side || pixel[3] == 0 {
                    pixel.copy_from_slice(&colour);
                }
            }
            continue;
        }
        for (part, pixels) in pixels.chunks_mut(RUN * 4).enumerate() {
            let count = pixels.len() / 4;
            square.places(py, start + part * RUN, &mut places[..count]);
            for (there, &place) in values[..count].iter_mut().zip(&*places) {
                *there = at(place);
            }
            for (pixel, &value) in pixels.chunks_exact_mut(4).zip(&*values) {
                if on_a_side && pixel[3] != 0 {
                    continue;
                }
                let colour = colour(value);
                if colour[3] != 0 {
                    pixel.copy_from_slice(&colour);
                }
            }
        }
    }
    true
}

fn low(a: f64, b: f64, c: f64, d: f64) -> f64 {
    a.min(b).min(c.min(d))
}

fn high(a: f64, b: f64, c: f64, d: f64) -> f64 {
    a.max(b).max(c.max(d))
}

/// The bilinear value at (u, v) of a square with the values p00, p10, p01, p11.
#[inline(always)]
fn value_in_square([v00, v10, v01, v11]: [f64; 4], (lowest, highest): (f64, f64), [u, v]: [f64; 2]) -> f64 {
    let there = (v00 * (1.0 - u) + v10 * u) * (1.0 - v) + (v01 * (1.0 - u) + v11 * u) * v;
    // Rounding never takes a pixel past the four corners: a value one step under a level would drop the level's
    // colour.
    let there = if there > lowest { there } else { lowest };
    if there < highest { there } else { highest }
}

enum SquareKind {
    /// No pixel centre lies in its reach: most squares of a grid finer than the picture.
    HoldsNoPixel,
    /// Folded, bent inwards, or without area.
    Bent,
    Bilinear(Square),
}

/// One grid square on the picture: which pixels are in it, and where in it each lies.
struct Square {
    points: [(f64, f64); 4],
    rows: (usize, usize),
    columns: (usize, usize),
    bottom: (f64, f64),
    top: (f64, f64),
    left: (f64, f64),
    right: (f64, f64),
    way: f64,
    slopes: [f64; 4],
    per_slope: Option<[f64; 4]>,
    size: f64,
    twist: (f64, f64),
    bend: f64,
}

impl Square {
    #[inline]
    fn new(points: [(f64, f64); 4], width: usize, rows: std::ops::Range<usize>) -> SquareKind {
        let [p00, p10, p01, p11] = points;
        let (x_low, x_high) = (low(p00.0, p10.0, p01.0, p11.0), high(p00.0, p10.0, p01.0, p11.0));
        let (y_low, y_high) = (low(p00.1, p10.1, p01.1, p11.1), high(p00.1, p10.1, p01.1, p11.1));
        let (first_y, last_y) = pixel_centres(y_low, y_high, rows.start, rows.end);
        let (first_x, last_x) = pixel_centres(x_low, x_high, 0, width);
        if first_y > last_y || first_x > last_x {
            return SquareKind::HoldsNoPixel;
        }

        let side = |from: (f64, f64), to: (f64, f64)| (to.0 - from.0, to.1 - from.1);
        let (bottom, top) = (side(p00, p10), side(p01, p11));
        let (left, right) = (side(p00, p01), side(p10, p11));
        // The turn at each corner. All four the same way round: the square is
        // convex and every place in it has one (u, v). A corner that is all but
        // straight is left to the triangles with the folded ones, because there
        // (u, v) is lost in rounding.
        let area = cross(bottom, left);
        let turns = [area, cross(bottom, right), cross(top, left), cross(top, right)];
        let way = if area < 0.0 { -1.0 } else { 1.0 };
        let most = turns.iter().fold(0.0_f64, |most, turn| most.max(turn * way));
        let least = (most * 1.0e-6).max(1.0e-9);
        if !turns.iter().all(|turn| turn * way > least) {
            return SquareKind::Bent;
        }
        // How far a pixel centre is inside the bottom, top, left and right side,
        // times the side's length, changes by this much from pixel to pixel.
        let slopes = [-way * bottom.1, way * top.1, way * left.1, -way * right.1];
        let twist = (top.0 - bottom.0, top.1 - bottom.1);
        SquareKind::Bilinear(Self {
            points,
            rows: (first_y, last_y),
            columns: (first_x, last_x),
            bottom,
            top,
            left,
            right,
            way,
            slopes,
            per_slope: (last_x - first_x >= 8).then(|| slopes.map(|slope| 1.0 / slope)),
            size: way * area,
            twist,
            bend: way * 4.0 * cross(twist, left),
        })
    }

    /// The first and last pixel of row `py` inside all four sides, one run because the square is convex, and whether
    /// either has its centre exactly on a side.
    #[inline]
    fn run(&self, py: usize) -> Option<(usize, usize, bool)> {
        let Self { points: [p00, p10, p01, _], bottom, top, left, right, way, slopes, .. } = *self;
        let (first_x, last_x) = self.columns;
        let y = py as f64 + 0.5;
        let (bottom_y, top_y) = ((y - p00.1) * bottom.0, (y - p01.1) * top.0);
        let (left_y, right_y) = ((y - p00.1) * left.0, (y - p10.1) * right.0);
        let sides = |px: usize| {
            let x = px as f64 + 0.5;
            [
                way * (bottom_y - (x - p00.0) * bottom.1),
                way * ((x - p01.0) * top.1 - top_y),
                way * ((x - p00.0) * left.1 - left_y),
                way * (right_y - (x - p10.0) * right.1),
            ]
        };
        let nearest = |px: usize| {
            let [bottom, top, left, right] = sides(px);
            low(bottom, top, left, right)
        };
        // A wide square jumps to two pixels before each end; the sides
        // themselves always settle where the run ends.
        let (mut start, mut end) = (first_x, last_x);
        if let Some(per_slope) = &self.per_slope {
            let at = sides(first_x);
            for side in 0..4 {
                let crossing = first_x as f64 - at[side] * per_slope[side];
                if slopes[side] > 0.0 && at[side] < 0.0 {
                    start = start.max((crossing - 2.0) as usize);
                } else if slopes[side] < 0.0 {
                    end = end.min((crossing + 2.0) as usize);
                }
            }
        }
        while start <= end && nearest(start) < 0.0 {
            start += 1;
        }
        if start > end {
            return None;
        }
        while end > start && nearest(end) < 0.0 {
            end -= 1;
        }
        Some((start, end, nearest(start) == 0.0 || nearest(end) == 0.0))
    }

    /// (u, v) of the pixels of row `py` from `first` on, all of them inside.
    #[inline]
    fn places(&self, py: usize, first: usize, places: &mut [[f64; 2]]) {
        let Self { points: [p00, ..], bottom, left, way, size, twist, bend, .. } = *self;
        let y = py as f64 + 0.5;
        let (bottom_y, left_y) = ((y - p00.1) * bottom.0, (y - p00.1) * left.0);
        let twist_y = (y - p00.1) * twist.0;
        let first = first as f64 + 0.5;
        for (pixel, place) in places.iter_mut().enumerate() {
            let x = first + pixel as u32 as f64;
            let from_bottom = way * (bottom_y - (x - p00.0) * bottom.1);
            let from_left = way * ((x - p00.0) * left.1 - left_y);
            // u and v each solve a quadratic with one square root for
            // both. Written with the root in the divisor, which is twice
            // the square's area element on the side u or v starts from,
            // it stays exact as the square becomes a parallelogram.
            let skew = way * ((x - p00.0) * twist.1 - twist_y);
            let root = (size + skew) * (size + skew) + bend * from_bottom;
            let root = if root > 0.0 { root } else { 0.0 }.sqrt();
            let (u_size, v_size) = (size - skew + root, size + skew + root);
            let per_size = 2.0 / (u_size * v_size);
            *place = [side_fraction(from_left * v_size * per_size), side_fraction(from_bottom * u_size * per_size)];
        }
    }
}

/// Every pixel's grid square and its place in it, for one bent grid on one map: worked out once, it leaves four
/// values and a colour a pixel for each product.
pub(crate) struct PixelSquares {
    /// The square's first corner, `NO_SQUARE` where the grid is not.
    cells: Vec<u32>,
    places: Vec<[f64; 2]>,
    /// Pixels with their centre on a side of more than one square, in drawing order: the first that has a colour
    /// there gives it.
    others: Vec<(u32, u32, [f64; 2])>,
}

const NO_SQUARE: u32 = u32::MAX;

impl PixelSquares {
    pub(crate) const BYTES_A_PIXEL: usize = size_of::<u32>() + size_of::<[f64; 2]>();

    /// None where a square is folded or bent inwards or two squares lie over one another: such a grid is drawn square
    /// by square.
    pub(crate) fn new(ny: usize, nx: usize, pixel_points: &[Option<(f32, f32)>], width: u32, height: u32) -> Option<Self> {
        let (width, height) = (width as usize, height as usize);
        if ny < 2 || nx < 2 || pixel_points.len() != ny * nx || width * height == 0 {
            return None;
        }
        if pixel_points.len() >= NO_SQUARE as usize || width * height >= u32::MAX as usize {
            return None;
        }
        // A band of the picture a thread, each through the whole grid in drawing order.
        let bands = crate::drawing_context::on_own_threads(height, 128, |rows| {
            vec![Self::band(ny, nx, pixel_points, width, rows)]
        });
        let mut all = Self { cells: Vec::with_capacity(width * height), places: Vec::with_capacity(width * height), others: Vec::new() };
        for band in bands {
            let band = band?;
            all.cells.extend(band.cells);
            all.places.extend(band.places);
            all.others.extend(band.others);
        }
        Some(all)
    }

    fn band(ny: usize, nx: usize, pixel_points: &[Option<(f32, f32)>], width: usize, rows: std::ops::Range<usize>) -> Option<Self> {
        let count = width * rows.len();
        let (mut cells, mut places, mut others) = (vec![NO_SQUARE; count], vec![[0.0; 2]; count], Vec::new());
        for j in 0..ny - 1 {
            for i in 0..nx - 1 {
                let cell = j * nx + i;
                let corners = [cell, cell + 1, cell + nx, cell + nx + 1].map(|corner| pixel_points[corner]);
                let [Some(p00), Some(p10), Some(p01), Some(p11)] = corners else {
                    continue;
                };
                let square = match Square::new([p00, p10, p01, p11].map(projected_pixel_to_f64), width, rows.clone()) {
                    SquareKind::HoldsNoPixel => continue,
                    SquareKind::Bent => return None,
                    SquareKind::Bilinear(square) => square,
                };
                for py in square.rows.0..=square.rows.1 {
                    let Some((start, end, side)) = square.run(py) else { continue };
                    let row = (py - rows.start) * width;
                    let run = row + start..row + end + 1;
                    if cells[run.clone()].iter().all(|cell| *cell == NO_SQUARE) {
                        cells[run.clone()].fill(cell as u32);
                        square.places(py, start, &mut places[run]);
                        continue;
                    }
                    let mut here = vec![[0.0; 2]; end + 1 - start];
                    square.places(py, start, &mut here);
                    for (at, place) in run.zip(here) {
                        if cells[at] == NO_SQUARE {
                            (cells[at], places[at]) = (cell as u32, place);
                        } else if side {
                            others.push(((rows.start * width + at) as u32, cell as u32, place));
                        } else {
                            return None;
                        }
                    }
                }
            }
        }
        Some(Self { cells, places, others })
    }

    /// The picture [`rasterize_projected_grid`] gives an interpolated field without missing values.
    fn draw(&self, data: &[f64], nx: usize, cmap: &LeveledColormap, img_w: u32, img_h: u32) -> RgbaImage {
        let steps = ColourSteps::new(cmap);
        let value_at = |cell: u32, place: [f64; 2]| {
            let cell = cell as usize;
            let values @ [v00, v10, v01, v11] = [data[cell], data[cell + 1], data[cell + nx], data[cell + nx + 1]];
            value_in_square(values, (low(v00, v10, v01, v11), high(v00, v10, v01, v11)), place)
        };
        let mut img = RgbaImage::new(img_w, img_h);
        const ROWS: usize = 64;
        let run = img_w as usize * ROWS;
        img.as_mut()
            .par_chunks_mut(run * 4)
            .zip(self.cells.par_chunks(run).zip(self.places.par_chunks(run)))
            .for_each(|(pixels, (cells, places))| {
                let mut step = 0;
                for ((pixel, &cell), &place) in pixels.chunks_exact_mut(4).zip(cells).zip(places) {
                    if cell != NO_SQUARE {
                        step = steps.step(value_at(cell, place), step);
                        if steps.colours[step][3] != 0 {
                            pixel.copy_from_slice(&steps.colours[step]);
                        }
                    }
                }
            });
        let pixels: &mut [u8] = img.as_mut();
        for &(at, cell, place) in &self.others {
            let pixel = &mut pixels[at as usize * 4..at as usize * 4 + 4];
            let colour = steps.colours[steps.step(value_at(cell, place), 0)];
            if pixel[3] == 0 && colour[3] != 0 {
                pixel.copy_from_slice(&colour);
            }
        }
        feather_projected_raster_edges(&mut img);
        img
    }
}

/// [`rasterize_projected_grid`] on a grid the maps of one domain share: an interpolated field without missing values
/// takes each pixel's square from the shared list.
pub(crate) fn rasterize_shared_grid(
    data: &[f64],
    ny: usize,
    nx: usize,
    grid: &crate::drawing_context::GridOnMap,
    cmap: &LeveledColormap,
    sample_mode: RasterSampleMode,
    img_w: u32,
    img_h: u32,
) -> RgbaImage {
    let points = grid.pixels();
    if matches!(sample_mode, RasterSampleMode::Linear)
        && data.len() == ny * nx
        && points.len() == ny * nx
        && rectilinear_pixel_axes(ny, nx, points).is_none()
        && data.iter().all(|value| value.is_finite())
    {
        if let Some(squares) = grid.squares() {
            return squares.draw(data, nx, cmap, img_w, img_h);
        }
    }
    rasterize_projected_grid(data, ny, nx, points, cmap, sample_mode, img_w, img_h)
}

#[derive(Clone, Copy)]
struct RectilinearPixelAxes {
    x0: f64,
    y0: f64,
    dx: f64,
    dy: f64,
}

fn rectilinear_pixel_axes(
    ny: usize,
    nx: usize,
    pixel_points: &[Option<(f32, f32)>],
) -> Option<RectilinearPixelAxes> {
    if ny < 2 || nx < 2 || pixel_points.len() != ny * nx {
        return None;
    }
    let first = pixel_points[0]?;
    let east = pixel_points[nx - 1]?;
    let south = pixel_points[(ny - 1) * nx]?;
    let first = projected_pixel_to_f64(first);
    let east = projected_pixel_to_f64(east);
    let south = projected_pixel_to_f64(south);
    let dx = (east.0 - first.0) / (nx - 1) as f64;
    let dy = (south.1 - first.1) / (ny - 1) as f64;
    if !dx.is_finite() || !dy.is_finite() || dx.abs() < 1.0e-9 || dy.abs() < 1.0e-9 {
        return None;
    }

    let tolerance = 0.08_f64;
    let sample_rows = [0, ny / 2, ny - 1];
    let sample_cols = [0, nx / 2, nx - 1];
    for &row in &sample_rows {
        for &col in &sample_cols {
            let point = projected_pixel_to_f64(pixel_points[row * nx + col]?);
            let expected_x = first.0 + dx * col as f64;
            let expected_y = first.1 + dy * row as f64;
            if (point.0 - expected_x).abs() > tolerance || (point.1 - expected_y).abs() > tolerance
            {
                return None;
            }
        }
    }

    Some(RectilinearPixelAxes {
        x0: first.0,
        y0: first.1,
        dx,
        dy,
    })
}

#[derive(Clone, Copy)]
struct AxisSample {
    lower: usize,
    upper: usize,
    fraction: f64,
}

fn axis_samples(
    origin: f64,
    delta: f64,
    count: usize,
    pixel_count: u32,
) -> Vec<Option<AxisSample>> {
    let mut samples = Vec::with_capacity(pixel_count as usize);
    let max_grid = count.saturating_sub(1) as f64;
    for pixel in 0..pixel_count {
        let grid = (pixel as f64 - origin) / delta;
        if !grid.is_finite() || grid < 0.0 || grid > max_grid {
            samples.push(None);
            continue;
        }
        let lower = grid.floor().min(max_grid) as usize;
        let upper = (lower + 1).min(count - 1);
        let fraction = if lower == upper {
            0.0
        } else {
            grid - lower as f64
        };
        samples.push(Some(AxisSample {
            lower,
            upper,
            fraction,
        }));
    }
    samples
}

fn rasterize_rectilinear_projected_grid(
    data: &[f64],
    ny: usize,
    nx: usize,
    pixel_points: &[Option<(f32, f32)>],
    cmap: &LeveledColormap,
    sample_mode: RasterSampleMode,
    img_w: u32,
    img_h: u32,
) -> Option<RgbaImage> {
    if data.len() != ny * nx {
        return None;
    }
    let axes = rectilinear_pixel_axes(ny, nx, pixel_points)?;
    #[cfg(any(windows, target_os = "linux"))]
    if let Some(img) = crate::rasterize_cuda::render(
        data,
        ny,
        nx,
        cmap,
        sample_mode,
        img_w,
        img_h,
        Some([axes.x0, axes.y0, axes.dx, axes.dy]),
    ) {
        return Some(img);
    }
    let mut img = rasterize_rectilinear_cpu(data, ny, nx, axes, cmap, sample_mode, img_w, img_h);
    feather_projected_raster_edges(&mut img);
    Some(img)
}

fn rasterize_rectilinear_cpu(
    data: &[f64],
    ny: usize,
    nx: usize,
    axes: RectilinearPixelAxes,
    cmap: &LeveledColormap,
    sample_mode: RasterSampleMode,
    img_w: u32,
    img_h: u32,
) -> RgbaImage {
    let x_samples = axis_samples(axes.x0, axes.dx, nx, img_w);
    let y_samples = axis_samples(axes.y0, axes.dy, ny, img_h);
    let mut img = RgbaImage::new(img_w, img_h);

    let colors = ColorLookup::new(cmap);

    img.as_mut()
        .par_chunks_mut((img_w as usize * 4).max(1))
        .enumerate()
        .for_each(|(py, row)| {
            let Some(y_sample) = y_samples[py] else {
                return;
            };
            let (pixels, _) = row.as_chunks_mut::<4>();
            let grid_row = |j: usize| &data[j * nx..(j + 1) * nx];
            match sample_mode {
                RasterSampleMode::Linear => {
                    let (south, north) = (grid_row(y_sample.lower), grid_row(y_sample.upper));
                    // The cell the pixel lies in: on the last row, the row below it.
                    let cell_j0 = y_sample.lower.min(ny - 2);
                    let (cell_south, cell_north) = (grid_row(cell_j0), grid_row(cell_j0 + 1));
                    let fy = y_sample.fraction;
                    for (pixel, x_sample) in pixels.iter_mut().zip(&x_samples) {
                        let Some(AxisSample { lower: i0, upper: i1, fraction: fx }) = *x_sample else {
                            continue;
                        };
                        let cell_i0 = i0.min(nx - 2);
                        let corners =
                            [cell_south[cell_i0], cell_south[cell_i0 + 1], cell_north[cell_i0], cell_north[cell_i0 + 1]];
                        // A sum of four numbers is finite unless one of them is not, or they are huge: then ask each.
                        if !(corners[0] + corners[1] + corners[2] + corners[3]).is_finite()
                            && !corners.iter().all(|value| value.is_finite())
                        {
                            continue;
                        }
                        let color = colors.map(bilinear(south[i0], south[i1], north[i0], north[i1], fx, fy));
                        if color[3] > 0 {
                            *pixel = color;
                        }
                    }
                }
                // The grid point this pixel is closest to; a non-finite one
                // maps to transparent and leaves the pixel empty.
                RasterSampleMode::Nearest => {
                    let nearest = grid_row(if y_sample.fraction < 0.5 { y_sample.lower } else { y_sample.upper });
                    for (pixel, x_sample) in pixels.iter_mut().zip(&x_samples) {
                        let Some(x_sample) = x_sample else {
                            continue;
                        };
                        let color = colors.map(nearest[if x_sample.fraction < 0.5 { x_sample.lower } else { x_sample.upper }]);
                        if color[3] > 0 {
                            *pixel = color;
                        }
                    }
                }
            }
        });

    img
}

pub(crate) fn rasterize_inverse_projected_grid(
    data: &[f64],
    ny: usize,
    nx: usize,
    lat_deg: &[f64],
    lon_deg: &[f64],
    projector: ProjectionProjector,
    clip_bounds: Option<GeographicClipBounds>,
    extent: &MapExtent,
    cmap: &LeveledColormap,
    sample_mode: RasterSampleMode,
    img_w: u32,
    img_h: u32,
) -> RgbaImage {
    if data.len() == ny.saturating_mul(nx)
        && lat_deg.len() == data.len()
        && lon_deg.len() == data.len()
    {
        if let Some(axes) = RegularLatLonAxes::from_grid(lat_deg, lon_deg, ny, nx) {
            #[cfg(any(windows, target_os = "linux"))]
            if let Some(params) = projector.inverse_kernel_params().filter(|p| p.kind == 1) {
                let clip =
                    clip_bounds.unwrap_or(GeographicClipBounds::new(-180.0, 180.0, -90.0, 90.0));
                let q = [
                    axes.lat0,
                    axes.lat_step,
                    axes.lon0,
                    axes.lon_step,
                    f64::from(axes.periodic_lon),
                    axes.period_points,
                    params.p0,
                    extent.x_min,
                    extent.x_max,
                    extent.y_min,
                    extent.y_max,
                    f64::from(clip_bounds.is_some()),
                    clip.west_deg,
                    clip.east_deg,
                    clip.south_deg,
                    clip.north_deg,
                ];
                if let Some(img) = crate::rasterize_cuda::render_inverse(
                    data,
                    ny,
                    nx,
                    cmap,
                    sample_mode,
                    img_w,
                    img_h,
                    &q,
                ) {
                    return img;
                }
            }
        }
    }
    rasterize_inverse_projected_grid_cpu(
        data,
        ny,
        nx,
        lat_deg,
        lon_deg,
        projector,
        clip_bounds,
        extent,
        cmap,
        sample_mode,
        img_w,
        img_h,
    )
}

/// The pixels a regular latitude-longitude grid covers on the map, whatever its values: the grid drawn with one
/// value at every point through [`rasterize_inverse_projected_grid`] (the same projection, clip bounds, sample mode
/// and CUDA or CPU path as the field), every covered pixel opaque white. A field whose colour scale leaves its low
/// values blank (`mask_below`: rain, snow, reflectivity) has an alpha that shows where it rained, not where the grid
/// is; this is the footprint the globe's edge is cut and outlined from for such a field.
pub(crate) fn rasterize_inverse_projected_footprint(
    ny: usize,
    nx: usize,
    lat_deg: &[f64],
    lon_deg: &[f64],
    projector: ProjectionProjector,
    clip_bounds: Option<GeographicClipBounds>,
    extent: &MapExtent,
    cmap: &LeveledColormap,
    sample_mode: RasterSampleMode,
    img_w: u32,
    img_h: u32,
) -> RgbaImage {
    // the field's colour map with one opaque band over the value drawn, and nothing left blank
    let covered = LeveledColormap {
        levels: vec![-1.0, 1.0],
        colors: vec![Rgba::WHITE],
        under_color: None,
        over_color: None,
        mask_below: None,
        ..cmap.clone()
    };
    rasterize_inverse_projected_grid(
        &vec![0.0; ny.saturating_mul(nx)],
        ny,
        nx,
        lat_deg,
        lon_deg,
        projector,
        clip_bounds,
        extent,
        &covered,
        sample_mode,
        img_w,
        img_h,
    )
}

fn rasterize_inverse_projected_grid_cpu(
    data: &[f64],
    ny: usize,
    nx: usize,
    lat_deg: &[f64],
    lon_deg: &[f64],
    projector: ProjectionProjector,
    clip_bounds: Option<GeographicClipBounds>,
    extent: &MapExtent,
    cmap: &LeveledColormap,
    sample_mode: RasterSampleMode,
    img_w: u32,
    img_h: u32,
) -> RgbaImage {
    let mut img = RgbaImage::new(img_w, img_h);
    if ny < 2
        || nx < 2
        || data.len() != ny * nx
        || lat_deg.len() != ny * nx
        || lon_deg.len() != ny * nx
    {
        return img;
    }

    let Some(axes) = RegularLatLonAxes::from_grid(lat_deg, lon_deg, ny, nx) else {
        return img;
    };

    let x_den = img_w.saturating_sub(1).max(1) as f64;
    let y_den = img_h.saturating_sub(1).max(1) as f64;
    img.as_mut()
        .par_chunks_mut((img_w as usize * 4).max(1))
        .enumerate()
        .for_each(|(py, row)| {
            let py = py as u32;
            let y = extent.y_max - (py as f64 / y_den) * (extent.y_max - extent.y_min);
            for px in 0..img_w {
                let x = extent.x_min + (px as f64 / x_den) * (extent.x_max - extent.x_min);
                let Some((lat, lon)) = projector.unproject(x, y) else {
                    continue;
                };
                if clip_bounds.is_some_and(|bounds| !bounds.contains(lat, lon)) {
                    continue;
                }
                let Some(value) =
                    sample_regular_latlon_grid_with_mode(data, &axes, lat, lon, sample_mode)
                else {
                    continue;
                };
                let color = cmap.map(value);
                let rgba = color.to_image_rgba();
                if rgba.0[3] > 0 {
                    row[px as usize * 4..px as usize * 4 + 4].copy_from_slice(&rgba.0);
                }
            }
        });
    img
}

pub fn rasterize_rgba_grid(
    pixels: &[Rgba],
    ny: usize,
    nx: usize,
    img_w: u32,
    img_h: u32,
) -> RgbaImage {
    let mut img = RgbaImage::new(img_w, img_h);

    if ny == 0 || nx == 0 || pixels.len() != ny * nx {
        return img;
    }

    let x_den = img_w.saturating_sub(1).max(1) as f64;
    let y_den = img_h.saturating_sub(1).max(1) as f64;
    let gx_den = nx.saturating_sub(1).max(1) as f64;
    let gy_den = ny.saturating_sub(1).max(1) as f64;

    img.as_mut()
        .par_chunks_mut((img_w as usize * 4).max(1))
        .enumerate()
        .for_each(|(py, row)| {
            let py = py as u32;
            for px in 0..img_w {
                let gx = px as f64 / x_den * gx_den;
                let gy = (img_h.saturating_sub(1) - py) as f64 / y_den * gy_den;

                let i0 = gx.floor() as usize;
                let j0 = gy.floor() as usize;
                let i1 = (i0 + 1).min(nx - 1);
                let j1 = (j0 + 1).min(ny - 1);
                let fx = gx - i0 as f64;
                let fy = gy - j0 as f64;

                let c00 = pixels[j0 * nx + i0];
                let c10 = pixels[j0 * nx + i1];
                let c01 = pixels[j1 * nx + i0];
                let c11 = pixels[j1 * nx + i1];
                let color = bilinear_rgba(c00, c10, c01, c11, fx, fy);
                if color.a > 0 {
                    row[px as usize * 4..px as usize * 4 + 4]
                        .copy_from_slice(&color.to_image_rgba().0);
                }
            }
        });

    img
}

#[derive(Clone, Copy)]
struct RegularLatLonAxes {
    nx: usize,
    ny: usize,
    lat0: f64,
    lat_step: f64,
    lon0: f64,
    lon_step: f64,
    periodic_lon: bool,
    period_points: f64,
}

impl RegularLatLonAxes {
    fn from_grid(lat_deg: &[f64], lon_deg: &[f64], ny: usize, nx: usize) -> Option<Self> {
        if nx < 2 || ny < 2 {
            return None;
        }
        let lat0 = lat_deg[0];
        let lat_last = lat_deg[(ny - 1) * nx];
        let lon0 = lon_deg[0];
        let lon1 = lon_deg[1];
        let lat_step = (lat_last - lat0) / (ny - 1) as f64;
        // The whole row's span over its cells: the first cell's own width is the difference of two single-precision
        // longitudes, and its rounding, carried over every column, moved the far edge of a fine window by kilometres.
        let first_cell = normalize_axis_lon_delta(lon1 - lon0);
        let cells = (nx - 1) as f64;
        let lon_step = first_cell
            + normalize_axis_lon_delta(lon_deg[nx - 1] - lon0 - first_cell * cells) / cells;
        if !lat_step.is_finite()
            || !lon_step.is_finite()
            || lat_step.abs() < 1.0e-9
            || lon_step.abs() < 1.0e-9
        {
            return None;
        }
        let step = lon_step.abs();
        let tol = (step * 1.5).max(1.0e-6);
        let no_duplicate_full = ((nx as f64 * step) - 360.0).abs() <= tol;
        let duplicate_endpoint_full = (((nx - 1) as f64 * step) - 360.0).abs() <= tol;
        Some(Self {
            nx,
            ny,
            lat0,
            lat_step,
            lon0,
            lon_step,
            periodic_lon: no_duplicate_full || duplicate_endpoint_full,
            period_points: if duplicate_endpoint_full && !no_duplicate_full {
                (nx - 1) as f64
            } else {
                nx as f64
            },
        })
    }
}

#[cfg(test)]
fn sample_regular_latlon_grid(
    data: &[f64],
    axes: &RegularLatLonAxes,
    lat: f64,
    lon: f64,
) -> Option<f64> {
    sample_regular_latlon_grid_with_mode(data, axes, lat, lon, RasterSampleMode::Linear)
}

fn sample_regular_latlon_grid_with_mode(
    data: &[f64],
    axes: &RegularLatLonAxes,
    lat: f64,
    lon: f64,
    sample_mode: RasterSampleMode,
) -> Option<f64> {
    if !lat.is_finite() || !lon.is_finite() {
        return None;
    }
    let gy = (lat - axes.lat0) / axes.lat_step;
    if gy < 0.0 || gy > (axes.ny - 1) as f64 {
        return None;
    }
    let gx = grid_x_for_axis_lon(lon, *axes)?;

    if matches!(sample_mode, RasterSampleMode::Nearest) {
        let i = if axes.periodic_lon {
            (gx.round()).rem_euclid(axes.period_points) as usize
        } else {
            (gx.round() as usize).min(axes.nx - 1)
        };
        let j = (gy.round() as usize).min(axes.ny - 1);
        return Some(data[j * axes.nx + i]);
    }

    let i0 = (gx.floor() as usize).min(axes.nx - 1);
    let j0 = gy.floor() as usize;
    let i1 = if axes.periodic_lon {
        ((i0 + 1) as f64).rem_euclid(axes.period_points) as usize
    } else {
        (i0 + 1).min(axes.nx - 1)
    };
    let j1 = (j0 + 1).min(axes.ny - 1);
    let fx = gx - i0 as f64;
    let fy = gy - j0 as f64;
    let idx = |j: usize, i: usize| j * axes.nx + i;
    Some(bilinear(
        data[idx(j0, i0)],
        data[idx(j0, i1)],
        data[idx(j1, i0)],
        data[idx(j1, i1)],
        fx,
        fy,
    ))
}

fn grid_x_for_axis_lon(lon: f64, axes: RegularLatLonAxes) -> Option<f64> {
    if axes.periodic_lon {
        return Some(((lon - axes.lon0) / axes.lon_step).rem_euclid(axes.period_points));
    }

    let mut adjusted = normalize_longitude_deg(lon);
    let axis_center = axes.lon0 + axes.lon_step * (axes.nx - 1) as f64 / 2.0;
    while adjusted - axis_center > 180.0 {
        adjusted -= 360.0;
    }
    while adjusted - axis_center < -180.0 {
        adjusted += 360.0;
    }

    let gx = (adjusted - axes.lon0) / axes.lon_step;
    (gx >= 0.0 && gx <= (axes.nx - 1) as f64).then_some(gx)
}

fn normalize_axis_lon_delta(delta: f64) -> f64 {
    if delta > 180.0 {
        delta - 360.0
    } else if delta < -180.0 {
        delta + 360.0
    } else {
        delta
    }
}

fn normalize_longitude_deg(mut lon: f64) -> f64 {
    while lon < -180.0 {
        lon += 360.0;
    }
    while lon >= 180.0 {
        lon -= 360.0;
    }
    lon
}

/// Draw a grid of ready colours. `Linear` fills a square with the bilinear
/// blend of its corners, on the same squares and pixels as a grid of values
/// ([`rasterize_projected_grid`]). `Nearest` gives every grid point a whole
/// cell of its own colour and blends nothing, which is what colours that
/// stand for kinds (a fuel model, a wave system) need.
pub fn rasterize_projected_rgba_grid(
    pixels: &[Rgba],
    ny: usize,
    nx: usize,
    pixel_points: &[Option<(f32, f32)>],
    sample_mode: RasterSampleMode,
    img_w: u32,
    img_h: u32,
) -> RgbaImage {
    let mut img = RgbaImage::new(img_w, img_h);

    if ny < 2 || nx < 2 || pixels.len() != ny * nx || pixel_points.len() != ny * nx {
        return img;
    }

    if img_w == 0 || img_h == 0 {
        return img;
    }
    draw_squares(
        &mut img,
        ny,
        nx,
        pixel_points,
        || Run::new([0.0; 4]),
        |rows, origin, cell, run| {
            rasterize_rgba_square_rows(
                rows,
                img_w,
                origin,
                pixels,
                nx,
                pixel_points,
                cell,
                sample_mode,
                run,
            );
        },
    );
    feather_projected_raster_edges(&mut img);
    img
}

/// [`rasterize_square_rows`] for a grid of ready colours. A clear corner is
/// a colour like any other here, so the only square that is not drawn is one
/// with a corner that is off the map.
fn rasterize_rgba_square_rows(
    pixels: &mut [u8],
    width: u32,
    origin: usize,
    grid: &[Rgba],
    nx: usize,
    pixel_points: &[Option<(f32, f32)>],
    cell: usize,
    sample_mode: RasterSampleMode,
    run: &mut Run<WeightedColour>,
) {
    let corners = [cell, cell + 1, cell + nx, cell + nx + 1];
    let [Some(p00), Some(p10), Some(p01), Some(p11)] = corners.map(|corner| pixel_points[corner])
    else {
        return;
    };
    let points = [p00, p10, p01, p11].map(projected_pixel_to_f64);
    let colours = corners.map(|corner| grid[corner]);
    let [c00, c10, c01, c11] = colours;
    if colours.iter().all(|colour| colour.a == 0) {
        return;
    }
    if matches!(sample_mode, RasterSampleMode::Linear) {
        let [w00, w10, w01, w11] = colours.map(weighted_colour);
        let drawn = bilinear_square_rows(
            pixels,
            width,
            origin,
            points,
            run,
            || (c10 == c00 && c01 == c00 && c11 == c00).then(|| c00.to_image_rgba().0),
            |[u, v]| {
                let corner = [(1.0 - u) * (1.0 - v), u * (1.0 - v), (1.0 - u) * v, u * v];
                std::array::from_fn(|part| {
                    w00[part] * corner[0]
                        + w10[part] * corner[1]
                        + w01[part] * corner[2]
                        + w11[part] * corner[3]
                })
            },
            |blend| plain_colour(blend).to_image_rgba().0,
        );
        if drawn {
            return;
        }
    }
    let [p00, p10, p01, p11] = points;
    for (points, colours) in [([p00, p10, p11], [c00, c10, c11]), ([p00, p11, p01], [c00, c11, c01])]
    {
        rasterize_rgba_triangle_rows(pixels, width, origin, points, colours, sample_mode);
    }
}

/// Red, green and blue times the opacity, and the opacity. Colours are added
/// up in this form, so each counts by how much of it is there: a clear corner
/// lends no colour of its own, and the edge of an area fades in the area's
/// colour. Blended plainly, the black that clear is stored as made a dark rim.
type WeightedColour = [f64; 4];

fn weighted_colour(colour: Rgba) -> WeightedColour {
    let opacity = f64::from(colour.a);
    [
        f64::from(colour.r) * opacity,
        f64::from(colour.g) * opacity,
        f64::from(colour.b) * opacity,
        opacity,
    ]
}

/// The colour of a sum of [`weighted_colour`]s whose weights add up to one.
fn plain_colour([r, g, b, opacity]: WeightedColour) -> Rgba {
    let alpha = opacity.round().clamp(0.0, 255.0) as u8;
    if alpha == 0 {
        return Rgba::TRANSPARENT;
    }
    let part = |sum: f64| (sum / opacity).round().clamp(0.0, 255.0) as u8;
    Rgba::with_alpha(part(r), part(g), part(b), alpha)
}

/// Rasterize projected grid coverage independent of fill values or colormap
/// alpha so frame calculations track the valid mesh footprint, not the weather
/// values currently painted into it.
pub fn rasterize_projected_coverage_mask(
    ny: usize,
    nx: usize,
    pixel_points: &[Option<(f32, f32)>],
    img_w: u32,
    img_h: u32,
) -> RgbaImage {
    rasterize_projected_valid_mask(ny, nx, pixel_points, None, img_w, img_h)
}

/// The projected grid's coverage, limited to the grid cells whose four
/// corners all hold a value (`valid`, one flag per grid point; `None` is
/// every point).  A barb layer uses it as its glyph footprint: on a
/// limited-area render the points off the mesh carry no wind, and a barb
/// anchored just inside the data drew its shaft and feathers over the
/// unshaded ground past the domain's rim (hex regional maps, 8 Dec 2026).
pub fn rasterize_projected_valid_mask(
    ny: usize,
    nx: usize,
    pixel_points: &[Option<(f32, f32)>],
    valid: Option<&[bool]>,
    img_w: u32,
    img_h: u32,
) -> RgbaImage {
    let mut img = RgbaImage::new(img_w, img_h);

    if ny < 2 || nx < 2 || pixel_points.len() != ny * nx {
        return img;
    }
    if valid.is_some_and(|flags| flags.len() != ny * nx) {
        return img;
    }

    for j in 0..(ny - 1) {
        for i in 0..(nx - 1) {
            let idx = |jj: usize, ii: usize| jj * nx + ii;
            if let Some(flags) = valid {
                if !(flags[idx(j, i)]
                    && flags[idx(j, i + 1)]
                    && flags[idx(j + 1, i)]
                    && flags[idx(j + 1, i + 1)])
                {
                    continue;
                }
            }
            let p00 = pixel_points[idx(j, i)];
            let p10 = pixel_points[idx(j, i + 1)];
            let p01 = pixel_points[idx(j + 1, i)];
            let p11 = pixel_points[idx(j + 1, i + 1)];

            let (p00, p10, p01, p11) = match (p00, p10, p01, p11) {
                (Some(a), Some(b), Some(c), Some(d)) => (a, b, c, d),
                _ => continue,
            };

            let p00 = projected_pixel_to_f64(p00);
            let p10 = projected_pixel_to_f64(p10);
            let p01 = projected_pixel_to_f64(p01);
            let p11 = projected_pixel_to_f64(p11);
            rasterize_mask_triangle(&mut img, p00, p10, p11);
            rasterize_mask_triangle(&mut img, p00, p11, p01);
        }
    }

    img
}

fn squared_distance(a: (f64, f64), b: (f64, f64)) -> f64 {
    (a.0 - b.0).powi(2) + (a.1 - b.1).powi(2)
}

fn bilinear(v00: f64, v10: f64, v01: f64, v11: f64, fx: f64, fy: f64) -> f64 {
    if v00.is_finite() && v10.is_finite() && v01.is_finite() && v11.is_finite() {
        // A uniform cell stays exactly at its source value. Weighted
        // summation can put a constant display-floor value one ULP below
        // its mask and punch transparent stripes into an opaque field.
        if [v10, v01, v11]
            .iter()
            .all(|value| value.to_bits() == v00.to_bits())
        {
            return v00;
        }
        let south = v00 * (1.0 - fx) + v10 * fx;
        let north = v01 * (1.0 - fx) + v11 * fx;
        south * (1.0 - fy) + north * fy
    } else {
        for value in [v00, v10, v01, v11] {
            if value.is_finite() {
                return value;
            }
        }
        f64::NAN
    }
}

fn bilinear_rgba(c00: Rgba, c10: Rgba, c01: Rgba, c11: Rgba, fx: f64, fy: f64) -> Rgba {
    if c00.a == 0 && c10.a == 0 && c01.a == 0 && c11.a == 0 {
        return Rgba::TRANSPARENT;
    }
    let south = lerp_rgba_pair(c00, c10, fx);
    let north = lerp_rgba_pair(c01, c11, fx);
    lerp_rgba_pair(south, north, fy)
}

#[cfg(test)]
fn rasterize_triangle(
    img: &mut RgbaImage,
    p0: (f64, f64),
    v0: f64,
    p1: (f64, f64),
    v1: f64,
    p2: (f64, f64),
    v2: f64,
    cmap: &LeveledColormap,
    sample_mode: RasterSampleMode,
) {
    let width = img.width();
    rasterize_triangle_rows(
        img.as_mut(),
        width,
        0,
        p0,
        v0,
        p1,
        v1,
        p2,
        v2,
        cmap,
        sample_mode,
    );
}

fn rasterize_triangle_rows(
    pixels: &mut [u8],
    width: u32,
    origin: usize,
    p0: (f64, f64),
    v0: f64,
    p1: (f64, f64),
    v1: f64,
    p2: (f64, f64),
    v2: f64,
    cmap: &LeveledColormap,
    sample_mode: RasterSampleMode,
) {
    let height = pixels.len() / (width as usize * 4).max(1);
    // An interpolated triangle needs all three values. A nearest one needs
    // only the vertex a pixel takes, and a non-finite one maps to
    // transparent, so the finite vertices keep their share of the triangle
    // exactly as the rectilinear path keeps theirs.
    if matches!(sample_mode, RasterSampleMode::Linear)
        && (!v0.is_finite() || !v1.is_finite() || !v2.is_finite())
    {
        return;
    }
    if !v0.is_finite() && !v1.is_finite() && !v2.is_finite() {
        return;
    }

    let min_x = p0.0.min(p1.0).min(p2.0).floor().max(0.0) as i32;
    let max_x = p0.0.max(p1.0).max(p2.0).ceil().min(width as f64 - 1.0) as i32;
    let min_y = p0.1.min(p1.1).min(p2.1).floor().max(origin as f64) as i32;
    let max_y =
        p0.1.max(p1.1)
            .max(p2.1)
            .ceil()
            .min((origin + height) as f64 - 1.0) as i32;

    if min_x > max_x || min_y > max_y {
        return;
    }

    let area = edge_fn(p0, p1, p2);
    if area.abs() < 1e-9 {
        return;
    }

    let inv_area = 1.0 / area;
    let constant = v0.is_finite() && v0.to_bits() == v1.to_bits() && v0.to_bits() == v2.to_bits();

    for py in min_y..=max_y {
        for px in min_x..=max_x {
            let p = (px as f64 + 0.5, py as f64 + 0.5);
            let w0 = edge_fn(p1, p2, p) * inv_area;
            let w1 = edge_fn(p2, p0, p) * inv_area;
            let w2 = edge_fn(p0, p1, p) * inv_area;

            if w0 < -1e-6 || w1 < -1e-6 || w2 < -1e-6 {
                continue;
            }

            let value = match sample_mode {
                RasterSampleMode::Linear if constant => v0,
                RasterSampleMode::Linear => v0 * w0 + v1 * w1 + v2 * w2,
                // The vertex nearest the pixel centre in pixel space. Each
                // grid quad is split along its p00-p11 diagonal, which is
                // the perpendicular bisector of p10-p01 on a square cell, so
                // the nearest of a triangle's three vertices is the nearest
                // of the quad's four and every grid point keeps a whole
                // cell around it.
                RasterSampleMode::Nearest => {
                    let d0 = squared_distance(p, p0);
                    let d1 = squared_distance(p, p1);
                    let d2 = squared_distance(p, p2);
                    if d0 <= d1 && d0 <= d2 {
                        v0
                    } else if d1 <= d2 {
                        v1
                    } else {
                        v2
                    }
                }
            };
            let color = cmap.map(value).to_image_rgba();
            if color.0[3] > 0 {
                let offset = ((py as usize - origin) * width as usize + px as usize) * 4;
                pixels[offset..offset + 4].copy_from_slice(&color.0);
            }
        }
    }
}

fn rasterize_rgba_triangle_rows(
    pixels: &mut [u8],
    width: u32,
    origin: usize,
    points: [(f64, f64); 3],
    colours: [Rgba; 3],
    sample_mode: RasterSampleMode,
) {
    if colours.iter().all(|colour| colour.a == 0) {
        return;
    }
    let [p0, p1, p2] = points;
    let height = pixels.len() / (width as usize * 4).max(1);

    let min_x = p0.0.min(p1.0).min(p2.0).floor().max(0.0) as i32;
    let max_x = p0.0.max(p1.0).max(p2.0).ceil().min(width as f64 - 1.0) as i32;
    let min_y = p0.1.min(p1.1).min(p2.1).floor().max(origin as f64) as i32;
    let max_y =
        p0.1.max(p1.1)
            .max(p2.1)
            .ceil()
            .min((origin + height) as f64 - 1.0) as i32;

    if min_x > max_x || min_y > max_y {
        return;
    }

    let area = edge_fn(p0, p1, p2);
    if area.abs() < 1e-9 {
        return;
    }

    let inv_area = 1.0 / area;
    let weighted = colours.map(weighted_colour);

    for py in min_y..=max_y {
        for px in min_x..=max_x {
            let p = (px as f64 + 0.5, py as f64 + 0.5);
            let w0 = edge_fn(p1, p2, p) * inv_area;
            let w1 = edge_fn(p2, p0, p) * inv_area;
            let w2 = edge_fn(p0, p1, p) * inv_area;

            if w0 < -1e-6 || w1 < -1e-6 || w2 < -1e-6 {
                continue;
            }

            let color = match sample_mode {
                RasterSampleMode::Linear => plain_colour(std::array::from_fn(|part| {
                    weighted[0][part] * w0 + weighted[1][part] * w1 + weighted[2][part] * w2
                })),
                // The nearest corner, as in `rasterize_triangle_rows`.
                RasterSampleMode::Nearest => {
                    let [d0, d1, d2] = points.map(|corner| squared_distance(p, corner));
                    colours[if d0 <= d1 && d0 <= d2 {
                        0
                    } else if d1 <= d2 {
                        1
                    } else {
                        2
                    }]
                }
            };
            if color.a > 0 {
                let offset = ((py as usize - origin) * width as usize + px as usize) * 4;
                pixels[offset..offset + 4].copy_from_slice(&color.to_image_rgba().0);
            }
        }
    }
}

fn lerp_rgba_pair(left: Rgba, right: Rgba, t: f64) -> Rgba {
    let t = t.clamp(0.0, 1.0);
    Rgba::with_alpha(
        lerp_u8(left.r, right.r, t),
        lerp_u8(left.g, right.g, t),
        lerp_u8(left.b, right.b, t),
        lerp_u8(left.a, right.a, t),
    )
}

fn lerp_u8(left: u8, right: u8, t: f64) -> u8 {
    (left as f64 + (right as f64 - left as f64) * t)
        .round()
        .clamp(0.0, 255.0) as u8
}

fn rasterize_mask_triangle(img: &mut RgbaImage, p0: (f64, f64), p1: (f64, f64), p2: (f64, f64)) {
    let min_x = p0.0.min(p1.0).min(p2.0).floor().max(0.0) as i32;
    let max_x =
        p0.0.max(p1.0)
            .max(p2.0)
            .ceil()
            .min(img.width() as f64 - 1.0) as i32;
    let min_y = p0.1.min(p1.1).min(p2.1).floor().max(0.0) as i32;
    let max_y =
        p0.1.max(p1.1)
            .max(p2.1)
            .ceil()
            .min(img.height() as f64 - 1.0) as i32;

    if min_x > max_x || min_y > max_y {
        return;
    }

    let area = edge_fn(p0, p1, p2);
    if area.abs() < 1e-9 {
        return;
    }

    let inv_area = 1.0 / area;
    let opaque = image::Rgba([255, 255, 255, 255]);

    for py in min_y..=max_y {
        for px in min_x..=max_x {
            let p = (px as f64 + 0.5, py as f64 + 0.5);
            let w0 = edge_fn(p1, p2, p) * inv_area;
            let w1 = edge_fn(p2, p0, p) * inv_area;
            let w2 = edge_fn(p0, p1, p) * inv_area;

            if w0 < -1e-6 || w1 < -1e-6 || w2 < -1e-6 {
                continue;
            }

            img.put_pixel(px as u32, py as u32, opaque);
        }
    }
}

fn edge_fn(a: (f64, f64), b: (f64, f64), p: (f64, f64)) -> f64 {
    (p.0 - a.0) * (b.1 - a.1) - (p.1 - a.1) * (b.0 - a.0)
}

/// Give a lone grid point that takes a colour a pixel of its own when the grid has more points than the map has
/// pixels.
///
/// WHAT BREAKAGE THIS PREVENTS: each map pixel takes the value at its centre, so on a grid denser than the map a
/// feature of a few points can fall between pixel centres and draw nothing, while the empty-map note, which reads
/// the values, stays off. A postage stamp of a 3 km CONUS member (1799 x 1059 points in a 480 x 360 stamp) whose
/// only echo was three points at 10-12 dBZ came out blank with no "No values to plot" (REFS m001, 8 Dec 2026).
///
/// Only a pixel with no coloured pixel in its 3 x 3 neighbourhood is painted, with the colour of the largest
/// value landing in it, so the edges of every feature the raster drew stay as they were, and a grid with no more
/// points than pixels is not touched at all.
pub(crate) fn keep_lone_subpixel_values(
    img: &mut RgbaImage,
    data: &[f64],
    ny: usize,
    nx: usize,
    pixel_points: Option<&[Option<(f32, f32)>]>,
    cmap: &LeveledColormap,
) {
    let (w, h) = (img.width() as usize, img.height() as usize);
    if w == 0 || h == 0 || ny == 0 || nx == 0 || data.len() != ny * nx || ny * nx <= w * h {
        return;
    }
    if pixel_points.is_some_and(|points| points.len() != ny * nx) {
        return;
    }
    let Some(lone) = lone_pixels(img) else {
        return;
    };
    let colors = ColorLookup::new(cmap);
    let (x_den, y_den) = (w.saturating_sub(1).max(1) as f64, h.saturating_sub(1).max(1) as f64);
    let (gx_den, gy_den) = (nx.saturating_sub(1).max(1) as f64, ny.saturating_sub(1).max(1) as f64);
    let mut kept: std::collections::BTreeMap<usize, f64> = std::collections::BTreeMap::new();
    for (index, &value) in data.iter().enumerate() {
        // The pixel whose square holds the point: projected points are in pixel space with pixel centres at
        // +0.5; the plain grid puts point i at the centre of pixel i / (nx - 1) * (w - 1), row 0 at the bottom.
        let (x, y) = match pixel_points {
            Some(points) => match points[index] {
                Some((x, y)) => (x as f64, y as f64),
                None => continue,
            },
            None => {
                let (j, i) = (index / nx, index % nx);
                ((i as f64 / gx_den * x_den).round() + 0.5, (h - 1) as f64 - (j as f64 / gy_den * y_den).round() + 0.5)
            }
        };
        if !(x >= 0.0 && y >= 0.0 && x < w as f64 && y < h as f64) {
            continue;
        }
        let (px, py) = (x.floor() as usize, y.floor() as usize);
        if !lone[py * w + px] || !value.is_finite() || colors.map(value)[3] == 0 {
            continue;
        }
        let entry = kept.entry(py * w + px).or_insert(value);
        if value > *entry {
            *entry = value;
        }
    }
    for (pixel, value) in kept {
        img.put_pixel((pixel % w) as u32, (pixel / w) as u32, cmap.map(value).to_image_rgba());
    }
}

/// Take the feathering off the edges of a map of flat classes (`LegendMode::FlatSteps`), after either rasterizer
/// (the CPU's or the card's) has put it on: each pixel that has a class shows the class's own colour.
///
/// THE BREAKAGE THIS CLOSES (science check, 23 Dec 2026): on a chance map the pixels beside a clear one were drawn 15 %
/// see-through, a colour that is not on the bar. A storm of one member in ten is mostly edge: a third of its area was
/// in the paler colour. A smooth field keeps its feathered edge, where there is no class to misread.
pub(crate) fn opaque_flat_classes(img: &mut RgbaImage, cmap: &LeveledColormap) {
    if cmap.colors.iter().chain(&cmap.under_color).chain(&cmap.over_color).any(|color| !matches!(color.a, 0 | 255)) {
        return;
    }
    for alpha in img.as_mut().iter_mut().skip(3).step_by(4) {
        if *alpha > 0 { *alpha = 255; }
    }
}

/// Whether each pixel is clear, and whether any is.
fn clear_pixels(img: &RgbaImage) -> (Vec<bool>, bool) {
    let clear: Vec<bool> = img.as_raw().as_chunks::<4>().0.iter().map(|pixel| pixel[3] == 0).collect();
    let any = clear.contains(&true);
    (clear, any)
}

/// For each pixel, whether `flags` holds at it or at one of its eight neighbours; `outside` is what is beyond the edge.
fn spread(flags: &[bool], w: usize, h: usize, outside: bool) -> Vec<bool> {
    let mut spread = vec![false; w * h];
    let mut column = vec![false; w];
    for (y, out) in spread.chunks_exact_mut(w).enumerate() {
        let row = |y: usize| &flags[y * w..(y + 1) * w];
        column.copy_from_slice(row(y));
        for near in [y.checked_sub(1), Some(y + 1).filter(|y| *y < h)] {
            match near {
                Some(near) => column.iter_mut().zip(row(near)).for_each(|(at, near)| *at |= near),
                None => column.iter_mut().for_each(|at| *at |= outside),
            }
        }
        for (out, three) in out[1..].iter_mut().zip(column.windows(3)) {
            *out = three[0] | three[1] | three[2];
        }
        out[0] = column[0] | column[1.min(w - 1)] | outside;
        out[w - 1] = column[w - 1] | column[w.saturating_sub(2)] | outside;
    }
    spread
}

/// The clear pixels with only clear pixels about them, or `None` where there is none.
fn lone_pixels(img: &RgbaImage) -> Option<Vec<bool>> {
    let (mut clear, any) = clear_pixels(img);
    if !any {
        return None;
    }
    let (w, h) = (img.width() as usize, img.height() as usize);
    clear.iter_mut().for_each(|clear| *clear = !*clear);
    let mut lone = spread(&clear, w, h, false);
    lone.iter_mut().for_each(|beside| *beside = !*beside);
    lone.contains(&true).then_some(lone)
}

/// Draw the pixels at the edge of the field, beside a clear one or on the border of the map, a little see-through.
fn feather_projected_raster_edges(img: &mut RgbaImage) {
    let (w, h) = (img.width() as usize, img.height() as usize);
    if w < 2 || h < 2 {
        return;
    }
    let soften = |pixel: &mut [u8; 4]| pixel[3] = pixel[3].min(216);
    let (clear, any) = clear_pixels(img);
    let (pixels, _) = img.as_mut().as_chunks_mut::<4>();
    if any {
        for (pixel, edge) in pixels.iter_mut().zip(spread(&clear, w, h, true)) {
            if edge {
                soften(pixel);
            }
        }
        return;
    }
    // Nothing is clear: the border of the map is all the edge there is.
    pixels[..w].iter_mut().for_each(soften);
    pixels[(h - 1) * w..].iter_mut().for_each(soften);
    for row in pixels.chunks_exact_mut(w) {
        soften(&mut row[0]);
        soften(&mut row[w - 1]);
    }
}

#[cfg(test)]
mod tests {
    use super::{
        RegularLatLonAxes, rasterize_grid, rasterize_projected_grid, sample_regular_latlon_grid,
        sample_regular_latlon_grid_with_mode,
    };
    use crate::color::Rgba;
    use crate::colormap::{Extend, LeveledColormap};
    use crate::request::RasterSampleMode;

    /// A chance map's one-member storm wears its class's own colour to its edge; a map with a see-through class of its
    /// own is left as drawn.
    #[test]
    fn a_flat_class_keeps_its_own_colour_to_its_edge() {
        let mut cmap = LeveledColormap {
            levels: vec![0.0, 10.0, 20.0],
            colors: vec![Rgba::new(13, 8, 135), Rgba::new(70, 3, 159)],
            legend_levels: vec![], legend_colors: vec![], under_color: None, over_color: None,
            mask_below: Some(0.01), categories: true, equal_bands: false, band_names: Vec::new(), pointed: [false; 2],
        };
        let (ny, nx) = (12, 12);
        let mut data = vec![0.0; ny * nx];
        for (j, i) in [(5, 5), (5, 6), (6, 5), (6, 6)] { data[j * nx + i] = 10.0; }
        let points: Vec<Option<(f32, f32)>> =
            (0..ny * nx).map(|k| Some(((k % nx) as f32 * 5.0 + 2.5, (ny - 1 - k / nx) as f32 * 5.0 + 2.5))).collect();
        let drawn = super::rasterize_projected_grid(&data, ny, nx, &points, &cmap, RasterSampleMode::Nearest, 60, 60);
        let own = cmap.map(10.0).to_image_rgba();
        let paler = |img: &image::RgbaImage| img.pixels().filter(|p| p.0[3] != 0 && **p != own).count();
        assert!(paler(&drawn) > 20, "the rasterizer feathers the edge ({} pixels)", paler(&drawn));
        let mut flat = drawn.clone();
        super::opaque_flat_classes(&mut flat, &cmap);
        assert_eq!(paler(&flat), 0);
        assert_eq!(flat.pixels().filter(|p| p.0[3] != 0).count(), drawn.pixels().filter(|p| p.0[3] != 0).count());
        cmap.colors[1].a = 216;
        let mut own_alpha = drawn.clone();
        super::opaque_flat_classes(&mut own_alpha, &cmap);
        assert_eq!(own_alpha.as_raw(), drawn.as_raw());
    }

    /// A lone point that takes a colour keeps a pixel on a grid denser than the image; a grid no denser than the
    /// image, and a pixel beside one the raster coloured, are left alone.
    #[test]
    fn a_lone_coloured_point_keeps_a_pixel_only_on_a_denser_grid() {
        let cmap = LeveledColormap {
            levels: vec![10.0, 20.0, 30.0],
            colors: vec![Rgba::new(70, 80, 90), Rgba::new(100, 110, 120)],
            legend_levels: vec![], legend_colors: vec![], under_color: None, over_color: None,
            mask_below: Some(10.0), categories: false, equal_bands: false, band_names: Vec::new(), pointed: [false; 2],
        };
        let coloured = |img: &image::RgbaImage| img.pixels().filter(|p| p.0[3] != 0).count();
        // 101 x 101 points in a 20 x 20 image: one point at 12, between pixel centres.
        let (ny, nx) = (101, 101);
        let mut data = vec![-35.0; ny * nx];
        data[52 * nx + 52] = 12.0;
        let mut img = super::rasterize_grid(&data, ny, nx, &cmap, RasterSampleMode::Linear, 20, 20);
        assert_eq!(coloured(&img), 0, "the sampled raster misses the point (the defect this keeps from showing)");
        super::keep_lone_subpixel_values(&mut img, &data, ny, nx, None, &cmap);
        assert_eq!(coloured(&img), 1);
        let pixel = img.pixels().find(|p| p.0[3] != 0).unwrap();
        assert_eq!(pixel.0, cmap.map(12.0).to_image_rgba().0);
        // A projected grid: the point's own pixel, the largest value of the points landing in it.
        let points: Vec<Option<(f32, f32)>> =
            (0..ny * nx).map(|k| Some(((k % nx) as f32 * 0.19 + 0.3, (ny - 1 - k / nx) as f32 * 0.19 + 0.3))).collect();
        data[52 * nx + 53] = 25.0;
        let mut img = image::RgbaImage::new(20, 20);
        super::keep_lone_subpixel_values(&mut img, &data, ny, nx, Some(&points), &cmap);
        assert_eq!(coloured(&img), 1);
        assert_eq!(img.get_pixel(10, 9).0, cmap.map(25.0).to_image_rgba().0);
        // A pixel whose neighbour is coloured is an edge of a drawn feature and stays as drawn.
        let mut img = image::RgbaImage::new(20, 20);
        img.put_pixel(11, 9, image::Rgba([1, 2, 3, 255]));
        let before = img.clone();
        super::keep_lone_subpixel_values(&mut img, &data, ny, nx, Some(&points), &cmap);
        assert_eq!(img.as_raw(), before.as_raw());
        // A grid with no more points than the image has pixels is not touched.
        let (ny, nx) = (20, 20);
        let mut data = vec![-35.0; ny * nx];
        data[5 * nx + 5] = 12.0;
        let mut img = image::RgbaImage::new(20, 20);
        super::keep_lone_subpixel_values(&mut img, &data, ny, nx, None, &cmap);
        assert_eq!(coloured(&img), 0);
    }

    #[test]
    fn parallel_stripes_keep_serial_triangle_bytes_across_boundaries() {
        let (nx, ny) = (47, 39);
        let points: Vec<_> = (0..ny)
            .flat_map(|j| {
                (0..nx).map(move |i| {
                    Some((
                        i as f32 * 4.5 + (j as f32 * 0.2).sin(),
                        j as f32 * 3.6 + (i as f32 * 0.3).sin(),
                    ))
                })
            })
            .collect();
        let values: Vec<_> = (0..nx * ny)
            .map(|i| {
                if i % 97 == 0 {
                    f64::NAN
                } else {
                    (i % 11) as f64
                }
            })
            .collect();
        let cmap = LeveledColormap::from_palette(
            &[Rgba::new(4, 30, 220), Rgba::new(250, 110, 0)],
            &[0.0, 5.0, 11.0],
            Extend::Both,
            None,
        );
        for mode in [RasterSampleMode::Linear, RasterSampleMode::Nearest] {
            let mut serial = image::RgbaImage::new(211, 139);
            for j in 0..ny - 1 {
                for i in 0..nx - 1 {
                    let a = j * nx + i;
                    let b = a + 1;
                    let c = a + nx;
                    let d = c + 1;
                    // An interpolated square is no longer two triangles.
                    if matches!(mode, RasterSampleMode::Linear) {
                        super::rasterize_square_rows(
                            serial.as_mut(),
                            211,
                            0,
                            &values,
                            nx,
                            &points,
                            a,
                            &cmap,
                            mode,
                            &super::ColourSteps::new(&cmap),
                            &mut super::Brush::new(),
                        );
                        continue;
                    }
                    let p = |idx: usize| super::projected_pixel_to_f64(points[idx].unwrap());
                    super::rasterize_triangle(
                        &mut serial,
                        p(a),
                        values[a],
                        p(b),
                        values[b],
                        p(d),
                        values[d],
                        &cmap,
                        mode,
                    );
                    super::rasterize_triangle(
                        &mut serial,
                        p(a),
                        values[a],
                        p(d),
                        values[d],
                        p(c),
                        values[c],
                        &cmap,
                        mode,
                    );
                }
            }
            super::feather_projected_raster_edges(&mut serial);
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(4)
                .build()
                .unwrap();
            let parallel = pool.install(|| {
                rasterize_projected_grid(&values, ny, nx, &points, &cmap, mode, 211, 139)
            });
            assert_eq!(parallel.as_raw(), serial.as_raw());
        }
    }

    #[test]
    fn projected_raster_keeps_nan_mask_holes_transparent() {
        let data = [f64::NAN, 1.0, 1.0, 1.0];
        let pixel_points = [
            Some((0.0, 0.0)),
            Some((3.0, 0.0)),
            Some((0.0, 3.0)),
            Some((3.0, 3.0)),
        ];
        let cmap = LeveledColormap::from_palette(
            &[Rgba::new(255, 0, 0)],
            &[0.0, 2.0],
            Extend::Neither,
            None,
        );

        let image = rasterize_projected_grid(
            &data,
            2,
            2,
            &pixel_points,
            &cmap,
            RasterSampleMode::Linear,
            4,
            4,
        );

        assert!(
            image.pixels().all(|px| px.0[3] == 0),
            "mixed-validity projected cells should remain masked instead of bleeding a nearby finite value",
        );
    }

    #[test]
    fn nearest_raster_sampling_preserves_source_bins() {
        let data = [0.0, 100.0];
        let cmap = LeveledColormap::from_palette(
            &[
                Rgba::new(0, 0, 255),
                Rgba::new(0, 255, 0),
                Rgba::new(255, 0, 0),
            ],
            &[0.0, 25.0, 75.0, 100.0],
            Extend::Neither,
            None,
        );

        let linear = rasterize_grid(&data, 1, 2, &cmap, RasterSampleMode::Linear, 9, 1);
        let nearest = rasterize_grid(&data, 1, 2, &cmap, RasterSampleMode::Nearest, 9, 1);

        let linear_px = linear.get_pixel(3, 0).0;
        let nearest_px = nearest.get_pixel(3, 0).0;
        assert_ne!(linear_px, nearest_px);
        assert_eq!(nearest_px[3], 255);
    }

    #[test]
    fn nearest_regular_latlon_sampling_keeps_gridpoint_value() {
        let nx = 2;
        let ny = 2;
        let lat = vec![0.0, 0.0, 1.0, 1.0];
        let lon = vec![0.0, 1.0, 0.0, 1.0];
        let data = vec![0.0, 100.0, 200.0, 300.0];
        let axes = RegularLatLonAxes::from_grid(&lat, &lon, ny, nx).unwrap();

        let linear = sample_regular_latlon_grid_with_mode(
            &data,
            &axes,
            0.49,
            0.49,
            RasterSampleMode::Linear,
        )
        .unwrap();
        let nearest = sample_regular_latlon_grid_with_mode(
            &data,
            &axes,
            0.49,
            0.49,
            RasterSampleMode::Nearest,
        )
        .unwrap();

        assert!(linear > 100.0);
        assert_eq!(nearest, 0.0);
    }

    #[test]
    fn partial_wide_longitude_crop_is_not_periodic() {
        let nx = 321;
        let ny = 2;
        let row_lon = (0..nx).map(|i| -140.0 + i as f64).collect::<Vec<_>>();
        let lon = row_lon
            .iter()
            .copied()
            .chain(row_lon.iter().copied())
            .collect::<Vec<_>>();
        let lat = vec![-10.0; nx]
            .into_iter()
            .chain(vec![0.0; nx])
            .collect::<Vec<_>>();
        let data = vec![1.0; nx * ny];

        let axes = RegularLatLonAxes::from_grid(&lat, &lon, ny, nx).unwrap();
        assert!(!axes.periodic_lon);
        assert!(sample_regular_latlon_grid(&data, &axes, -5.0, -170.0).is_none());
    }

    #[test]
    fn full_0_360_axis_samples_negative_longitudes_periodically() {
        let nx = 360;
        let ny = 2;
        let row_lon = (0..nx).map(|i| i as f64).collect::<Vec<_>>();
        let lon = row_lon
            .iter()
            .copied()
            .chain(row_lon.iter().copied())
            .collect::<Vec<_>>();
        let lat = vec![0.0; nx]
            .into_iter()
            .chain(vec![1.0; nx])
            .collect::<Vec<_>>();
        let data = lon.clone();

        let axes = RegularLatLonAxes::from_grid(&lat, &lon, ny, nx).unwrap();
        assert!(axes.periodic_lon);
        let value = sample_regular_latlon_grid(&data, &axes, 0.5, -170.0).unwrap();
        assert!((value - 190.0).abs() < 1.0);
    }
}

/// THE BREAKAGE THIS CLOSES (27 Dec 2026): every grid square was drawn as two triangles, always split along the same
/// diagonal. Bands of vorticity one to three squares wide that ran across it came out as rows of beads, a checkerboard
/// in the model to a reader, and the same bands mirrored were smooth.
#[cfg(test)]
mod bilinear_square_tests {
    use super::*;
    use crate::colormap::{ColormapBuildOptions, Extend, LegendControls, LegendMode};

    type Points = Vec<Option<(f32, f32)>>;

    /// A colour for each of 240 steps of 0 to 1, so that a pixel's red says its value.
    fn fine() -> LeveledColormap {
        LeveledColormap {
            levels: (0..=240).map(|step| step as f64 / 240.0).collect(),
            colors: (0..240).map(|step| Rgba::new(step as u8, 0, 0)).collect(),
            legend_levels: vec![], legend_colors: vec![],
            under_color: Some(Rgba::new(250, 0, 0)), over_color: Some(Rgba::new(251, 0, 0)),
            mask_below: None, categories: false, equal_bands: false, band_names: Vec::new(), pointed: [false; 2],
        }
    }

    /// A curved grid: no two squares of the same shape, `size` pixels a square, `margin` in from the picture's corner.
    fn curved(ny: usize, nx: usize, size: f32, margin: f32) -> Points {
        (0..ny * nx)
            .map(|k| {
                let (j, i) = ((k / nx) as f32, (k % nx) as f32);
                Some((
                    margin + size * (i + 0.21 * (j * 0.7).sin() + 0.013 * i * j * 0.3),
                    margin + size * (j + 0.17 * (i * 0.9).cos() + 0.2),
                ))
            })
            .collect()
    }

    fn uneven(count: usize) -> Vec<f64> {
        (0..count).map(|k| ((k * 7919 + 131) % 1009) as f64 / 1009.0 * 0.98 + 0.011).collect()
    }

    fn draw(data: &[f64], ny: usize, nx: usize, points: &Points, cmap: &LeveledColormap, mode: RasterSampleMode,
            w: u32, h: u32) -> RgbaImage {
        assert!(rectilinear_pixel_axes(ny, nx, points).is_none(), "the grid must take the square by square path");
        rasterize_projected_grid(data, ny, nx, points, cmap, mode, w, h)
    }

    /// What the two triangles of every square drew, for the squares that still take them.
    fn triangles(data: &[f64], ny: usize, nx: usize, points: &Points, cmap: &LeveledColormap, mode: RasterSampleMode,
                 w: u32, h: u32) -> RgbaImage {
        let mut img = RgbaImage::new(w, h);
        for j in 0..ny - 1 {
            for i in 0..nx - 1 {
                let k = [j * nx + i, j * nx + i + 1, (j + 1) * nx + i, (j + 1) * nx + i + 1];
                let [Some(a), Some(b), Some(c), Some(d)] = k.map(|k| points[k]) else { continue };
                let [a, b, c, d] = [a, b, c, d].map(projected_pixel_to_f64);
                rasterize_triangle(&mut img, a, data[k[0]], b, data[k[1]], d, data[k[3]], cmap, mode);
                rasterize_triangle(&mut img, a, data[k[0]], d, data[k[3]], c, data[k[2]], cmap, mode);
            }
        }
        feather_projected_raster_edges(&mut img);
        img
    }

    /// A pixel stands for the value at its centre, px + 0.5, so in a picture `w` wide the mirror of pixel px is
    /// w - 1 - px, and the mirror of the place x is w - x.
    /// Each product of a bent grid takes its pixels from the shared list of squares and gets the picture the squares
    /// drawn one by one give, with squares on whole pixels (centres on sides) and colours that are not drawn.
    #[test]
    fn the_shared_list_of_squares_gives_the_picture_of_the_squares_drawn_one_by_one() {
        let (w, h) = (211u32, 173u32);
        let cmap = LeveledColormap {
            levels: (0..12).map(f64::from).collect(),
            colors: (0..11u8).map(|k| Rgba::with_alpha(20 * k, 255 - 20 * k, 7 * k, if k % 4 == 1 { 0 } else { 255 })).collect(),
            over_color: Some(Rgba::new(1, 2, 3)),
            under_color: None,
            mask_below: Some(0.7),
            ..fine()
        };
        // Squares of 6.5 pixels, and four or more squares to a pixel: a 300 m grid cut out small.
        for (bend, size, nx, ny) in [(0.0f64, 6.5, 37usize, 29usize), (0.4, 6.5, 37, 29), (3.0, 6.5, 37, 29), (0.3, 0.45, 520, 430), (2.0, 1.3, 180, 150)] {
            let points: Vec<Option<(f32, f32)>> = (0..nx * ny)
                .map(|k| {
                    let (i, j) = (size / 6.5 * (k % nx) as f64, size / 6.5 * (k / nx) as f64);
                    let x = 6.5 * i - 8.5 + j * (bend / 3.0).floor() + bend * (j / 5.0).sin();
                    let y = 6.5 * j - 4.5 + bend * (i / 6.0).cos();
                    (k % 211 != 17).then_some((x as f32, y as f32))
                })
                .collect();
            let squares = PixelSquares::new(ny, nx, &points, w, h).expect("no square is folded");
            assert_eq!(bend == 0.0, !squares.others.is_empty(), "centres on sides at bend {bend}");
            for wave in [3.0, 0.9] {
                let data: Vec<f64> = (0..nx * ny).map(|k| 6.0 + 7.0 * ((k % nx) as f64 / wave).sin() * ((k / nx) as f64 / 2.0).cos()).collect();
                let steps = ColourSteps::new(&cmap);
                let mut plain = RgbaImage::new(w, h);
                let mut brush = Brush::new();
                for cell in (0..ny - 1).flat_map(|j| (0..nx - 1).map(move |i| j * nx + i)) {
                    rasterize_square_rows(plain.as_mut(), w, 0, &data, nx, &points, cell, &cmap, RasterSampleMode::Linear, &steps, &mut brush);
                }
                feather_projected_raster_edges(&mut plain);
                assert!(squares.draw(&data, nx, &cmap, w, h) == plain, "bend {bend}, wave {wave}");
            }
        }
        // Two squares over one another, or one folded: no list.
        let folded: Vec<_> = (0..9).map(|k| Some(([0.0f32, 40.0, 20.0][k % 3], 30.0 * (k / 3) as f32))).collect();
        assert!(PixelSquares::new(3, 3, &folded, 60, 60).is_none());
    }

    #[test]
    fn a_mirrored_field_gives_the_mirrored_picture() {
        let (ny, nx, w, h) = (17, 21, 211u32, 181u32);
        let points = curved(ny, nx, 9.3, 4.0);
        let data = uneven(ny * nx);
        let cmap = fine();
        let drawn = draw(&data, ny, nx, &points, &cmap, RasterSampleMode::Linear, w, h);
        assert!(drawn.pixels().filter(|p| p.0[3] == 255).count() > 20_000);

        let west_east: Vec<usize> = (0..ny * nx).map(|k| k / nx * nx + nx - 1 - k % nx).collect();
        let values: Vec<f64> = west_east.iter().map(|&k| data[k]).collect();
        let places: Points = west_east.iter().map(|&k| points[k].map(|(x, y)| (w as f32 - x, y))).collect();
        let mirrored = draw(&values, ny, nx, &places, &cmap, RasterSampleMode::Linear, w, h);
        assert_eq!(image::imageops::flip_horizontal(&mirrored).as_raw(), drawn.as_raw());

        let south_north: Vec<usize> = (0..ny * nx).map(|k| (ny - 1 - k / nx) * nx + k % nx).collect();
        let values: Vec<f64> = south_north.iter().map(|&k| data[k]).collect();
        let places: Points = south_north.iter().map(|&k| points[k].map(|(x, y)| (x, h as f32 - y))).collect();
        let mirrored = draw(&values, ny, nx, &places, &cmap, RasterSampleMode::Linear, w, h);
        assert_eq!(image::imageops::flip_vertical(&mirrored).as_raw(), drawn.as_raw());

        // The two triangles did not: the test sees the fault it is for.
        let split = triangles(&data, ny, nx, &points, &cmap, RasterSampleMode::Linear, w, h);
        let values: Vec<f64> = west_east.iter().map(|&k| data[k]).collect();
        let places: Points = west_east.iter().map(|&k| points[k].map(|(x, y)| (w as f32 - x, y))).collect();
        let other = image::imageops::flip_horizontal(&triangles(&values, ny, nx, &places, &cmap,
            RasterSampleMode::Linear, w, h));
        let differing = other.pixels().zip(split.pixels()).filter(|(a, b)| a != b).count();
        assert!(differing > 5_000, "{differing}");
    }

    /// The darkest and the brightest step along the ridge of a one-square band, for a band down either diagonal.
    #[test]
    fn a_narrow_diagonal_band_is_as_even_one_way_as_the_other() {
        let (n, size, w) = (25usize, 10.0f32, 250u32);
        // Grid points at 5, 15, 25 ..., one of them off the line so that the grid is not taken for a rectilinear one.
        let mut points: Points = (0..n * n)
            .map(|k| Some(((k % n) as f32 * size + 5.0, (k / n) as f32 * size + 5.0)))
            .collect();
        points[0] = Some((4.0, 4.0));
        let cmap = fine();
        let band = |down: bool| -> Vec<f64> {
            (0..n * n)
                .map(|k| {
                    let (j, i) = ((k / n) as f64, (k % n) as f64);
                    let off = if down { j - i } else { j + i - (n - 1) as f64 };
                    (0.9 - 0.4 * off.abs()).max(0.05)
                })
                .collect()
        };
        let along = |img: &RgbaImage, down: bool| -> (u8, u8) {
            (60..190u32)
                .map(|x| img.get_pixel(x, if down { x } else { w - 1 - x }).0[0])
                .fold((255, 0), |(low, high), step| (low.min(step), high.max(step)))
        };
        let mode = RasterSampleMode::Linear;
        let [one, other] = [true, false].map(|down| along(&draw(&band(down), n, n, &points, &cmap, mode, w, w), down));
        assert_eq!(one, other, "the two directions differ along the ridge");
        let [one_split, other_split] =
            [true, false].map(|down| along(&triangles(&band(down), n, n, &points, &cmap, mode, w, w), down));
        let sway = |(low, high): (u8, u8)| high - low;
        assert_eq!(sway(one_split), 0, "down the diagonal the triangles were split along, the ridge was flat");
        assert!(sway(other_split) > 70, "and beaded down the other: {other_split:?}");
        assert!(sway(one) <= sway(other_split) / 2 + 1, "{one:?} against {other_split:?}");
    }

    /// A pixel centre on a grid point shows the point's own value, and no pixel is past the four points around it.
    #[test]
    fn grid_points_keep_their_value_and_no_pixel_goes_past_its_corners() {
        let (ny, nx, w, h) = (12usize, 14usize, 150u32, 130u32);
        // Grid points on pixel centres, on a grid with no straight lines.
        let points: Points = (0..ny * nx)
            .map(|k| {
                let (j, i) = (k / nx, k % nx);
                Some(((i * 10 + (j * 3 + i) % 4) as f32 + 3.5, (j * 10 + (i * 5 + j) % 4) as f32 + 3.5))
            })
            .collect();
        // Every value is a level itself: a value one rounding step under it would take the colour below.
        let data: Vec<f64> = (0..ny * nx).map(|k| ((k * 89 + 7) % 239 + 1) as f64 / 240.0).collect();
        let cmap = fine();
        let img = draw(&data, ny, nx, &points, &cmap, RasterSampleMode::Linear, w, h);
        for (k, point) in points.iter().enumerate() {
            let (x, y) = point.unwrap();
            assert_eq!(img.get_pixel(x as u32, y as u32).0[0], cmap.map(data[k]).r, "grid point {k}");
        }
        let (mut most, mut inside) = (0u8, 0usize);
        for (px, py, pixel) in img.enumerate_pixels().filter(|(_, _, pixel)| pixel.0[3] != 0) {
            let p = (px as f64 + 0.5, py as f64 + 0.5);
            // The steps of the corners of every square the centre is in or on.
            let (mut low, mut high) = (255u8, 0u8);
            for k in (0..(ny - 1) * nx).filter(|k| k % nx < nx - 1) {
                let ring = [k, k + 1, k + nx + 1, k + nx].map(|k| projected_pixel_to_f64(points[k].unwrap()));
                let turns: Vec<f64> = (0..4).map(|s| edge_fn(ring[s], ring[(s + 1) % 4], p)).collect();
                if turns.iter().all(|t| *t <= 1e-9) || turns.iter().all(|t| *t >= -1e-9) {
                    for corner in [k, k + 1, k + nx, k + nx + 1] {
                        low = low.min(cmap.map(data[corner]).r);
                        high = high.max(cmap.map(data[corner]).r);
                    }
                    inside += 1;
                }
            }
            assert!(low <= pixel.0[0] && pixel.0[0] <= high, "({px}, {py}): {} not in {low}..{high}", pixel.0[0]);
            most = most.max(pixel.0[0]);
        }
        assert!(inside > 10_000);
        assert_eq!(most, cmap.map(data.iter().copied().fold(0.0, f64::max)).r, "the highest value is still drawn");
    }

    /// The place (u, v) of a square that is no parallelogram, moved onto a pixel centre, shows the bilinear value there.
    #[test]
    fn a_place_in_a_crooked_square_shows_its_bilinear_value() {
        let cmap = fine();
        let steps = ColourSteps::new(&cmap);
        let values = [0.15, 0.85, 0.95, 0.35];
        let squares = [
            [(0.0, 0.0), (30.0, 4.0), (-6.0, 25.0), (41.0, 52.0)],
            [(0.0, 0.0), (9.0, -1.0), (2.0, 44.0), (60.0, 31.0)],
            [(0.0, 0.0), (3.1, 0.2), (0.3, 2.9), (3.5, 3.3)],
            [(0.0, 0.0), (25.0, 0.0), (0.0, 25.0), (13.0, 12.6)], // all but straight at the last corner
            [(0.0, 0.0), (50.0, 0.0), (0.0, 40.0), (50.0, 40.0)],
        ];
        for square in squares {
            for turned in [false, true] {
                let square = square.map(|(x, y): (f64, f64)| if turned { (y, x) } else { (x, y) });
                for (j, i) in (0..=12).flat_map(|j| (0..=12).map(move |i| (j, i))) {
                    let (u, v) = (i as f64 / 12.0, j as f64 / 12.0);
                    let at = |c: fn((f64, f64)) -> f64| bilinear(c(square[0]), c(square[1]), c(square[2]), c(square[3]), u, v);
                    let (dx, dy) = (70.5 - at(|p| p.0), 70.5 - at(|p| p.1));
                    let mut img = RgbaImage::new(141, 141);
                    let corners = square.map(|(x, y)| (x + dx, y + dy));
                    assert!(rasterize_bilinear_square_rows(img.as_mut(), 141, 0, corners, values, &steps, &mut Brush::new()));
                    let pixel = img.get_pixel(70, 70);
                    if pixel.0[3] == 0 {
                        // Moved onto a side, rounding may leave the centre a hair outside.
                        assert!(i % 12 == 0 || j % 12 == 0, "({u}, {v}) of {square:?} is not drawn");
                        continue;
                    }
                    let wanted = cmap.map(bilinear(values[0], values[1], values[2], values[3], u, v)).r;
                    assert!(pixel.0[0].abs_diff(wanted) <= 1, "({u}, {v}) of {square:?}: {} for {wanted}", pixel.0[0]);
                }
            }
        }
    }

    /// A square with a missing corner: the half with three values where p10 or p01 is the missing one, nothing where
    /// p00 or p11 is. Nothing of it reaches the squares beside it, and a map of only such squares is as it was.
    #[test]
    fn a_square_with_a_missing_corner_is_drawn_as_before() {
        let cmap = fine();
        let mode = RasterSampleMode::Linear;
        let points: Points = vec![Some((2.0, 3.0)), Some((41.0, 5.0)), Some((4.0, 39.0)), Some((43.0, 44.0))];
        for missing in 0..4 {
            for hole in [f64::NAN, f64::INFINITY] {
                let mut data = [0.2, 0.5, 0.7, 0.9];
                data[missing] = hole;
                let img = draw(&data, 2, 2, &points, &cmap, mode, 48, 48);
                assert_eq!(img.as_raw(), triangles(&data, 2, 2, &points, &cmap, mode, 48, 48).as_raw());
                let drawn = img.pixels().filter(|p| p.0[3] != 0).count();
                assert_eq!(drawn > 0, missing == 1 || missing == 2, "corner {missing}: {drawn} pixels");
            }
        }
        // In a whole field, only the squares around the hole change.
        let (ny, nx, w, h) = (9usize, 9usize, 100u32, 100u32);
        let points = curved(ny, nx, 10.0, 3.0);
        let whole = uneven(ny * nx);
        let mut holed = whole.clone();
        holed[4 * nx + 4] = f64::NAN;
        let (a, b) = (draw(&whole, ny, nx, &points, &cmap, mode, w, h), draw(&holed, ny, nx, &points, &cmap, mode, w, h));
        let ring = [(3, 3), (3, 5), (5, 5), (5, 3)].map(|(j, i)| points[j * nx + i].unwrap());
        for (x, y, pixel) in b.enumerate_pixels() {
            let near = ring.iter().map(|p| p.0).fold(f32::INFINITY, f32::min) - 3.0 <= x as f32
                && x as f32 <= ring.iter().map(|p| p.0).fold(0.0, f32::max) + 3.0
                && ring.iter().map(|p| p.1).fold(f32::INFINITY, f32::min) - 3.0 <= y as f32
                && y as f32 <= ring.iter().map(|p| p.1).fold(0.0, f32::max) + 3.0;
            assert!(near || a.get_pixel(x, y) == pixel, "({x}, {y}) changed away from the hole");
        }
        assert!(b.pixels().filter(|p| p.0[3] == 0).count() > a.pixels().filter(|p| p.0[3] == 0).count() + 100);
    }

    /// Every pixel centre in the grid is drawn once: by one square, whatever the size of the squares.
    #[test]
    fn neighbouring_squares_leave_no_gap_and_draw_no_pixel_twice() {
        let (ny, nx) = (15usize, 16usize);
        let cmap = fine();
        for (size, whole_numbers) in [(0.4f32, false), (1.0, false), (2.7, false), (23.0, false), (61.0, false), (4.0, true), (1.0, true)] {
            let points: Points = if whole_numbers {
                // Sides and grid points on the pixel centres themselves.
                (0..ny * nx).map(|k| Some(((k % nx) as f32 * size + 0.5, (k / nx + k % nx % 2) as f32 * size + 0.5))).collect()
            } else {
                curved(ny, nx, size, 1.0)
            };
            let w = (nx as f32 * size * 1.2) as u32 + 8;
            let h = (ny as f32 * size * 1.2) as u32 + 8;
            let mut img = RgbaImage::new(w, h);
            let mut drawn = 0usize;
            for k in (0..(ny - 1) * nx).filter(|k| k % nx < nx - 1) {
                let corners = [k, k + 1, k + nx, k + nx + 1].map(|k| projected_pixel_to_f64(points[k].unwrap()));
                let before = img.clone();
                // Two colours by turns, so that a second square on a pixel shows.
                let value = [0.1, 0.9][(k / nx + k % nx) % 2];
                assert!(rasterize_bilinear_square_rows(img.as_mut(), w, 0, corners, [value; 4], &ColourSteps::new(&cmap), &mut Brush::new()));
                for (was, is) in before.pixels().zip(img.pixels()).filter(|(was, is)| was != is) {
                    assert_eq!(was.0[3], 0, "a pixel was drawn twice at {size} pixels a square");
                    assert_eq!(is.0[3], 255);
                    drawn += 1;
                }
            }
            let mut covered = RgbaImage::new(w, h);
            for k in (0..(ny - 1) * nx).filter(|k| k % nx < nx - 1) {
                let [a, b, c, d] = [k, k + 1, k + nx, k + nx + 1].map(|k| projected_pixel_to_f64(points[k].unwrap()));
                rasterize_mask_triangle(&mut covered, a, b, d);
                rasterize_mask_triangle(&mut covered, a, d, c);
            }
            let alpha = |img: &RgbaImage| img.pixels().map(|p| p.0[3]).collect::<Vec<_>>();
            assert_eq!(alpha(&img), alpha(&covered), "a gap or a pixel too many at {size} pixels a square");
            assert_eq!(drawn, covered.pixels().filter(|p| p.0[3] != 0).count());
        }
    }

    /// Folded, bent, flat and lost squares: drawn by the triangles as before, with no crash and no endless loop.
    #[test]
    fn squares_that_are_not_convex_fall_back_to_the_triangles() {
        let cmap = fine();
        let data = [0.2, 0.5, 0.7, 0.9];
        let far = 3.0e8f32;
        let shapes: [[(f32, f32); 4]; 9] = [
            [(2.0, 2.0), (30.0, 30.0), (2.0, 30.0), (30.0, 2.0)],    // crossed over
            [(2.0, 2.0), (30.0, 3.0), (3.0, 30.0), (8.0, 8.0)],      // bent inwards
            [(2.0, 2.0), (30.0, 2.0), (2.0, 30.0), (16.0, 16.0)],    // three corners on a line
            [(2.0, 2.0), (10.0, 10.0), (20.0, 20.0), (30.0, 30.0)],  // no area
            [(5.0, 5.0); 4],
            [(2.0, 2.0), (2.0, 2.0), (2.0, 30.0), (30.0, 30.0)],     // two corners in one place
            [(f32::NAN, 2.0), (30.0, 3.0), (3.0, 30.0), (31.0, 33.0)],
            [(f32::INFINITY, 2.0), (30.0, 3.0), (3.0, 30.0), (31.0, 33.0)],
            [(-far, -far), (far, far), (-far, far), (far, -far)],
        ];
        for (index, shape) in shapes.iter().enumerate() {
            let points: Points = shape.iter().map(|p| Some(*p)).collect();
            let img = rasterize_projected_grid(&data, 2, 2, &points, &cmap, RasterSampleMode::Linear, 40, 40);
            assert_eq!(img.as_raw(), triangles(&data, 2, 2, &points, &cmap, RasterSampleMode::Linear, 40, 40).as_raw(),
                       "shape {index}");
        }
        // A convex one much larger than the picture is still the bilinear value: 0.5 + x / 4000 here.
        let points: Points = vec![Some((-1001.0, -900.0)), Some((1000.0, -900.0)), Some((-1000.0, 800.0)), Some((1000.0, 800.0))];
        let img = draw(&[0.25, 0.75, 0.25, 0.75], 2, 2, &points, &cmap, RasterSampleMode::Linear, 40, 40);
        assert!(img.pixels().all(|p| (119..=123).contains(&p.0[0]) && p.0[3] != 0));
    }

    /// The stripes on several threads and the plain loop over the squares give the same bytes, and so does the loop a
    /// grid takes when its squares cross too many stripes.
    #[test]
    fn stripes_and_the_plain_loop_give_the_same_bytes() {
        let cmap = fine();
        let (ny, nx, w, h) = (41usize, 37usize, 190u32, 230u32);
        let mut points = curved(ny, nx, 4.7, 2.0);
        points[5 * nx + 7] = None;
        let mut data = uneven(ny * nx);
        for hole in [90, 300, 301, 777] {
            data[hole] = f64::NAN;
        }
        // Rows thrown from the top of the picture to the bottom and back: every square crosses every stripe.
        let thrown: Points = (0..ny * nx)
            .map(|k| Some(((k % nx) as f32 * 5.0 + 1.0, if k / nx % 2 == 0 { 1.0 } else { 228.0 } + (k % nx % 3) as f32)))
            .collect();
        for points in [&points, &thrown] {
            for mode in [RasterSampleMode::Linear, RasterSampleMode::Nearest] {
                let mut plain = RgbaImage::new(w, h);
                for k in (0..(ny - 1) * nx).filter(|k| k % nx < nx - 1) {
                    rasterize_square_rows(plain.as_mut(), w, 0, &data, nx, points, k, &cmap, mode, &ColourSteps::new(&cmap), &mut Brush::new());
                }
                feather_projected_raster_edges(&mut plain);
                for threads in [1, 4] {
                    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
                    let striped = pool.install(|| rasterize_projected_grid(&data, ny, nx, points, &cmap, mode, w, h));
                    assert_eq!(striped.as_raw(), plain.as_raw(), "{threads} threads, {mode:?}");
                }
            }
        }
    }

    /// The raster's table of colours is the colormap's own answer for every value, wherever the search starts.
    #[test]
    fn the_table_of_colours_is_the_colormaps_own_answer() {
        let listed = [Rgba::new(1, 2, 3), Rgba::new(4, 5, 6), Rgba::new(7, 8, 9)];
        for floor in [None, Some(-0.5), Some(0.0), Some(1.5), Some(9.0)] {
            for (under, over) in [(None, None), (Some(Rgba::new(20, 0, 0)), Some(Rgba::new(30, 0, 0)))] {
                for levels in [vec![0.0, 1.0, 2.0, 4.0], vec![0.0, 1.0, 1.0, 4.0], vec![3.0], vec![]] {
                    let cmap = LeveledColormap {
                        levels, colors: listed.to_vec(), legend_levels: vec![], legend_colors: vec![],
                        under_color: under, over_color: over, mask_below: floor, categories: false, equal_bands: false,
                        band_names: Vec::new(), pointed: [false; 2],
                    };
                    let steps = ColourSteps::new(&cmap);
                    let edges = [-0.0, 1.0 - 1e-16, 4.0 - 1e-15, f64::MAX, f64::MIN];
                    for value in (-40..=200).map(|k| k as f64 / 20.0).chain(edges) {
                        for near in 0..steps.colours.len() {
                            let step = steps.step(value, near);
                            assert_eq!(steps.colours[step], cmap.map(value).to_image_rgba().0, "{value} from {near}");
                        }
                    }
                }
            }
        }
        // Many levels: further off than the few steps the search takes one by one.
        let cmap = fine();
        let steps = ColourSteps::new(&cmap);
        for near in [0, 7, 120, 241] {
            for value in uneven(500) {
                assert_eq!(steps.colours[steps.step(value, near)], cmap.map(value).to_image_rgba().0);
            }
        }
    }

    /// How the code tells a map of kinds from a map of amounts: the scale's legend mode. `LegendMode::Categories`
    /// (precipitation type, land use) makes the request `Nearest`, a chance map asks for `Nearest` itself, and
    /// `Nearest` never reaches the bilinear square. Its picture is the one the triangles drew, to the byte, with
    /// every pixel in a listed colour and nothing in a cell that has no value.
    #[test]
    fn a_map_of_kinds_keeps_whole_cells_and_blends_nothing() {
        let kinds = LeveledColormap::from_palette_with_options(
            &[Rgba::new(30, 160, 40), Rgba::new(40, 90, 230), Rgba::new(230, 60, 200), Rgba::new(250, 140, 20)],
            &[0.5, 1.5, 2.5, 3.5, 4.5],
            Extend::Neither,
            None,
            ColormapBuildOptions {
                legend: LegendControls { mode: LegendMode::Categories, ..LegendControls::default() },
                ..ColormapBuildOptions::default()
            },
        );
        assert!(kinds.categories);
        let (ny, nx, w, h) = (13usize, 15usize, 170u32, 150u32);
        let points = curved(ny, nx, 9.6, 3.0);
        let mut data: Vec<f64> = (0..ny * nx).map(|k| [1.0, 4.0, 2.0, 3.0, 1.0][(k * 7 + k / nx) % 5]).collect();
        data[6 * nx + 7] = f64::NAN;
        let img = draw(&data, ny, nx, &points, &kinds, RasterSampleMode::Nearest, w, h);
        assert_eq!(img.as_raw(), triangles(&data, ny, nx, &points, &kinds, RasterSampleMode::Nearest, w, h).as_raw());
        for pixel in img.pixels().filter(|p| p.0[3] != 0) {
            assert!(kinds.colors.iter().any(|c| [c.r, c.g, c.b] == pixel.0[..3]), "{pixel:?} is no kind's colour");
        }
        let (x, y) = points[6 * nx + 7].unwrap();
        for (dx, dy) in [(0, 0), (2, 0), (-2, 0), (0, 2), (0, -2)] {
            assert_eq!(img.get_pixel((x as i32 + dx) as u32, (y as i32 + dy) as u32).0[3], 0, "the empty cell is filled");
        }
    }

    /// The same through a whole map request: codes 0 and 2 side by side. A map of kinds never shows a 1; the same
    /// numbers as amounts pass through it.
    #[test]
    fn a_map_request_tells_kinds_from_amounts_by_its_legend_mode() {
        use crate::{Color, ColorScale, DiscreteColorScale, ExtendMode, Field2D, GridShape, LatLonGrid, MapRenderRequest,
                    ProductKey, ProjectedDomain, ProjectedExtent, StaticPlotStyle};
        let n = 5usize;
        let at = |k: usize| ((k % n) as f64, (k / n) as f64);
        let values: Vec<f32> = (0..n * n).map(|k| if (k / n + k % n) % 2 == 0 { 0.0 } else { 2.0 }).collect();
        let green = |mode: LegendMode| {
            let grid = LatLonGrid::new(GridShape::new(n, n).unwrap(), (0..n * n).map(|k| 35.0 + at(k).1 as f32).collect::<Vec<_>>(),
                                       (0..n * n).map(|k| -97.0 + at(k).0 as f32).collect::<Vec<_>>()).unwrap();
            let field = Field2D::new(ProductKey::named("kinds"), "", grid, values.clone()).unwrap();
            let mut request = MapRenderRequest::new(field, ColorScale::Discrete(DiscreteColorScale {
                levels: vec![-0.5, 0.5, 1.5, 2.5],
                colors: vec![Color::rgba(0, 0, 255, 255), Color::rgba(0, 255, 0, 255), Color::rgba(255, 0, 0, 255)],
                extend: ExtendMode::Neither,
                mask_below: None,
            }));
            (request.width, request.height, request.colorbar) = (360, 300, false);
            request.legend = LegendControls { mode, ..LegendControls::default() };
            request.projected_domain = Some(ProjectedDomain {
                x: (0..n * n).map(|k| at(k).0 + 0.3 * at(k).1).collect(),
                y: (0..n * n).map(|k| at(k).1 + 0.05 * at(k).0 * at(k).0).collect(),
                extent: ProjectedExtent { x_min: 0.0, x_max: 5.2, y_min: 0.0, y_max: 4.8 },
            });
            let image = crate::render_image_with_style(&request, StaticPlotStyle::OperationalFast).unwrap();
            image.pixels().filter(|p| p.0[1] > 200 && p.0[0] < 60 && p.0[2] < 60).count()
        };
        assert_eq!(green(LegendMode::Categories), 0);
        let blended = green(LegendMode::Thresholds);
        assert!(blended > 1000, "{blended}");
    }
}

#[cfg(test)]
mod rgba_square_tests {
    use super::*;

    type Points = Vec<Option<(f32, f32)>>;
    const RED: Rgba = Rgba::new(230, 60, 20);
    const LINEAR: RasterSampleMode = RasterSampleMode::Linear;
    const NEAREST: RasterSampleMode = RasterSampleMode::Nearest;

    /// A curved grid: no two squares of the same shape, `size` pixels a square.
    fn curved(ny: usize, nx: usize, size: f32) -> Points {
        (0..ny * nx)
            .map(|k| {
                let (j, i) = ((k / nx) as f32, (k % nx) as f32);
                Some((
                    4.0 + size * (i + 0.21 * (j * 0.7).sin() + 0.013 * i * j * 0.3),
                    4.0 + size * (j + 0.17 * (i * 0.9).cos() + 0.2),
                ))
            })
            .collect()
    }

    /// Colours of every kind: opaque, half clear and clear, with no two neighbours alike.
    fn uneven(count: usize) -> Vec<Rgba> {
        let part = |k: usize, by: usize| ((k * by + 131) % 251) as u8;
        (0..count)
            .map(|k| Rgba::with_alpha(part(k, 7919), part(k, 104_729), part(k, 1_299_709), [255, 90, 0, 255, 200][k * 7 % 5]))
            .collect()
    }

    #[test]
    fn a_mirrored_colour_grid_gives_the_mirrored_picture() {
        let (ny, nx, w, h) = (17, 21, 211u32, 181u32);
        let (points, colours) = (curved(ny, nx, 9.3), uneven(ny * nx));
        let drawn = rasterize_projected_rgba_grid(&colours, ny, nx, &points, LINEAR, w, h);
        let order: Vec<usize> = (0..ny * nx).map(|k| k / nx * nx + nx - 1 - k % nx).collect();
        let turned: Vec<Rgba> = order.iter().map(|&k| colours[k]).collect();
        let places: Points = order.iter().map(|&k| points[k].map(|(x, y)| (w as f32 - x, y))).collect();
        let mirrored = rasterize_projected_rgba_grid(&turned, ny, nx, &places, LINEAR, w, h);
        let mirrored = image::imageops::flip_horizontal(&mirrored);
        // The four products of a blend are added in another order, which may round one step the other way.
        for (one, other) in drawn.pixels().zip(mirrored.pixels()) {
            let apart = (0..4).map(|part| one.0[part].abs_diff(other.0[part])).max().unwrap();
            assert!(apart <= 1, "{one:?} against {other:?}");
        }
    }

    /// Ready greys on a grid look like the same numbers drawn through a grey scale.
    #[test]
    fn a_grid_of_ready_colours_is_drawn_like_a_grid_of_values() {
        let (ny, nx, w, h) = (17, 21, 211u32, 181u32);
        let points = curved(ny, nx, 9.3);
        let steps: Vec<u8> = (0..ny * nx).map(|k| ((k * 7919 + 131) % 251) as u8).collect();
        let greys: Vec<Rgba> = steps.iter().map(|&step| Rgba::new(step, step, step)).collect();
        let values: Vec<f64> = steps.iter().map(|&step| f64::from(step)).collect();
        let scale = LeveledColormap {
            levels: (0..=256).map(|step| f64::from(step) - 0.5).collect(),
            colors: (0..=255).map(|step| Rgba::new(step, step, step)).collect(),
            legend_levels: vec![], legend_colors: vec![], under_color: None, over_color: None,
            mask_below: None, categories: false, equal_bands: false, band_names: Vec::new(), pointed: [false; 2],
        };
        for mode in [LINEAR, NEAREST] {
            let colours = rasterize_projected_rgba_grid(&greys, ny, nx, &points, mode, w, h);
            let numbers = rasterize_projected_grid(&values, ny, nx, &points, &scale, mode, w, h);
            assert!(numbers.pixels().filter(|pixel| pixel.0[3] != 0).count() > 20_000);
            for (colour, number) in colours.pixels().zip(numbers.pixels()) {
                assert_eq!(colour.0[3], number.0[3]);
                assert!(colour.0[0].abs_diff(number.0[0]) <= 1, "{colour:?} against {number:?}");
            }
        }
    }

    /// An area beside clear cells, which are stored as clear black, fades out in its own colour: no pixel is darker
    /// or of another hue. The folded square of the second grid is drawn by the triangles and does the same.
    #[test]
    fn an_area_beside_clear_cells_has_no_dark_rim() {
        let (ny, nx, w, h) = (9usize, 9usize, 130u32, 130u32);
        let mut folded = curved(ny, nx, 13.0);
        folded[4 * nx + 4] = folded[5 * nx + 6];
        for points in [curved(ny, nx, 13.0), folded] {
            let area = |k: usize| (3..6).contains(&(k / nx)) && (3..6).contains(&(k % nx));
            let colours: Vec<Rgba> = (0..ny * nx).map(|k| if area(k) { RED } else { Rgba::TRANSPARENT }).collect();
            let img = rasterize_projected_rgba_grid(&colours, ny, nx, &points, LINEAR, w, h);
            let drawn: Vec<_> = img.pixels().filter(|pixel| pixel.0[3] != 0).collect();
            assert!(drawn.iter().any(|pixel| pixel.0[3] < 60) && drawn.iter().any(|pixel| pixel.0[3] == 255));
            assert!(drawn.iter().all(|pixel| pixel.0[..3] == [RED.r, RED.g, RED.b]), "the area changes its colour");
        }
        // Between a half clear blue and an opaque red the opaque one counts for more.
        let blend = plain_colour(std::array::from_fn(|part| {
            (weighted_colour(RED)[part] + weighted_colour(Rgba::with_alpha(0, 0, 250, 85))[part]) / 2.0
        }));
        assert_eq!(blend, Rgba::with_alpha(173, 45, 78, 170));
    }

    /// A grid point under a pixel centre keeps its colour and opacity to the step, and an opaque grid has no gap.
    #[test]
    fn grid_points_keep_their_colour_and_an_opaque_grid_has_no_gap() {
        let (ny, nx, w, h) = (12usize, 14usize, 150u32, 130u32);
        let points: Points = (0..ny * nx)
            .map(|k| {
                let (j, i) = (k / nx, k % nx);
                Some(((i * 10 + (j * 3 + i) % 4) as f32 + 3.5, (j * 10 + (i * 5 + j) % 4) as f32 + 3.5))
            })
            .collect();
        let colours = uneven(ny * nx);
        let img = rasterize_projected_rgba_grid(&colours, ny, nx, &points, LINEAR, w, h);
        for (k, colour) in colours.iter().enumerate().filter(|(k, _)| (1..ny - 1).contains(&(k / nx)) && (1..nx - 1).contains(&(k % nx))) {
            let (x, y) = points[k].unwrap();
            let pixel = img.get_pixel(x as u32, y as u32).0;
            if colour.a == 0 {
                assert_eq!(pixel[3], 0, "clear grid point {k}");
            } else {
                // The picture's soft edge caps the opacity beside a clear pixel.
                assert_eq!(pixel[..3], [colour.r, colour.g, colour.b], "grid point {k}");
                assert!(pixel[3] == colour.a || pixel[3] == colour.a.min(216), "grid point {k}: {pixel:?}");
            }
        }
        let opaque: Vec<Rgba> = colours.iter().map(|colour| Rgba::new(colour.r, colour.g, colour.b)).collect();
        for size in [0.7f32, 1.0, 2.7, 9.3] {
            let img = rasterize_projected_rgba_grid(&opaque, ny, nx, &curved(ny, nx, size), LINEAR, w, h);
            let (across, down) = ((4.0 + size * 12.0) as u32, (4.0 + size * 10.0) as u32);
            for (x, y) in (0..down.min(h)).flat_map(|y| (0..across.min(w)).map(move |x| (x, y))) {
                if x as f32 > 4.0 + size * 0.5 && y as f32 > 4.0 + size * 0.5 {
                    assert_ne!(img.get_pixel(x, y).0[3], 0, "gap at {x}, {y} with squares of {size}");
                }
            }
        }
    }

    /// Colours that stand for kinds, `Nearest`: whole cells, on the same pixels as the codes themselves drawn as a
    /// map of kinds, and no colour that is not one of the kinds'.
    #[test]
    fn colours_of_kinds_keep_whole_cells_and_blend_nothing() {
        let kinds = [Rgba::new(30, 160, 40), Rgba::new(40, 90, 230), Rgba::new(230, 60, 200)];
        let scale = LeveledColormap {
            levels: vec![-0.5, 0.5, 1.5, 2.5], colors: kinds.to_vec(),
            legend_levels: vec![], legend_colors: vec![], under_color: None, over_color: None,
            mask_below: None, categories: true, equal_bands: false, band_names: Vec::new(), pointed: [false; 2],
        };
        let (ny, nx, w, h) = (13usize, 15usize, 170u32, 150u32);
        let points = curved(ny, nx, 9.6);
        let mut codes: Vec<f64> = (0..ny * nx).map(|k| ((k * 7 + k / nx) % 3) as f64).collect();
        codes[6 * nx + 7] = f64::NAN;
        let colours: Vec<Rgba> =
            codes.iter().map(|code| if code.is_nan() { Rgba::TRANSPARENT } else { kinds[*code as usize] }).collect();
        let img = rasterize_projected_rgba_grid(&colours, ny, nx, &points, NEAREST, w, h);
        assert_eq!(img.as_raw(), rasterize_projected_grid(&codes, ny, nx, &points, &scale, NEAREST, w, h).as_raw());
        for pixel in img.pixels().filter(|pixel| pixel.0[3] != 0) {
            assert!(kinds.iter().any(|kind| [kind.r, kind.g, kind.b] == pixel.0[..3]), "{pixel:?} is no kind's colour");
        }
    }

    /// The stripes on several threads and one plain loop over the squares write the same bytes.
    #[test]
    fn stripes_and_the_plain_loop_give_the_same_colours() {
        let (ny, nx, w, h) = (31usize, 23usize, 260u32, 333u32);
        let points = curved(ny, nx, 10.4);
        let colours = uneven(ny * nx);
        for mode in [LINEAR, NEAREST] {
            let mut plain = RgbaImage::new(w, h);
            for cell in (0..ny - 1).flat_map(|j| (0..nx - 1).map(move |i| j * nx + i)) {
                rasterize_rgba_square_rows(plain.as_mut(), w, 0, &colours, nx, &points, cell, mode, &mut Run::new([0.0; 4]));
            }
            feather_projected_raster_edges(&mut plain);
            for threads in [1, 4] {
                let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
                let img = pool.install(|| rasterize_projected_rgba_grid(&colours, ny, nx, &points, mode, w, h));
                assert_eq!(img.as_raw(), plain.as_raw(), "{threads} thread(s)");
            }
        }
    }
}

#[cfg(test)]
mod uniform_sampling_tests {
    use super::*;
    use crate::colormap::Extend;

    #[test]
    fn bilinear_sampling_keeps_every_uniform_cell_value_exact() {
        for value in [10.0f64, 9.999, 95.0, 0.0, -0.0] {
            for x in 0..101 {
                for y in 0..101 {
                    let sampled = bilinear(value, value, value, value,
                                           x as f64 / 100.0, y as f64 / 100.0);
                    assert_eq!(sampled.to_bits(), value.to_bits(),
                               "uniform value {value} changed at ({x}, {y})");
                }
            }
        }
    }

    #[test]
    fn a_uniform_mask_floor_has_no_holes_in_rectilinear_or_projected_pixels() {
        let masked = LeveledColormap::from_palette(
            &[Rgba::WHITE, Rgba::new(120, 120, 120)],
            &[10.0, 50.0, 100.0], Extend::Max, Some(10.0));
        let unmasked = LeveledColormap::from_palette(
            &[Rgba::WHITE, Rgba::new(120, 120, 120)],
            &[10.0, 50.0, 100.0], Extend::Both, None);
        let data = [10.0; 4];
        let drawn = rasterize_grid(&data, 2, 2, &masked, RasterSampleMode::Linear, 257, 193);
        let control = rasterize_grid(&data, 2, 2, &unmasked, RasterSampleMode::Linear, 257, 193);
        assert_eq!(drawn, control, "the mask punched a hole into a uniform first level");
        let points = [Some((1.2, 2.3)), Some((254.7, 1.5)),
                      Some((2.5, 190.2)), Some((255.2, 191.0))];
        let drawn = rasterize_projected_grid(&data, 2, 2, &points, &masked,
                                             RasterSampleMode::Linear, 257, 193);
        let control = rasterize_projected_grid(&data, 2, 2, &points, &unmasked,
                                               RasterSampleMode::Linear, 257, 193);
        assert_eq!(drawn, control, "the projected mask punched a hole into a uniform first level");
        let below = rasterize_grid(&[9.999; 4], 2, 2, &masked,
                                   RasterSampleMode::Linear, 257, 193);
        assert!(below.pixels().all(|pixel| pixel[3] == 0),
                "the uniform-cell fix must not widen the display floor");
    }
}

#[cfg(all(test, any(windows, target_os = "linux")))]
mod cuda_replay {
    use super::*;
    // Explicit device replay: run this under the card mutex with this variable.
    // CPU-only test runs do not acquire a CUDA context.
    #[test]
    fn structured_cuda_matches_current_cpu_pixels() {
        if std::env::var_os("RUSTWX_TEST_CUDA").is_none() { return; }
        let (ny, nx, w, h) = (53, 64, 1200, 800);
        let mut data: Vec<f64> = (0..ny*nx).map(|i| ((i*7919 % 1009) as f64 - 200.0)/10.0).collect();
        data[31] = f64::NAN;
        data[32] = f64::INFINITY;
        data[33] = f64::NEG_INFINITY;
        data[34] = -0.0;
        let cmap = LeveledColormap {
            levels: vec![-10.0, 0.0, 0.1, 10.0, 20.0, 40.0, 80.0],
            colors: vec![Rgba::new(1,2,3), Rgba::new(10,20,30), Rgba::new(40,50,60),
                Rgba::new(70,80,90), Rgba::new(100,110,120), Rgba::new(130,140,150)],
            legend_levels: vec![], legend_colors: vec![], under_color: Some(Rgba::new(4,5,6)),
            over_color: Some(Rgba::new(250,251,252)), mask_below: Some(0.1), categories: false, equal_bands: false, band_names: Vec::new(), pointed: [false; 2],
        };
        let axes = RectilinearPixelAxes { x0: -9.25, y0: 780.75, dx: 18.875, dy: -14.75 };
        let mut total = 0;
        for uniform in [false, true] {
            if uniform { data.fill(0.1); }
            for mode in [RasterSampleMode::Linear, RasterSampleMode::Nearest] {
                for projected in [false, true] {
                    let mut expected = if projected {
                        rasterize_rectilinear_cpu(&data, ny, nx, axes, &cmap, mode, w, h)
                    } else { rasterize_grid_cpu(&data, ny, nx, &cmap, mode, w, h) };
                    if projected { feather_projected_raster_edges(&mut expected); }
                    let before = crate::rasterize_cuda::stats()[0].1;
                    let actual = crate::rasterize_cuda::render(&data, ny, nx, &cmap, mode, w, h,
                        projected.then_some([axes.x0, axes.y0, axes.dx, axes.dy])).expect("GPU fill must execute");
                    assert_eq!(crate::rasterize_cuda::stats()[0].1, before + 1);
                    let different = actual.as_raw().iter().zip(expected.as_raw()).filter(|(a,b)|a!=b).count();
                    assert_eq!(different, 0, "uniform={uniform}, projected={projected}, mode={mode:?}");
                    total += actual.as_raw().len();
                    if !uniform && projected && matches!(mode, RasterSampleMode::Linear) {
                        if let Some(folder) = std::env::var_os("RUSTWX_REPLAY_OUT") {
                            let path = std::path::Path::new(&folder);
                            std::fs::create_dir_all(path).unwrap();
                            expected.save(path.join("cpu.png")).unwrap();
                            actual.save(path.join("gpu.png")).unwrap();
                        }
                    }
                }
            }
        }
        // A one-pixel-wide image skips the CPU feather pass entirely.
        let axes = RectilinearPixelAxes { x0: 0.0, y0: 0.0, dx: 1.0, dy: 1.0 };
        for (w, h) in [(1, 1), (1, 7), (7, 1)] {
            for mode in [RasterSampleMode::Linear, RasterSampleMode::Nearest] {
                let expected = rasterize_rectilinear_cpu(&data, ny, nx, axes, &cmap, mode, w, h);
                let actual = crate::rasterize_cuda::render(&data, ny, nx, &cmap, mode, w, h,
                    Some([axes.x0, axes.y0, axes.dx, axes.dy])).expect("GPU narrow viewport");
                assert_eq!(actual.as_raw(), expected.as_raw());
                total += actual.as_raw().len();
            }
        }
        println!("CUDA_PIXEL_REPLAY bytes={total} differing=0 calls={}", crate::rasterize_cuda::stats()[0].1);
    }
}

#[cfg(all(test, any(windows, target_os = "linux")))]
mod inverse_cuda_replay {
    use super::*;
    #[test]
    fn robinson_cuda_matches_cpu_at_seam_and_clip() {
        if std::env::var_os("RUSTWX_TEST_CUDA").is_none() { return; }
        let (ny,nx)=(19,36);
        let lat:Vec<f64>=(0..ny).flat_map(|j|std::iter::repeat_n(-90.0+j as f64*10.0,nx)).collect();
        let lon:Vec<f64>=(0..ny).flat_map(|_|(0..nx).map(|i|i as f64*10.0)).collect();
        let mut data:Vec<f64>=(0..ny*nx).map(|i| (i as f64*0.37).sin()*30.0).collect();
        data[42]=f64::NAN; data[43]=f64::INFINITY;
        let cmap=LeveledColormap { levels:vec![-30.0,-10.0,0.0,10.0,30.0],
            colors:vec![Rgba::new(10,20,30),Rgba::new(40,50,60),Rgba::new(70,80,90),Rgba::new(100,110,120)],
            legend_levels:vec![],legend_colors:vec![],under_color:None,over_color:None,mask_below:None,categories:false,equal_bands:false, band_names: Vec::new(), pointed: [false; 2] };
        let projector=ProjectionProjector::Robinson(crate::projection::RobinsonProjection::new(30.0));
        let extent=MapExtent { x_min:-18000000.0,x_max:18000000.0,y_min:-9000000.0,y_max:9000000.0 };
        let mut bytes=0;
        for mode in [RasterSampleMode::Linear,RasterSampleMode::Nearest] {
            for clip in [None,Some(GeographicClipBounds::new(150.0,-150.0,-60.0,60.0))] {
                let before=crate::rasterize_cuda::stats()[0].1;
                let expected=rasterize_inverse_projected_grid_cpu(&data,ny,nx,&lat,&lon,projector,clip,&extent,&cmap,mode,701,403);
                let actual=rasterize_inverse_projected_grid(&data,ny,nx,&lat,&lon,projector,clip,&extent,&cmap,mode,701,403);
                assert!(crate::rasterize_cuda::stats()[0].1>before,"CUDA did not execute");
                assert_eq!(actual.as_raw(),expected.as_raw(),"mode={mode:?} clip={clip:?}");
                bytes+=actual.as_raw().len();
            }
        }
        println!("CUDA_INVERSE_REPLAY bytes={bytes} differing=0 calls=4");
    }
}

/// THE BREAKAGE THIS PREVENTS (21 Dec 2026): the axis' step was the first two longitudes' difference, and a grid's
/// longitudes are single precision: rounded there by up to 7.6e-6 degrees and carried over every column, a 500 m
/// window's far edge lay 3 columns (1.7 km) off its coastline, a 250 m one's up to 9.
#[cfg(test)]
mod axis_step_tests {
    use super::*;

    #[test]
    fn the_last_column_of_a_fine_latitude_longitude_grid_is_where_its_longitude_says() {
        for (west, step, nx) in [(128.3f64, 0.004496, 1500usize), (128.0, 0.002248, 2000), (-103.37, 0.004496, 1500),
            (-180.0, 0.1, 3600), (0.05, 0.1, 3600), (170.0, 0.008993, 1500)]
        {
            let ny = 3;
            let lat: Vec<f64> = (0..ny * nx).map(|k| (-12.0 + step * (k / nx) as f64) as f32 as f64).collect();
            let lon: Vec<f64> = (0..ny * nx)
                .map(|k| {
                    let lon = west + step * (k % nx) as f64;
                    (if lon >= 180.0 { lon - 360.0 } else { lon }) as f32 as f64
                })
                .collect();
            let axes = RegularLatLonAxes::from_grid(&lat, &lon, ny, nx).unwrap();
            assert_eq!(axes.periodic_lon, step * nx as f64 > 359.0, "{west} {step}");
            for i in [1, nx / 2, nx - 1] {
                let at = grid_x_for_axis_lon(lon[i], axes).unwrap();
                assert!((at - i as f64).abs() < 0.02, "{step} deg from {west}: column {i} drawn at {at:.3}");
            }
        }
    }
}

#[cfg(test)]
mod edge_tests {
    use super::*;

    /// The two passes as they were written first, a pixel and its eight neighbours at a time.
    fn plain_feather(src: &RgbaImage) -> RgbaImage {
        let mut out = src.clone();
        let (w, h) = (src.width() as i32, src.height() as i32);
        for (x, y, pixel) in out.enumerate_pixels_mut() {
            let beside_clear = (-1..=1).flat_map(|dy| (-1..=1).map(move |dx| (dx, dy))).filter(|at| *at != (0, 0)).any(|(dx, dy)| {
                let (nx, ny) = (x as i32 + dx, y as i32 + dy);
                nx < 0 || ny < 0 || nx >= w || ny >= h || src.get_pixel(nx as u32, ny as u32).0[3] == 0
            });
            if pixel.0[3] > 0 && beside_clear {
                pixel.0[3] = pixel.0[3].min(216);
            }
        }
        out
    }

    fn plain_lone(img: &RgbaImage) -> Vec<bool> {
        let (w, h) = (img.width(), img.height());
        (0..w * h)
            .map(|k| {
                let (x, y) = (k % w, k / w);
                (y.saturating_sub(1)..=(y + 1).min(h - 1))
                    .all(|yy| (x.saturating_sub(1)..=(x + 1).min(w - 1)).all(|xx| img.get_pixel(xx, yy).0[3] == 0))
            })
            .collect()
    }

    #[test]
    fn edges_and_lone_pixels_are_found_as_pixel_by_pixel() {
        for (w, h) in [(2, 2), (2, 9), (17, 3), (40, 31)] {
            for kind in 0..6u32 {
                let img = RgbaImage::from_fn(w, h, |x, y| {
                    let hash = (x * 7919 + y * 104_729 + kind * 31).wrapping_mul(2_654_435_761) >> 24;
                    let alpha = match kind {
                        0 => 255,
                        1 => 0,
                        2 => if hash < 20 { 0 } else { 255 },
                        3 => if hash < 12 { 200 } else { 0 },
                        4 => if x > w / 2 { 230 } else { 0 },
                        _ => hash as u8,
                    };
                    image::Rgba([hash as u8, x as u8, y as u8, alpha])
                });
                let mut feathered = img.clone();
                feather_projected_raster_edges(&mut feathered);
                assert!(feathered == plain_feather(&img), "{w}x{h} kind {kind}");
                let lone = lone_pixels(&img).unwrap_or_else(|| vec![false; (w * h) as usize]);
                assert_eq!(lone, plain_lone(&img), "{w}x{h} kind {kind}");
            }
        }
    }
}
