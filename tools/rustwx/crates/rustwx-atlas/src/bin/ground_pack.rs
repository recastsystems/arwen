//! Makes the small ground pack that ships from the large one:
//!
//!     ground_pack FROM_DIR TO_DIR
//!
//! Heights and depths: the whole earth at 0.13 degrees and North America at 0.033 (a map of the lower 48 that is 1600
//! pixels wide has pixels of 0.04 degrees); closer in the maps take the terrain of the model run. Map lines: every class
//! but the finest detail, packed. Numbered roads: the interstates and highways. Places: as they are.
use rayon::prelude::*;
use rustwx_render::relief::pack::{self, Pack};
use std::path::Path;

const TILE: usize = 512;
struct Cut { name: &'static str, from: f64, west: f64, north: f64, nx: usize, ny: usize, res: f64 }

/// Steps no eye sees on a lit map: a metre near the sea, a hundredth of the height above, a fiftieth of the depth.
fn round(v: f32) -> f32 {
    let step = if v >= 0.0 { (v * 0.01).max(1.0) } else { (-v * 0.02).max(1.0) };
    let step = 2f32.powf(step.log2().round());
    (v / step).round() * step
}
fn png(z: &[u16], w: usize, h: usize) -> Result<Vec<u8>, String> {
    use image::ImageEncoder;
    let mut out = Vec::new();
    let bytes: Vec<u8> = z.iter().flat_map(|v| v.to_ne_bytes()).collect();
    image::codecs::png::PngEncoder::new_with_quality(&mut out, image::codecs::png::CompressionType::Best, image::codecs::png::FilterType::Adaptive)
        .write_image(&bytes, w as u32, h as u32, image::ExtendedColorType::L16).map_err(|e| e.to_string())?;
    Ok(out)
}
fn heights(from: &Path) -> Result<Vec<u8>, String> {
    let p = Pack::open(from)?;
    let cuts = [
        Cut { name: "globe", from: 0.0667, west: -180.0, north: 90.0, nx: 2700, ny: 1350, res: 2.0 / 15.0 },
        Cut { name: "globe", from: 0.1334, west: -180.0, north: 90.0, nx: 1350, ny: 675, res: 4.0 / 15.0 },
        Cut { name: "america", from: 0.0167, west: -130.0, north: 54.0, nx: 2250, ny: 1050, res: 1.0 / 30.0 },
        Cut { name: "america", from: 0.0334, west: -130.0, north: 54.0, nx: 1125, ny: 525, res: 1.0 / 15.0 },
    ];
    let (mut levels, mut body) = (Vec::new(), Vec::new());
    for c in cuts {
        let l = p.levels.iter().filter(|l| l.name == "globe").min_by(|a, b| (a.res - c.from).abs().total_cmp(&(b.res - c.from).abs())).ok_or("the pack has no globe")?;
        let w = p.window(l, c.west, c.west + c.res * c.nx as f64, c.north - c.res * c.ny as f64, c.north)?;
        let z: Vec<u16> = (0..c.nx * c.ny).into_par_iter().map(|k| {
            let (lon, lat) = (c.west + (0.5 + (k % c.nx) as f64) * c.res, c.north - (0.5 + (k / c.nx) as f64) * c.res);
            w.at(lon, lat).map_or(0, |v| (round(v.0) * 2.5 + 32768.0).round().clamp(1.0, 65535.0) as u16)
        }).collect();
        let (tx, ty) = (c.nx.div_ceil(TILE), c.ny.div_ceil(TILE));
        let tiles: Vec<Vec<u8>> = (0..tx * ty).into_par_iter().map(|t| {
            let (x, y) = (t % tx * TILE, t / tx * TILE);
            let (tw, th) = (TILE.min(c.nx - x), TILE.min(c.ny - y));
            let cut: Vec<u16> = (0..th).flat_map(|j| z[(y + j) * c.nx + x..(y + j) * c.nx + x + tw].iter().copied()).collect();
            png(&cut, tw, th)
        }).collect::<Result<_, _>>()?;
        let mut offsets = vec![body.len()];
        for t in tiles { body.extend(t); offsets.push(body.len()) }
        println!("{} {:.4} degrees: {:.1} MB", c.name, c.res, (body.len() - offsets[0]) as f64 / 1e6);
        levels.push(serde_json::json!({ "name": c.name, "res": c.res, "west": c.west, "north": c.north, "nx": c.nx, "ny": c.ny, "scale": 2.5, "offsets": offsets }));
    }
    let head = serde_json::json!({ "tile": TILE, "levels": levels }).to_string();
    let mut out = b"RWGRND1\n".to_vec();
    out.extend((head.len() as u32).to_le_bytes());
    out.extend(head.as_bytes());
    out.extend(body);
    Ok(out)
}
/// The road file with only some of its layers, in the same form.
fn roads(path: &Path, layers: &[u8]) -> Result<Vec<u8>, String> {
    let d = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if d.len() < 24 || &d[..6] != b"RSGEO1" { return Err(format!("{} is not a road file", path.display())) }
    let u = |o: usize| u32::from_le_bytes([d[o], d[o + 1], d[o + 2], d[o + 3]]);
    let (nl, np, nt) = (u(8) as usize, u(12) as usize, u(20) as usize);
    let text = 24 + nl * 40 + np * 20;
    let points = text + nt;
    let (mut table, mut steps, mut words) = (Vec::<u8>::new(), Vec::<u8>::new(), Vec::<u8>::new());
    let mut n = 0u32;
    for k in 0..nl {
        let o = 24 + k * 40;
        if !layers.contains(&d[o]) { continue }
        let mut row = d[o..o + 40].to_vec();
        let (at, len) = (u(o + 4) as usize, usize::from(d[o + 2]));
        row[4..8].copy_from_slice(&(words.len() as u32).to_le_bytes());
        words.extend(&d[text + at..text + at + len]);
        let (first, many) = (u(o + 8) as usize, u(o + 36) as usize);
        row[8..12].copy_from_slice(&((steps.len() / 4) as u32).to_le_bytes());
        steps.extend(&d[points + first * 4..points + (first + many) * 4]);
        table.extend(row);
        n += 1;
    }
    let mut out = d[..8].to_vec();
    for v in [n, 0, (steps.len() / 4) as u32, words.len() as u32] { out.extend(v.to_le_bytes()) }
    out.extend(table); out.extend(words); out.extend(steps);
    Ok(out)
}
fn run() -> Result<(), String> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let [from, to] = &a[..] else { return Err("ground_pack FROM_DIR TO_DIR".into()) };
    let (from, to) = (Path::new(from), Path::new(to));
    std::fs::create_dir_all(to).map_err(|e| format!("{}: {e}", to.display()))?;
    let write = |name: &str, b: Vec<u8>| { println!("{name}: {:.2} MB", b.len() as f64 / 1e6); std::fs::write(to.join(name), b).map_err(|e| format!("{name}: {e}")) };
    write("ground.bin", heights(from)?)?;
    let lines: Vec<_> = pack::everything(from)?.into_iter().filter(|p| p.0 > 0).collect();
    write("lines.bin", pack::packed(&lines)?)?;
    write("usmap.rsgeo", roads(&from.join("usmap.rsgeo"), &[4, 5])?)?;
    write("places.tsv", std::fs::read(from.join("places.tsv")).map_err(|e| e.to_string())?)
}
fn main() -> std::process::ExitCode { match run() { Ok(()) => std::process::ExitCode::SUCCESS, Err(e) => { eprintln!("{e}"); std::process::ExitCode::from(2) } } }
