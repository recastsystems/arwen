//! cmp_stores A B: every stored field of the frames two stores (or two hour files) share, bit for bit, NaN equal to NaN.
//! One tab-separated row a field: frame, field, kind, equal|DIFFERS|ONLY_A|ONLY_B|SHAPE, cells, cells that differ, largest
//! difference, where one side is missing. With A alone: a row a field with a sum of its bits (all NaN alike), to compare later. The volumes are stored as 16-bit steps, so they are compared as stored. A checking tool.
use rw_store::reader::HourReader;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

fn hours(root: &Path, at: &Path, out: &mut BTreeMap<String, PathBuf>) {
    if at.is_file() {
        if HourReader::open(at).is_ok() {
            let slot = at.file_stem().unwrap_or_default().to_string_lossy().into_owned();
            if let Some(other) = out.insert(slot.clone(), at.to_path_buf()) {
                eprintln!("{}: two files of the frame {slot}: {} and {}; name one run", root.display(), other.display(), at.display());
                std::process::exit(2);
            }
        }
        return;
    }
    let mut names: Vec<PathBuf> = std::fs::read_dir(at).map(|d| d.flatten().map(|e| e.path()).collect()).unwrap_or_default();
    names.sort();
    for name in names {
        hours(root, &name, out);
    }
}

fn main() {
    let args: Vec<PathBuf> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    if args.is_empty() || args.len() > 2 {
        eprintln!("cmp_stores A B (store folders or hour files), or cmp_stores A for a sum of each field");
        std::process::exit(2);
    }
    let read = |root: &Path| {
        let mut out = BTreeMap::new();
        hours(root, root, &mut out);
        out
    };
    if args.len() == 1 {
        for (frame, path) in read(&args[0]) {
            let hour = HourReader::open(&path).expect("A opens");
            for v in &hour.meta().variables {
                let values = if v.kind == "surface2d" { hour.read_full_2d(&v.name) } else { hour.read_full_3d(&v.name) }.expect("a field reads");
                let sum = values.iter().fold(0xcbf2_9ce4_8422_2325_u64, |sum, value| {
                    let bits = if value.is_nan() { f32::NAN.to_bits() } else { value.to_bits() };
                    (sum ^ u64::from(bits)).wrapping_mul(0x0000_0100_0000_01b3).rotate_left(23)
                });
                println!("{frame}\t{}\t{}\t{}\t{:?}\t{}\t{sum:016x}", v.name, v.kind, v.units, v.levels_hpa, values.len());
            }
        }
        return;
    }
    let (a, b) = (read(&args[0]), read(&args[1]));
    if a.is_empty() || b.is_empty() {
        eprintln!("no frame found: {} in A, {} in B", a.len(), b.len());
        std::process::exit(2);
    }
    let (mut same, mut other) = (0usize, 0usize);
    println!("frame\tfield\tkind\tresult\tcells\tdifferent\tlargest\tone_missing");
    for frame in a.keys().chain(b.keys().filter(|key| !a.contains_key(*key))) {
        let (Some(pa), Some(pb)) = (a.get(frame), b.get(frame)) else {
            println!("{frame}\t-\t-\tFRAME_{}", if a.contains_key(frame) { "ONLY_A" } else { "ONLY_B" });
            other += 1;
            continue;
        };
        let (ra, rb) = (HourReader::open(pa).expect("A opens"), HourReader::open(pb).expect("B opens"));
        if ra.meta().grid_hash != rb.meta().grid_hash {
            println!("{frame}\t(grid)\t-\tDIFFERS");
            other += 1;
        }
        let names: Vec<&str> = ra.meta().variables.iter().map(|v| v.name.as_str()).collect();
        for v in rb.meta().variables.iter().filter(|v| !names.contains(&v.name.as_str())) {
            println!("{frame}\t{}\t{}\tONLY_B", v.name, v.kind);
            other += 1;
        }
        for v in &ra.meta().variables {
            let Some(w) = rb.variable(&v.name) else {
                println!("{frame}\t{}\t{}\tONLY_A", v.name, v.kind);
                other += 1;
                continue;
            };
            let get = |r: &HourReader| if v.kind == "surface2d" { r.read_full_2d(&v.name) } else { r.read_full_3d(&v.name) };
            let (x, y) = match (get(&ra), get(&rb)) {
                (Ok(x), Ok(y)) => (x, y),
                (x, y) => {
                    println!("{frame}\t{}\t{}\tUNREADABLE {:?} {:?}", v.name, v.kind, x.err(), y.err());
                    other += 1;
                    continue;
                }
            };
            if x.len() != y.len() || v.kind != w.kind || v.levels_hpa != w.levels_hpa || v.units != w.units {
                println!("{frame}\t{}\t{}\tSHAPE\t{} against {} cells, {} against {}", v.name, v.kind, x.len(), y.len(), v.units, w.units);
                other += 1;
                continue;
            }
            let (mut count, mut largest, mut missing) = (0usize, 0f32, 0usize);
            for (p, q) in x.iter().zip(&y) {
                if p.to_bits() == q.to_bits() || (p.is_nan() && q.is_nan()) {
                    continue;
                }
                count += 1;
                if p.is_nan() != q.is_nan() {
                    missing += 1;
                } else {
                    largest = largest.max((p - q).abs());
                }
            }
            let word = if count == 0 { same += 1; "equal" } else { other += 1; "DIFFERS" };
            println!("{frame}\t{}\t{}\t{word}\t{}\t{count}\t{largest:e}\t{missing}", v.name, v.kind, x.len());
        }
    }
    println!("# {same} fields equal, {other} not");
    std::process::exit(i32::from(other > 0));
}
