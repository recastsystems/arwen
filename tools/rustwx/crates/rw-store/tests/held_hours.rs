//! An hour held in memory ([`rw_store::memory`]) reads as the written one does. A process of its own: holding is the whole
//! process's setting.

use rw_store::format::{TILE_X, TILE_Y};
use rw_store::memory::{held_at_most, hold, holding};
use rw_store::{reader::HourReader, writer::HourWriter};

#[test]
fn a_held_hour_reads_as_the_written_one_does_to_the_bit() {
    let (nx, ny) = (TILE_X + 40, TILE_Y + 30);
    let mut mixed: Vec<f32> = (0..nx * ny).map(|k| (k as f32 * 0.37).sin()).collect();
    mixed[5] = f32::INFINITY;
    // The right-hand tiles: one without a value, one whose values are the two zeros.
    for y in 0..ny {
        for x in TILE_X..nx {
            mixed[y * nx + x] = match y < TILE_Y {
                true => [f32::NAN, f32::INFINITY][x % 2],
                false => [0.0, -0.0][(x + y) % 2],
            };
        }
    }
    let planes = [("mixed", mixed), ("flat", vec![3.5; nx * ny]), ("none", vec![f32::NAN; nx * ny])];
    let write = |run: &str, count: usize| {
        let path = std::env::temp_dir().join(format!("rw-store-held-{}-{run}.rws", std::process::id()));
        let mut writer = HourWriter::new("wrf", run, 7, nx, ny, "grid", "test").held_if_it_fits(count);
        for (name, values) in &planes {
            writer.add_surface2d(name, "K", serde_json::Value::Null, values).unwrap();
        }
        writer.finish(&path).unwrap();
        path
    };
    let written = write("written", planes.len());
    let room = (planes.len() * nx * ny * 4) as u64;
    hold(room);
    assert!(holding() && held_at_most() == room);
    let held = write("held", planes.len());
    // No room for a second hour: it is written in full.
    let second = write("second", planes.len());
    let size = |path: &std::path::Path| std::fs::metadata(path).unwrap().len();
    assert!(size(&held) < 4096 && size(&second) > 4096);
    let bits = |values: Vec<f32>| values.into_iter().map(f32::to_bits).collect::<Vec<_>>();
    let (a, b) = (HourReader::open(&written).unwrap(), HourReader::open(&held).unwrap());
    for (name, _) in &planes {
        assert_eq!(bits(a.read_full_2d(name).unwrap()), bits(b.read_full_2d(name).unwrap()), "{name}");
        let window = |reader: &HourReader| {
            let window = reader.read_window_2d(name, 3, 9, nx - 2, ny - 1).unwrap();
            ((window.x0, window.y0, window.nx, window.ny), bits(window.values))
        };
        assert_eq!(window(&a), window(&b), "{name}");
    }
    for path in [written, held, second] {
        let _ = std::fs::remove_file(path);
    }
}
