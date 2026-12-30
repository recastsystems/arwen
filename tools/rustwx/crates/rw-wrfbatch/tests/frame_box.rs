//! A frame box read by both readers the import uses: the values sent are the values read, a field that was not sent
//! is refused by name (its bytes are a hole, which would read as zeros), and both are told to the running forecast.

use netcdf_writer::frame_box::{BoxField, write};
use netcdf_writer::{AttrValue, NcFormat, NcType};
use netcdf_writer::Schema;

const N: [usize; 3] = [3, 4, 5];

fn boxed(path: &std::path::Path, left_out: &[&str]) {
    let mut schema = Schema::new(NcFormat::Offset64);
    let time = schema.def_dim("Time", 0, true).unwrap();
    let len = schema.def_dim("DateStrLen", 19, false).unwrap();
    let dim = |schema: &mut Schema, name: &str, size: usize| schema.def_dim(name, size, false).unwrap();
    let (x, y, z) =
        (dim(&mut schema, "west_east", N[2]), dim(&mut schema, "south_north", N[1]), dim(&mut schema, "bottom_top", N[0]));
    let (xs, ys, zs) = (
        dim(&mut schema, "west_east_stag", N[2] + 1),
        dim(&mut schema, "south_north_stag", N[1] + 1),
        dim(&mut schema, "bottom_top_stag", N[0] + 1),
    );
    schema.put_global_attr("GPUWM_FRAME_BOX", AttrValue::Text("0123456789abcdef0123456789abcdef".into())).unwrap();
    schema.put_global_attr("GPUWM_FRAME_BOX_LEFT_OUT", AttrValue::Text(left_out.join(","))).unwrap();
    schema.def_var("Times", NcType::Char, &[time, len]).unwrap();
    let shapes = [
        ("XLAT", vec![time, y, x], N[1] * N[2]),
        ("XLONG", vec![time, y, x], N[1] * N[2]),
        ("T", vec![time, z, y, x], N[0] * N[1] * N[2]),
        ("U", vec![time, z, y, xs], N[0] * N[1] * (N[2] + 1)),
        ("V", vec![time, z, ys, x], N[0] * (N[1] + 1) * N[2]),
        ("PH", vec![time, zs, y, x], (N[0] + 1) * N[1] * N[2]),
    ];
    let mut values = Vec::new();
    for (name, dims, size) in &shapes {
        schema.def_var(name, NcType::Float, dims).unwrap();
        values.push((0..*size).flat_map(|i| (i as f32 + 0.5).to_ne_bytes()).collect::<Vec<u8>>());
    }
    let mut fields = vec![BoxField { varid: 0, data: &b"2026-12-29_00:00:00"[..] }];
    let mut holes = Vec::new();
    for (varid, ((name, ..), data)) in shapes.iter().zip(&values).enumerate() {
        if left_out.contains(name) {
            holes.push(varid + 1);
        } else {
            fields.push(BoxField { varid: varid + 1, data });
        }
    }
    write(path, &schema, &fields, &holes, 2).unwrap();
}

#[test]
fn what_was_not_sent_is_refused_by_name_and_told() {
    let folder = std::env::temp_dir().join(format!("frame-box-readers-{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    let path = folder.join("wrfout_d01_2026-12-29_00_00_00");
    boxed(&path, &["U"]);
    let _ = rw_wrfbatch::frame_box::take_reads();

    let file = wrf_core::WrfFile::open(&path).unwrap();
    let t = file.read_var("T", 0).unwrap();
    assert_eq!((t[0], t[t.len() - 1]), (0.5, (N[0] * N[1] * N[2]) as f64 - 0.5));
    let refused = file.read_var("U", 0).unwrap_err().to_string();
    assert!(refused.contains("U was not sent with this frame"), "{refused}");
    let (held, asked) = rw_wrfbatch::frame_box::take_reads();
    assert!(held.contains(&"T".to_string()), "{held:?}");
    assert_eq!(asked, ["U"]);

    let file = netcrust::open(&path).unwrap();
    assert_eq!(file.read_array::<f32>("XLAT").unwrap().iter().next(), Some(&0.5));
    let refused = file.read_array::<f32>("U").unwrap_err().to_string();
    assert!(refused.contains("U was not sent with this frame"), "{refused}");
    let (held, asked) = rw_wrfbatch::frame_box::take_reads();
    assert_eq!((held, asked), (vec!["XLAT".to_string()], vec!["U".to_string()]));

    // Its identity is the header's, so one frame's box never stands for another's.
    let print = |path: &std::path::Path| rw_wrfbatch::frame_box::fingerprint(path, "wrfout", 7);
    assert!(print(&path).is_some() && print(&path) == print(&path));
    let plain = folder.join("plain");
    std::fs::write(&plain, b"CDF\x02 no box").unwrap();
    assert!(print(&plain).is_none());
    std::fs::remove_dir_all(&folder).unwrap();
}
