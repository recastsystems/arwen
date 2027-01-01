//! Check both the wire bytes against the binary64 API and the values against
//! the input plane. The two front ends share a bit writer, so both checks matter.
use super::{Grib2Writer, GridDefinition, MessageBuilder, PackingMethod};
use crate::grib2::{parser::Grib2File, unpack::unpack_message};
use PackingMethod::{ComplexSpatial, ComplexSpatialScaled, Ieee32, Simple};

fn row(n: usize) -> GridDefinition {
    GridDefinition {
        nx: n as u32,
        ny: 1,
        dx: 0.25,
        dy: 0.25,
        lon2: (n - 1) as f64 * 0.25,
        scan_mode: 0x40,
        ..Default::default()
    }
}

fn check(values: &[f32], packing: PackingMethod, mask: Option<&[bool]>) -> Vec<f64> {
    let grid = row(values.len());
    let mut native = MessageBuilder::from_f32(0, values)
        .grid(grid.clone())
        .packing(packing.clone());
    let mut widened = MessageBuilder::new(0, values.iter().copied().map(f64::from).collect())
        .grid(grid)
        .packing(packing.clone());
    if let Some(m) = mask {
        native = native.bitmap(m.to_vec());
        widened = widened.bitmap(m.to_vec());
    }
    let bytes = native.to_bytes().unwrap();
    let reference = Grib2Writer::new().add_message(widened).to_bytes().unwrap();
    assert_eq!(bytes, reference, "{packing:?}");

    let file = Grib2File::from_bytes(&bytes).unwrap();
    assert_eq!(file.messages.len(), 1);
    let msg = &file.messages[0];
    let dr = &msg.data_rep;
    match packing {
        Simple { .. } => assert_eq!(dr.template, 0),
        Ieee32 => assert_eq!(dr.template, 4),
        ComplexSpatial { order, .. } | ComplexSpatialScaled { order, .. } => {
            assert_eq!(dr.template, 3);
            if dr.num_groups != 0 && values.len() > 1 {
                assert_eq!(dr.spatial_diff_order, order);
            }
        }
    }
    if let ComplexSpatialScaled {
        decimal_scale,
        binary_scale,
        ..
    } = packing
    {
        assert_eq!(
            (dr.decimal_scale, dr.binary_scale),
            (decimal_scale, binary_scale)
        );
    }
    let decoded = unpack_message(msg).unwrap();
    assert_eq!(decoded.len(), values.len());
    let step = 2f64.powi(i32::from(dr.binary_scale)) / 10f64.powi(i32::from(dr.decimal_scale));
    for (i, (&v, &y)) in values.iter().zip(&decoded).enumerate() {
        if !v.is_finite() || mask.is_some_and(|m| !m[i]) {
            assert!(y.is_nan(), "expected missing at {i} in {packing:?}");
        } else if matches!(packing, Ieee32) {
            assert_eq!((y as f32).to_bits(), v.to_bits());
        } else {
            // Allow only the rounding of the inverse scale in the decoder.
            let tol = step * 0.5 + 4.0 * f64::EPSILON * f64::from(v).abs();
            assert!(
                (y - f64::from(v)).abs() <= tol,
                "{packing:?} [{i}] {v} -> {y}, step {step}"
            );
            if v == 0.0 {
                assert_eq!(y, 0.0);
            }
        }
    }
    decoded
}

#[test]
fn binary_widths_and_partial_groups() {
    // Non-byte-aligned tail, with extrema in different SIMD lanes and a
    // last value outside all preceding groups.
    let mut x: Vec<f32> = (0..521)
        .map(|i| ((i * 773) % 1019) as f32 / 7.0 - 75.25)
        .collect();
    x[7] = -101.125;
    x[520] = 147.5;
    for bits_per_value in 0..=32 {
        check(&x, Simple { bits_per_value }, None);
        for order in [1, 2] {
            check(
                &x,
                ComplexSpatial {
                    bits_per_value,
                    order,
                },
                None,
            );
        }
    }
}

#[test]
fn scaled_midpoints_round_the_unsigned_code_up() {
    // Include values whose product with 10 rounds to a half in binary32,
    // and the immediate binary32 neighbours of an exact negative tie.
    let half = (-0.5f32).to_bits();
    let x = [
        -12.0,
        -2.5,
        -1.25,
        -0.35,
        -0.15,
        f32::from_bits(half + 1),
        -0.5,
        f32::from_bits(half - 1),
        0.0,
        0.05,
        0.35,
        0.5,
        3.5,
        98.625,
        104.875,
    ];
    for order in [1, 2] {
        for (decimal_scale, binary_scale) in
            [(0, 0), (0, -4), (1, 0), (2, 4), (3, -2), (-1, 1), (-2, -4)]
        {
            let y = check(
                &x,
                ComplexSpatialScaled {
                    decimal_scale,
                    binary_scale,
                    order,
                },
                None,
            );
            if (decimal_scale, binary_scale) == (0, 0) {
                assert_eq!(y[1], -2.0);
                assert_eq!(&y[5..8], &[-1.0, 0.0, 0.0]);
            }
        }
    }
}

#[test]
fn bitmap_padding_nonfinite_and_constant_planes() {
    let x = [
        0.0,
        -0.0,
        f32::NAN,
        2.5,
        f32::INFINITY,
        -5.125,
        1.0,
        f32::NEG_INFINITY,
        3.0,
    ];
    for method in [
        Simple { bits_per_value: 11 },
        ComplexSpatial {
            bits_per_value: 20,
            order: 2,
        },
        ComplexSpatialScaled {
            decimal_scale: 2,
            binary_scale: -1,
            order: 1,
        },
        Ieee32,
    ] {
        check(&x, method.clone(), None);
        check(
            &x,
            method.clone(),
            Some(&[true, false, false, true, false, true, true, false, true]),
        );
        check(&[f32::NAN; 9], method.clone(), None);
        check(&[273.125; 17], method, None);
    }
    check(&[f32::from_bits(1), f32::MIN, f32::MAX, -0.0], Ieee32, None);
}

#[test]
fn invalid_bitmaps_are_rejected() {
    let native = MessageBuilder::from_f32(0, &[1.0, f32::NAN, 3.0]).grid(row(3));
    assert!(native
        .clone()
        .bitmap(vec![false; 2])
        .to_bytes()
        .unwrap_err()
        .contains("length"));
    assert!(native
        .bitmap(vec![true; 3])
        .to_bytes()
        .unwrap_err()
        .contains("index 1"));
}

#[test]
fn second_differences_can_exceed_a_word() {
    // Adjacent differences alternate sign. Subtracting the minimum second
    // difference leaves some residuals requiring 34 bits.
    let x: Vec<f32> = (0..67)
        .map(|i| if i % 2 == 0 { 0.0 } else { 4_000_000_000.0 })
        .collect();
    let y = check(
        &x,
        ComplexSpatial {
            bits_per_value: 32,
            order: 2,
        },
        None,
    );
    assert!(y.iter().zip(&x).all(|(&a, &b)| a == f64::from(b)));
}
