//! The radar rows WRF's fast spectral bin microphysics writes with `sbm_diagnostics = 1`: `Total_zh`, `Drops_zdr` and
//! the other pairs of nine particle classes and six quantities (WRF v4.8.1 Registry/registry.polrad).
//!
//! Where a class scatters nothing WRF writes a fixed value (-35 dBZ, -10 dB of ZDR, a correlation of 0). It is a mark,
//! not a measurement: averaged with a neighbouring cell it became a false low correlation around every echo, and
//! drawn it flooded the map with the colour bar's first colour. Every reader of these rows takes it as no value.

use rustwx_render::RadarTable;

const CLASSES: [(&str, &str); 9] = [
    ("Drops", "drops"),
    ("Hail", "hail"),
    ("Freezing_D", "freezing drops"),
    ("Graupel", "graupel"),
    ("Plates", "plates"),
    ("Dendrites", "dendrites"),
    ("Snow", "snow"),
    ("Columns", "columns"),
    ("Total", "all particles"),
];

/// One row: what it holds and how it is drawn.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Row {
    pub particles: &'static str,
    pub quantity: &'static str,
    pub units: &'static str,
    /// The value WRF writes where the class scatters nothing.
    pub nothing: f32,
    /// The colour table of the moment; `None` for the depolarization ratio, which has none.
    pub table: Option<RadarTable>,
}

impl Row {
    /// Whether `value` is a measurement.
    pub fn holds(&self, value: f64) -> bool {
        value.is_finite() && value != f64::from(self.nothing)
    }
}

/// The row a history variable name spells, or `None` for any other name.
pub fn row(name: &str) -> Option<Row> {
    let (class, quantity) = name.rsplit_once('_')?;
    let particles = CLASSES.iter().find(|(spelled, _)| *spelled == class)?.1;
    let (quantity, units, nothing, table) = match quantity {
        "zh" => ("Reflectivity", "dBZ", -35.0, Some(RadarTable::Reflectivity)),
        "zv" => ("Vertically Polarized Reflectivity", "dBZ", -10.0, Some(RadarTable::Reflectivity)),
        "zdr" => ("Differential Reflectivity", "dB", -10.0, Some(RadarTable::DifferentialReflectivity)),
        "ldr" => ("Linear Depolarization Ratio", "dB", -100.0, None),
        "kdp" => ("Specific Differential Phase", "deg/km", 0.0, Some(RadarTable::SpecificDifferentialPhase)),
        "crs" => ("Correlation Coefficient", "", 0.0, Some(RadarTable::CorrelationCoefficient)),
        _ => return None,
    };
    Some(Row { particles, quantity, units, nothing, table })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_registry_name_is_a_row_and_no_other_name_is() {
        for (class, particles) in CLASSES {
            for quantity in ["zh", "zv", "zdr", "ldr", "kdp", "crs"] {
                assert_eq!(row(&format!("{class}_{quantity}")).unwrap().particles, particles);
            }
        }
        for other in ["REFL_10CM", "total_zh", "Total_zh2", "Total", "Total_", "Rain_zh", "TR17_1"] {
            assert_eq!(row(other), None, "{other}");
        }
    }

    #[test]
    fn the_empty_value_is_no_measurement_and_a_weak_one_is() {
        let zdr = row("Total_zdr").unwrap();
        assert!(!zdr.holds(-10.0) && !zdr.holds(f64::NAN));
        assert!(zdr.holds(0.0) && zdr.holds(-9.9));
        assert!(!row("Drops_zh").unwrap().holds(-35.0) && row("Drops_zh").unwrap().holds(-34.9));
        assert!(!row("Snow_crs").unwrap().holds(0.0));
    }
}
