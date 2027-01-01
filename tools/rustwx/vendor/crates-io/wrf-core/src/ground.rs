//! The pressure at the ground, for a sea-level pressure, a parcel and the bottom of a column's profile: which grids take it
//! from their lowest level, and how. This one file is wrf-core's (every map's CAPE, `WrfFile::ground_pressure`) and
//! rw-mpas's (`rw_mpas::mslp`, for sea-level pressure, soundings, column stores and GRIB2 files).

/// Dry-air gas constant, J/(kg K), as the NCEP post uses it.
pub const RD: f64 = 287.04;
/// Gravity, m/s^2.
pub const G: f64 = 9.80665;
/// The standard-atmosphere lapse rate, K/m.
pub const LAPSE: f64 = 0.0065;
/// How high above the ground (m) the lowest level may lie for its pressure to stand for the ground's. The lowest level of
/// a whole model column lies far under this; a file that keeps only some levels can begin kilometres up.
pub const LOWEST_LEVEL_MAX_ABOVE_GROUND_M: f64 = 500.0;

/// Grid spacing (m) from which on a sea-level pressure starts from the file's PSFC, the weight of the air column. A finer
/// grid starts from its lowest level's pressure ([`ground_pressure_pa`]).
///
/// THE BREAKAGE THIS PREVENTS, on fine grids: inside a storm the weight of the column is not the pressure at the ground.
/// Storms of one day on 111 m, 167 m, 333 m and 1 km grids: up to 18 hPa off, and in every frame 30 to 250 closed isobars
/// that the pressure at the ground does not have. At 1 km that is 9 to 21 for every 10,000 km2 of map, at 3 km under 1.
/// On coarse grids PSFC is the nearer one. Two days at 3 km against airport reports, station pressure: 0.80 and 0.87 hPa
/// rms from PSFC, 1.01 and 1.02 from the lowest level, which lies 0.2 to 0.5 hPa lower on average.
/// No run between 1 km and 3 km was measured; 2 km is a choice inside that gap.
pub const COLUMN_WEIGHT_FROM_GRID_M: f64 = 2_000.0;

/// Whether the sea-level pressure and the parcels of a grid of `grid_m` metres start from its lowest level's pressure (else
/// from PSFC): the one rule for maps, tiles, stores, point columns and GRIB2 files; gpuwm/ensemble/severe.py says the same
/// for the ensemble and the live frame. A spacing that is not known, or is in degrees, is no fine grid.
pub fn starts_from_lowest_level(grid_m: f64) -> bool {
    (1.0..COLUMN_WEIGHT_FROM_GRID_M).contains(&grid_m)
}

/// Pressure at the ground, Pa, from the lowest model level: that level's pressure carried down to the ground with its own
/// temperature (K) and water-vapour mixing ratio (kg/kg), 6.5 K/km warmer on the way as the sea-level reduction has it.
/// The sea-level pressure and the parcels of a fine grid start from it ([`starts_from_lowest_level`]).
///
/// `above_ground_m` is half the lowest layer's geopotential thickness over [`G`], not a height above sea level less a
/// terrain height: WRF makes its geopotential with 9.81, and at 3,000 m that difference alone is a metre, 0.1 hPa.
///
/// `None` where the level cannot stand for the ground: no usable pressure or temperature, a level under the ground, or one
/// more than [`LOWEST_LEVEL_MAX_ABOVE_GROUND_M`] above it. The caller then starts from the file's surface pressure.
pub fn ground_pressure_pa(p_lowest_pa: f64, t_lowest_k: f64, qv_lowest: f64, above_ground_m: f64) -> Option<f64> {
    let usable = p_lowest_pa.is_finite()
        && p_lowest_pa > 10_000.0
        && t_lowest_k.is_finite()
        && t_lowest_k > 100.0
        && (0.0..=LOWEST_LEVEL_MAX_ABOVE_GROUND_M).contains(&above_ground_m);
    usable.then(|| {
        let tv = t_lowest_k * (1.0 + 0.608 * qv_lowest.max(0.0));
        p_lowest_pa * (G * above_ground_m / (RD * (tv + 0.5 * LAPSE * above_ground_m))).exp()
    })
}
