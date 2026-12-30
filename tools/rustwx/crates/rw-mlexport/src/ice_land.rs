//! LANDMASK of a WRF or gpuwm file as the ground under its sea and lake ice.
//!
//! real.exe writes a cell that starts under ice as land of the ice category (LANDMASK 1, LU_INDEX ISICE), and wrf.exe keeps
//! both. THE BREAKAGE THIS PREVENTS: a program that wants the land took the frozen sea for land: fire indices, soil and a
//! station's match on it. A glacier has the same category and stays land. The rule is that of
//! `gpuwm.ingest.ice_snow.ground_under_ice`. Programs that do not link this crate take the file by its path.

/// Takes the ice on water out of `land`. `read` gives a plane of the file, or None for one that is not there; without
/// LU_INDEX, `ice_category` (ISICE) or a plane that tells ice from ground the mask stays the file's own.
pub fn without_ice<T: From<u8>>(land: &mut [T], ice_category: Option<f64>, read: impl Fn(&str) -> Option<Vec<f64>>) {
    let cells = land.len();
    let plane = |name: &str| read(name).filter(|v| v.len() == cells);
    let (Some(ice_category), Some(category)) = (ice_category, plane("LU_INDEX")) else {
        return;
    };
    let ice = plane("SEAICE").or_else(|| plane("XICE"));
    // The deep temperature real.exe gives ice on water and nothing else: all that marks water it froze for its
    // temperature alone.
    let deep = plane("TMN").map(|v| v.iter().map(|v| f64::from(*v as f32 == 271.4)).collect());
    let tests = [(ice, 0.0), (plane("XLAND"), 1.5), (plane("LAKEMASK"), 0.5), (deep, 0.5)];
    for (cell, land) in land.iter_mut().enumerate() {
        let above = |(values, limit): &(Option<Vec<f64>>, f64)| values.as_ref().is_some_and(|v| v[cell] > *limit);
        if category[cell] == ice_category && tests.iter().any(above) {
            *land = T::from(0);
        }
    }
}

#[cfg(test)]
mod tests {
    /// land, glacier, sea, frozen sea, sea that has thawed, frozen lake, sea frozen for its temperature alone
    const FILE: [(&str, [f64; 7]); 5] = [
        ("LU_INDEX", [7., 15., 17., 15., 15., 15., 15.]),
        ("SEAICE", [0., 0., 0., 0.6, 0., 1., 0.]),
        ("XLAND", [1., 1., 2., 1., 2., 1., 1.]),
        ("LAKEMASK", [0., 0., 0., 0., 0., 1., 0.]),
        ("TMN", [284., 262., 0., 271.4, 271.4, 271.4, 271.4]),
    ];
    const WRITTEN: [f64; 7] = [1., 1., 0., 1., 1., 1., 1.];

    fn ground(ice_category: Option<f64>, without: &[&str]) -> Vec<f64> {
        let mut land = WRITTEN.to_vec();
        super::without_ice(&mut land, ice_category, |name| {
            FILE.iter().find(|(has, _)| *has == name && !without.contains(&name)).map(|(_, v)| v.to_vec())
        });
        land
    }

    #[test]
    fn ice_is_water_and_a_glacier_is_land() {
        assert_eq!(ground(Some(15.), &[]), [1., 1., 0., 0., 0., 0., 0.]);
        // Nothing to tell ice by, no categories, no name for the ice category: the file's words.
        assert_eq!(ground(Some(15.), &["SEAICE", "XLAND", "LAKEMASK", "TMN"]), WRITTEN);
        assert_eq!(ground(Some(15.), &["LU_INDEX"]), WRITTEN);
        assert_eq!(ground(None, &[]), WRITTEN);
    }
}
