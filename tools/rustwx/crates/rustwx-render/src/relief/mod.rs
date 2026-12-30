//! What the maps of the new look stand on: the ground pack (`pack`), shapes and strokes (`ink`), letters (`letters`),
//! colours between stops (`look`), and the clock people read. The present maps use none of it.
pub mod ink;
pub mod letters;
pub mod look;
pub mod pack;

fn civil(t: i64) -> (i64, usize, i64, i64, i64, usize) {
    let (d, s) = (t.div_euclid(86400), t.rem_euclid(86400));
    let z = d + 719468;
    let era = z.div_euclid(146097);
    let doe = z.rem_euclid(146097);
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (yoe + era * 400 + i64::from(m <= 2), m as usize, doy - (153 * mp + 2) / 5 + 1, s / 3600, s % 3600 / 60, (d + 4).rem_euclid(7) as usize)
}
const MONTH: [&str; 12] = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];
const DAY: [&str; 7] = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"];
/// The valid time as the people under the middle of the map read their clocks, and the same moment in UTC.
pub fn clock(t: i64, zone: &str) -> (String, String) {
    let (y, m, d, h, min, wd) = civil(t);
    let utc = format!("{h:02}:{min:02} UTC {} {d}, {y}", MONTH[m - 1]);
    const EAST: [&str; 13] = ["America/New_York", "America/Detroit", "America/Indiana/Indianapolis", "America/Kentucky/Louisville", "America/Toronto", "America/Nassau", "America/Kentucky/Monticello", "America/Indiana/Vincennes", "America/Montreal", "America/Louisville", "America/Port-au-Prince", "America/Havana", "America/Iqaluit"];
    let (hours, name, summer) = match zone {
        z if EAST.contains(&z) || z.starts_with("America/Indiana/") && !matches!(z, "America/Indiana/Knox" | "America/Indiana/Tell_City") => (-5, "E", true),
        "America/Chicago" | "America/Menominee" | "America/Indiana/Knox" | "America/Indiana/Tell_City" | "America/North_Dakota/Center" | "America/North_Dakota/New_Salem" | "America/North_Dakota/Beulah" | "America/Winnipeg" | "America/Matamoros" => (-6, "C", true),
        "America/Denver" | "America/Boise" | "America/Edmonton" => (-7, "M", true),
        "America/Phoenix" => (-7, "M", false),
        "America/Regina" | "America/Mexico_City" | "America/Monterrey" | "America/Chihuahua" => (-6, "C", false),
        "America/Los_Angeles" | "America/Vancouver" | "America/Tijuana" => (-8, "P", true),
        "America/Anchorage" | "America/Juneau" | "America/Sitka" | "America/Nome" | "America/Yakutat" | "America/Metlakatla" => (-9, "AK", true),
        "Pacific/Honolulu" => (-10, "H", false),
        "America/Halifax" | "America/Moncton" | "America/Glace_Bay" => (-4, "A", true),
        "America/Puerto_Rico" | "America/St_Thomas" => (-4, "A", false),
        _ => return (format!("{}, {} {d}, {y}, {h:02}:{min:02} UTC", DAY[wd], MONTH[m - 1]), String::new()),
    };
    // Summer time: second Sunday of March to first Sunday of November, two o'clock on the old clock.
    let local = civil(t + hours * 3600);
    let sunday = |month: usize, nth: i64| {
        // The month's first day, from the weekday of the day in hand.
        let days = |y: i64, m: i64, d: i64| {
            let (y, m) = if m <= 2 { (y - 1, m + 9) } else { (y, m - 3) };
            y * 365 + y.div_euclid(4) - y.div_euclid(100) + y.div_euclid(400) + (153 * m + 2) / 5 + d - 1 - 719468
        };
        let first = days(local.0, month as i64, 1);
        let wd = (first + 4).rem_euclid(7);
        first + (7 - wd) % 7 + 7 * (nth - 1)
    };
    let is = summer && {
        let s = t + hours * 3600;
        s >= sunday(3, 2) * 86400 + 7200 && s < sunday(11, 1) * 86400 + 3600
    };
    let (y, m, d, h, min, wd) = civil(t + (hours + i64::from(is)) * 3600);
    let half = if h < 12 { "AM" } else { "PM" };
    let h = if h % 12 == 0 { 12 } else { h % 12 };
    let when = if min == 0 { format!("{h} {half}") } else { format!("{h}:{min:02} {half}") };
    (format!("{}, {} {d}, {y}, {when} {name}{}T", DAY[wd], MONTH[m - 1], if is { "D" } else { "S" }), utc)
}
pub fn number(v: f32) -> String {
    let s = if v.abs() >= 10.0 || (v - v.round()).abs() < 0.005 { format!("{v:.0}") } else if (v * 10.0 - (v * 10.0).round()).abs() < 0.02 { format!("{v:.1}") } else { format!("{v:.2}") };
    if s == "-0" { "0".into() } else { s }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn summer_and_winter_clocks() {
        assert_eq!(clock(1721091600, "America/Chicago").0, "Monday, July 15, 2024, 8 PM CDT");
        assert_eq!(clock(1736089200, "America/New_York").0, "Sunday, January 5, 2025, 10 AM EST");
        assert_eq!(clock(1741503600, "America/New_York").0, "Sunday, March 9, 2025, 3 AM EDT");
        assert_eq!(clock(1741503599, "America/New_York").0, "Sunday, March 9, 2025, 1:59 AM EST");
        assert_eq!(clock(1762063200, "America/New_York").0, "Sunday, November 2, 2025, 1 AM EST");
    }
    #[test]
    fn a_square_covers_its_area_and_two_neighbours_leave_no_seam() {
        let ring = |a: f32, b: f32| vec![(a, 2.25), (b, 2.25), (b, 6.75), (a, 6.75), (a, 2.25)];
        let one = ink::fill(&[ring(1.5, 4.25)], 10, 10);
        assert!((one.iter().sum::<f32>() - 2.75 * 4.5).abs() < 1e-3);
        let two = ink::fill(&[ring(-3.0, 4.3), ring(4.3, 14.0)], 10, 10);
        assert!((two[4 * 10 + 4] - 1.0).abs() < 1e-5 && (two[4 * 10] - 1.0).abs() < 1e-5 && two[0] == 0.0);
    }
}
