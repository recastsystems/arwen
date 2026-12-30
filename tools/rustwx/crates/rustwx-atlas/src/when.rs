//! The second line of a finished map ("Init 21 May 18Z | F003 | Valid Tue 21 May 2024 21Z | WRF | Δx 3 km") read back into
//! times, and written in the words and on the clock of the people under the map.
use rustwx_render::relief::clock;

const MONTHS: [&str; 12] = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
fn day(y: i64, m: i64, d: i64) -> i64 {
    let (y, m) = if m <= 2 { (y - 1, m + 9) } else { (y, m - 3) };
    y * 365 + y.div_euclid(4) - y.div_euclid(100) + y.div_euclid(400) + (153 * m + 2) / 5 + d - 1 - 719_468
}
/// "18Z", "18:03Z" or "18:03:30Z" in seconds of the day.
fn hour(s: &str) -> Option<i64> {
    let mut n = s.strip_suffix('Z')?.split(':').map(|p| p.parse::<i64>().ok());
    let (h, m, s) = (n.next()??, n.next().unwrap_or(Some(0))?, n.next().unwrap_or(Some(0))?);
    (h < 24 && m < 60 && s < 61).then_some(h * 3600 + m * 60 + s)
}
fn month(s: &str) -> Option<i64> { MONTHS.iter().position(|m| *m == s).map(|k| k as i64 + 1) }
/// A day, month and second of the day without a year: the last such time that is not after `v`.
fn before((d, m, h): (i64, i64, i64), v: i64) -> Option<i64> {
    let y = 1970 + v.div_euclid(31_556_952) + 1;
    (y - 3..=y).rev().map(|y| day(y, m, d) * 86400 + h).find(|t| *t <= v)
}
/// "Tuesday, May 21, 2024, 1 PM CDT" as "1 PM CDT Tue May 21".
fn spoken(t: i64, zone: &str) -> Option<String> {
    let t = clock(t, zone).0;
    let p: Vec<&str> = t.split(", ").collect();
    let [week, date, _, hour] = p[..] else { return None };
    let short = |s: &str| s.chars().take(3).collect::<String>();
    let date = date.split_once(' ').map_or(date.to_owned(), |(m, d)| format!("{} {d}", short(m)));
    Some(format!("{hour} {} {date}", short(week)))
}

#[derive(Default, Debug)]
pub struct Read {
    pub valid: Option<i64>,
    pub start: Option<i64>,
    /// A valid time in words nobody could read back, large and small.
    pub spoken: Option<(String, String)>,
    /// The hours of the run a total or a highest value spans.
    pub span: Option<(i64, i64)>,
    pub rest: Vec<String>,
}
impl Read {
    pub fn of(lines: &[&str]) -> Self {
        let mut r = Self::default();
        let mut init = None;
        for p in lines.iter().flat_map(|l| l.split(" | ")).map(str::trim).filter(|p| !p.is_empty()) {
            let w: Vec<&str> = p.split_whitespace().collect();
            if let ["Valid", _, d, m, y, h] = w[..] {
                if let (Ok(d), Some(m), Ok(y), Some(h)) = (d.parse(), month(m), y.parse(), hour(h)) { r.valid = Some(day(y, m, d) * 86400 + h); continue }
            }
            if let Some(v) = p.strip_prefix("Valid ") { r.spoken = Some(v.rsplit_once(' ').map_or((v.to_owned(), String::new()), |(a, b)| (b.to_owned(), a.to_owned()))); continue }
            if let ["Init", d, m, h, ..] = w[..] {
                if let (Ok(d), Some(m), Some(h)) = (d.parse::<i64>(), month(m), hour(h)) { init = Some((d, m, h)); if w.len() > 4 { r.rest.push(w[4..].join(" ").trim_matches(['(', ')']).to_owned()) } continue }
            }
            if let Some(f) = p.strip_prefix('F').filter(|f| f.starts_with(|c: char| c.is_ascii_digit())) {
                if let Some((a, b)) = f.split_once("-F") { if let (Ok(a), Ok(b)) = (a.parse(), b.parse()) { r.span = Some((a, b)) } }
                continue;
            }
            // Where the files came from, and marks of the drawing, tell a reader of the map nothing.
            if p.starts_with("source: ") || p.starts_with("render grid") || p == "hex" || p == "nest at frame position" { continue }
            if let Some(g) = p.strip_prefix("Δx ") { let g = format!("{g} grid"); if let Some(l) = r.rest.last_mut() { *l = format!("{l}, {g}") } else { r.rest.push(g) } continue }
            r.rest.push(p.to_owned());
        }
        if let (Some(t), Some(v)) = (init, r.valid) { r.start = before(t, v) }
        r
    }
    /// "Snowfall since Tue 21 May 18Z (in)" with that time on the local clock, or as the start of the run.
    pub fn title(&self, title: &str, zone: &str) -> String {
        let read = || {
            let (a, tail) = title.split_once(" since ")?;
            let (t, unit) = tail.split_once(" (").map_or((tail, String::new()), |(t, u)| (t, format!(" ({u}")));
            let w: Vec<&str> = t.split_whitespace().collect();
            let [_, d, m, h] = w[..] else { return None };
            let t = before((d.parse().ok()?, month(m)?, hour(h)?), self.valid?)?;
            Some(if self.start == Some(t) { format!("{a} Since the Start{unit}") } else { format!("{a} Since {}{unit}", spoken(t, zone)?) })
        };
        read().unwrap_or_else(|| title.to_owned())
    }
    /// The model, when its run began and how far in this is.
    pub fn words(&self, zone: &str) -> Vec<String> {
        let mut out = self.rest.clone();
        let Some((s, v)) = self.start.zip(self.valid) else { return out };
        if let Some(t) = spoken(s, zone) { out.push(format!("Run started {t}")) }
        let n = |v: i64, one: &str| format!("{v} {one}{}", if v == 1 { "" } else { "s" });
        let m = (v - s) / 60;
        out.push(match (self.span, m) {
            (Some((a, b)), _) if b > a => format!("Hours {a} to {b} of the run"),
            (_, 0) => "Start of the run".into(),
            (_, m) if m < 60 => format!("{} in", n(m, "minute")),
            (_, m) if m % 60 == 0 => format!("{} in", n(m / 60, "hour")),
            (_, m) => format!("{} {} in", n(m / 60, "hour"), n(m % 60, "minute")),
        });
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_line_of_codes_becomes_a_clock_and_plain_words() {
        let r = Read::of(&["Init 21 May 18Z | F000:03 | Valid Tue 21 May 2024 18:03Z | WRF | Δx 300 m", "source: local import"]);
        assert_eq!(r.valid, Some(1_716_314_580));
        assert_eq!(r.words("America/Chicago"), ["WRF, 300 m grid", "Run started 1 PM CDT Tue May 21", "3 minutes in"]);
        assert_eq!(r.title("Snowfall since Tue 21 May 18Z (in)", "America/Chicago"), "Snowfall Since the Start (in)");
        assert_eq!(r.title("Snowfall since Tue 21 May 15Z", "America/Chicago"), "Snowfall Since 10 AM CDT Tue May 21");
        assert_eq!(r.title("Rain since Then", ""), "Rain since Then");
        let r = Read::of(&["Init 31 Dec 18Z (GFS 31 Dec 12Z f006) | F025-F048 | Valid Thu 2 Jan 2025 18Z | HRRR"]);
        assert_eq!(r.words(""), ["GFS 31 Dec 12Z f006", "HRRR", "Run started 18:00 UTC Tue Dec 31", "Hours 25 to 48 of the run"]);
        assert_eq!(Read::of(&["Valid sometime"]).spoken, Some(("sometime".into(), String::new())));
    }
}
