//! Colours by value: even to the eye between the stops of a scale.
pub type Rgb = [f32; 3];
pub fn hex(s: &str) -> Rgb {
    let v = u32::from_str_radix(s.trim_start_matches('#'), 16).unwrap_or(0x80_80_80);
    [(v >> 16 & 255) as f32 / 255.0, (v >> 8 & 255) as f32 / 255.0, (v & 255) as f32 / 255.0]
}
fn lin(c: f32) -> f32 {
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}
fn unlin(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.0031308 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 }
}
/// Oklab (Ottosson 2020): mixing here keeps the steps between two colours even to the eye.
fn oklab(c: Rgb) -> Rgb {
    let [r, g, b] = c.map(lin);
    let l = (0.41222147 * r + 0.53633254 * g + 0.051445995 * b).cbrt();
    let m = (0.2119035 * r + 0.6806995 * g + 0.10739696 * b).cbrt();
    let s = (0.08830246 * r + 0.28171884 * g + 0.6299787 * b).cbrt();
    [
        0.21045426 * l + 0.7936178 * m - 0.004072047 * s,
        1.9779985 * l - 2.4285922 * m + 0.4505937 * s,
        0.025904037 * l + 0.78277177 * m - 0.80867577 * s,
    ]
}
fn unoklab(c: Rgb) -> Rgb {
    let l = (c[0] + 0.39633778 * c[1] + 0.21580376 * c[2]).powi(3);
    let m = (c[0] - 0.105561346 * c[1] - 0.06385417 * c[2]).powi(3);
    let s = (c[0] - 0.08948418 * c[1] - 1.2914855 * c[2]).powi(3);
    [
        unlin(4.0767417 * l - 3.3077116 * m + 0.23096994 * s),
        unlin(-1.268438 * l + 2.6097574 * m - 0.34131938 * s),
        unlin(-0.0041960863 * l - 0.7034186 * m + 1.7076147 * s),
    ]
}

/// A colour for every value: smooth between the stops, evenly spaced stop by stop on the bar unless the row counts
/// by equal ticks.
pub struct Ramp {
    values: Vec<f32>,
    /// Where each stop stands, 0 to 1.
    pos: Vec<f32>,
    table: Vec<Rgb>,
}
const N: usize = 4096;
impl Ramp {
    pub fn new(stops: &[(f32, Rgb)], even: bool) -> Self {
        let n = stops.len();
        let values: Vec<f32> = stops.iter().map(|s| s.0).collect();
        // A pair of stops close together is an edge between two classes and takes little room on the bar.
        let mut pos = vec![0f32; n];
        for k in 1..n {
            let step = values[k] - values[k - 1];
            let around = (values[(k + 1).min(n - 1)] - values[k.saturating_sub(2)]).max(1e-6);
            let w = if even { step } else if n > 3 && step < 0.12 * around { 0.02 } else { 1.0 };
            pos[k] = pos[k - 1] + w;
        }
        let full = pos[n - 1];
        pos.iter_mut().for_each(|p| *p /= full);
        let lab: Vec<Rgb> = stops.iter().map(|s| oklab(s.1)).collect();
        let table = (0..N)
            .map(|k| {
                let t = k as f32 / (N - 1) as f32;
                let i = pos.partition_point(|p| *p <= t).clamp(1, n - 1);
                let u = (t - pos[i - 1]) / (pos[i] - pos[i - 1]);
                unoklab([0, 1, 2].map(|c| lab[i - 1][c] * (1.0 - u) + lab[i][c] * u))
            })
            .collect();
        Self { values, pos, table }
    }
    pub fn place(&self, v: f32) -> f32 {
        let n = self.values.len();
        if v <= self.values[0] {
            return 0.0;
        }
        if v >= self.values[n - 1] {
            return 1.0;
        }
        let i = self.values.partition_point(|x| *x <= v).clamp(1, n - 1);
        let u = (v - self.values[i - 1]) / (self.values[i] - self.values[i - 1]);
        self.pos[i - 1] * (1.0 - u) + self.pos[i] * u
    }
    pub fn at(&self, place: f32) -> Rgb {
        let x = place.clamp(0.0, 1.0) * (N - 1) as f32;
        let i = (x as usize).min(N - 2);
        let u = x - i as f32;
        [0, 1, 2].map(|c| self.table[i][c] * (1.0 - u) + self.table[i + 1][c] * u)
    }
    pub fn color(&self, v: f32) -> Rgb {
        self.at(self.place(v))
    }
    pub fn ends(&self) -> (f32, f32) {
        (self.values[0], self.values[self.values.len() - 1])
    }
}
