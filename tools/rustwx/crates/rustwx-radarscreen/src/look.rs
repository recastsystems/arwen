//! What each quantity looks like, and the two grounds.
use crate::canvas::Rgb;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Field { Echo, Velocity, DropShape, Alike, RainRate, Hail }

type Stops = &'static [(f32, Rgb, Rgb)];
/// National Weather Service reflectivity colours, each step shaded towards the next so that cores keep their form. The
/// top of the scale is magenta and violet, never white: a white core reads as a hole.
const ECHO: Stops = &[
    (10., [70, 170, 205], [40, 130, 210]), (15., [30, 110, 215], [16, 62, 200]), (20., [20, 222, 24], [8, 190, 12]), (25., [6, 180, 8], [2, 148, 4]), (30., [1, 138, 2], [0, 98, 0]),
    (35., [255, 246, 10], [244, 214, 0]), (40., [234, 194, 0], [222, 160, 0]), (45., [255, 150, 0], [255, 112, 0]), (50., [255, 22, 10], [226, 0, 0]), (55., [208, 0, 0], [178, 0, 0]),
    (60., [160, 0, 10], [128, 0, 26]), (65., [255, 20, 255], [214, 0, 226]), (70., [176, 88, 224], [128, 60, 190]), (75., [226, 206, 255], [240, 230, 255]),
];
/// Wind along the beam, miles per hour. Cool = towards the radar, warm = away; brighter = faster; a grey seam at zero.
const VELOCITY: Stops = &[
    (-140., [235, 220, 255], [214, 170, 255]), (-120., [206, 150, 255], [140, 70, 235]), (-100., [90, 70, 235], [40, 110, 255]), (-80., [30, 130, 255], [20, 190, 255]), (-60., [40, 215, 245], [70, 250, 220]),
    (-45., [60, 250, 150], [30, 226, 80]), (-30., [20, 206, 58], [10, 168, 40]), (-20., [8, 150, 36], [6, 118, 30]), (-10., [10, 100, 34], [34, 84, 48]), (-3., [84, 96, 90], [120, 122, 120]),
    (0., [122, 120, 120], [98, 82, 82]), (3., [92, 34, 34], [112, 14, 18]), (10., [134, 10, 16], [170, 6, 14]), (20., [196, 8, 14], [232, 18, 14]), (30., [250, 40, 18], [255, 76, 14]), (45., [255, 100, 12], [255, 156, 12]),
    (60., [255, 176, 20], [255, 224, 40]), (80., [255, 236, 70], [255, 250, 160]), (100., [255, 190, 215], [255, 120, 200]), (120., [250, 90, 190], [190, 20, 140]), (140., [170, 0, 120], [130, 0, 90]),
];
const HAIL: Stops = &[
    (0.25, [120, 190, 235], [70, 150, 225]), (0.5, [50, 125, 215], [30, 90, 190]), (0.75, [40, 190, 110], [20, 150, 70]), (1., [255, 235, 60], [250, 200, 20]), (1.5, [255, 165, 20], [250, 120, 10]), (1.75, [250, 90, 20], [235, 40, 20]),
    (2., [220, 20, 30], [180, 0, 20]), (2.75, [235, 40, 200], [190, 10, 170]), (4., [150, 60, 210], [110, 30, 170]),
];
const DROP: Stops = &[
    (-2., [70, 74, 86], [96, 100, 112]), (-0.5, [110, 114, 126], [150, 154, 164]), (0.25, [60, 90, 190], [50, 140, 225]), (1., [40, 190, 220], [30, 205, 130]), (2., [50, 215, 70], [180, 230, 40]), (3., [250, 230, 40], [255, 170, 20]), (4., [255, 130, 20], [240, 50, 20]), (5., [215, 20, 40], [160, 0, 60]), (6., [235, 60, 200], [180, 20, 170]),
];
/// Calm where all targets are alike (plain rain or snow), loud where they are mixed: hail, melting, debris.
const ALIKE: Stops = &[
    (0.45, [196, 150, 235], [206, 120, 230]), (0.7, [240, 40, 190], [225, 20, 60]), (0.8, [230, 40, 30], [250, 110, 20]), (0.88, [255, 150, 20], [255, 214, 40]), (0.93, [236, 232, 60], [120, 200, 90]), (0.96, [70, 170, 120], [52, 120, 130]), (0.98, [48, 96, 128], [44, 74, 112]), (1.0, [44, 74, 112], [44, 74, 112]),
];
const RATE: Stops = &[
    (0.25, [40, 90, 70], [40, 130, 80]), (0.5, [40, 160, 70], [80, 210, 60]), (1., [200, 225, 40], [255, 220, 30]), (2., [255, 170, 20], [255, 110, 20]), (3., [240, 50, 30], [200, 10, 40]), (5., [225, 30, 170], [170, 10, 160]), (7., [140, 60, 210], [110, 40, 190]),
];

fn blend(t: Stops, v: f32) -> Rgb {
    let k = t.partition_point(|s| s.0 <= v).max(1) - 1;
    let (a, c0, c1) = t[k];
    let b = t.get(k + 1).map_or(a + 1.0, |s| s.0);
    let f = ((v - a) / (b - a)).clamp(0.0, 1.0);
    std::array::from_fn(|i| (f32::from(c0[i]) + (f32::from(c1[i]) - f32::from(c0[i])) * f).round() as u8)
}
impl Field {
    pub fn parse(s: &str) -> Result<Self, String> {
        Ok(match s {
            "echo" | "z" | "refc" | "refl1km" | "prefl" | "zmax" | "z1km" => Self::Echo,
            "velocity" | "storm-wind" | "v" | "vr" => Self::Velocity,
            "drop-shape" | "zdr" => Self::DropShape,
            "alike" | "cc" => Self::Alike,
            "rain-water" | "kdp" => Self::RainRate,
            "hail" | "mesh_mm" => Self::Hail,
            _ => return Err(format!("the radar-screen style draws echo, velocity, storm-wind, drop-shape, alike, rain-water and hail, not {s:?}")),
        })
    }
    fn stops(self) -> Stops { match self { Self::Echo => ECHO, Self::Velocity => VELOCITY, Self::DropShape => DROP, Self::Alike => ALIKE, Self::RainRate => RATE, Self::Hail => HAIL } }
    /// The colour, or nothing where the ground shows.
    pub fn color(self, v: f32) -> Option<Rgb> {
        let t = self.stops();
        if !v.is_finite() || (v < t[0].0 && matches!(self, Self::Echo | Self::Hail | Self::RainRate)) { return None; }
        Some(blend(t, v.max(t[0].0)))
    }
    /// From the file's unit (dBZ, m/s, dB, ratio, degrees a kilometre, mm) to the one shown.
    pub fn shown(self) -> f32 { match self { Self::Velocity => 2.236_936, Self::Hail => 1.0 / 25.4, _ => 1.0 } }
    pub fn title(self) -> &'static str {
        match self { Self::Echo => "Radar echo", Self::Velocity => "Wind toward and away from the radar", Self::DropShape => "Shape of the drops", Self::Alike => "How alike the targets are", Self::RainRate => "Rain water along the beam", Self::Hail => "Largest hail in the storm" }
    }
    pub fn unit(self) -> &'static str {
        match self { Self::Echo => "dBZ", Self::Velocity => "mph", Self::DropShape => "dB", Self::Alike => "1 = all alike", Self::RainRate => "degrees per km", Self::Hail => "inches" }
    }
    /// Bar range, ticks, and words set under the bar at values.
    pub fn bar(self) -> (f32, f32, &'static [f32], &'static [(f32, &'static str)]) {
        match self {
            Self::Echo => (10., 75., &[10., 20., 30., 40., 50., 60., 70.], &[(17., "light rain"), (35., "moderate"), (48., "heavy"), (65., "very heavy, hail possible")]),
            Self::Velocity => (-120., 120., &[-120., -90., -60., -30., 0., 30., 60., 90., 120.], &[(-60., "toward the radar"), (60., "away from the radar")]),
            Self::DropShape => (-2., 7., &[-2., 0., 1., 2., 3., 4., 5., 6.], &[(-0.6, "round: hail"), (3.4, "flat: big raindrops")]),
            Self::Alike => (0.45, 1.0, &[0.5, 0.6, 0.7, 0.8, 0.9, 1.0], &[(0.6, "debris, clutter"), (0.86, "hail and rain mixed"), (0.97, "rain or snow")]),
            Self::RainRate => (0.25, 7., &[0.5, 1., 2., 3., 4., 5., 6., 7.], &[(1.6, "rain"), (5.5, "torrential rain")]),
            Self::Hail => (0.25, 4., &[0.25, 0.5, 1., 1.5, 2., 2.5, 3., 3.5, 4.], &[(1., "quarter"), (1.75, "golf ball"), (2.75, "baseball")]),
        }
    }
}

/// A ground: every colour that is not data.
pub struct Ground {
    pub page: Rgb, pub water: Rgb, pub land: Rgb, pub shore: Rgb, pub county: Rgb, pub state: Rgb, pub road: [Rgb; 3], pub casing: Rgb,
    pub town: Rgb, pub small: Rgb, pub county_name: Rgb, pub halo: Rgb, pub ring: Rgb, pub title: Rgb, pub quiet: Rgb, pub accent: Rgb, pub track: Rgb, pub edge: Rgb, pub veil: Rgb,
}
pub const DARK: Ground = Ground {
    page: [10, 12, 16], water: [13, 27, 42], land: [27, 30, 35], shore: [96, 128, 152], county: [84, 92, 102], state: [190, 198, 208], road: [[186, 142, 92], [142, 118, 92], [100, 92, 84]], casing: [8, 9, 12],
    town: [246, 248, 250], small: [232, 236, 240], county_name: [168, 178, 190], halo: [6, 8, 11], ring: [150, 172, 190], title: [244, 247, 250], quiet: [160, 170, 182], accent: [255, 206, 84], track: [255, 255, 255], edge: [58, 66, 76], veil: [52, 56, 62],
};
pub const LIGHT: Ground = Ground {
    page: [255, 255, 255], water: [202, 221, 234], land: [246, 245, 241], shore: [104, 132, 152], county: [176, 176, 172], state: [70, 74, 80], road: [[190, 120, 60], [196, 158, 116], [206, 194, 178]], casing: [255, 255, 255],
    town: [18, 22, 28], small: [30, 34, 40], county_name: [96, 102, 110], halo: [255, 255, 255], ring: [92, 112, 130], title: [18, 22, 28], quiet: [92, 100, 110], accent: [186, 74, 0], track: [10, 12, 16], edge: [196, 200, 206], veil: [176, 180, 184],
};
