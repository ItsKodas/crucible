//! Audio: turns what reaches the microphone (sound.rs's `Heard`: strikes arriving, and the
//! levels of the continuous sounds) into sound out of the speakers.
//!
//! Each strike plays once, as the thing struck rings: a short attack click, then a few decaying
//! partials tuned to its material (a struck bar's inharmonic ones for metal, which ring on for
//! a second or two; high, short ones for glass; low, quick ones for stone), lower for a bigger
//! piece, duller when it came through a wall. The continuous sounds are noise shaped per kind
//! (grit, splash, hiss, crackle, hum). A reverb, as wet as the mic is enclosed, gives echoes;
//! a soft limiter keeps even a huge blast from clipping. The pitch and length of everything
//! follow how fast the simulation runs, so slow motion is lower and longer.

use crate::sound::{Heard, TEXTURES, Timbre};
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

/// Samples per second.
pub const RATE: usize = 44100;

/// What to play for the next stretch of real time.
#[derive(Clone, Debug, Default)]
pub struct Control {
    pub heard: Heard,
    /// Simulated seconds per real second (pitch and ring follow it).
    pub speed: f32,
    /// Master volume (0..2).
    pub volume: f32,
    /// How long this lasts (real seconds).
    pub seconds: f32,
}

/// With nothing new to play, keep the continuous sounds going this long (a slow frame
/// shouldn't cut them), then fade them out over `FADE`. Strikes ring out regardless.
const HOLD: f32 = 0.15;
const FADE: f32 = 0.1;
/// Most controls to keep waiting (more is too far behind: the oldest are dropped).
const MAX_QUEUE: usize = 6;
/// Overall loudness before the limiter, and of strikes and the continuous sounds.
const GAIN: f32 = 0.5;
/// The limiter: the most the output may reach before it is turned down (instantly), and how
/// long it takes to come back up (seconds). A huge blast gets quieter, not broken.
const CEILING: f32 = 0.8;
const RELEASE: f32 = 0.25;
/// A single sound's loudness is softened past this (a very loud one is loud, not deafening).
const KNEE: f32 = 3.0;
/// The real air's pressure at the mic (sound.rs `Heard::pressure`): how loud per unit of
/// pressure, the filters that take out steady pressure (a mic hears changes) and smooth the
/// steps between samples away (Hz, scaled by sim speed), and how much overdrive adds
/// harmonics, so a rumble too deep for most speakers is still heard.
const PRESSURE_GAIN: f32 = 2.5e-3;
const PRESSURE_STEADY: f32 = 6.0;
const PRESSURE_SMOOTH: f32 = 70.0;
const PRESSURE_DRIVE: f32 = 3.0;
const PRESSURE_EXCITE: f32 = 0.6;
const STRIKE_GAIN: f32 = 1.0;
const TEXTURE_GAIN: [f32; TEXTURES] = [0.5, 0.6, 0.35, 1.2, 0.8];
/// Most strikes ringing at once (past it, the quietest stops).
const MAX_VOICES: usize = 64;
/// How much reverb a fully enclosed mic gets.
const MAX_WET: f32 = 0.55;

/// How a material rings when struck: its lowest partial for a piece of 20 particles (Hz),
/// the partials (frequency ratio, loudness, seconds to fade by 60 dB), and how loud and long
/// (seconds) its attack click is.
struct Ring {
    f0: f32,
    partials: &'static [(f32, f32, f32)],
    click: f32,
    click_len: f32,
    /// Whether size changes its pitch.
    sized: bool,
}

fn ring_of(t: Timbre) -> Ring {
    match t {
        Timbre::Metal => Ring { f0: 620.0, partials: &[(1.0, 1.0, 2.2), (2.76, 0.7, 1.5), (5.40, 0.45, 1.0), (8.93, 0.3, 0.6)], click: 0.3, click_len: 0.004, sized: true },
        Timbre::Glass => Ring { f0: 2300.0, partials: &[(1.0, 1.0, 0.8), (2.32, 0.6, 0.55), (4.25, 0.4, 0.35), (6.63, 0.25, 0.25)], click: 0.4, click_len: 0.003, sized: true },
        Timbre::Stone => Ring { f0: 150.0, partials: &[(1.0, 1.0, 0.14), (1.62, 0.7, 0.1), (2.43, 0.5, 0.07), (3.6, 0.3, 0.05)], click: 1.2, click_len: 0.03, sized: true },
        Timbre::Wood => Ring { f0: 380.0, partials: &[(1.0, 1.0, 0.22), (2.57, 0.5, 0.13), (4.1, 0.3, 0.08)], click: 0.6, click_len: 0.008, sized: true },
        Timbre::Soft => Ring { f0: 110.0, partials: &[(1.0, 1.0, 0.12), (1.9, 0.4, 0.07)], click: 0.5, click_len: 0.02, sized: true },
        Timbre::Crack => Ring { f0: 2800.0, partials: &[(1.0, 0.6, 0.05), (1.7, 0.5, 0.035), (2.9, 0.4, 0.025)], click: 1.0, click_len: 0.004, sized: false },
        Timbre::Boom => Ring { f0: 48.0, partials: &[(1.0, 1.0, 1.6), (1.5, 0.6, 1.0), (2.2, 0.4, 0.7)], click: 1.5, click_len: 0.35, sized: false },
    }
}

/// One decaying partial: a phasor turning and shrinking each sample.
#[derive(Clone, Copy)]
struct Partial {
    re: f32,
    im: f32,
    /// Per sample: decay times cos and sin of the turn.
    c: f32,
    s: f32,
}

/// One strike ringing out.
struct Voice {
    partials: Vec<Partial>,
    /// Attack click: samples left, and how loud.
    click_left: usize,
    click_len: usize,
    click: f32,
    left: f32,
    right: f32,
    /// Muffling: a one-pole low-pass (coefficient and state).
    lp_k: f32,
    lp: f32,
    /// A rough measure of how loud it still is.
    level: f32,
}

impl Voice {
    fn new(t: Timbre, size: f32, left: f32, right: f32, muffle: f32, speed: f32) -> Self {
        let ring = ring_of(t);
        let scale = if ring.sized { (20.0 / size.max(1.0)).powf(0.35).clamp(0.3, 2.5) } else { 1.0 };
        let f0 = ring.f0 * scale * speed;
        let partials = ring
            .partials
            .iter()
            .filter(|p| f0 * p.0 < RATE as f32 * 0.45)
            .map(|&(ratio, amp, t60)| {
                let w = std::f32::consts::TAU * f0 * ratio / RATE as f32;
                // Fades by 60 dB (a thousandth) over t60 seconds, longer in slow motion.
                let decay = (0.001f32.ln() / (t60 / speed * RATE as f32)).exp();
                Partial { re: 0.0, im: amp, c: decay * w.cos(), s: decay * w.sin() }
            })
            .collect();
        let click_len = ((ring.click_len / speed) * RATE as f32) as usize + 1;
        let cutoff = 14000.0 * (1.0 - muffle) + 500.0 * muffle;
        let lp_k = 1.0 - (-std::f32::consts::TAU * cutoff / RATE as f32).exp();
        Voice { partials, click_left: click_len, click_len, click: ring.click, left, right, lp_k, lp: 0.0, level: 1.0 }
    }

    #[inline]
    fn sample(&mut self, noise: f32) -> f32 {
        let mut x = 0.0;
        let mut energy = 0.0;
        for p in &mut self.partials {
            let re = p.re * p.c - p.im * p.s;
            let im = p.re * p.s + p.im * p.c;
            p.re = re;
            p.im = im;
            x += im;
            energy += re * re + im * im;
        }
        if self.click_left > 0 {
            let t = self.click_left as f32 / self.click_len as f32;
            x += noise * self.click * t * t;
            self.click_left -= 1;
        }
        self.level = energy + if self.click_left > 0 { 1.0 } else { 0.0 };
        self.lp += (x - self.lp) * self.lp_k;
        self.lp
    }
}

/// A comb filter for the reverb.
struct Comb {
    buf: Vec<f32>,
    i: usize,
    store: f32,
}

impl Comb {
    fn new(len: usize) -> Self {
        Self { buf: vec![0.0; len], i: 0, store: 0.0 }
    }
    #[inline]
    fn run(&mut self, x: f32, feedback: f32, damp: f32) -> f32 {
        let y = self.buf[self.i];
        self.store = y * (1.0 - damp) + self.store * damp;
        self.buf[self.i] = x + self.store * feedback;
        self.i = (self.i + 1) % self.buf.len();
        y
    }
}

/// An all-pass filter for the reverb.
struct AllPass {
    buf: Vec<f32>,
    i: usize,
}

impl AllPass {
    fn new(len: usize) -> Self {
        Self { buf: vec![0.0; len], i: 0 }
    }
    #[inline]
    fn run(&mut self, x: f32) -> f32 {
        let b = self.buf[self.i];
        let y = b - x;
        self.buf[self.i] = x + b * 0.5;
        self.i = (self.i + 1) % self.buf.len();
        y
    }
}

/// A small stereo reverb (four combs and two all-passes per side, as Freeverb).
struct Reverb {
    combs: [Vec<Comb>; 2],
    passes: [Vec<AllPass>; 2],
}

impl Reverb {
    fn new() -> Self {
        let side = |spread: usize| {
            (
                [1116, 1188, 1277, 1356].iter().map(|&l| Comb::new(l + spread)).collect::<Vec<_>>(),
                [556, 441].iter().map(|&l| AllPass::new(l + spread)).collect::<Vec<_>>(),
            )
        };
        let (cl, pl) = side(0);
        let (cr, pr) = side(23);
        Self { combs: [cl, cr], passes: [pl, pr] }
    }

    #[inline]
    fn run(&mut self, x: f32, side: usize) -> f32 {
        let mut y = 0.0;
        for c in &mut self.combs[side] {
            y += c.run(x, 0.8, 0.3);
        }
        for p in &mut self.passes[side] {
            y = p.run(y);
        }
        y * 0.25
    }
}

/// The continuous sounds' noise shaping, per ear.
#[derive(Default)]
struct Textures {
    hp_in: f32,
    hp_out: f32,
    hiss_in: f32,
    hiss_out: f32,
    // Splash: a band-pass (two-pole) state.
    b1: f32,
    b2: f32,
    crackle: f32,
}

/// The synthesizer: plays a queue of `Control`s.
pub struct Synth {
    queue: VecDeque<Control>,
    /// The continuous sounds' levels at the start and end of the stretch playing now, how long
    /// it is and how far in, and the echo's wetness likewise.
    from: [[f32; TEXTURES]; 2],
    to: [[f32; TEXTURES]; 2],
    wet_from: f32,
    wet_to: f32,
    len: usize,
    pos: usize,
    speed: f32,
    volume: f32,
    /// Samples played with nothing new to play.
    starved: usize,
    hungry: bool,
    voices: Vec<Voice>,
    textures: [Textures; 2],
    reverb: Reverb,
    noise: u32,
    hum_phase: f32,
    level: f32,
    /// The limiter's level, and its per-sample fall.
    limit: f32,
    release: f32,
    /// The real air's pressure at the ears: the last sample of the previous stretch and this
    /// stretch's samples, and each ear's filters (steady-pressure remover, two smoothers).
    track_from: [f32; 2],
    track: Vec<[f32; 2]>,
    air: [[f32; 4]; 2],
}

impl Synth {
    pub fn new() -> Self {
        Self {
            queue: VecDeque::new(),
            from: [[0.0; TEXTURES]; 2],
            to: [[0.0; TEXTURES]; 2],
            wet_from: 0.0,
            wet_to: 0.0,
            len: 0,
            pos: 0,
            speed: 1.0,
            volume: 1.0,
            starved: 0,
            hungry: false,
            voices: Vec::new(),
            textures: [Textures::default(), Textures::default()],
            reverb: Reverb::new(),
            noise: 0x1234_5678,
            hum_phase: 0.0,
            level: 0.0,
            limit: 0.0,
            release: (-1.0 / (RELEASE * RATE as f32)).exp(),
            track_from: [0.0; 2],
            track: Vec::new(),
            air: [[0.0; 4]; 2],
        }
    }

    /// Adds the next stretch to play.
    pub fn push(&mut self, c: Control) {
        self.queue.push_back(c);
        while self.queue.len() > MAX_QUEUE {
            self.queue.pop_front();
        }
    }

    /// The loudest recent output (0..1), for a level meter.
    pub fn level(&self) -> f32 {
        self.level
    }

    /// White noise in -1..1.
    #[inline]
    fn noise(&mut self) -> f32 {
        let mut x = self.noise;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.noise = x;
        (x as f32 / u32::MAX as f32) * 2.0 - 1.0
    }

    /// Fills `out` (interleaved left, right).
    pub fn render(&mut self, out: &mut [f32]) {
        let mut peak = 0.0f32;
        let tau = std::f32::consts::TAU;
        for frame in out.chunks_mut(2) {
            if self.pos >= self.len {
                self.next_stretch();
            }
            let t = if self.len > 0 { self.pos as f32 / self.len as f32 } else { 1.0 };
            self.pos += 1;
            if self.hungry {
                self.starved += 1;
            }
            let held = self.starved as f32 / RATE as f32;
            let fade = if held <= HOLD { 1.0 } else { (1.0 - (held - HOLD) / FADE).max(0.0) };
            let sp = self.speed;
            // Strikes (mono each, panned).
            let (mut l, mut r) = (0.0, 0.0);
            for v in 0..self.voices.len() {
                let n = self.noise();
                let x = self.voices[v].sample(n);
                l += x * self.voices[v].left;
                r += x * self.voices[v].right;
            }
            l *= STRIKE_GAIN;
            r *= STRIKE_GAIN;
            // Continuous sounds.
            let hp_k = { let rc = 1.0 / (tau * 1500.0 * sp); rc / (rc + 1.0 / RATE as f32) };
            let hiss_k = { let rc = 1.0 / (tau * 4000.0 * sp); rc / (rc + 1.0 / RATE as f32) };
            let (bw, bf) = (tau * 900.0 * sp / RATE as f32, 0.97);
            self.hum_phase = (self.hum_phase + tau * 55.0 * sp / RATE as f32) % tau;
            let hum = self.hum_phase.sin() * 0.7 + (2.0 * self.hum_phase).sin() * 0.3;
            for ear in 0..2 {
                let lvl: [f32; TEXTURES] = std::array::from_fn(|k| (self.from[ear][k] + (self.to[ear][k] - self.from[ear][k]) * t) * fade);
                if lvl.iter().all(|&x| x == 0.0) {
                    continue;
                }
                let (n1, n2, n3) = (self.noise(), self.noise(), self.noise());
                let tx = &mut self.textures[ear];
                let mut y = 0.0;
                // Grit: high noise in bursts, like grains.
                tx.hp_out = hp_k * (tx.hp_out + n1 - tx.hp_in);
                tx.hp_in = n1;
                let grain = if n2 > 0.4 { 1.0 } else { 0.25 };
                y += tx.hp_out * grain * lvl[0] * TEXTURE_GAIN[0];
                // Splash: band-passed noise.
                let s = n3 + 2.0 * bf * bw.cos() * tx.b1 - bf * bf * tx.b2;
                tx.b2 = tx.b1;
                tx.b1 = s;
                y += s * (1.0 - bf) * lvl[1] * TEXTURE_GAIN[1] * 4.0;
                // Hiss: higher noise.
                tx.hiss_out = hiss_k * (tx.hiss_out + n2 - tx.hiss_in);
                tx.hiss_in = n2;
                y += tx.hiss_out * lvl[2] * TEXTURE_GAIN[2];
                // Crackle: a random click now and then, more the louder.
                if (n3 * 0.5 + 0.5) < lvl[3] * 0.004 {
                    tx.crackle = 1.0;
                }
                tx.crackle *= 0.93;
                y += tx.crackle * n1 * TEXTURE_GAIN[3];
                // Hum.
                y += hum * lvl[4] * TEXTURE_GAIN[4];
                if ear == 0 {
                    l += y;
                } else {
                    r += y;
                }
            }
            // The real air: its pressure through this stretch (samples spread evenly over it),
            // steady pressure taken out, smoothed, given harmonics.
            if !self.track.is_empty() || self.air[0][0] != 0.0 || self.air[1][0] != 0.0 {
                let n = self.track.len();
                let steady_k = { let rc = 1.0 / (tau * PRESSURE_STEADY * sp); rc / (rc + 1.0 / RATE as f32) };
                let smooth_k = 1.0 - (-tau * PRESSURE_SMOOTH * sp / RATE as f32).exp();
                for ear in 0..2 {
                    let at = |k: usize| if k == 0 { self.track_from[ear] } else { self.track[(k - 1).min(n.saturating_sub(1))][ear] };
                    let x = if n == 0 {
                        self.track_from[ear]
                    } else {
                        let f = t * n as f32;
                        let k = (f.floor() as usize).min(n - 1);
                        at(k) + (at(k + 1) - at(k)) * (f - k as f32)
                    } * PRESSURE_GAIN;
                    // [steady-pressure filter output, its last input, smoother 1, smoother 2]
                    let a = &mut self.air[ear];
                    a[0] = steady_k * (a[0] + x - a[1]);
                    a[1] = x;
                    a[2] += (a[0] - a[2]) * smooth_k;
                    a[3] += (a[2] - a[3]) * smooth_k;
                    let y = a[3] + PRESSURE_EXCITE * (PRESSURE_DRIVE * a[3]).tanh();
                    if ear == 0 {
                        l += y;
                    } else {
                        r += y;
                    }
                }
            }
            // Echo, as wet as the mic is enclosed.
            let wet = (self.wet_from + (self.wet_to - self.wet_from) * t) * MAX_WET;
            if wet > 1e-4 || self.voices.is_empty() == false {
                let (el, er) = (self.reverb.run(l, 0), self.reverb.run(r, 1));
                l += el * wet;
                r += er * wet;
            }
            // The limiter: follow the louder side's peak (up at once, down slowly) and turn the
            // whole output down while it is over the ceiling.
            let (l, r) = (l * GAIN * self.volume, r * GAIN * self.volume);
            let (l, r) = if l.is_finite() && r.is_finite() { (l, r) } else { (0.0, 0.0) };
            let p = l.abs().max(r.abs());
            self.limit = if p > self.limit { p } else { self.limit * self.release + p * (1.0 - self.release) };
            let g = if self.limit > CEILING { CEILING / self.limit } else { 1.0 };
            for (k, s) in frame.iter_mut().enumerate() {
                let y = (if k == 0 { l } else { r } * g).tanh();
                *s = y;
                peak = peak.max(y.abs());
            }
            // Strikes that have rung out stop.
            if self.pos % 256 == 0 {
                self.voices.retain(|v| v.level > 1e-7);
            }
        }
        // The meter falls back over about a third of a second.
        let decay = (-((out.len() / 2) as f32) / (0.3 * RATE as f32)).exp();
        self.level = (self.level * decay).max(peak);
    }

    /// Moves on to the next control (starting its strikes), or holds the last if there is none.
    fn next_stretch(&mut self) {
        self.from = self.to;
        self.wet_from = self.wet_to;
        if let Some(&last) = self.track.last() {
            self.track_from = last;
        }
        self.track.clear();
        if let Some(c) = self.queue.pop_front() {
            self.track = c.heard.pressure.iter().copied().filter(|p| p[0].is_finite() && p[1].is_finite()).collect();
            self.to = c.heard.texture;
            self.wet_to = c.heard.enclosure;
            self.len = ((c.seconds.max(0.0) * RATE as f32) as usize).max(1);
            self.volume = c.volume.clamp(0.0, 2.0);
            self.speed = if c.speed.is_finite() { c.speed.clamp(0.25, 2.0) } else { 1.0 };
            for a in &c.heard.strikes {
                if !(a.left.is_finite() && a.right.is_finite()) {
                    continue;
                }
                let soft = |x: f32| KNEE * x / (KNEE + x);
                self.voices.push(Voice::new(a.timbre, a.size, soft(a.left.max(0.0)), soft(a.right.max(0.0)), a.muffle.clamp(0.0, 1.0), self.speed));
            }
            if self.voices.len() > MAX_VOICES {
                // The quietest stop.
                self.voices.sort_by(|a, b| (b.level * (b.left + b.right)).total_cmp(&(a.level * (a.left + a.right))));
                self.voices.truncate(MAX_VOICES);
            }
            self.starved = 0;
            self.hungry = false;
        } else {
            // Nothing new: hold the last levels (they fade in `render` past the hold).
            self.hungry = true;
            self.len = (RATE / 100).max(1);
        }
        self.pos = 0;
    }
}

/// The sound card, playing a `Synth`.
pub struct Output {
    synth: Arc<Mutex<Synth>>,
    _device: tinyaudio::OutputDevice,
}

impl Output {
    /// Opens the default output; none if there is no device (the game then runs silent).
    pub fn open() -> Option<Output> {
        let synth = Arc::new(Mutex::new(Synth::new()));
        let s = synth.clone();
        let params = tinyaudio::OutputDeviceParameters { sample_rate: RATE, channels_count: 2, channel_sample_count: 1024 };
        let device = tinyaudio::run_output_device(params, move |data: &mut [f32]| match s.lock() {
            Ok(mut s) => s.render(data),
            Err(_) => data.iter_mut().for_each(|x| *x = 0.0),
        })
        .ok()?;
        Some(Output { synth, _device: device })
    }

    pub fn push(&self, c: Control) {
        if let Ok(mut s) = self.synth.lock() {
            s.push(c);
        }
    }

    pub fn level(&self) -> f32 {
        self.synth.lock().map(|s| s.level()).unwrap_or(0.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sound::{Arrival, Texture};

    fn strike(t: Timbre, size: f32, loud: f32, enclosure: f32, speed: f32) -> Control {
        let mut heard = Heard { enclosure, ..Default::default() };
        heard.strikes.push(Arrival { timbre: t, size, left: loud, right: loud, muffle: 0.0 });
        Control { heard, speed, volume: 1.0, seconds: 1.0 / 60.0 }
    }

    /// Feeds `first`, then empty frames, rendering `seconds`; returns the left channel.
    fn play(first: Control, seconds: f32) -> Vec<f32> {
        let mut s = Synth::new();
        let enclosure = first.heard.enclosure;
        s.push(first);
        let mut out = Vec::new();
        let frames = (seconds * 60.0) as usize;
        for _ in 0..frames {
            let mut buf = vec![0.0; (RATE / 60) * 2];
            s.render(&mut buf);
            out.extend(buf.chunks(2).map(|f| f[0]));
            s.push(Control { heard: Heard { enclosure, ..Default::default() }, speed: 1.0, volume: 1.0, seconds: 1.0 / 60.0 });
        }
        out
    }

    fn rms(x: &[f32], from: f32, to: f32) -> f32 {
        let (a, b) = ((from * RATE as f32) as usize, ((to * RATE as f32) as usize).min(x.len()));
        (x[a..b].iter().map(|v| v * v).sum::<f32>() / (b - a).max(1) as f32).sqrt()
    }

    /// The lowest partial's frequency (Hz) of a strike voice.
    fn pitch(t: Timbre, size: f32, speed: f32) -> f32 {
        let v = Voice::new(t, size, 1.0, 1.0, 0.0, speed);
        let p = v.partials[0];
        p.s.atan2(p.c) / std::f32::consts::TAU * RATE as f32
    }

    #[test]
    fn a_bigger_piece_sounds_lower() {
        let (small, big) = (pitch(Timbre::Metal, 20.0, 1.0), pitch(Timbre::Metal, 200.0, 1.0));
        assert!(big < small / 1.6, "small {small:.0} Hz, big {big:.0} Hz");
    }

    #[test]
    fn halving_speed_halves_pitch() {
        let (full, half) = (pitch(Timbre::Metal, 20.0, 1.0), pitch(Timbre::Metal, 20.0, 0.5));
        assert!((half / full - 0.5).abs() < 0.01, "{full:.0} Hz and {half:.0} Hz");
    }

    #[test]
    fn a_strike_sounds_its_pitch() {
        // It rings at about its partials (crossings come from the strongest of them).
        let x = play(strike(Timbre::Metal, 20.0, 0.3, 0.0, 1.0), 0.4);
        let f = pitch(Timbre::Metal, 20.0, 1.0);
        let seg = &x[(0.1 * RATE as f32) as usize..(0.3 * RATE as f32) as usize];
        let crossings = seg.windows(2).filter(|w| (w[0] < 0.0) != (w[1] < 0.0)).count() as f32 / 0.2 / 2.0;
        assert!(crossings > f * 0.8, "it rings at about its partials ({crossings:.0} Hz vs lowest {f:.0} Hz)");
    }

    #[test]
    fn output_is_bounded_and_finite() {
        let mut s = Synth::new();
        for _ in 0..60 {
            let mut heard = Heard { enclosure: 1.0, texture: [[1e6; TEXTURES]; 2], ..Default::default() };
            for t in [Timbre::Metal, Timbre::Boom, Timbre::Glass, Timbre::Stone, Timbre::Crack] {
                heard.strikes.push(Arrival { timbre: t, size: 5.0, left: 1e6, right: 1e6, muffle: 0.0 });
            }
            s.push(Control { heard, speed: 1.0, volume: 2.0, seconds: 1.0 / 60.0 });
            let mut buf = vec![0.0; (RATE / 60) * 2];
            s.render(&mut buf);
            assert!(buf.iter().all(|v| v.is_finite() && v.abs() <= 1.0));
        }
    }

    #[test]
    fn textures_hold_then_fade_when_starved() {
        let mut s = Synth::new();
        let mut heard = Heard::default();
        heard.texture[0][Texture::Splash as usize] = 1.0;
        heard.texture[1][Texture::Splash as usize] = 1.0;
        s.push(Control { heard, speed: 1.0, volume: 1.0, seconds: 1.0 / 60.0 });
        let mut buf = vec![0.0; (RATE / 2) * 2];
        s.render(&mut buf);
        let x: Vec<f32> = buf.chunks(2).map(|f| f[0]).collect();
        assert!(rms(&x, 0.05, 0.15) > 0.0, "held a moment");
        assert!(rms(&x, 0.3, 0.5) < 1e-4, "then faded: {}", rms(&x, 0.3, 0.5));
    }

    #[test]
    fn a_barrage_stays_clean() {
        // A hundred booms over two seconds, each very loud: loud, but limited, not clipped.
        let mut s = Synth::new();
        let mut out = Vec::new();
        for f in 0..120 {
            let mut heard = Heard::default();
            if f % 2 == 0 && f < 100 {
                for _ in 0..2 {
                    heard.strikes.push(Arrival { timbre: Timbre::Boom, size: 1.0, left: 40.0, right: 40.0, muffle: 0.0 });
                }
            }
            s.push(Control { heard, speed: 1.0, volume: 1.0, seconds: 1.0 / 60.0 });
            let mut buf = vec![0.0; (RATE / 60) * 2];
            s.render(&mut buf);
            out.extend(buf);
        }
        let hot = out.iter().filter(|v| v.abs() > 0.95).count() as f32 / out.len() as f32;
        let rms = (out.iter().map(|v| v * v).sum::<f32>() / out.len() as f32).sqrt();
        assert!(hot < 0.005, "{:.1}% of samples pinned at full scale", hot * 100.0);
        assert!(rms > 0.1, "but still loud ({rms})");
    }

    /// Plays a pressure track (four samples a frame, as the air gives them) for `seconds`.
    fn play_pressure(f: impl Fn(f32) -> f32, seconds: f32) -> Vec<f32> {
        let mut s = Synth::new();
        let mut out = Vec::new();
        let frames = (seconds * 60.0) as usize;
        for k in 0..frames {
            let heard = Heard { pressure: (0..4).map(|j| { let t = (k * 4 + j + 1) as f32 / 240.0; [f(t), f(t)] }).collect(), ..Default::default() };
            s.push(Control { heard, speed: 1.0, volume: 1.0, seconds: 1.0 / 60.0 });
            let mut buf = vec![0.0; (RATE / 60) * 2];
            s.render(&mut buf);
            out.extend(buf.chunks(2).map(|x| x[0]));
        }
        out
    }

    #[test]
    fn the_real_air_is_heard() {
        // A 30 Hz pressure wave in the air at the mic: heard, and bounded.
        let x = play_pressure(|t| 2000.0 * (std::f32::consts::TAU * 30.0 * t).sin(), 1.0);
        let r = rms(&x, 0.3, 0.9);
        assert!(r > 0.05, "a pressure wave is heard ({r})");
        assert!(x.iter().all(|v| v.is_finite() && v.abs() <= 1.0));
    }

    #[test]
    fn steady_pressure_is_silent() {
        // A sealed, pumped-up box: pressure that holds still is no sound (a mic hears changes).
        let x = play_pressure(|_| 5000.0, 1.5);
        assert!(rms(&x, 1.0, 1.4) < 1e-3, "steady pressure fades to silence ({})", rms(&x, 1.0, 1.4));
    }

    #[test]
    fn silence_in_silence_out() {
        let x = play(Control { heard: Heard::default(), speed: 1.0, volume: 1.0, seconds: 1.0 / 60.0 }, 0.3);
        assert!(x.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn an_enclosed_strike_lingers() {
        let open = play(strike(Timbre::Stone, 20.0, 0.5, 0.0, 1.0), 0.6);
        let shut = play(strike(Timbre::Stone, 20.0, 0.5, 1.0, 1.0), 0.6);
        let (o, s) = (rms(&open, 0.25, 0.45), rms(&shut, 0.25, 0.45));
        assert!(s > 10.0 * o.max(1e-6), "echoes in a closed space: open {o:.6}, enclosed {s:.6}");
    }
}
