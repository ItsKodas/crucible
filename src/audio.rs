//! Audio: turns what the microphone hears (sound.rs's `Hearing`, a loudness per voice per ear,
//! many times a second) into sound out of the speakers.
//!
//! Each voice is noise, shaped by the loudness reaching the mic, played through resonators
//! tuned to the material: a struck bar's inharmonic partials for metal (which ring on after
//! the hit), high glassy ones for glass, a low boom for heavy things, and plain high noise for
//! hiss. The pitch follows how fast the simulation runs, so slow motion is lower and longer.
//! Everything goes through a soft limiter, so even a huge blast can't clip.

use crate::sound::{Hearing, VOICES};
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

/// Samples per second.
pub const RATE: usize = 44100;

/// What to play for the next stretch of real time.
#[derive(Clone, Copy, Debug, Default)]
pub struct Control {
    pub hear: Hearing,
    /// Simulated seconds per real second (pitch and ring follow it).
    pub speed: f32,
    /// Master volume (0..2).
    pub volume: f32,
    /// How long this lasts (real seconds).
    pub seconds: f32,
}

/// With nothing new to play, keep playing the last values this long (a slow frame shouldn't
/// cut the sound), then fade out over `FADE`.
const HOLD: f32 = 0.15;
const FADE: f32 = 0.1;
/// Most controls to keep waiting (more is too far behind: the oldest are dropped).
const MAX_QUEUE: usize = 6;
/// Overall loudness before the limiter.
const GAIN: f32 = 0.45;

/// A resonator per voice: (frequency Hz, Q, weight).
const THUD: &[(f32, f32, f32)] = &[(70.0, 3.0, 1.0), (140.0, 4.0, 0.5)];
const CLANG: &[(f32, f32, f32)] = &[(520.0, 300.0, 1.0), (1435.0, 300.0, 0.55), (2808.0, 260.0, 0.35), (4644.0, 220.0, 0.2)];
const TINK: &[(f32, f32, f32)] = &[(2400.0, 220.0, 1.0), (5520.0, 200.0, 0.6), (9360.0, 160.0, 0.35)];
/// How loud each voice is against the others.
const VOICE_GAIN: [f32; VOICES] = [1.6, 1.0, 0.9, 0.5];
/// Low-pass for the thud's rumble, and high-pass for the hiss (Hz).
const THUD_LOW: f32 = 300.0;
const HISS_HIGH: f32 = 1800.0;

/// A two-pole band-pass filter (unit gain at its centre).
#[derive(Clone, Copy, Default)]
struct Resonator {
    b0: f32,
    a1: f32,
    a2: f32,
    x1: f32,
    x2: f32,
    y1: f32,
    y2: f32,
    /// Makes up for how little of white noise falls in a narrow band.
    comp: f32,
    weight: f32,
}

impl Resonator {
    fn tune(&mut self, f: f32, q: f32, weight: f32) {
        let f = f.min(RATE as f32 * 0.45);
        let w0 = std::f32::consts::TAU * f / RATE as f32;
        let alpha = w0.sin() / (2.0 * q);
        let a0 = 1.0 + alpha;
        self.b0 = alpha / a0;
        self.a1 = -2.0 * w0.cos() / a0;
        self.a2 = (1.0 - alpha) / a0;
        self.comp = (RATE as f32 * q / (std::f32::consts::PI * f)).sqrt().min(60.0);
        self.weight = weight;
    }

    #[inline]
    fn run(&mut self, x: f32) -> f32 {
        let y = self.b0 * (x - self.x2) - self.a1 * self.y1 - self.a2 * self.y2;
        self.x2 = self.x1;
        self.x1 = x;
        self.y2 = self.y1;
        self.y1 = y;
        y * self.comp * self.weight
    }
}

/// One ear's voices.
#[derive(Clone, Default)]
struct Ear {
    thud: Vec<Resonator>,
    clang: Vec<Resonator>,
    tink: Vec<Resonator>,
    low: f32,
    high_in: f32,
    high_out: f32,
    noise: u32,
}

impl Ear {
    fn new(seed: u32) -> Self {
        let bank = |r: &[(f32, f32, f32)]| vec![Resonator::default(); r.len()];
        Self { thud: bank(THUD), clang: bank(CLANG), tink: bank(TINK), noise: seed, ..Default::default() }
    }

    fn tune(&mut self, speed: f32) {
        for (bank, spec) in [(&mut self.thud, THUD), (&mut self.clang, CLANG), (&mut self.tink, TINK)] {
            for (r, &(f, q, w)) in bank.iter_mut().zip(spec) {
                r.tune(f * speed, q, w);
            }
        }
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

    /// One sample, from the four voices' loudness.
    #[inline]
    fn sample(&mut self, env: &[f32; VOICES], low_k: f32, high_k: f32) -> f32 {
        let mut out = 0.0;
        // Thud: rumble (low-passed noise) through low resonators.
        let n = self.noise() * env[0];
        self.low += (n - self.low) * low_k;
        let mut thud = self.low * 2.0;
        for r in &mut self.thud {
            thud += r.run(n);
        }
        out += thud * VOICE_GAIN[0];
        let n = self.noise() * env[1];
        let mut clang = 0.0;
        for r in &mut self.clang {
            clang += r.run(n);
        }
        out += clang * VOICE_GAIN[1];
        let n = self.noise() * env[2];
        let mut tink = 0.0;
        for r in &mut self.tink {
            tink += r.run(n);
        }
        out += tink * VOICE_GAIN[2];
        // Hiss: high-passed noise.
        let n = self.noise() * env[3];
        self.high_out = high_k * (self.high_out + n - self.high_in);
        self.high_in = n;
        out += self.high_out * VOICE_GAIN[3];
        out
    }
}

/// The synthesizer: plays a queue of `Control`s.
pub struct Synth {
    queue: VecDeque<Control>,
    /// The stretch playing now: loudness at its start and end per ear, how long, how far in.
    from: Hearing,
    to: Hearing,
    len: usize,
    pos: usize,
    speed: f32,
    volume: f32,
    /// Samples played with nothing new to play.
    starved: usize,
    /// Nothing new to play (holding the last values, then fading).
    hungry: bool,
    ears: [Ear; 2],
    level: f32,
}

impl Synth {
    pub fn new() -> Self {
        let mut ears = [Ear::new(0x1234_5678), Ear::new(0x9ABC_DEF1)];
        for e in &mut ears {
            e.tune(1.0);
        }
        Self {
            queue: VecDeque::new(),
            from: Hearing::default(),
            to: Hearing::default(),
            len: 0,
            pos: 0,
            speed: 1.0,
            volume: 1.0,
            starved: 0,
            hungry: false,
            ears,
            level: 0.0,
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

    /// Fills `out` (interleaved left, right).
    pub fn render(&mut self, out: &mut [f32]) {
        let mut peak = 0.0f32;
        for frame in out.chunks_mut(2) {
            if self.pos >= self.len {
                self.next_stretch();
            }
            let t = if self.len > 0 { self.pos as f32 / self.len as f32 } else { 1.0 };
            self.pos += 1;
            // Past the hold, fade out.
            let held = self.starved as f32 / RATE as f32;
            let fade = if held <= HOLD { 1.0 } else { (1.0 - (held - HOLD) / FADE).max(0.0) };
            if self.hungry {
                self.starved += 1;
            }
            let lerp = |a: &[f32; VOICES], b: &[f32; VOICES]| -> [f32; VOICES] { std::array::from_fn(|v| (a[v] + (b[v] - a[v]) * t) * fade) };
            let env = [lerp(&self.from.left, &self.to.left), lerp(&self.from.right, &self.to.right)];
            let low_k = 1.0 - (-std::f32::consts::TAU * THUD_LOW * self.speed / RATE as f32).exp();
            let rc = 1.0 / (std::f32::consts::TAU * HISS_HIGH * self.speed);
            let high_k = rc / (rc + 1.0 / RATE as f32);
            for (k, s) in frame.iter_mut().enumerate() {
                let raw = self.ears[k].sample(&env[k], low_k, high_k) * GAIN * self.volume;
                let y = if raw.is_finite() { raw.tanh() } else { 0.0 };
                *s = y;
                peak = peak.max(y.abs());
            }
        }
        // The meter falls back over about a third of a second.
        let decay = (-((out.len() / 2) as f32) / (0.3 * RATE as f32)).exp();
        self.level = (self.level * decay).max(peak);
    }

    /// Moves on to the next control, or holds the last one if there is none.
    fn next_stretch(&mut self) {
        self.from = self.to;
        if let Some(c) = self.queue.pop_front() {
            self.to = c.hear;
            self.len = ((c.seconds.max(0.0) * RATE as f32) as usize).max(1);
            self.volume = c.volume.clamp(0.0, 2.0);
            let speed = if c.speed.is_finite() { c.speed.clamp(0.25, 2.0) } else { 1.0 };
            if (speed - self.speed).abs() > 1e-3 {
                self.speed = speed;
                for e in &mut self.ears {
                    e.tune(speed);
                }
            }
            self.starved = 0;
            self.hungry = false;
        } else {
            self.hungry = true;
            // Nothing new: hold the last loudness (it fades in `render` past the hold).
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

    fn ctl(v: usize, level: f32, seconds: f32, speed: f32) -> Control {
        let mut hear = Hearing::default();
        hear.left[v] = level;
        hear.right[v] = level;
        Control { hear, speed, volume: 1.0, seconds }
    }

    /// Renders `seconds`, returning the left channel.
    fn render(s: &mut Synth, seconds: f32) -> Vec<f32> {
        let mut buf = vec![0.0; (seconds * RATE as f32) as usize * 2];
        for chunk in buf.chunks_mut(2048) {
            s.render(chunk);
        }
        buf.chunks(2).map(|f| f[0]).collect()
    }

    fn rms(x: &[f32], from: f32, to: f32) -> f32 {
        let (a, b) = ((from * RATE as f32) as usize, (to * RATE as f32) as usize);
        (x[a..b].iter().map(|v| v * v).sum::<f32>() / (b - a) as f32).sqrt()
    }

    #[test]
    fn clang_rings_after_excitation() {
        let mut s = Synth::new();
        s.push(ctl(1, 1.0, 0.02, 1.0));
        s.push(ctl(1, 0.0, 0.5, 1.0));
        let x = render(&mut s, 0.3);
        let (hit, ring) = (rms(&x, 0.0, 0.05), rms(&x, 0.1, 0.2));
        eprintln!("hit {hit:.4}, ring {ring:.4}");
        assert!(ring > 0.2 * hit, "metal rings on: hit {hit}, ring {ring}");
    }

    #[test]
    fn output_is_bounded_and_finite() {
        let mut s = Synth::new();
        let hear = Hearing { left: [1e6; VOICES], right: [1e6; VOICES] };
        for _ in 0..60 {
            s.push(Control { hear, speed: 1.0, volume: 2.0, seconds: 1.0 / 60.0 });
            let x = render(&mut s, 1.0 / 60.0);
            assert!(x.iter().all(|v| v.is_finite() && v.abs() <= 1.0));
        }
    }

    /// The main period (samples) of the ring 0.05..0.25 s after a clang: the lag where it
    /// best matches itself (the struck bar's partials aren't harmonic, so zero crossings mislead).
    fn period(speed: f32) -> usize {
        let mut s = Synth::new();
        s.push(ctl(1, 1.0, 0.02, speed));
        s.push(ctl(1, 0.0, 0.5, speed));
        let x = render(&mut s, 0.3);
        let (a, b) = ((0.05 * RATE as f32) as usize, (0.25 * RATE as f32) as usize);
        let seg = &x[a..b];
        let corr = |lag: usize| seg.iter().zip(&seg[lag..]).map(|(p, q)| p * q).sum::<f32>();
        (30..400).max_by(|&l, &m| corr(l).total_cmp(&corr(m))).unwrap()
    }

    #[test]
    fn halving_speed_halves_pitch() {
        let (full, half) = (period(1.0), period(0.5));
        let ratio = full as f32 / half as f32;
        assert!((ratio - 0.5).abs() < 0.05, "periods {full} and {half} samples: pitch ratio {ratio}");
    }

    #[test]
    fn holds_then_fades_when_starved() {
        let mut s = Synth::new();
        s.push(ctl(3, 1.0, 1.0 / 60.0, 1.0));
        let x = render(&mut s, 0.5);
        assert!(rms(&x, 0.05, 0.15) > 0.0, "held a moment");
        assert!(rms(&x, 0.3, 0.5) < 1e-4, "then faded: {}", rms(&x, 0.3, 0.5));
    }

    #[test]
    fn silence_in_silence_out() {
        let mut s = Synth::new();
        for _ in 0..10 {
            s.push(Control { hear: Hearing::default(), speed: 1.0, volume: 1.0, seconds: 1.0 / 60.0 });
        }
        let x = render(&mut s, 0.3);
        assert!(x.iter().all(|&v| v == 0.0));
    }
}
