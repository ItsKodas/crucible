//! The air (GPU engine): gases, fire and plasma aren't particles but amounts in a grid over the
//! world, carried by the air's own flow (see gas.wgsl). This is the particles' side of it, once
//! a frame on the CPU:
//! - before the GPU runs: gas particles (painted, or just boiled off a liquid) go into the air
//!   as amounts in their cell, at their heat, expanding (so boiling water puffs out steam); and
//!   the cells the particles fill are marked as walls to the air, moving with them;
//! - after: particles trade heat with the air beside them and are pushed by its wind; and gas
//!   cooled below where it condenses (steam under 90 deg C) turns back into drops of its liquid.
//! - the air can be squeezed (see gas.wgsl): boiling, blasts and pumps add air or take it out,
//!   a sealed space holds its pressure, and pressure pushes on what it touches (a box of
//!   boiling water bursts, a blast throws sand).
use crate::sim::{Material, World};
use glam::Vec2;

/// A cell's width, in world units (a particle's).
pub const CELL: f32 = 1.0;

/// The gases the air carries: the material, and where its amount is (field `a` to `f`: 0 to 5;
/// and which of its four).
pub const GASES: [(Material, usize, usize); 19] = [
    (Material::Steam, 0, 0),
    (Material::Smoke, 0, 1),
    (Material::Fire, 0, 2),
    (Material::Plasma, 0, 3),
    (Material::RockVapour, 1, 1),
    (Material::GlassVapour, 1, 2),
    (Material::CeramicVapour, 2, 0),
    (Material::WaxVapour, 2, 1),
    (Material::OilVapour, 2, 2),
    (Material::Oxygen, 3, 0),
    (Material::Hydrogen, 3, 1),
    (Material::CarbonDioxide, 3, 2),
    (Material::BronzeVapour, 2, 3),
    (Material::IronVapour, 4, 0),
    (Material::SteelVapour, 4, 1),
    (Material::CopperVapour, 4, 2),
    (Material::TinVapour, 4, 3),
    (Material::Helium, 3, 3),
    (Material::Chlorine, 5, 0),
];

/// The gases that condense back (into `GASES`): their totals are kept true (see `Gas::fix`),
/// in this order (steam; rock, glass; ceramic, wax, oil vapour; oxygen, hydrogen, carbon
/// dioxide; bronze, iron, steel, copper, tin vapour; helium).
const CONDENSING: [usize; NC] = [0, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17];
const NC: usize = 15;

/// Every gas amount slot: (field, which of its four).
const SLOTS: [(usize, usize); 19] = [(0, 0), (0, 1), (0, 2), (0, 3), (1, 1), (1, 2), (2, 0), (2, 1), (2, 2), (3, 0), (3, 1), (3, 2), (2, 3), (4, 0), (4, 1), (4, 2), (4, 3), (3, 3), (5, 0)];

// --- Knobs (the GPU's in gpu.rs pass these on to gas.wgsl) ---

/// How much gas one particle's worth makes (a cell full is about 1: drawn thick).
pub const GAS_PER_PARTICLE: f32 = 1.0;
/// How much room (cells) a particle turning into gas takes up as it does: how hard boiling
/// water's steam puffs out.
pub const BOIL_EXPAND: f32 = 0.6;
/// How much of a gas fills an air cell at 1 atm (as a block of it painted solid does: one
/// particle's worth for each patch of `GAS_SPACING` lattice): the cursor's readout of the air's
/// mix counts it as all that gas. Squeezed air holds more (twice as much at 2 atm).
pub const GAS_FULL: f32 = GAS_PER_PARTICLE * 2.0 / (1.732_050_8 * crate::sim::GAS_SPACING * crate::sim::GAS_SPACING) * CELL * CELL;
/// The share of a gas cooled well below its condensing point (`CONDENSE_SPAN` deg C or more)
/// that condenses each second; just below it, proportionally less.
pub const CONDENSE_RATE: f32 = 0.5;
pub const CONDENSE_SPAN: f32 = 25.0;
/// Steam's own, where its cloud is thick (see `CLOUD_DENSE`): cooled, it stays a cloud of fine
/// drops (drawn white) for a while, rising with its lift, before they gather into drops that
/// fall. Lower: it rises higher before it rains. Env var STEAM_CONDENSE overrides.
pub const STEAM_CONDENSE_RATE: f32 = 0.4;
/// Cool steam is cloud, and a cloud only rains once it is thick: a cell holding less steam than
/// `CLOUD_DENSE` (a drop's worth is 1) only drizzles, at `CLOUD_DRIZZLE` (per second, as
/// `STEAM_CONDENSE_RATE`); from there to twice as thick it climbs to the full rate. So a thin
/// haze hangs about as cloud (and still drizzles out slowly, so no water is lost), and rain
/// falls from under a cloud's thick parts. Env vars CLOUD_DENSE, CLOUD_DRIZZLE override.
pub const CLOUD_DENSE: f32 = 0.05;
pub const CLOUD_DRIZZLE: f32 = 0.02;
/// Condensing gas gathers over blocks this many cells across into drops (a thin mist spread
/// over many cells still rains).
const DROP_BLOCK: usize = 4;
/// How fast a particle takes on the heat of the air beside it (per second, over its heat
/// capacity).
pub const AIR_HEAT: f32 = 0.6;
/// Flames heat what they lick much faster than hot air alone: this much more (per second, at
/// full flame, over its heat capacity). Higher: fire spreads faster over what burns.
pub const FLAME_TOUCH: f32 = 6.0;
/// How hard moving air pushes the particles it blows past (times each material's air drag).
pub const WIND: f32 = 1.0;
/// Air slower than this (units a second) doesn't push.
pub const WIND_MIN: f32 = 1.0;
/// Wind over a liquid's surface (water, oil...) doesn't lift it straight off as spray: it
/// drags the surface along (`WAVE_SHEAR`, on the wind's share along the surface) and presses
/// on faces it blows into (`WAVE_FACE`): the windward side of a bump is pushed, its lee isn't,
/// so ripples grow into waves. Both times the liquid's air drag. (Env WAVE_SHEAR, WAVE_FACE.)
pub const WAVE_SHEAR: f32 = 20.0;
pub const WAVE_FACE: f32 = 20.0;
/// How far out from a liquid's surface (cells) the wind on it is read: the air right against
/// it is held nearly still by it, so the wind a little way out is what drives it. (Env
/// WAVE_REACH.)
pub const WAVE_REACH: f32 = 3.0;
/// How hard low pressure over a liquid's surface pulls it up (1: as on anything else). Wind
/// over a crest is thinner there and lifts it; at full strength that draws crests up into
/// spikes that tear off as spray. (Env WAVE_LIFT.)
pub const WAVE_LIFT: f32 = 0.25;
/// And how hard high pressure pushes on it (1: as on anything else): wind blowing into a
/// crest's face. (Env WAVE_PRESS.)
pub const WAVE_PRESS: f32 = 0.25;
/// A particle this far (deg C) from the room's temperature keeps the air running.
const HOT: f32 = 2.0;

/// Hot air rises: how much of the lift its lightness gives it.
pub const BUOYANCY: f32 = 0.35;
/// How hard the air's small curls are kept turning (higher: curlier smoke and flames).
pub const SWIRL: f32 = 6.0;
/// How fast the air cools to the room's temperature (per second).
pub const AIR_COOLING: f32 = 0.2;
/// Steamy air's own lift (moist air is lighter than dry): as if a cell full of steam were this
/// much hotter, over the room's absolute temperature. Higher: steam rises off faster.
pub const STEAM_LIFT: f32 = 4.0;
/// How fast gas caught under a liquid (or inside anything) bubbles up through it (units a
/// second).
pub const BUBBLE_SPEED: f32 = 80.0;
/// How much of fire's or plasma's heat goes into what puts it out (water poured on it, or
/// plasma painted under water: the water boils).
pub const QUENCH_HEAT: f32 = 0.5;
/// How light oxygen, hydrogen and carbon dioxide make their air, as `STEAM_LIFT` does steam's
/// (by how much lighter than air each is: hydrogen far lighter, rising fast; carbon dioxide
/// heavier, sinking and pooling along the floor; oxygen a little heavier).
pub const OXYGEN_LIFT: f32 = -1.0;
pub const HYDROGEN_LIFT: f32 = 12.0;
pub const CO2_LIFT: f32 = -8.0;
/// Helium: a seventh of air's weight, so nearly hydrogen's lift.
pub const HELIUM_LIFT: f32 = 10.0;
/// Chlorine: two and a half times air's weight, so it sinks and pools.
pub const CHLORINE_LIFT: f32 = -10.0;
/// With walls that leak air (Params::leaky): how open each solid side is to the air outside
/// (1: as open as a world with no edge, so a wave passes out through it rather than echoing;
/// less: part wall, part open, so it echoes a little and a sealed box empties slower). Env var
/// WALL_OPEN overrides.
pub const WALL_OPEN: f32 = 1.0;
/// How much of the air's warmth cold liquid helium takes (a share of `AIR_HEAT`): lower, a
/// cup of it lasts longer in a warm room.
pub const HELIUM_AIR_HEAT: f32 = 0.1;
/// Metal vapours' (iron, steel, copper, tin; bronze shares ceramic's field and has no lift):
/// heavy, they sink.
pub const METAL_VAPOUR_LIFT: f32 = -6.0;
/// How much colder the room's air is a unit higher up (deg C): steam rising cools and
/// condenses into clouds up high. 0: the same everywhere.
pub const LAPSE: f32 = 0.4;
/// How fast the air's flow dies down by itself (per second).
pub const AIR_DRAG: f32 = 0.1;
/// Fire: how long it burns (seconds, to about a third), how much smoke it leaves, and how hot
/// it keeps its air (deg C above the room).
pub const FIRE_LIFE: f32 = 0.6;
pub const FIRE_SMOKE: f32 = 0.5;
pub const FIRE_HEAT: f32 = 900.0;
/// Smoke: how long it lasts (seconds, to about a third).
pub const SMOKE_LIFE: f32 = 4.0;
/// Plasma: how long it glows and how hot it keeps its air.
pub const PLASMA_LIFE: f32 = 0.35;
pub const PLASMA_HEAT: f32 = 4000.0;
/// How fast the air takes on the heat of the particles it touches (per second, a side).
pub const TOUCH_HEAT: f32 = 1.0;
/// The air's top speed (units a second).
pub const AIR_MAX_SPEED: f32 = 150.0;
/// How fast pressure travels through the air (units a second). Faster: the air is stiffer
/// (harder to squeeze); slower: blast waves you can watch cross the world.
pub const SOUND_SPEED: f32 = 300.0;
/// How fast pressure fades away by itself (per second), even sealed in (no seal is perfect).
pub const PRESSURE_FADE: f32 = 0.05;
/// What the particles feel of the air's pressure: an average over about this long (seconds),
/// less this much either way. The air's pressure flickers where a surface jiggles; held or
/// lasting a few frames (a sealed box, a blast) it comes through.
pub const FELT_TIME: f32 = 0.1;

/// A cell's pressure (relative to the open air's, as in `b[k][3]`) in atmospheres: the air
/// can be thinned by at most the speed of sound squared (gas.wgsl's floor, no air at all),
/// so that much is one atmosphere.
pub fn atmospheres(p: f32) -> f32 {
    (1.0 + p / (SOUND_SPEED * SOUND_SPEED)).max(0.0)
}

/// The inverse of `atmospheres`: the pressure (relative to the open air's) of `atm`.
pub fn pressure_of(atm: f32) -> f32 {
    (atm.max(0.0) - 1.0) * SOUND_SPEED * SOUND_SPEED
}

/// The Pressure tool: how fast it brings the air under it to its pressure (a share of the way
/// a second, at the brush's middle). Higher: it gets there sooner, but in open air the air
/// rushes away as fast as it puts it in, and too high overshoots. Env var PRESS_RATE overrides.
pub const PRESS_RATE: f32 = 30.0;
/// The Pressure tool's gauge: from no air at all to this (atmospheres).
pub const PRESS_MAX: f32 = 100.0;

/// Where a pressure (atmospheres) is on the Pressure tool's gauge (0 at the bottom, 1 at the
/// top): by powers of ten above a tenth of an atmosphere, the bottom tenth of the gauge down to
/// no air, so a vacuum, 1 atm and 100 atm are all easy to reach.
pub fn press_place(atm: f32) -> f32 {
    let floor = 0.1f32;
    if atm <= floor {
        0.1 * atm.max(0.0) / floor
    } else {
        0.1 + 0.9 * (atm / floor).ln() / (PRESS_MAX / floor).ln()
    }
    .clamp(0.0, 1.0)
}

/// The pressure (atmospheres) at a place on the Pressure tool's gauge (`press_place`'s inverse).
pub fn press_atm(s: f32) -> f32 {
    let (s, floor) = (s.clamp(0.0, 1.0), 0.1f32);
    if s <= 0.1 {
        floor * s / 0.1
    } else {
        floor * (PRESS_MAX / floor).powf((s - 0.1) / 0.9)
    }
}

/// `felt` (the pressure the particles feel, with `FELT_MIN` taken off either way) in
/// atmospheres: past the dead band, the whole of it.
pub fn felt_atmospheres(felt: f32) -> f32 {
    atmospheres(if felt == 0.0 { 0.0 } else { felt + felt.signum() * FELT_MIN })
}
pub const FELT_MIN: f32 = 2000.0;
/// How much the air where particles are moves with them (1: fully, so falling things drag
/// the air and stir smoke; 0: held still). Particles jiggle, so more stirs up stray pressure.
pub const AIR_FOLLOW: f32 = 1.0;
/// The world is open to the air outside at its edges: within `EDGE_CELLS` of one, pressure
/// fades this much faster (per second), so waves pass out instead of echoing round.
pub const EDGE_FADE: f32 = 1.5;
pub const EDGE_CELLS: f32 = 6.0;
/// How hard pressure pushes on what it touches, against how hard it pushes the air itself
/// (over the particle's mass). Higher: blasts throw things further, sealed boxes burst sooner.
pub const PRESSURE_PUSH: f32 = 1.0;
/// How strong the Blast tool is, times its old strength.
pub const BLAST: f32 = 8.0;
/// Pumps and vacuums: how much air each bit of one pushes in (or takes out) a second, in
/// cells' worth, slowing as the air beside it nears its pressure.
pub const PUMP_FLOW: f32 = 200.0;
/// How far (cells, through open air) a pump's push or pull reaches.
pub const PUMP_REACH: usize = 8;
/// They push at full flow until the air beside them is within this much of their pressure.
pub const PUMP_SPAN: f32 = 5000.0;
/// An explosion buried in what is left of its charge waits up to this many frames for an open
/// cell within `PENDING_REACH` cells to go off in (its charge burnt away, there usually is).
const PENDING_FRAMES: u8 = 2;
const PENDING_REACH: i32 = 3;
/// Pressure passes a frame (more: the air's flow stays smoother, at a little cost).
pub const PRESSURE_PASSES: u32 = 40;
/// How much heat a cell of air holds, beside what goes into it (as in gas.wgsl).
const AIR_MASS: f32 = 0.25;

pub struct Gas {
    pub nx: usize,
    pub ny: usize,
    /// The flow (units a second), as read back from the GPU.
    pub v: Vec<Vec2>,
    /// Steam, smoke, fire, plasma.
    pub a: Vec<[f32; 4]>,
    /// Temperature (deg C), rock vapour, glass vapour, pressure.
    pub b: Vec<[f32; 4]>,
    /// Ceramic vapour, wax vapour, oil vapour, bronze vapour.
    pub c: Vec<[f32; 4]>,
    /// Oxygen, hydrogen, carbon dioxide, unused.
    pub d: Vec<[f32; 4]>,
    /// Iron, steel, copper, tin vapour.
    pub e: Vec<[f32; 4]>,
    /// Chlorine, three unused.
    pub f: Vec<[f32; 4]>,
    /// What goes in this frame (see gas.wgsl): amounts; heat, vapours, heat weight; push and
    /// expansion.
    pub src_a: Vec<[f32; 4]>,
    pub src_b: Vec<[f32; 4]>,
    pub src_v: Vec<[f32; 4]>,
    pub src_c: Vec<[f32; 4]>,
    pub src_d: Vec<[f32; 4]>,
    pub src_e: Vec<[f32; 4]>,
    pub src_f: Vec<[f32; 4]>,
    /// The cells the particles fill: whether, their velocity, their temperature.
    pub solid: Vec<[f32; 4]>,
    /// Gas cooled enough to condense, building up over a block of cells (`DROP_BLOCK` across)
    /// until there's a drop's worth.
    budget: Vec<[f32; NC]>,
    /// The GPU's fields are to be cleared.
    pub reset: bool,
    /// The condensing gases (`CONDENSING`): how much there should be in all (what went in less
    /// what condensed), and the scale the GPU puts on each next frame to keep it so.
    expected: [f32; NC],
    pub fix: [f32; NC],
    /// Anything going on (else the GPU skips the air).
    pub active: bool,
    /// How many particles are in each cell (as the frame starts).
    pub count: Vec<u16>,
    /// The pressure the particles feel (see `FELT_TIME`).
    pub felt: Vec<f32>,
    /// Explosions waiting for room to go off in (see `deposit_pending`): where, the room their
    /// gas takes up (cells), their fire, and how many frames they have waited.
    pub pending: Vec<(Vec2, f32, f32, u8)>,
}

impl Gas {
    pub fn new(width: f32, height: f32) -> Self {
        let (nx, ny) = ((width / CELL).ceil().max(1.0) as usize, (height / CELL).ceil().max(1.0) as usize);
        let n = nx * ny;
        Gas {
            nx,
            ny,
            v: vec![Vec2::ZERO; n],
            a: vec![[0.0; 4]; n],
            b: vec![[crate::sim::AMBIENT_TEMP, 0.0, 0.0, 0.0]; n],
            c: vec![[0.0; 4]; n],
            src_a: vec![[0.0; 4]; n],
            src_c: vec![[0.0; 4]; n],
            src_d: vec![[0.0; 4]; n],
            src_e: vec![[0.0; 4]; n],
            src_f: vec![[0.0; 4]; n],
            f: vec![[0.0; 4]; n],
            d: vec![[0.0; 4]; n],
            e: vec![[0.0; 4]; n],
            src_b: vec![[0.0; 4]; n],
            src_v: vec![[0.0; 4]; n],
            solid: vec![[0.0; 4]; n],
            budget: vec![[0.0; NC]; nx.div_ceil(DROP_BLOCK) * ny.div_ceil(DROP_BLOCK)],
            reset: true,
            active: false,
            expected: [0.0; NC],
            fix: [1.0; NC],
            count: vec![0; n],
            felt: vec![0.0; n],
            pending: Vec::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.nx * self.ny
    }

    /// What was to go in has gone up to the GPU: count it, and start afresh.
    pub fn sent(&mut self) {
        if self.reset {
            self.expected = [0.0; NC];
        }
        for k in 0..self.len() {
            for (n, &g) in CONDENSING.iter().enumerate() {
                let (field, ch) = (GASES[g].1, GASES[g].2);
                self.expected[n] += self.field_src(field)[k][ch];
            }
        }
        self.expected = self.expected.map(|e| e.max(0.0));
        for s in [&mut self.src_a, &mut self.src_b, &mut self.src_v, &mut self.src_c, &mut self.src_d, &mut self.src_e, &mut self.src_f] {
            s.iter_mut().for_each(|c| *c = [0.0; 4]);
        }
        self.reset = false;
    }

    /// Everything gone (a cleared world).
    pub fn clear(&mut self) {
        self.v.iter_mut().for_each(|v| *v = Vec2::ZERO);
        self.a.iter_mut().for_each(|a| *a = [0.0; 4]);
        self.b.iter_mut().for_each(|b| *b = [crate::sim::AMBIENT_TEMP, 0.0, 0.0, 0.0]);
        self.c.iter_mut().for_each(|c| *c = [0.0; 4]);
        self.d.iter_mut().for_each(|d| *d = [0.0; 4]);
        self.e.iter_mut().for_each(|e| *e = [0.0; 4]);
        self.f.iter_mut().for_each(|f| *f = [0.0; 4]);
        for s in [&mut self.src_a, &mut self.src_b, &mut self.src_v, &mut self.src_c, &mut self.src_d, &mut self.src_e, &mut self.src_f] {
            s.iter_mut().for_each(|c| *c = [0.0; 4]);
        }
        self.budget.iter_mut().for_each(|b| *b = [0.0; NC]);
        self.expected = [0.0; NC];
        self.fix = [1.0; NC];
        self.felt.iter_mut().for_each(|f| *f = 0.0);
        self.pending.clear();
        self.reset = true;
        self.active = false;
    }

    pub(crate) fn cell(&self, p: Vec2) -> Option<usize> {
        if p.x < 0.0 || p.y < 0.0 {
            return None;
        }
        let (x, y) = ((p.x / CELL) as usize, (p.y / CELL) as usize);
        (x < self.nx && y < self.ny).then(|| y * self.nx + x)
    }

    pub(crate) fn centre(&self, k: usize) -> Vec2 {
        Vec2::new((k % self.nx) as f32 + 0.5, (k / self.nx) as f32 + 0.5) * CELL
    }

    /// The air cells beside cell `k` (not filled by particles): up to four.
    pub(crate) fn open_beside(&self, k: usize) -> impl Iterator<Item = usize> + '_ {
        let (x, y) = ((k % self.nx) as i32, (k / self.nx) as i32);
        [(1, 0), (-1, 0), (0, 1), (0, -1)].into_iter().filter_map(move |(dx, dy)| {
            let (a, b) = (x + dx, y + dy);
            if a < 0 || b < 0 || a as usize >= self.nx || b as usize >= self.ny {
                return None;
            }
            let j = b as usize * self.nx + a as usize;
            (self.solid[j][0] < 0.5).then_some(j)
        })
    }

    /// Whether cell `k` is inside what the particles fill (filled, with at least two filled
    /// beside it): not just a drop passing through.
    pub fn buried(&self, k: usize) -> bool {
        if self.solid[k][0] < 0.5 {
            return false;
        }
        let (x, y) = (k % self.nx, k / self.nx);
        let filled = |a: usize, b: usize| self.solid[b * self.nx + a][0] > 0.5;
        let mut n = 0;
        if x > 0 && filled(x - 1, y) { n += 1; }
        if x + 1 < self.nx && filled(x + 1, y) { n += 1; }
        if y > 0 && filled(x, y - 1) { n += 1; }
        if y + 1 < self.ny && filled(x, y + 1) { n += 1; }
        n >= 2
    }

    /// The push the air's pressure gives what fills cell `k`: from each open cell beside it,
    /// its pressure, inwards.
    /// (High pressure's push times `press`, low pressure's pull times `lift`.)
    pub fn push_on(&self, k: usize, press: f32, lift: f32) -> Vec2 {
        let (x, y) = ((k % self.nx) as i32, (k / self.nx) as i32);
        let mut f = Vec2::ZERO;
        for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
            let (a, b) = (x + dx, y + dy);
            if a < 0 || b < 0 || a as usize >= self.nx || b as usize >= self.ny {
                continue;
            }
            let j = b as usize * self.nx + a as usize;
            if self.solid[j][0] < 0.5 {
                let p = self.felt[j];
                f -= Vec2::new(dx as f32, dy as f32) * p * if p < 0.0 { lift } else { press };
            }
        }
        f
    }

    /// How fast the pressure rises across open cell `k` (per unit, along x and y); walls and
    /// the world's edge count as the cell's own.
    pub fn slope(&self, k: usize) -> Vec2 {
        let (x, y) = ((k % self.nx) as i32, (k / self.nx) as i32);
        let here = self.felt[k];
        let at = |a: i32, b: i32| {
            if a < 0 || b < 0 || a as usize >= self.nx || b as usize >= self.ny {
                return here;
            }
            let j = b as usize * self.nx + a as usize;
            if self.solid[j][0] > 0.5 { here } else { self.felt[j] }
        };
        Vec2::new(at(x + 1, y) - at(x - 1, y), at(x, y + 1) - at(x, y - 1)) * (0.5 / CELL)
    }

    /// Each cell in a circle, with how near the middle it is (1 there, 0 at the rim).
    fn each_in(&self, c: Vec2, r: f32, mut f: impl FnMut(usize, f32)) {
        let r = r.max(CELL);
        let (x0, x1) = (((c.x - r) / CELL).floor().max(0.0) as usize, (((c.x + r) / CELL).ceil() as usize).min(self.nx));
        let (y0, y1) = (((c.y - r) / CELL).floor().max(0.0) as usize, (((c.y + r) / CELL).ceil() as usize).min(self.ny));
        for y in y0..y1 {
            for x in x0..x1 {
                let k = y * self.nx + x;
                let d = self.centre(k).distance(c);
                if d < r {
                    f(k, 1.0 - d / r);
                }
            }
        }
    }

    /// The open cells within `reach` steps of cell `k` through open air (not counting `k`).
    pub(crate) fn open_within(&self, k: usize, reach: usize) -> Vec<usize> {
        let mut seen = std::collections::HashSet::from([k]);
        let mut edge = vec![k];
        let mut out = Vec::new();
        for _ in 0..reach {
            let mut next = Vec::new();
            for &c in &edge {
                for j in self.open_beside(c) {
                    if seen.insert(j) {
                        next.push(j);
                        out.push(j);
                    }
                }
            }
            edge = next;
        }
        out
    }

    /// The room (in cells) gas making `pressure` takes up (`pressure` as the Blast tool's).
    pub(crate) fn room_for(pressure: f32) -> f32 {
        pressure * BLAST / (SOUND_SPEED * SOUND_SPEED)
    }

    /// A burst of `pressure` in a circle (strongest in the middle): it spreads out as a wave.
    pub fn blast(&mut self, c: Vec2, r: f32, pressure: f32) {
        let add = pressure * BLAST / (SOUND_SPEED * SOUND_SPEED);
        let mut room = Vec::new();
        self.each_in(c, r, |k, w| room.push((k, w)));
        for (k, w) in room {
            self.src_v[k][2] += add * w;
        }
        self.active = true;
    }

    /// Fire, and gas taking up `room` cells, put into the open cell nearest `p` (within `reach`
    /// cells; level or up preferred). False if every cell that near is filled.
    pub(crate) fn deposit(&mut self, p: Vec2, reach: i32, room: f32, fire: f32) -> bool {
        let Some(k) = self.cell(p) else { return true };
        let (x, y) = ((k % self.nx) as i32, (k / self.nx) as i32);
        let mut best = (f32::INFINITY, usize::MAX);
        for dy in -reach..=reach {
            for dx in -reach..=reach {
                let (a, b) = (x + dx, y + dy);
                if a < 0 || b < 0 || a as usize >= self.nx || b as usize >= self.ny {
                    continue;
                }
                let j = b as usize * self.nx + a as usize;
                if self.solid[j][0] > 0.5 {
                    continue;
                }
                let d = (dx * dx + dy * dy) as f32 + if dy > 0 { 0.5 } else { 0.0 };
                if d < best.0 {
                    best = (d, j);
                }
            }
        }
        if best.1 == usize::MAX {
            return false;
        }
        let j = best.1;
        self.src_v[j][2] += room;
        self.src_a[j][2] += fire;
        self.active = true;
        true
    }

    /// Fire, and gas taking up `room` cells, spread over the open cells within `r` of `p`
    /// (more near the middle); if none is that near, into the nearest open cell within `reach`.
    pub(crate) fn deposit_around(&mut self, p: Vec2, r: f32, reach: i32, room: f32, fire: f32) -> bool {
        let mut cells = Vec::new();
        self.each_in(p, r, |k, w| cells.push((k, w + 0.1)));
        cells.retain(|&(k, _)| self.solid[k][0] < 0.5);
        let total: f32 = cells.iter().map(|c| c.1).sum();
        if total <= 0.0 {
            return self.deposit(p, reach, room, fire);
        }
        for (k, w) in cells {
            let share = w / total;
            self.src_v[k][2] += room * share;
            self.src_a[k][2] += fire * share;
        }
        self.active = true;
        true
    }

    /// Explosions waiting for room: each goes off in the open cell nearest it, once there is
    /// one (the charge itself gone, its hollow is open air); one still shut in after
    /// `PENDING_FRAMES` goes off without (its fire in the open air further off, if any). Those
    /// that went off are handed back (where, and the room their gas takes up): they also throw
    /// what is round them (see `World::burst_kick`).
    fn deposit_pending(&mut self) -> Vec<(Vec2, f32)> {
        let pending = std::mem::take(&mut self.pending);
        let mut went = Vec::new();
        for (p, room, fire, age) in pending {
            if self.deposit(p, PENDING_REACH, room, fire) {
                went.push((p, room));
            } else if age < PENDING_FRAMES {
                self.pending.push((p, room, fire, age + 1));
            } else {
                self.deposit(p, 2 * PENDING_REACH, 0.0, fire);
                went.push((p, room));
            }
        }
        went
    }

    /// The air's cells inside a brush's `area`, with the brush's strength at each.
    fn each_in_area(&self, area: &crate::brush::Area, mut f: impl FnMut(usize, f32)) {
        let (lo, hi) = area.bounds();
        let (x0, x1) = ((lo.x / CELL).floor().max(0.0) as usize, ((hi.x / CELL).ceil().max(0.0) as usize).min(self.nx));
        let (y0, y1) = ((lo.y / CELL).floor().max(0.0) as usize, ((hi.y / CELL).ceil().max(0.0) as usize).min(self.ny));
        for y in y0..y1 {
            for x in x0..x1 {
                let k = y * self.nx + x;
                let c = self.centre(k);
                if area.contains(c) {
                    f(k, area.strength(c));
                }
            }
        }
    }

    /// What the air inside `area` is made of: each gas's share (0..1, the most first, any
    /// under half a percent left out) and the share that is plain air (the rest). Over its
    /// open cells, each as full as `GAS_FULL` at its pressure; a cell packed fuller than that
    /// has no air and its gases share it.
    pub fn mix_in(&self, area: &crate::brush::Area) -> (Vec<(Material, f32)>, f32) {
        let mut sum = [0.0f32; GASES.len()];
        let mut cells = 0.0f32;
        self.each_in_area(area, |k, _| {
            if self.solid[k][0] > 0.5 {
                return;
            }
            let full = GAS_FULL * atmospheres(self.b[k][3]).max(0.01);
            let mut here = [0.0f32; GASES.len()];
            for (n, &(_, f, ch)) in GASES.iter().enumerate() {
                here[n] = self.field(f)[k][ch].max(0.0) / full;
            }
            let total: f32 = here.iter().sum();
            let scale = if total > 1.0 { 1.0 / total } else { 1.0 };
            for n in 0..GASES.len() {
                sum[n] += here[n] * scale;
            }
            cells += 1.0;
        });
        if cells == 0.0 {
            return (Vec::new(), 1.0);
        }
        let mut gases: Vec<(Material, f32)> = GASES.iter().zip(sum).map(|(&(m, _, _), s)| (m, s / cells)).collect();
        let air = (1.0 - gases.iter().map(|g| g.1).sum::<f32>()).max(0.0);
        gases.retain(|g| g.1 >= 0.005);
        gases.sort_by(|a, b| b.1.total_cmp(&a.1));
        (gases, air)
    }

    /// The temperature tool on the air under it: `share` (0..1, at full brush strength) of the
    /// way to `target` deg C this frame, mixed in as the air takes heat (see gas.wgsl).
    pub fn temper_in(&mut self, area: &crate::brush::Area, target: f32, rate: f32, instant: bool) {
        let mut cells = Vec::new();
        self.each_in_area(area, |k, w| cells.push((k, w)));
        for (k, w) in cells {
            let share = if instant { 0.999 } else { 1.0 - (-rate * w).exp() };
            let weight = AIR_MASS * share / (1.0 - share);
            self.src_b[k][0] += target * weight;
            self.src_b[k][3] += weight;
        }
        self.active = true;
    }

    /// The Pressure tool on the air under it, held for `held` seconds: its open cells brought
    /// toward `atm` atmospheres (air put in or taken out, as a pump does), `PRESS_RATE` of the
    /// way a second at the brush's middle.
    pub fn press_in(&mut self, area: &crate::brush::Area, atm: f32, held: f32) {
        let target = pressure_of(atm);
        let c2 = SOUND_SPEED * SOUND_SPEED;
        let rate = crate::pressure::knob("PRESS_RATE", PRESS_RATE);
        let mut cells = Vec::new();
        self.each_in_area(area, |k, w| cells.push((k, w)));
        for (k, w) in cells {
            if self.solid[k][0] > 0.5 {
                continue;
            }
            let share = 1.0 - (-rate * w * held).exp();
            self.src_v[k][2] += (target - self.b[k][3]) / c2 * share;
        }
        self.active = true;
    }

    /// The eraser on the air under it: every gas there goes.
    pub fn erase_in(&mut self, area: &crate::brush::Area) {
        let mut cells = Vec::new();
        self.each_in_area(area, |k, _| cells.push(k));
        for k in cells {
            for &(f, ch) in &SLOTS {
                let here = self.field(f)[k][ch];
                if here > 0.0 {
                    self.field_src_mut(f)[k][ch] -= here;
                }
            }
        }
        self.active = true;
    }

    /// The air under a brush pushed towards velocity `v` (fling, drag), fading to nothing at
    /// the brush's edge.
    pub fn push_in(&mut self, area: &crate::brush::Area, v: Vec2) {
        let mut cells = Vec::new();
        self.each_in_area(area, |k, w| cells.push((k, w)));
        for (k, w) in cells {
            let d = (v - self.v[k]) * ((w - 0.3) / 0.7).max(0.0);
            self.src_v[k][0] += d.x;
            self.src_v[k][1] += d.y;
        }
        self.active = true;
    }

    /// The open air in the box `a`..`b` nudged towards velocity `v`, `rate` of the way.
    pub fn steer(&mut self, a: Vec2, b: Vec2, v: Vec2, rate: f32) {
        let (x0, x1) = ((a.x / CELL).floor().max(0.0) as usize, ((b.x / CELL).ceil().max(0.0) as usize).min(self.nx));
        let (y0, y1) = ((a.y / CELL).floor().max(0.0) as usize, ((b.y / CELL).ceil().max(0.0) as usize).min(self.ny));
        for y in y0..y1 {
            for x in x0..x1 {
                let k = y * self.nx + x;
                if self.solid[k][0] > 0.5 {
                    continue;
                }
                let d = (v - self.v[k]) * rate;
                self.src_v[k][0] += d.x;
                self.src_v[k][1] += d.y;
            }
        }
        self.active = true;
    }

    /// The air in a circle pushed towards velocity `v` (strongest in the middle).
    pub fn blow(&mut self, c: Vec2, r: f32, v: Vec2) {
        let mut cells = Vec::new();
        self.each_in(c, r, |k, w| cells.push((k, w)));
        for (k, w) in cells {
            let d = (v - self.v[k]) * w;
            self.src_v[k][0] += d.x;
            self.src_v[k][1] += d.y;
        }
        self.active = true;
    }

    /// A field of amounts (0: `a`, 1: `b`, 2: `c`, 3: `d`, 4: `e`, 5: `f`).
    pub fn field(&self, field: usize) -> &Vec<[f32; 4]> {
        match field {
            0 => &self.a,
            1 => &self.b,
            2 => &self.c,
            3 => &self.d,
            4 => &self.e,
            _ => &self.f,
        }
    }

    /// What goes into a field this frame.
    fn field_src(&self, field: usize) -> &Vec<[f32; 4]> {
        match field {
            0 => &self.src_a,
            1 => &self.src_b,
            2 => &self.src_c,
            3 => &self.src_d,
            4 => &self.src_e,
            _ => &self.src_f,
        }
    }

    pub(crate) fn field_src_mut(&mut self, field: usize) -> &mut Vec<[f32; 4]> {
        match field {
            0 => &mut self.src_a,
            1 => &mut self.src_b,
            2 => &mut self.src_c,
            3 => &mut self.src_d,
            4 => &mut self.src_e,
            _ => &mut self.src_f,
        }
    }

    /// How much gas (all kinds) is in cell `k`.
    pub fn gas_in_cell(&self, k: usize) -> f32 {
        SLOTS.iter().map(|&(f, ch)| self.field(f)[k][ch]).sum()
    }

    /// How much of every gas there is in all.
    fn total(&self) -> f32 {
        (0..self.len()).map(|k| self.gas_in_cell(k)).sum()
    }
}

/// Where gas `m` goes in the air, if it is one the air carries.
fn slot(m: Material) -> Option<(usize, usize)> {
    GASES.iter().find(|g| g.0 == m).map(|g| (g.1, g.2))
}

/// How much gas `m` cell `k` holds (counting what is on its way in this frame), if the air
/// carries it.
pub(crate) fn amount_in(g: &Gas, m: Material, k: usize) -> Option<f32> {
    let (f, ch) = slot(m)?;
    Some(g.field(f)[k][ch] + g.field_src(f)[k][ch])
}

/// The cell with the most gas `m` of `k` and the open cells beside it (a particle's own cell
/// is usually filled, its gas pushed out round it), and how much.
pub(crate) fn richest_near(g: &Gas, m: Material, k: usize) -> Option<(usize, f32)> {
    std::iter::once(k).chain(g.open_beside(k)).filter_map(|j| amount_in(g, m, j).map(|a| (j, a))).max_by(|a, b| a.1.total_cmp(&b.1))
}

/// Take up to `amount` of gas `m` out of cell `k` (a reaction used it).
pub(crate) fn take(g: &mut Gas, m: Material, k: usize, amount: f32) {
    let Some(have) = amount_in(g, m, k) else { return };
    let (f, ch) = slot(m).unwrap();
    g.field_src_mut(f)[k][ch] -= amount.min(have.max(0.0));
    g.active = true;
}

impl Gas {
    /// Gas `m` given off at `p` (`amount` particles' worth, at `temp` deg C): into the air
    /// there, taking up room as boiling does (under water it bubbles up, see `gas_out`).
    pub(crate) fn emit(&mut self, p: Vec2, m: Material, amount: f32, temp: f32) {
        let (Some((f, ch)), Some(k)) = (slot(m), self.cell(p)) else { return };
        self.field_src_mut(f)[k][ch] += amount * GAS_PER_PARTICLE;
        self.src_b[k][0] += temp * amount * GAS_PER_PARTICLE;
        self.src_b[k][3] += amount * GAS_PER_PARTICLE;
        self.src_v[k][2] += amount * BOIL_EXPAND;
        self.active = true;
    }
}

impl World {
    /// Before a frame on the GPU: gas particles into the air, and the cells the rest fill.
    pub(crate) fn gas_in(&mut self, dt: f32) {
        let want = ((self.width / CELL).ceil().max(1.0) as usize, (self.height / CELL).ceil().max(1.0) as usize);
        if (self.gas.nx, self.gas.ny) != want {
            self.gas = Gas::new(self.width, self.height);
        }
        let g = &mut self.gas;
        let n = self.pos.len();
        let mut keep = vec![true; n];
        let mut any_gas = false;
        for i in 0..n {
            let Some((field, ch)) = slot(self.mat[i]) else { continue };
            keep[i] = false;
            let Some(k) = g.cell(self.pos[i]) else { continue };
            any_gas = true;
            g.field_src_mut(field)[k][ch] += GAS_PER_PARTICLE;
            g.src_b[k][0] += self.temp[i] * GAS_PER_PARTICLE;
            g.src_b[k][3] += GAS_PER_PARTICLE;
            let v = self.vel[i];
            g.src_v[k][0] += v.x * 0.3;
            g.src_v[k][1] += v.y * 0.3;
            g.src_v[k][2] += BOIL_EXPAND;
        }
        if any_gas {
            self.retain_particles(&keep);
        }
        let ambient = self.params.ambient;
        let sp = self.space();
        let g = &mut self.gas;
        // The cells the particles fill (and gaps mostly surrounded by filled ones: a body of
        // water's spacing leaves some cells empty, and the air mustn't seep through it).
        let mut count = vec![0u32; g.len()];
        let mut fill = vec![[0.0f32; 4]; g.len()];
        // (Cells holding a solid that leaks air with leaky walls on: what walls are built of,
        // stone, brick, glass, metal, wood, ceramic, but not the Wall material, which never
        // does, nor ice (squeezed into pressure ice it would let its own pressure out), liquids
        // or powders. Marked 2.)
        let mut leaks = vec![false; g.len()];
        let mut wall = vec![false; g.len()];
        let mut hot = false;
        for i in 0..self.pos.len() {
            let Some(k) = g.cell(self.pos[i]) else { continue };
            count[k] += 1;
            let m = self.mat[i];
            wall[k] |= m == crate::sim::Material::Wall;
            leaks[k] |= !matches!(m, crate::sim::Material::Wall | crate::sim::Material::Ice) && crate::mesh::roughness(m).is_some();
            let t = crate::thermal::felt(self.mat[i], self.temp[i]);
            fill[k][1] += self.vel[i].x;
            fill[k][2] += self.vel[i].y;
            fill[k][3] += t;
            hot |= (t - ambient).abs() > HOT;
        }
        let (nx, ny) = (g.nx, g.ny);
        // Only what is massed together walls the air in: a lone grain or drop flying through
        // it doesn't (the wind carries it instead).
        let filled = |k: usize| count[k] > 0;
        let massed: Vec<bool> = (0..g.len())
            .map(|k| {
                if !filled(k) {
                    return false;
                }
                let (x, y) = (k % nx, k / nx);
                let n = [x > 0 && filled(k - 1), x + 1 < nx && filled(k + 1), y > 0 && filled(k - nx), y + 1 < ny && filled(k + nx)];
                n.iter().filter(|&&b| b).count() >= 2
            })
            .collect();
        for k in 0..g.len() {
            if massed[k] {
                let c = count[k] as f32;
                g.solid[k] = [if leaks[k] && !wall[k] { 2.0 } else { 1.0 }, fill[k][1] / c, fill[k][2] / c, fill[k][3] / c];
                continue;
            }
            g.solid[k] = [0.0; 4];
            let (x, y) = (k % nx, k / nx);
            if x == 0 || y == 0 || x + 1 >= nx || y + 1 >= ny {
                continue;
            }
            let around = [k - 1, k + 1, k - nx, k + nx];
            let filled: Vec<usize> = around.iter().copied().filter(|&j| massed[j]).collect();
            if filled.len() >= 3 {
                let c = filled.len() as f32;
                let mut s = [if filled.iter().all(|&j| leaks[j] && !wall[j]) { 2.0 } else { 1.0 }, 0.0, 0.0, 0.0];
                for &j in &filled {
                    let cj = count[j] as f32;
                    s[1] += fill[j][1] / cj / c;
                    s[2] += fill[j][2] / cj / c;
                    s[3] += fill[j][3] / cj / c;
                }
                g.solid[k] = s;
            }
        }
        // Gas where particles now are (a wave rolled over it, or it boiled off under water)
        // rises up through them like bubbles, `BUBBLE_SPEED` a second, to the open air above.
        // Fire and plasma can't burn in there: they go out, their heat into what put them out.
        let mut quench = vec![0.0f32; if g.active || any_gas { g.len() } else { 0 }];
        if !quench.is_empty() {
            let reach = ((BUBBLE_SPEED * dt / CELL).round() as usize).max(1);
            for k in 0..g.len() {
                if !g.buried(k) {
                    continue;
                }
                let (a, b, cc, dd, ee, ff) = (g.a[k], g.b[k], g.c[k], g.d[k], g.e[k], g.f[k]);
                let (sa, sb, sc, sd, se, sf) = (g.src_a[k], g.src_b[k], g.src_c[k], g.src_d[k], g.src_e[k], g.src_f[k]);
                let here = g.gas_in_cell(k);
                let fresh = sa.iter().sum::<f32>() + sb[1] + sb[2] + sc.iter().sum::<f32>() + sd.iter().sum::<f32>() + se.iter().sum::<f32>() + sf.iter().sum::<f32>();
                if here + fresh < 1e-4 {
                    continue;
                }
                quench[k] = (a[2] + sa[2]).max(0.0) * FIRE_HEAT + (a[3] + sa[3]).max(0.0) * PLASMA_HEAT;
                // Up to `reach` cells up: the first open cell (with open air past it, not a
                // gap between drops), else as far as it gets this frame.
                let start = g.centre(k);
                let up = -sp.gravity_at(start).normalize_or(Vec2::NEG_Y);
                let mut to = None;
                for s in 1..=reach {
                    let Some(j) = g.cell(start + up * (s as f32 * CELL)) else { break };
                    to = Some(j);
                    let past = g.cell(start + up * ((s + 1) as f32 * CELL));
                    if g.solid[j][0] < 0.5 && past.is_none_or(|p| g.solid[p][0] < 0.5) {
                        break;
                    }
                }
                // What's here goes (fire and plasma for good); the rest comes out further up
                // (or, at the world's edge, is lost).
                g.src_a[k] = a.map(|x| -x);
                g.src_b[k] = [0.0, -b[1], -b[2], 0.0];
                g.src_c[k] = cc.map(|x| -x);
                g.src_d[k] = dd.map(|x| -x);
                g.src_e[k] = ee.map(|x| -x);
                g.src_f[k] = ff.map(|x| -x);
                let expand = std::mem::take(&mut g.src_v[k][2]);
                if let Some(j) = to {
                    let moved = a[0] + a[1] + b[1] + b[2] + cc.iter().sum::<f32>() + dd.iter().sum::<f32>() + ee.iter().sum::<f32>() + ff.iter().sum::<f32>();
                    for c in 0..2 {
                        g.src_a[j][c] += a[c] + sa[c];
                    }
                    for c in 0..4 {
                        g.src_c[j][c] += cc[c] + sc[c];
                        g.src_d[j][c] += dd[c] + sd[c];
                        g.src_e[j][c] += ee[c] + se[c];
                        g.src_f[j][c] += ff[c] + sf[c];
                    }
                    g.src_b[j][0] += sb[0] + b[0] * moved;
                    g.src_b[j][1] += b[1] + sb[1];
                    g.src_b[j][2] += b[2] + sb[2];
                    g.src_b[j][3] += sb[3] + moved;
                    g.src_v[j][2] += expand;
                }
            }
        }
        // The quenched heat, into the particles in those cells.
        if quench.iter().any(|&q| q > 0.0) {
            for i in 0..self.pos.len() {
                let Some(k) = self.gas.cell(self.pos[i]) else { continue };
                if quench[k] > 0.0 && count[k] > 0 {
                    self.temp[i] += quench[k] * QUENCH_HEAT / (count[k] as f32 * self.mat[i].props().heat_capacity.max(0.05));
                }
            }
        }
        let g = &mut self.gas;
        // Pumps and vacuums push air into the open air beside them (or take it out), until
        // it is at their pressure.
        let power = self.params.pump_power.max(0.0);
        let mut pumps = false;
        for i in 0..self.pos.len() {
            let Some(target) = self.mat[i].props().pressure else { continue };
            let Some(k) = g.cell(self.pos[i]) else { continue };
            pumps = true;
            // (Spread over the open air within `PUMP_REACH` cells of it, through the air: the
            // cells right beside it alone would be emptied out, the rest barely touched.)
            let open = g.open_within(k, crate::pressure::knob("PUMP_REACH", PUMP_REACH as f32) as usize);
            let target = target * power;
            if open.is_empty() {
                continue;
            }
            // (Steered by the air it reaches on the whole, so it keeps on until that is at its
            // pressure, not just the cells right beside it.)
            let mean = open.iter().map(|&j| g.b[j][3]).sum::<f32>() / open.len() as f32;
            let short = ((target - mean) / PUMP_SPAN.min(target.abs().max(1.0))).clamp(-1.0, 1.0);
            for &j in &open {
                g.src_v[j][2] += PUMP_FLOW * power * short * dt / open.len() as f32;
            }
        }
        // Explosions go off where there is room for them now.
        let went = if g.pending.is_empty() { Vec::new() } else { g.deposit_pending() };
        g.count = count.iter().map(|&c| c.min(u16::MAX as u32) as u16).collect();
        if any_gas || hot || pumps || std::env::var("AIR_ON").is_ok() {
            g.active = true;
        }
        if !went.is_empty() {
            self.burst_kick(&went);
        }
        // What the particles feel of the pressure (`FELT_TIME`, `FELT_MIN`).
        let ease = 1.0 - (-dt / FELT_TIME.max(1e-3)).exp();
        for k in 0..self.gas.len() {
            let p = self.gas.b[k][3];
            let p = p.signum() * (p.abs() - FELT_MIN).max(0.0);
            self.gas.felt[k] += (p - self.gas.felt[k]) * ease;
        }
        // Deep in a pool or pile (no open air beside it), what's there feels the air over its
        // top: each such cell takes the one above it's, top down. (So a pool in a vacuum
        // boils all through, not just its surface.)
        {
            let g = &mut self.gas;
            let nx = g.nx;
            for k in nx..g.len() {
                if g.solid[k][0] > 0.5 && g.open_beside(k).next().is_none() {
                    g.felt[k] = g.felt[k - nx];
                }
            }
        }
        // The pressure's push on the particles (after the air has taken how they move, so the
        // push isn't taken for the walls flying apart).
        if self.gas.active && std::env::var("PRESSURE_OFF").is_err() {
            for i in 0..self.pos.len() {
                let shove = self.air_push(i, dt);
                self.vel[i] += shove * dt;
                // (Pushed hard, a settled grain is woken: else the pile holds it still.)
                if shove.length_squared() * dt * dt > 1.0 {
                    self.still[i] = 0;
                }
            }
        }
    }

    /// The load the air's pressure puts on particle `i` (as an acceleration), for cracking:
    /// the full push on each open side (a held wall isn't moving, so nothing pushes back).
    pub(crate) fn air_load(&self, i: usize) -> Vec2 {
        let g = &self.gas;
        let inv = self.mat[i].props().inv_mass;
        let Some(k) = g.cell(self.pos[i]) else { return Vec2::ZERO };
        if inv == 0.0 || g.solid[k][0] < 0.5 {
            return Vec2::ZERO;
        }
        let share = g.count.get(k).copied().unwrap_or(1).max(1) as f32;
        let (press, lift) = if self.mat[i].is_fluid() { (crate::pressure::knob("WAVE_PRESS", WAVE_PRESS), crate::pressure::knob("WAVE_LIFT", WAVE_LIFT)) } else { (1.0, 1.0) };
        g.push_on(k, press, lift) * (PRESSURE_PUSH * inv / share)
    }

    /// The push (acceleration) the air's pressure gives particle `i` over a frame of `dt`.
    pub(crate) fn air_push(&self, i: usize, dt: f32) -> Vec2 {
        let g = &self.gas;
        let inv = self.mat[i].props().inv_mass;
        if inv == 0.0 {
            return Vec2::ZERO;
        }
        let Some(k) = g.cell(self.pos[i]) else { return Vec2::ZERO };
        if g.solid[k][0] < 0.5 {
            // A loose bit: pushed down the pressure's slope where it is. (A drop of liquid as
            // its surface would be, so wind doesn't hurl spray about.)
            let press = if self.mat[i].is_fluid() { crate::pressure::knob("WAVE_PRESS", WAVE_PRESS) } else { 1.0 };
            return g.slope(k) * (-PRESSURE_PUSH * inv * press);
        }
        // What walls the air in: pushed by the pressure on each open side.
        let _ = dt;
        self.air_load(i)
    }

    /// After a frame on the GPU (its air read back into `gas`): heat and wind between the air
    /// and the particles, and gas condensing into drops.
    pub(crate) fn gas_out(&mut self, dt: f32) {
        if !self.gas.active {
            return;
        }
        let ambient = self.params.ambient;
        // How far each condensing gas's total has drifted from what it should be: put right as
        // the next frame starts.
        {
            let g = &mut self.gas;
            let mut actual = [0.0f32; NC];
            for (n, &gi) in CONDENSING.iter().enumerate() {
                let (field, ch) = (GASES[gi].1, GASES[gi].2);
                actual[n] = g.field(field).iter().map(|v| v[ch]).sum();
            }
            for n in 0..NC {
                g.fix[n] = if actual[n] > 1e-3 { (g.expected[n] / actual[n]).clamp(0.0, 2.0) } else { 1.0 };
                g.expected[n] = actual[n] * g.fix[n];
            }
        }
        // Heat and wind: each particle beside open air.
        let (shear, face) = (crate::pressure::knob("WAVE_SHEAR", WAVE_SHEAR), crate::pressure::knob("WAVE_FACE", WAVE_FACE));
        let reach = crate::pressure::knob("WAVE_REACH", WAVE_REACH);
        for i in 0..self.pos.len() {
            let Some(k) = self.gas.cell(self.pos[i]) else { continue };
            let (mut t, mut v, mut fire, mut c) = (0.0f32, Vec2::ZERO, 0.0f32, 0.0f32);
            // (Which way the open air lies: out of the surface.)
            let mut out = Vec2::ZERO;
            for j in self.gas.open_beside(k) {
                t += self.gas.b[j][0];
                v += self.gas.v[j];
                fire += self.gas.a[j][2];
                c += 1.0;
                out += self.gas.centre(j) - self.gas.centre(k);
            }
            if c == 0.0 {
                continue;
            }
            let (t, v) = (t / c, v / c);
            let heat = 1.0 - (-(AIR_HEAT + FLAME_TOUCH * (fire / c).min(1.0)) * dt).exp();
            let p = self.mat[i].props();
            let felt = crate::thermal::felt(self.mat[i], self.temp[i]);
            // (Cold helium takes the room's warmth slowly, so a cup of it lasts a while.)
            let share = if matches!(self.mat[i], Material::LiquidHelium | Material::SuperfluidHelium | Material::SolidHelium) { HELIUM_AIR_HEAT } else { 1.0 };
            self.temp[i] += (t - felt) * heat * share / p.heat_capacity.max(0.05);
            let vi = self.vel[i];
            let n = out.normalize_or_zero();
            if p.liquid.is_some() && !p.gas && n != Vec2::ZERO {
                // The wind a little way out (if that's open air).
                let v = match self.gas.cell(self.gas.centre(k) + n * reach * CELL) {
                    Some(j) if self.gas.solid[j][0] < 0.5 => self.gas.v[j],
                    _ => v,
                };
                if v.length() > WIND_MIN {
                    // Along the surface: dragged towards the wind's speed that way.
                    let rel = v - vi;
                    let along = rel - n * rel.dot(n);
                    let mut dv = along * (1.0 - (-p.air_drag * WIND * shear * dt).exp());
                    // Into it: a face the wind blows into is pushed in (never pulled out).
                    let into = (-v.dot(n)).max(0.0);
                    let sinking = -vi.dot(n);
                    if into > sinking {
                        dv -= n * (into - sinking) * (1.0 - (-p.air_drag * WIND * face * dt).exp());
                    }
                    self.vel[i] = vi + dv;
                }
            } else if v.length() > WIND_MIN {
                let push = 1.0 - (-p.air_drag * WIND * dt).exp();
                self.vel[i] = vi + (v - vi) * push;
            }
        }
        // Condensing: gas below its condensing point turns back into its liquid, a cell's
        // drop at a time.
        let mut drops: Vec<(Vec2, Material, f32, Vec2)> = Vec::new();
        let g = &mut self.gas;
        let bx = g.nx.div_ceil(DROP_BLOCK);
        // Per block and gas: the open cell with the most of it (where a drop forms).
        let mut best = vec![[(0.0f32, usize::MAX); NC]; g.budget.len()];
        let steam_rate = crate::pressure::knob("STEAM_CONDENSE", STEAM_CONDENSE_RATE);
        let dense = crate::pressure::knob("CLOUD_DENSE", CLOUD_DENSE).max(1e-4);
        let drizzle = crate::pressure::knob("CLOUD_DRIZZLE", CLOUD_DRIZZLE);
        for k in 0..g.len() {
            let t = g.b[k][0];
            let blk = (k / g.nx / DROP_BLOCK) * bx + (k % g.nx) / DROP_BLOCK;
            for (n, &gi) in CONDENSING.iter().enumerate() {
                let (m, field, ch) = GASES[gi];
                let Some(freeze) = m.props().freeze else { continue };
                let amount = g.field(field)[k][ch];
                if amount < 1e-3 {
                    continue;
                }
                // (Squeezed air holds its vapour hotter; thin air colder: see pressure.rs.)
                let atm = felt_atmospheres(g.felt[k]);
                let at = if (atm - 1.0).abs() < 1e-3 { freeze.at } else { crate::pressure::condense_at(m, atm).unwrap_or(freeze.at) };
                if t >= at {
                    continue;
                }
                let under = ((at - t) / CONDENSE_SPAN).clamp(0.0, 1.0);
                let rate = if m == Material::Steam {
                    // (Thin cloud drizzles; thick cloud rains.)
                    let x = ((amount - dense) / dense).clamp(0.0, 1.0);
                    drizzle + (steam_rate - drizzle) * x * x * (3.0 - 2.0 * x)
                } else {
                    CONDENSE_RATE
                };
                let c = amount * (1.0 - (-rate * under * dt).exp());
                g.field_src_mut(field)[k][ch] -= c;
                // (The room it took up goes with it: a sealed box of steam loses its pressure
                // as it cools.)
                g.src_v[k][2] -= c / GAS_PER_PARTICLE * BOIL_EXPAND;
                g.budget[blk][n] += c;
                if g.solid[k][0] < 0.5 && amount > best[blk][n].0 {
                    best[blk][n] = (amount, k);
                }
            }
        }
        for blk in 0..g.budget.len() {
            for (n, m) in CONDENSING.iter().map(|&gi| GASES[gi].0).enumerate() {
                let (_, k) = best[blk][n];
                let Some(freeze) = m.props().freeze else { continue };
                if g.budget[blk][n] >= GAS_PER_PARTICLE && k != usize::MAX {
                    g.budget[blk][n] -= GAS_PER_PARTICLE;
                    // (A little below where it condenses there, so it doesn't boil straight off.)
                    let atm = felt_atmospheres(g.felt[k]);
                    let at = if (atm - 1.0).abs() < 1e-3 { freeze.at } else { crate::pressure::condense_at(m, atm).unwrap_or(freeze.at) };
                    drops.push((g.centre(k), freeze.to, at - 2.0, g.v[k]));
                }
            }
        }
        for (p, m, t, v) in drops {
            self.add(p, m, v);
            let i = self.pos.len() - 1;
            self.temp[i] = t;
        }
        // Quiet once there's no gas left and the air is back at the room's temperature.
        let g = &self.gas;
        let warm = g.b.iter().any(|b| (b[0] - ambient).abs() > HOT);
        let hot = (0..self.pos.len()).any(|i| (self.temp[i] - ambient).abs() > HOT);
        let pressed = g.b.iter().any(|b| b[3].abs() > 20.0);
        let moving = g.v.iter().any(|v| v.length_squared() > 1.0);
        if g.total() < 1e-3 && !warm && !hot && !pressed && !moving {
            self.gas.active = false;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brush::{Area, Shape};

    #[test]
    fn the_mix_under_the_brush_is_each_gas_share_with_air_the_rest() {
        let mut g = Gas::new(60.0, 60.0);
        let area = Area::Brush { c: Vec2::new(30.0, 30.0), r: 6.0, shape: Shape::Circle };
        // Half a full cell of steam and a tenth of carbon dioxide everywhere, at 1 atm.
        for k in 0..g.len() {
            g.a[k][0] = 0.5 * GAS_FULL;
            g.d[k][2] = 0.1 * GAS_FULL;
        }
        let (gases, air) = g.mix_in(&area);
        assert_eq!(gases[0].0, Material::Steam, "the most first ({gases:?})");
        assert!((gases[0].1 - 0.5).abs() < 0.01, "half steam ({gases:?})");
        assert_eq!(gases[1].0, Material::CarbonDioxide);
        assert!((gases[1].1 - 0.1).abs() < 0.01, "a tenth carbon dioxide ({gases:?})");
        assert!((air - 0.4).abs() < 0.01, "the rest air ({air})");
        // Packed past full: no air, and the shares still add to one.
        for k in 0..g.len() {
            g.a[k][0] = 3.0 * GAS_FULL;
        }
        let (gases, air) = g.mix_in(&area);
        let sum: f32 = gases.iter().map(|x| x.1).sum();
        assert!(air.abs() < 1e-3 && (sum - 1.0).abs() < 1e-3, "air {air}, gases {gases:?}");
        // Squeezed to 2 atm, a cell holds twice as much.
        for k in 0..g.len() {
            g.a[k][0] = 0.5 * GAS_FULL;
            g.d[k][2] = 0.0;
            g.b[k][3] = SOUND_SPEED * SOUND_SPEED;
        }
        let (gases, _) = g.mix_in(&area);
        assert!((gases[0].1 - 0.25).abs() < 0.01, "a quarter steam at 2 atm ({gases:?})");
    }
}
