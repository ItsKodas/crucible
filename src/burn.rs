//! Burning, on the GPU engine. Once a frame on the CPU, after the air's heat has reached the
//! particles (see gas.rs):
//! - a flammable particle (`MaterialProps::burn`) past its lighting point burns where it has
//!   open air beside it (an air cell no particles fill): it heats itself towards its burning
//!   heat, uses up its fuel (kept in `progress`) and feeds flames into that air. The flames heat
//!   the air, the air heats what is beside it, and so fire spreads: slowly into wood, which
//!   conducts poorly, fast through oil. Buried, it smoulders; wet, it goes out.
//! - explosives carry their own air: they burn anywhere, at full heat at once, and when burnt
//!   through their gas goes off in the air as a burst of pressure and a fireball. A blast
//!   strong enough sets off a charge cold (`Burn::shock`).
//! - liquid fuel spread thin (a mist of drops) catches far sooner and flashes through.
//! - wax and oil vapour in the air burn where the air is past their lighting point or flames
//!   touch them, so a cloud of it goes up as a flame front.
use crate::gas::Gas;
use glam::Vec2;
use crate::sim::{Material, World, DIAMETER, MAX_NEIGHBORS};

// --- Knobs ---

/// Flames a burning particle feeds into the air beside it, a second (a cell full is about 1).
pub const FLAME: f32 = 8.0;
/// How far round a burning particle its flames start (cells): wider, and fire spreads
/// faster over what is burning.
pub const FLAME_REACH: f32 = 2.0;
/// Flames lick along what burns: a burning particle heats the fuel it touches that is out in
/// the air too, this fast (per second, towards its burning heat, over the other's heat
/// capacity). Higher: fire runs faster over a surface.
pub const FLAME_SPREAD: f32 = 4.0;
/// The more gas a fuel gives off, the bigger its flames: one more flame's worth for each this
/// much gas (gunpowder's flames are about 2.6 times wood's, TNT's 9 times).
pub const FIREBALL: f32 = 5000.0;
/// An explosive burnt through leaves this much fire (times its flame size) where it went off.
pub const BURST_FIRE: f32 = 0.5;
/// How fast a burning particle heats towards its burning heat (per second).
pub const BURN_WARM: f32 = 1.5;
/// How much room the gas burning gives off takes up, times each material's `gas` (1: as the
/// Blast tool would put it). Higher: explosions throw harder.
pub const BURN_GAS: f32 = 1.0;
/// A charge sets off cold when the air's pressure beside it reaches its `shock` times this.
pub const SHOCK: f32 = 1.75;
/// The share of what burns to ash that is left as ash (the rest goes up as smoke and gas).
pub const ASH_LEFT: f32 = 0.15;
/// Water beside a burning solid holds it at this (deg C): it can't burn wet.
pub const QUENCH_TO: f32 = 95.0;
/// Liquid fuel with at most `MIST_CROWD` others touching it is a mist: it lights at
/// `MIST_IGNITE` of its usual heat (or at once where flames `CATCH` thick touch it), burns
/// `MIST_FAST` times as fast and gives off `MIST_GAS` times the gas (fuel mixed through air
/// goes up all at once).
pub const MIST_CROWD: u32 = 1;
pub const MIST_IGNITE: f32 = 0.4;
pub const MIST_FAST: f32 = 20.0;
pub const MIST_GAS: f32 = 150.0;
/// Flames this thick in the air light mist and vapour they touch at once.
pub const CATCH: f32 = 0.1;
/// An explosion throws what is round it (within its reach, outwards, more near the middle):
/// this much push (momentum) for each cell of room its gas takes up, shared out between them
/// by mass (so a charge buried in a heap throws the whole heap, not just the grains touching
/// it: the pressure alone can't get through a packed pile in time). `BURST_TOP`: the fastest
/// it throws anything (units a second).
pub const BURST_KICK: f32 = 5000.0;
/// A blast's reach: `BURST_REACH` units, growing with the square root of its room over
/// `BURST_ROOM` (a gunpowder grain's room is about 0.7 cells, a TNT bit's 3.6).
pub const BURST_REACH: f32 = 8.0;
pub const BURST_ROOM: f32 = 10.0;
pub const BURST_TOP: f32 = 400.0;
/// Oxygen in the air beside a burning particle (`OXYGEN_FULL` thick or more, or liquid oxygen
/// touching it; thinner, proportionally less) makes it burn up to `OXYGEN_FAST` times as fast
/// and `OXYGEN_HOT` times as hot, using up to `OXYGEN_USE` of the oxygen a second. A burning
/// gas uses `OXYGEN_PER` of oxygen for each of its amount (hydrogen: one oxygen for two
/// hydrogen).
pub const OXYGEN_FULL: f32 = 0.05;
pub const OXYGEN_FAST: f32 = 4.0;
pub const OXYGEN_HOT: f32 = 1.3;
pub const OXYGEN_USE: f32 = 0.5;
pub const OXYGEN_PER: f32 = 0.5;
/// Carbon dioxide this thick in the air smothers fire: what would burn there doesn't, and
/// flames in it go out within about `SMOTHER_TIME` seconds.
pub const SMOTHER: f32 = 0.05;
pub const SMOTHER_TIME: f32 = 0.1;
/// A flame runs through burnable gas (thicker than `FRONT_MIN`) up to this many cells a frame
/// (higher: a cloud goes up more at once, a bang).
pub const FRONT_CELLS: usize = 4;
pub const FRONT_MIN: f32 = 0.05;
/// Gas burning in the air swells as it burns (hot, and more of it): the room (cells) each of
/// its amount takes up more as it burns. Higher: a hydrogen cloud goes off with more of a bang.
pub const VAPOUR_EXPAND: f32 = 3.0;
/// Burning vapour: the flames it makes for each of its amount that burns.
pub const VAPOUR_FLAME: f32 = 3.0;

impl World {
    /// One frame of burning (see the module notes).
    pub(crate) fn gpu_burn(&mut self, dt: f32) {
        self.burn_vapours(dt);
        let n = self.len();
        if n == 0 || !self.mat.iter().any(|m| m.props().burn.is_some()) {
            return;
        }
        if self.neighbor_count.len() != n {
            self.refresh_neighbors();
        }
        self.progress.resize(n, 0.0);
        let sp = self.space();
        let near2 = (1.3 * DIAMETER).powi(2);
        let warm = 1.0 - (-BURN_WARM * dt).exp();
        let mut gone = vec![false; n];
        let mut unbond = false;
        // Heat licked onto the fuel beside what burns (see `FLAME_SPREAD`).
        let mut licked: Vec<(usize, f32)> = Vec::new();
        let lick = 1.0 - (-FLAME_SPREAD * dt).exp();
        for i in 0..n {
            let m = self.mat[i];
            let Some(mut b) = m.props().burn else { continue };
            let Some(k) = self.gas.cell(self.pos[i]) else { continue };
            // A blast strong enough sets off a charge, cold or not.
            if b.shock.is_finite() && self.pressure_near(k) >= b.shock * SHOCK {
                self.temp[i] = self.temp[i].max(b.ignite);
            }
            // What touches it: water (it is wet), and how crowded it is (a lone drop is mist).
            let (mut wet, mut crowd, mut lox) = (false, 0u32, false);
            let mut fuel = Vec::new();
            for &j in &self.neighbors[i * MAX_NEIGHBORS..i * MAX_NEIGHBORS + self.neighbor_count[i] as usize] {
                let j = j as usize;
                if j >= n || sp.d(self.pos[j] - self.pos[i]).length_squared() >= near2 {
                    continue;
                }
                wet |= self.mat[j] == Material::Water;
                lox |= matches!(self.mat[j], Material::LiquidOxygen | Material::SolidOxygen);
                crowd += u32::from(!self.mat[j].is_gas());
                if self.mat[j].props().burn.is_some() {
                    fuel.push(j);
                }
            }
            let mist = !b.own_air && m.is_fluid() && crowd <= MIST_CROWD;
            if mist {
                b.ignite *= MIST_IGNITE;
                b.seconds /= MIST_FAST;
                b.gas *= MIST_GAS;
                if self.gas.a[k][2] >= CATCH {
                    self.temp[i] = self.temp[i].max(b.ignite);
                }
            }
            if self.temp[i] < b.ignite {
                continue;
            }
            // (Liquid fuel floats on water and burns on its top: only solids are put out.)
            if wet && !m.is_fluid() {
                self.temp[i] = self.temp[i].min(QUENCH_TO);
                continue;
            }
            // Air: its own cell open, and the open cells beside it. Shut in, it only smoulders
            // (unless liquid oxygen feeds it); in carbon dioxide, it is smothered.
            let mut air: [usize; 5] = [usize::MAX; 5];
            let mut cells = 0;
            if self.gas.solid[k][0] < 0.5 {
                air[0] = k;
                cells = 1;
            }
            for j in self.gas.open_beside(k) {
                air[cells] = j;
                cells += 1;
            }
            let air = &air[..cells];
            let share = |f: &dyn Fn(usize) -> f32| if air.is_empty() { 0.0 } else { air.iter().map(|&j| f(j)).sum::<f32>() / air.len() as f32 };
            let (oxygen, co2) = (share(&|j| self.gas.d[j][0]), share(&|j| self.gas.d[j][2]));
            if !b.own_air && ((air.is_empty() && !lox) || co2 >= SMOTHER) {
                continue;
            }
            // Oxygen beside it feeds it: faster and hotter, using the oxygen up.
            let fed = if lox { 1.0 } else { (oxygen / OXYGEN_FULL).min(1.0) };
            if !b.own_air && fed > 0.0 {
                b.seconds /= 1.0 + (OXYGEN_FAST - 1.0) * fed;
                b.heat *= 1.0 + (OXYGEN_HOT - 1.0) * fed;
                let used = OXYGEN_USE * fed * dt / air.len().max(1) as f32;
                for &j in air {
                    let take = used.min(self.gas.d[j][0]);
                    self.gas.src_d[j][0] -= take;
                }
            }
            let before = self.progress[i];
            self.progress[i] += dt / b.seconds;
            let burnt = self.progress[i] >= 1.0;
            let size = 1.0 + b.gas / FIREBALL;
            let flame = FLAME * dt * size;
            let p = self.pos[i];
            if b.own_air {
                // An explosive burns at full heat at once, so the burning runs on through it; its
                // gas goes off when it is burnt through (into the hollow it leaves).
                self.temp[i] = self.temp[i].max(b.heat);
                self.gas.deposit_around(p, FLAME_REACH * size.sqrt(), 1, 0.0, flame);
                if burnt {
                    self.gas.pending.push((p, Gas::room_for(b.gas * BURN_GAS), BURST_FIRE * size, 0));
                }
            } else {
                self.temp[i] += (b.heat - self.temp[i]).max(0.0) * warm;
                for j in fuel {
                    let open = self.gas.cell(self.pos[j]).is_some_and(|kj| self.gas.solid[kj][0] < 0.5 || self.gas.open_beside(kj).next().is_some());
                    if open {
                        let cap = self.mat[j].props().heat_capacity.max(0.05);
                        licked.push((j, (self.temp[i] - self.temp[j]).max(0.0) * lick / cap));
                    }
                }
                let released = b.gas * (self.progress[i].min(1.0) - before.min(1.0));
                self.gas.deposit_around(p, FLAME_REACH * size.sqrt(), 1, Gas::room_for(released * BURN_GAS), flame);
            }
            if burnt {
                unbond |= m.is_bondable() || m.props().link.is_some();
                match b.into {
                    Some(Material::Ash) if self.rand() > ASH_LEFT => gone[i] = true,
                    Some(into) if crate::gpu::usable(into) => self.mat[i] = into,
                    _ => gone[i] = true,
                }
                self.progress[i] = 0.0;
                self.still[i] = 0;
            }
        }
        for (j, heat) in licked {
            self.temp[j] += heat;
        }
        if unbond {
            self.drop_stale_bonds();
            self.bodies_dirty = true;
        }
        if gone.iter().any(|&g| g) {
            let keep: Vec<bool> = gone.iter().map(|&g| !g).collect();
            self.retain_particles(&keep);
        }
    }

    /// Explosions that went off (`(where, room)`): those going off together (within
    /// `BURST_REACH` of each other) are one blast, and each blast throws what is round it (see
    /// `BURST_KICK`). (Every grain it moves has to be pushed itself: grains don't pass on a
    /// push through a pile, see `GRAIN_SEPARATION` in gpu.rs.)
    pub(crate) fn burst_kick(&mut self, bursts: &[(Vec2, f32)]) {
        let sp = self.space();
        // Blasts: (middle, room).
        let mut blasts: Vec<(Vec2, f32)> = Vec::new();
        for &(p, room) in bursts {
            match blasts.iter_mut().find(|b| sp.d(p - b.0).length() < BURST_REACH) {
                Some(b) => {
                    let total = b.1 + room;
                    b.0 = sp.wrap(b.0 + sp.d(p - b.0) * (room / total.max(1e-6)));
                    b.1 = total;
                }
                None => blasts.push((p, room)),
            }
        }
        let n = self.len();
        let mut dv = vec![Vec2::ZERO; n];
        for &(c, room) in &blasts {
            let reach = BURST_REACH * (1.0 + room / BURST_ROOM).sqrt();
            let mut hits = Vec::new();
            let mut total = 0.0f32;
            for i in 0..n {
                let m = self.mat[i];
                if m.props().inv_mass == 0.0 || m.is_gas() {
                    continue;
                }
                let d = sp.d(self.pos[i] - c);
                let dist = d.length();
                if dist >= reach {
                    continue;
                }
                let w = 1.0 - dist / reach;
                total += w / m.props().inv_mass;
                hits.push((i, w, if dist > 1e-3 { d / dist } else { Vec2::NEG_Y }));
            }
            // (Shared by mass: the push it gives is the same however heavy what it throws.)
            for (i, w, dir) in hits {
                dv[i] += dir * (BURST_KICK * room * w / total.max(1.0));
            }
        }
        if std::env::var("KICK_TRACE").is_ok() {
            let pushed: Vec<f32> = dv.iter().filter(|v| **v != Vec2::ZERO).map(|v| v.length()).collect();
            let room: f32 = bursts.iter().map(|b| b.1).sum();
            eprintln!(
                "kick: {} bursts in {} blasts, room {room:.1}, {} pushed, fastest {:.0}, mean {:.0}",
                bursts.len(),
                blasts.len(),
                pushed.len(),
                pushed.iter().copied().fold(0.0f32, f32::max),
                pushed.iter().sum::<f32>() / pushed.len().max(1) as f32
            );
        }
        for i in 0..n {
            if dv[i] != Vec2::ZERO {
                self.vel[i] += dv[i].clamp_length_max(BURST_TOP);
                self.still[i] = 0;
            }
        }
    }

    /// The highest pressure in cell `k` and the four beside it.
    fn pressure_near(&self, k: usize) -> f32 {
        let g = &self.gas;
        let (x, y) = (k % g.nx, k / g.nx);
        let mut p = g.b[k][3];
        if x > 0 { p = p.max(g.b[k - 1][3]); }
        if x + 1 < g.nx { p = p.max(g.b[k + 1][3]); }
        if y > 0 { p = p.max(g.b[k - g.nx][3]); }
        if y + 1 < g.ny { p = p.max(g.b[k + g.nx][3]); }
        p
    }

    /// Burnable gas in the air (wax and oil vapour, hydrogen) burns where the air is past its
    /// lighting point or flames touch it: into flames, gas, and what it burns into (hydrogen:
    /// steam); faster in oxygen, not at all in carbon dioxide. Flames in carbon dioxide go out.
    fn burn_vapours(&mut self, dt: f32) {
        let g = &mut self.gas;
        if !g.active {
            return;
        }
        let (nx, ny) = (g.nx, g.ny);
        let out = 1.0 - (-dt / SMOTHER_TIME.max(1e-3)).exp();
        for k in 0..g.len() {
            if g.d[k][2] >= SMOTHER && g.a[k][2] > 0.0 {
                g.src_a[k][2] -= g.a[k][2] * out;
            }
        }
        for &(m, field, ch) in crate::gas::GASES.iter() {
            let Some(b) = m.props().burn else { continue };
            let into = b.into.and_then(|t| crate::gas::GASES.iter().find(|g| g.0 == t)).map(|g| (g.1, g.2));
            let burnable = |k: usize| g.field(field)[k][ch] >= 1e-3 && g.solid[k][0] < 0.5 && g.d[k][2] < SMOTHER;
            // Lit: past its lighting point, or flames touch it; and from there the flame runs
            // on through the gas, up to `FRONT_CELLS` cells a frame.
            let mut lit = vec![false; g.len()];
            let mut front = Vec::new();
            for k in 0..g.len() {
                if !burnable(k) {
                    continue;
                }
                let (x, y) = (k % nx, k / nx);
                let fire = |j: usize| g.a[j][2] >= CATCH;
                if g.b[k][0] >= b.ignite
                    || fire(k)
                    || (x > 0 && fire(k - 1))
                    || (x + 1 < nx && fire(k + 1))
                    || (y > 0 && fire(k - nx))
                    || (y + 1 < ny && fire(k + nx))
                {
                    lit[k] = true;
                    front.push(k);
                }
            }
            for _ in 0..FRONT_CELLS {
                let mut next = Vec::new();
                for &k in &front {
                    let (x, y) = (k % nx, k / nx);
                    let around = [(x > 0).then(|| k - 1), (x + 1 < nx).then(|| k + 1), (y > 0).then(|| k - nx), (y + 1 < ny).then(|| k + nx)];
                    for j in around.into_iter().flatten() {
                        if !lit[j] && g.field(field)[j][ch] >= FRONT_MIN && burnable(j) {
                            lit[j] = true;
                            next.push(j);
                        }
                    }
                }
                if next.is_empty() {
                    break;
                }
                front = next;
            }
            for k in 0..g.len() {
                if !lit[k] {
                    continue;
                }
                let amount = g.field(field)[k][ch];
                let fed = (g.d[k][0] / OXYGEN_FULL).min(1.0);
                let seconds = b.seconds / (1.0 + (OXYGEN_FAST - 1.0) * fed);
                let burnt = amount * (1.0 - (-dt / seconds.max(1e-3)).exp());
                g.field_src_mut(field)[k][ch] -= burnt;
                g.src_d[k][0] -= (burnt * OXYGEN_PER).min(g.d[k][0]);
                if let Some((f, c)) = into {
                    g.field_src_mut(f)[k][c] += burnt;
                }
                g.src_a[k][2] += burnt * VAPOUR_FLAME;
                g.src_v[k][2] += VAPOUR_EXPAND * burnt / crate::gas::GAS_PER_PARTICLE;
            }
        }
    }
}
