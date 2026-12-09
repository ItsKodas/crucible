//! Electricity on the GPU engine. Every conductor (metal, water) has a voltage, and current
//! flows between conductors that touch, from high to low, as through a web of resistors: each
//! pair passes current in proportion to the difference across it, more for good conductors.
//! Each conductor also holds a little charge (so a spark spreads and drains away over a moment
//! rather than at once) and leaks a little into the air.
//!
//! A battery has two ends: conductors touching its + end are held at half its voltage, those
//! touching its - end at minus half (its + end is its right end, or its top if it stands up).
//! So a wire from one end round to the other carries current all the time, and a wire from
//! one end only is live but carries almost none. Conductors resting on the floor are earthed
//! (held at nothing): current runs into the ground through them.
//!
//! Current heats what it runs through by the voltage dropped across each bit: where a circuit
//! narrows (a thin wire between thick bars), all the current squeezes through a few bits and
//! they glow; a thick bar only warms. Bits carrying a lot of current light what burns beside
//! them, and water carrying current splits into hydrogen and oxygen. Across a small gap a big
//! enough voltage arcs: the spark jumps it, carrying current over, and lights what is in its
//! way. The Spark tool charges conductors (they drain away again, or hold while it is held),
//! and lightning dumps a huge charge where it strikes, which rushes to the ground through
//! whatever it hit, heating the narrow parts of the way to melting.

use crate::sim::{DIAMETER, MAX_NEIGHBORS, Material, World};
use glam::Vec2;
use std::collections::HashMap;

/// How well two touching conductors pass current: this over their two resistances added.
pub const CONDUCT: f32 = 4.0;
/// How much charge each conductor holds per volt: with `LEAK`, how long a charge takes to
/// drain (about `HOLD / LEAK` seconds from a lone wire), and how fast a spark spreads.
pub const HOLD: f32 = 0.01;
/// How much each conductor leaks into the air (per volt).
pub const LEAK: f32 = 0.02;
/// Conductors this close to the floor (world units) are earthed.
pub const EARTH: f32 = 1.2;
/// Heat from current (deg C a second per unit of power, before the material's heat capacity).
pub const JOULE: f32 = 8000.0;
/// Power in a bit past which it lights what burns beside it (a chance a frame, `IGNITE`), and
/// how far past its lighting point that heats it.
pub const IGNITE_POWER: f32 = 0.05;
pub const IGNITE: f32 = 0.3;
pub const IGNITE_HEAT: f32 = 300.0;
/// Water carrying current splits: the chance a second per unit of power.
pub const SPLIT: f32 = 1.0;
/// Salt water split by current: the chlorine and the hydrogen it gives off (particles' worth
/// each), leaving lye.
pub const SALT_SPLIT_GAS: f32 = 0.5;
/// An arc jumps a gap when the voltage across it is more than this per world unit, from
/// conductors at least `ARC_FROM` volts, across at most `ARC_REACH` world units, and passes
/// current as `ARC_PASS` (against `CONDUCT`).
pub const ARC_FIELD: f32 = 2.5;
pub const ARC_FROM: f32 = 2.0;
pub const ARC_REACH: f32 = 3.5;
pub const ARC_PASS: f32 = 0.5;
/// The charge lightning leaves where it strikes (volts).
pub const LIGHTNING_VOLTS: f32 = 400.0;
/// Rounds of the solve a frame (more: the voltages settle more fully each frame).
pub const ROUNDS: usize = 80;
/// Power at which a bit carrying current glows fully (for drawing).
pub const GLOW_POWER: f32 = 0.05;
/// Conductors this close (diameters) touch.
const TOUCH: f32 = 1.4;

impl World {
    /// Charge conductor `i` to `volts` (the Spark tool, lightning). Whether it conducts.
    pub(crate) fn charge(&mut self, i: usize, volts: f32) -> bool {
        if !self.mat[i].conducts() {
            return false;
        }
        if let Some(&id) = self.ids.get(i) {
            self.potential.insert(id, volts);
        }
        true
    }

    /// Run the electricity for a frame on the GPU engine (see the module's notes).
    pub(crate) fn gpu_power(&mut self, dt: f32) {
        self.arcs.clear();
        self.current.clear();
        self.bolts.retain_mut(|b| {
            b.age += dt;
            b.age < crate::electric::BOLT_SHOW
        });
        let n = self.len();
        if n == 0 || self.neighbor_count.len() != n {
            return;
        }
        let batteries: Vec<usize> = (0..n).filter(|&i| self.mat[i] == Material::Battery).collect();
        if self.potential.is_empty() && batteries.is_empty() {
            return;
        }
        let sp = self.space();
        let touch2 = (TOUCH * DIAMETER).powi(2);
        let touching = |w: &World, i: usize| -> Vec<usize> {
            w.neighbors[i * MAX_NEIGHBORS..i * MAX_NEIGHBORS + w.neighbor_count[i] as usize]
                .iter()
                .map(|&j| j as usize)
                .filter(|&j| j < n && j != i && sp.d(w.pos[j] - w.pos[i]).length_squared() < touch2)
                .collect()
        };
        // Last frame's voltages (by particle now).
        let mut old = vec![0.0f32; n];
        let mut charged = Vec::new();
        for i in 0..n {
            if let Some(&v) = self.ids.get(i).and_then(|id| self.potential.get(id)) {
                if self.mat[i].conducts() {
                    old[i] = v;
                    charged.push(i);
                }
            }
        }
        // Batteries: each piece's two ends, and the conductors held by them.
        let mut held: HashMap<usize, (f32, f32)> = HashMap::new();
        let volts = self.params.voltage;
        if !batteries.is_empty() {
            let mut piece: HashMap<usize, usize> = HashMap::new();
            let mut pieces: Vec<Vec<usize>> = Vec::new();
            for &b in &batteries {
                if piece.contains_key(&b) {
                    continue;
                }
                let k = pieces.len();
                let mut members = vec![b];
                piece.insert(b, k);
                let mut at = 0;
                while at < members.len() {
                    let i = members[at];
                    at += 1;
                    for j in touching(self, i) {
                        if self.mat[j] == Material::Battery && !piece.contains_key(&j) {
                            piece.insert(j, k);
                            members.push(j);
                        }
                    }
                }
                pieces.push(members);
            }
            for members in &pieces {
                // Its long way, + at the right (or the top).
                let c = members.iter().map(|&i| self.pos[i]).sum::<Vec2>() / members.len() as f32;
                let (mut xx, mut xy, mut yy) = (0.0f32, 0.0f32, 0.0f32);
                for &i in members {
                    let d = self.pos[i] - c;
                    xx += d.x * d.x;
                    xy += d.x * d.y;
                    yy += d.y * d.y;
                }
                let angle = 0.5 * (2.0 * xy).atan2(xx - yy);
                let mut axis = Vec2::from_angle(angle);
                if axis.x < -1e-3 || (axis.x.abs() <= 1e-3 && axis.y > 0.0) {
                    axis = -axis;
                }
                for &b in members {
                    let pole = if (self.pos[b] - c).dot(axis) >= 0.0 { 0.5 * volts } else { -0.5 * volts };
                    for j in touching(self, b) {
                        if self.mat[j].conducts() {
                            let e = held.entry(j).or_insert((0.0, 0.0));
                            e.0 += pole;
                            e.1 += 1.0;
                        }
                    }
                }
            }
        }
        // The conductors in play: everything joined to a battery or a charge.
        let floor = self.height - EARTH;
        let mut index = vec![u32::MAX; n];
        let mut nodes: Vec<usize> = Vec::new();
        let mut queue: Vec<usize> = held.keys().copied().chain(charged.iter().copied()).collect();
        let mut edges: Vec<(u32, u32, f32)> = Vec::new();
        let grow = |w: &World, queue: &mut Vec<usize>, index: &mut Vec<u32>, nodes: &mut Vec<usize>, edges: &mut Vec<(u32, u32, f32)>| {
            while let Some(i) = queue.pop() {
                if index[i] != u32::MAX {
                    continue;
                }
                index[i] = nodes.len() as u32;
                nodes.push(i);
                let ri = w.mat[i].resistance().unwrap_or(f32::INFINITY);
                for j in touching(w, i) {
                    let Some(rj) = w.mat[j].resistance() else { continue };
                    if index[j] == u32::MAX {
                        queue.push(j);
                    } else {
                        edges.push((index[i], index[j], CONDUCT / (ri + rj)));
                    }
                }
            }
        };
        grow(self, &mut queue, &mut index, &mut nodes, &mut edges);
        if nodes.is_empty() {
            self.potential.clear();
            return;
        }
        // Arcs: across gaps to other conductors, and down to the floor.
        let mut earth_arcs: Vec<(u32, f32)> = Vec::new();
        let mut arcs: Vec<(usize, usize)> = Vec::new();
        let reach2 = ARC_REACH * ARC_REACH;
        for k in 0..nodes.len() {
            let i = nodes[k];
            let vi = held.get(&i).map_or(old[i], |h| h.0 / h.1);
            if vi.abs() < ARC_FROM {
                continue;
            }
            let p = self.pos[i];
            let mut found = Vec::new();
            for off in [Vec2::ZERO, Vec2::X, -Vec2::X, Vec2::Y, -Vec2::Y] {
                self.grid.for_each_near(p + off * 2.0 * DIAMETER, |j| {
                    if j < n && j != i && self.mat[j].conducts() && !found.contains(&j) {
                        let d2 = sp.d(self.pos[j] - p).length_squared();
                        if d2 >= touch2 && d2 < reach2 {
                            found.push(j);
                        }
                    }
                });
            }
            for j in found {
                let vj = held.get(&j).map_or(old[j], |h| h.0 / h.1);
                let d = sp.d(self.pos[j] - p).length();
                if (vi - vj).abs() > ARC_FIELD * d && !arcs.contains(&(j, i)) {
                    arcs.push((i, j));
                }
            }
            let gap = self.height - p.y;
            if p.y < floor && gap < ARC_REACH && vi.abs() > ARC_FIELD * gap {
                earth_arcs.push((k as u32, gap));
                self.arcs.push(crate::electric::Arc { a: p, b: Vec2::new(p.x, self.height) });
            }
        }
        for &(i, j) in &arcs {
            if index[j] == u32::MAX {
                queue.push(j);
                grow(self, &mut queue, &mut index, &mut nodes, &mut edges);
            }
            edges.push((index[i], index[j], ARC_PASS));
            self.arcs.push(crate::electric::Arc { a: self.pos[i], b: self.pos[j] });
        }
        // Each node: held (a battery's end, the ground) or free.
        let m = nodes.len();
        let fixed: Vec<Option<f32>> = nodes
            .iter()
            .map(|&i| {
                if let Some(h) = held.get(&i) {
                    Some(h.0 / h.1)
                } else if self.pos[i].y >= floor {
                    Some(0.0)
                } else {
                    None
                }
            })
            .collect();
        // The solve (backward Euler, so it is steady however stiff): for each free node,
        //   (HOLD/dt + LEAK) v + sum g (v - v_other) = HOLD/dt v_old,
        // by conjugate gradients, from last frame's voltages.
        let own = HOLD / dt + LEAK;
        let mut diag = vec![own; m];
        let mut rhs: Vec<f32> = nodes.iter().map(|&i| HOLD / dt * old[i]).collect();
        let mut adj: Vec<Vec<(u32, f32)>> = vec![Vec::new(); m];
        for &(a, b, g) in &edges {
            let (a, b) = (a as usize, b as usize);
            diag[a] += g;
            diag[b] += g;
            match (fixed[a], fixed[b]) {
                (None, None) => {
                    adj[a].push((b as u32, g));
                    adj[b].push((a as u32, g));
                }
                (None, Some(vb)) => rhs[a] += g * vb,
                (Some(va), None) => rhs[b] += g * va,
                _ => {}
            }
        }
        for &(k, _) in &earth_arcs {
            diag[k as usize] += ARC_PASS;
        }
        let mut v: Vec<f32> = (0..m).map(|k| fixed[k].unwrap_or(old[nodes[k]])).collect();
        let free: Vec<bool> = fixed.iter().map(|f| f.is_none()).collect();
        let apply = |x: &[f32], out: &mut [f32]| {
            for k in 0..m {
                if !free[k] {
                    out[k] = 0.0;
                    continue;
                }
                let mut s = diag[k] * x[k];
                for &(o, g) in &adj[k] {
                    s -= g * x[o as usize];
                }
                out[k] = s;
            }
        };
        let mut ax = vec![0.0f32; m];
        apply(&v, &mut ax);
        let mut r: Vec<f32> = (0..m).map(|k| if free[k] { rhs[k] - ax[k] } else { 0.0 }).collect();
        let mut z: Vec<f32> = (0..m).map(|k| r[k] / diag[k]).collect();
        let mut p = z.clone();
        let mut rz: f32 = r.iter().zip(&z).map(|(a, b)| a * b).sum();
        let scale: f32 = rhs.iter().map(|x| x * x).sum::<f32>().max(1e-12);
        let mut ap = vec![0.0f32; m];
        for _ in 0..ROUNDS {
            if rz.abs() < 1e-10 * scale {
                break;
            }
            apply(&p, &mut ap);
            let pap: f32 = p.iter().zip(&ap).map(|(a, b)| a * b).sum();
            if pap.abs() < 1e-20 {
                break;
            }
            let alpha = rz / pap;
            for k in 0..m {
                v[k] += alpha * p[k];
                r[k] -= alpha * ap[k];
                z[k] = r[k] / diag[k];
            }
            let rz2: f32 = r.iter().zip(&z).map(|(a, b)| a * b).sum();
            let beta = rz2 / rz;
            rz = rz2;
            for k in 0..m {
                p[k] = z[k] + beta * p[k];
            }
        }
        // Power in each bit: half of what drops across each of its pairs, and its leak.
        let mut power = vec![0.0f32; m];
        for &(a, b, g) in &edges {
            let d = v[a as usize] - v[b as usize];
            let e = 0.5 * g * d * d;
            power[a as usize] += e;
            power[b as usize] += e;
        }
        for &(k, _) in &earth_arcs {
            let e = ARC_PASS * v[k as usize] * v[k as usize];
            power[k as usize] += e;
        }
        // What current does: heat, light what burns beside it, split water.
        let mut split = Vec::new();
        for k in 0..m {
            let i = nodes[k];
            let pw = power[k];
            if pw > 1e-6 {
                let c = self.mat[i].props().heat_capacity.max(0.3);
                self.temp[i] = (self.temp[i] + JOULE * pw * dt / c).min(crate::sim::HOTTEST);
            }
            if let Some(&id) = self.ids.get(i) {
                let glow = (pw / GLOW_POWER).max(v[k].abs() / crate::electric::MAX_VOLTS * 0.3);
                if glow > 0.02 {
                    self.current.insert(id, glow.min(1.0));
                }
            }
            if pw > IGNITE_POWER && !matches!(self.mat[i], Material::Water | Material::SaltWater) {
                for j in touching(self, i) {
                    if let Some(b) = self.mat[j].props().burn {
                        if !self.mat[j].conducts() && self.rand() < IGNITE {
                            self.temp[j] = self.temp[j].max(b.ignite + IGNITE_HEAT);
                        }
                    }
                }
            }
            if matches!(self.mat[i], Material::Water | Material::SaltWater) && self.rand() < SPLIT * pw * dt {
                split.push(i);
            }
        }
        // Arcs light what is in their way.
        let lit: Vec<(Vec2, Vec2)> = self.arcs.iter().map(|a| (a.a, a.b)).collect();
        let mut light = Vec::new();
        for (a, b) in lit {
            let mid = (a + b) * 0.5;
            let r2 = (0.5 * a.distance(b) + DIAMETER).powi(2);
            for q in [a, mid, b] {
                self.grid.for_each_near(q, |i| {
                    if i < n && self.pos[i].distance_squared(mid) < r2 && !self.mat[i].conducts() && self.mat[i].props().burn.is_some() {
                        light.push(i);
                    }
                });
            }
        }
        for i in light {
            if let Some(b) = self.mat[i].props().burn {
                self.temp[i] = self.temp[i].max(b.ignite + IGNITE_HEAT);
            }
        }
        for i in split {
            if self.mat[i] == Material::SaltWater {
                // Salt water: chlorine and hydrogen off (into the air), lye left behind.
                if crate::gpu::active() {
                    let (p, t) = (self.pos[i], self.temp[i]);
                    self.gas.emit(p, Material::Chlorine, SALT_SPLIT_GAS, t);
                    self.gas.emit(p, Material::Hydrogen, SALT_SPLIT_GAS, t);
                }
                self.mat[i] = Material::Lye;
            } else {
                // Two hydrogen to every oxygen.
                self.mat[i] = if self.rand() < 2.0 / 3.0 { Material::Hydrogen } else { Material::Oxygen };
            }
            self.still[i] = 0;
        }
        // Keep the voltages (by id) of the free bits still charged.
        self.potential.clear();
        for k in 0..m {
            if free[k] && v[k].abs() > 0.01 && self.mat[nodes[k]].conducts() {
                if let Some(&id) = self.ids.get(nodes[k]) {
                    self.potential.insert(id, v[k]);
                }
            }
        }
    }
}
