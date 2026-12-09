# Pressure, helium, friction heat and chemistry: implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build both approved designs on the GPU engine. Pressure moves boiling points and freezes squeezed water. Contact work heats things. Add helium (with a creeping superfluid), an option for leaky containers, and a chemistry reaction list with acid, sodium, lye, salt, salt water and chlorine.

**Architecture:** The CPU work happens once a frame in `World::gpu_heat`: state changes, reactions, and the heat that the GPU reports. The GPU contact pass adds one per-particle buffer, `work` (friction heat and contact pressure). It is read back each frame. The air grid gets field `f` (chlorine), made possible by merging the five gas source buffers into one. The reaction list is a const table in a new `src/chem.rs`. `react` in `thermal.rs` runs everything through it.

**Tech Stack:** Rust, wgpu/WGSL compute, macroquad UI.

**Specs:**
- `docs/superpowers/specs/2026-12-09-pressure-helium-friction-design.md` (project 1)
- `docs/superpowers/specs/2026-12-09-chemistry-design.md` (project 2)

## Global Constraints

- GPU engine only. CPU-engine scenes must not change.
- Nothing changes at normal pressure. A scene without the new materials behaves exactly as before.
- Headless checks: `timeout 60 ./target/release/crucible.exe --gpu-check <scene> <frames>`, with modest frame counts. Never open a window.
- No commits. The user's standing rule is to commit only when asked, so this plan's commit steps are replaced by "leave in the working tree" on branch `pressure-chemistry`.
- Every new behaviour gets knobs, as named consts (env vars where cheap) in one place. The user tunes the feel.
- New materials go in: the `Material` enum, `ALL` and `PROPS` (sim.rs); names (sim.rs); catalog family, category, short code and blurb (catalog.rs); colour (scene.rs `material_color`); `gpu::on_gpu`; and conductivity (electric.rs), where it applies.
- `cargo test --release` must stay at 191 passed with 1 known failure (`a_sleeping_beam_holds_up_what_rests_on_it`, which already failed at e253ad5).

## Review Focus

1. **A plain room-temperature scene** (water, sand, stone, metal at rest) must not warm up or change state. Covered by `restpile` in Task 3, plus Task 1's unit test that 1 atm leaves the boiling point unchanged.
2. **Pressure flicker at a water surface** must not boil or freeze it back and forth. The air reading uses `felt`, which is already smoothed with a dead band, and the ice rule has a release gap. Covered by Task 2's test.
3. **Superfluid in open air** with no wall nearby must not fly up or jitter. Cling acts only within h of a solid, and the film speed is capped. Covered by `heliumcup` in Task 4, which checks that no helium rises above the rim plus 20 units.
4. **One acid drop on a big plate** must stop after `ACID_BITES`, so nothing runs away. Covered by Task 7's test.
5. **Sodium in a large pool** must bang once, not keep exploding. Covered by `sodiumpool` in Task 8, which counts the bursts.

---

### Task 1: Boiling points shift with pressure

**Files:**
- Create: `src/pressure.rs` (pure functions and knobs; add `mod pressure;` in main.rs)
- Modify: `src/thermal.rs` `change_phases`; `src/gas.rs` condensing in `gas_out`
- Test: unit tests in `src/pressure.rs`; bench scene `vacuumboil`

**Interfaces:**
- Produces:
  - `pub const BOIL_SHIFT: f32 = 0.000204;`
  - `pub fn boil_at(boil: f32, melt: Option<f32>, atm: f32) -> f32`: shifted °C, from `1/T = 1/T0 − k·ln P` with `k = BOIL_SHIFT·373.15/T0` (kelvin), never below `melt + BOIL_ABOVE_MELT` (5 °C); P is clamped to at least `THINNEST` (0.01).
  - `pub fn melt_of(m: Material) -> Option<f32>`: the solid→liquid point that leads to this liquid (from the material whose `melt.to == m`).
  - `World::atm_at(i: usize) -> f32`: the larger of the air's `atmospheres(gas.felt[cell])` and `crush_atm(i)` (Task 3; until then 1).

- [ ] Tests:
  - `boil_at(100.0, Some(0.0), 1.0) == 100.0` (±0.01);
  - `boil_at(100.0, Some(0.0), 0.1)` in 42..48;
  - `boil_at(100.0, Some(0.0), 10.0)` in 172..188;
  - `boil_at(100.0, Some(0.0), 0.0001) >= 5.0`;
  - iron (`boil 2862`, `melt 1538`) at 0.1 atm is above 1543 and below 2862.
- [ ] Run `cargo test --release pressure`. Expected: fail (no module).
- [ ] Implement. Two call sites:
  - `change_phases`: for `melt` whose `to.is_gas()`, compare against `boil_at(at, melt_of(m), atm)`; for `freeze` of a gas particle, against the same shifted point less the existing gap.
  - `gas_out` condensing: for each cell, use `boil_at(freeze.at, melt_of(freeze.to), atmospheres(felt[k]))` in place of `freeze.at`.
- [ ] Bench `vacuumboil`: a glass box of 20 °C water with a Vacuum block pumping it. Print the box's atm and its water and steam counts every 30 frames. Expected: water boils as atm falls below about 0.03.
- [ ] Tests pass; `vacuumboil` shows boiling. `sealedboil` still holds liquid a little past 100 °C.

### Task 2: Squeezed water freezes

**Files:** `src/pressure.rs` (knobs), `src/thermal.rs` `change_phases`

- Knobs: `ICE_PRESSURE = 20.0` atm; `ICE_WARMEST = 40.0` °C; `ICE_RELEASE = 0.8` (ice made this way melts again once below 0.8 × `ICE_PRESSURE`, or by the normal rule if warmer than `ICE_WARMEST`).
- Produces: `pub fn pressed_ice(m: Material, t: f32, atm: f32) -> Option<Material>`, which returns `Some(Ice)` for Water at `atm >= ICE_PRESSURE && t <= ICE_WARMEST`. Also `pub fn holds_as_ice(t: f32, atm: f32) -> bool`, which is true while `atm >= ICE_PRESSURE*ICE_RELEASE && t <= ICE_WARMEST` (Ice skips its normal melt).
- [ ] Tests:
  - `pressed_ice(Water, 25.0, 21.0) == Some(Ice)`;
  - `pressed_ice(Water, 25.0, 19.0) == None`;
  - `holds_as_ice(25.0, 17.0)` is true (in the gap);
  - `holds_as_ice(25.0, 15.0)` is false.
- [ ] Implement. Check it in `change_phases` before the normal rules.
- [ ] Bench `piston`: water in a steel cup under a heavy steel block. It lands in Task 3, once contact pressure exists.

### Task 3: Contact pressure, friction heat and squeeze heat (GPU)

**Files:** `src/gpu.wgsl` (binding 21 `work: array<vec2f>`, in `touch_at` and `lambda`), `src/gpu.rs` (buffer, bind group, readback, apply), `src/sim.rs` (a `crush: Vec<f32>` per particle, kept with the particle arrays, i.e. in `retain_particles`, `add`, etc.), `src/pressure.rs` (knobs)

- Knobs:
  - `FRICTION_HEAT`: °C·heat capacity per unit of slid work;
  - `SQUEEZE_HEAT`: per unit of push-apart × mass;
  - `HEAT_MIN`: per-frame work below this gives no heat;
  - `CRUSH_ATMOSPHERE`: contact units per extra atmosphere;
  - `CRUSH_TIME`: 0.1 s smoothing.

  Starting values are set in the bench, then handed over.
- GPU, main `touch` pass only (not `touch_solids`):
  - sliding (kinetic branch): `work.x += mu_k * pen * s` (slid work);
  - every contact: `work.y += pen`;
  - in `lambda`, for liquids: `work.y += max(rho/rho0 − 1, 0) * DIAMETER`.

  `work` is zeroed in `clear` at the frame's first substep only (a `first` flag in Params, using `_e0`).
- CPU, after readback:
  - `heat = FRICTION_HEAT*work.x + SQUEEZE_HEAT*work.y*mass`, applied only where `work.x > HEAT_MIN`;
  - `temp += heat / heat_capacity`;
  - `crush` eases toward `work.y / substeps` over `CRUSH_TIME`;
  - `crush_atm(i) = 1 + max(crush − CRUSH_REST(material), 0) / CRUSH_ATMOSPHERE`, where `CRUSH_REST` is the reading of a settled 30-deep pile, measured in the bench and stored as a const.
- [ ] Bench `restpile`: a stone and sand pile plus a resting steel block, 300 frames. Print the hottest particle's rise. Expected: < 0.5 °C.
- [ ] Bench `scrape`: a steel block dragged across a steel plate at 80 units/s under a heavy block (a constant velocity set each frame). Expected: the contact face warms by ≥ 50 °C over 300 frames.
- [ ] Bench `piston` (from Task 2): with a heavy enough load, part of the water turns to ice.
- [ ] Tests pass; frame time for `restpile` is within 5% of before.

### Task 4: Helium

**Files:** `src/sim.rs` (Helium, LiquidHelium, SuperfluidHelium, SolidHelium), `src/gas.rs` (GASES slot `(Helium, 3, 3)`, HELIUM_LIFT, not CONDENSING… see below), `src/gpu.rs` (`lift_d.w`, Mat `cling`), `src/gpu.wgsl` (cling in `viscosity`), the catalog, colours, `on_gpu`

- Phases:
  - Helium gas ⇄ LiquidHelium at −268.9 °C (shifted by pressure, through Task 1);
  - LiquidHelium ⇄ SuperfluidHelium at −270.97 °C (0.3 °C gap);
  - Liquid or superfluid → SolidHelium only when `atm >= HELIUM_SOLID_PRESSURE` (25) and t < −270, as a `pressure.rs` rule like `pressed_ice`;
  - SolidHelium melts back below 25 × 0.9 atm.
- Helium gas is CONDENSING, so cold air rains out liquid helium.
- Game tuning ("lasts a while"): liquid and superfluid `latent` = 400; conductivity 0.02 of water's; `heat_capacity` 3.
- Superfluid: `liquid` viscosity 0; `mu` 0; new Mat field `cling: f32` (CLING = 600 units/s²) for SuperfluidHelium only.
  - In `viscosity`, for a liquid with `cling > 0`: sum the directions to solid neighbours (kind 2/3, within h) and add `cling * dt` along that sum's direction.
  - Clamp the speed along a surface to `FILM_SPEED` (40 units/s) while touching a solid.
- Mat struct: add `cling` on both sides. The WGSL struct must match the Rust struct's size; pad it to a multiple of 16 bytes (there are 12 f32s now, so add `cling` plus 3 pads).
- [ ] Unit test: Helium at −275 condenses to LiquidHelium; LiquidHelium at −271.5 becomes Superfluid; Superfluid at 30 atm and −271.5 becomes SolidHelium; at 1 atm it stays.
- [ ] Bench `heliumcup`: a glass cup of superfluid helium at −271.5 °C in a 20 °C room, 600 frames. Print helium inside the cup, outside below the rim, and above rim+20. Expected: some outside within 600 frames, none above rim+20, no NaN.

### Task 5: Leaky containers

**Files:** `src/sim.rs` Params `leaky: bool` (default false); `src/hud.rs` settings toggle "Walls leak air"; `src/gas.wgsl` `spread`; `src/gpu.rs` GasParams (`_p0` becomes `leak: f32`); knob `WALL_LEAK = 0.5` per second per solid side, in gas.rs.

- In `spread`: if `G.leak > 0`, an open cell's `held` also decays by `exp(-G.leak * solid_sides * dt)`.
- [ ] Bench `sealedboil` with env `LEAKY=1`: the peak pressure falls over time instead of holding. Without it, the output is unchanged.

### Task 6: Air field f, by merging the source buffers

**Files:** `src/gas.rs` (`f`, `src_f`, SLOTS and GASES grow; `field`/`field_src_mut` index 5), `src/gas.wgsl` (one `src: array<vec4f>` of 6 per cell replaces `srca`…`srce`; add `gf`, `gf2`), `src/gpu.rs` (upload interleaved; readback adds f; READ_BYTES = 8+16*6)

- Bindings must end at 22 or fewer: remove 5 sources, add 1 source and 2 field buffers.
- [ ] Every existing gas bench (`steamcloud`, `hydrogen`, `metalboil`, `airtools`) prints the same as before, within ±1% (run before and after, and keep both outputs in the scratchpad).

### Task 7: Reaction list (chemistry approach A)

**Files:** Create `src/chem.rs`; replace the body of `thermal.rs` `react`; `sim.rs` materials Acid, Sodium, MoltenSodium, Lye, Salt, SaltWater, Chlorine.

- Produces:
  ```rust
  pub enum Out { Same, Gone, Into(Material) }
  pub struct Reaction { pub a: Material, pub b: Option<Material>, pub min_temp: f32, pub rate: f32,
      pub a_to: Out, pub b_to: Out, pub heat: f32, pub gas: Option<(Material, f32)>, pub puff: f32,
      pub flash: f32, pub uses: u8 }
  pub const REACTIONS: &[Reaction];
  ```
  - `uses`: how many times `a` reacts before `a_to` applies, counted in `progress`.
  - `flash`: fire put into the air cell.
- Table:
  - Iron+Water → Rust (30 s, as now);
  - the four alloys (as now);
  - Acid + Iron/Steel/Tin/Bronze/Copper/Sodium: metal Gone; acid uses 3 (`ACID_BITES`) then becomes SaltWater; H2 and heat. Rates are sodium 40, iron 4, steel 3, tin 2, bronze 1, copper 0.3.
  - Acid + Stone/Gravel: rate 0.3, CO2; the stone becomes Gravel, gravel becomes Gone.
  - Acid + Wood/Fabric/String/Coal: rate 1 → Ash, with heat.
  - Sodium + Water: rate 30; sodium → Lye, water Gone; heat 400; H2 1.0; flash 1.0; puff.
  - Sodium/MoltenSodium alone above 300 °C, with air: burns, as a `burn` prop (orange flame) rather than in the table.
  - Lye + Acid: both → SaltWater, heat 60.
  - Salt + Water: Salt Gone, water → SaltWater, rate 2.
  - Sodium + Chlorine (gas, from the air cell): sodium → Salt, heat 300.

  Gas reactants (Chlorine) are read from the particle's air cell, not from neighbours. Chlorine is a grid gas only.
- Materials:
  - Acid: liquid like water, a bit denser, clear green-yellow; boils to Steam at 110.
  - Lye: liquid, clear pale blue; boils to Steam at 105.
  - SaltWater: liquid like water; freezes to Ice at −10; boils at 101 into Salt, putting its steam into the air.
  - Salt: powder, white.
  - Sodium: soft solid grains, silver, light (density 0.97); melts to MoltenSodium at 98.
  - MoltenSodium: liquid, boils at 883 to SteelVapour-like…. **Ruling:** no sodium vapour, it stays liquid (non-goal); its boil is left unset.
  - Chlorine: gas only (`gas: true`), heavy (lift −8), green; a grid slot in field f; not condensing.
- [ ] Unit tests (CPU World, `refresh_neighbors`, call `react` for N frames):
  - acid on a 5×5 steel plate eats at most 3 plate bits per acid particle, and the acid ends as SaltWater;
  - acid next to Glass leaves the glass after 600 frames;
  - Lye+Acid give SaltWater;
  - Salt+Water give SaltWater;
  - iron in water still rusts in about 30 s (±20%);
  - the alloys still form.
- [ ] Conductivity: SaltWater, Acid and Lye at water ×4; Sodium like copper.

### Task 8: Sodium's bang, electrolysis of salt water, checks

**Files:** `src/chem.rs` (flash/puff into the air via `gas.deposit` / `gas.blast`), `src/power.rs` (electrolysis), `src/bench.rs`

- Electrolysis: where water becomes H2/O2 by current, SaltWater becomes Lye and gives Chlorine (in place of the oxygen) and Hydrogen.
- [ ] Bench `sodiumpool`: a 30-particle lump of sodium dropped into a pool. Expected: within 300 frames one burst (the peak pressure jumps once), most of the sodium gone, lye in the pool.
- [ ] Bench `acidplate`: acid poured on a steel plate in a glass dish. Expected: a hole after about 600 frames, the glass intact, H2 in the air.
- [ ] Benches `acidstone`, `lyeacid`, `saltwater`, `brine` (electrolysis), `sodiumchlorine`: each prints its reactant counts at the start and end.
- [ ] Full `cargo test --release`: 191 passed, 1 known failure, plus the new tests passing.

### Task 9: Handover

- [ ] Rebuild; relaunch the play copy (`target\play\crucible.exe`, stderr to `%TEMP%\crucible-err.txt`).
- [ ] A fresh reviewer over the whole diff (code-reviewer prompt, most capable model).
- [ ] A knobs sheet in the closing message: every const, with its value and file:line.
