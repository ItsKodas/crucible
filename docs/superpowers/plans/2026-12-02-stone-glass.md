# Stone and Glass Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add stone (from cooled lava), glass (from cooled molten glass) and molten glass (from melted sand) as materials, with rigid breakable stone/glass bodies and temperature-dependent liquid viscosity.

**Architecture:** Three new `Material` variants. The ice rigid-body code in `rigid.rs` is generalised from "ice" to "bondable materials" (ice, stone, glass) with per-material strengths; bonds only join equal materials. Phase changes and a viscosity curve live in `thermal.rs`/`sim.rs`. Rendering adds a fourth field.

**Tech Stack:** Rust, glam 0.27, macroquad 0.4 (GLSL), rayon.

**Spec:** `docs/superpowers/specs/2026-12-02-stone-glass-design.md`

## Global Constraints

- Phase points: sand -> molten glass above 1700 C; molten glass -> glass below 1400; glass -> molten glass above 1500; lava -> stone below 1100; stone -> lava above 1200. Lava no longer turns into sand.
- Bonds only join particles of the same material. Only snow sinters.
- Small bodies (< `MIN_SOLID`): stone = rubble (granular, grippy, drawn as stone); glass = turns into sand.
- Wall stays static and unmeltable.
- Existing thermal/rest tests must keep their behaviour (ice beams, icebergs, snow, boil, float).

## Review Focus

- Molten glass/lava painted next to existing stone/glass: setting particles bond to touching same-material solid, never to ice or the other material.
- Glass fragments turning to sand while still inside a body's neighbour lists: no stale bond indices (drop bonds of particles whose material changed).
- Rubble resting in piles: must sleep and stay put like sand, not jitter.
- Very hot molten glass vs cooling edge: viscosity stays within 0..1 (XSPH stability).
- Ice-specific constants (latent heat, sintering, snow look) must not leak into stone/glass.

---

### Task 1: Materials, phase changes, viscosity curve

**Files:** Modify `src/sim.rs` (enum, `ALL`, `name`, `PROPS`, `spawn_temp`, `is_fluid`, `update_velocities` viscosity), `src/thermal.rs` (`change_phases`, docs), `src/scene.rs` (`color`), `src/bench.rs` (new thermal cases).

**Interfaces:**
- Produces: `Material::{Stone, Glass, MoltenGlass}` (= 6, 7, 8); `Material::is_bondable(self) -> bool` (Ice | Stone | Glass); `fn liquid_viscosity(m: Material, temp: f32) -> f32` in `sim.rs` (pub(crate)), returning the XSPH coefficient in 0..=0.98.
- Lava: hot (>= 1900) 0.35, rising to 0.97 at its set point 1100. Molten glass: 0.5 at >= 2000, rising to 0.98 at 1400 (wider thick range: curve exponent 0.6 vs lava 1.5). Water unchanged.

- [ ] Step 1: unit tests in `sim.rs` `#[cfg(test)]`: `liquid_viscosity(Lava, 1900.0) < 0.4`, `liquid_viscosity(Lava, 1110.0) > 0.9`, monotonic over 1100..2000; molten glass at 1700 thicker than lava at 1700; water returns its fixed 0.1.
- [ ] Step 2: `cargo test` fails (no function / variants).
- [ ] Step 3: implement variants, props (stone inv_mass 1/2.6, mu 0.8/0.6, conductivity 1.2; glass inv_mass 1/2.5, mu 0.4/0.3, conductivity 1.0; molten glass inv_mass 1/2.4, conductivity 1.0), spawn temps (molten glass 2000), phase rules from Global Constraints, `liquid_viscosity` used in `update_velocities`.
- [ ] Step 4: thermal bench cases `lava-cool` (lava pool cools: stone > 0 after 10 s) and `sand-glass` (sand heated for 3 s then left: glass > 0 at 10 s). Run `cargo test` and `particles --thermal` with `P_ONLY=lava-cool` / `sand-glass`; expect counts > 0.
- [ ] Step 5: commit.

### Task 2: Rigid bodies for any bondable material

**Files:** Modify `src/rigid.rs`, `src/sim.rs` (friction/sleep use loose-solid helpers), `src/thermal.rs` (bond newly set stone/glass), `src/bench.rs`.

**Interfaces:**
- Consumes: `Material::is_bondable`.
- Produces: `Bodies::is_loose(i, m) -> bool` (bondable and not in a body of >= MIN_SOLID; replaces `is_snow`), `World::is_solid(i) -> bool` (replaces `is_solid_ice` for rigid logic; `is_solid_ice` kept for ice-only callers), `World::bond_set(&mut self, set: &[usize])` (generalised `bond_frozen`: bonds each to touching same-material particles), per-material `(tensile, compressive)` from `Params` (`stone_tensile 20000, stone_compressive 200000, glass_tensile 1500, glass_compressive 80000`), `World::shatter_glass()` (loose glass -> sand, dropping its bonds).
- All "ice mass" unit uses become the body's own material mass; crack faces, crack contacts, snow mask, rigid contact inverse masses compare same material.
- Loose stone friction (rubble) = sand's; loose stone sleeps like sand.

- [ ] Step 1: thermal bench cases `stone-drop` (stone slab dropped from height breaks into several bodies, max solid speed < 5 at 10 s) and `glass-drop` (glass pane dropped from moderate height: more bodies than stone, sand count > 0 at 10 s), `stone-rest` (stone block on floor: 1 body, no bonds lost).
- [ ] Step 2: run them; expect failures (no bonding for stone/glass).
- [ ] Step 3: generalise.
- [ ] Step 4: run all thermal cases; ice cases unchanged in behaviour (beam-short holds, beam-long cracks, iceberg-low holds); new cases pass.
- [ ] Step 5: commit.

### Task 3: Rendering, paint keys, docs

**Files:** Modify `src/render.rs`, `src/app.rs`, `README.md`.

**Interfaces:** Fourth field: R = stone (bodies and rubble), G = glass, B = molten-glass weight. Detail buffer also stamped by stone. New shaders `ROCK_FRAG` (moving speckle texture, bevel) and `GLASS_FRAG` (translucent green-tinted, bright rim, sheen); `LAVA_FRAG` reads field 4 to shift molten glass toward yellow-orange. Crack lines drawn on stone and glass too (dark for stone, white for glass).
- Keys: 1-9 paint Sand, Water, Wall, Ice, Steam, Lava, Stone, Glass, Molten glass; H heat, F freeze (cool).

- [ ] Step 1: screenshots via `--shot` of new scenes `--scene stone` (lava basin cooling + stone slab drop) and `--scene glass` (sand pile under heat lamp + glass pane drop).
- [ ] Step 2: implement; check screenshots read as stone, glass and molten glass.
- [ ] Step 3: README controls and material/phase docs.
- [ ] Step 4: run `--thermal` and `--rest`; relaunch play build; commit.
