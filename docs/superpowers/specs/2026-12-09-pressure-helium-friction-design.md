# Pressure, helium and friction heat (GPU engine)

## Why

Crucible is a falling-sand physics sandbox. The user wants matter to answer to more than temperature:
- squeezing and thinning the air should change what state things are in;
- things rubbing and crushing together should heat up.

The point is play you can set up and watch:
- water boiling in a vacuum box at room temperature;
- a pressure vessel that holds water liquid past 100 °C;
- liquid helium crawling out of its cup;
- metal grinding on metal until it glows.

This is project 1 of 2. Project 2 is chemistry; see `2026-12-09-chemistry-design.md`.

## Goals

1. **Pressure shifts boiling.** Every liquid ⇄ gas change (boiling, and condensing in the air) happens at a temperature that depends on the pressure where it is:
   - lower in thin air;
   - higher when squeezed.
2. **Squeezed water freezes warm.** Water held above a set pressure turns to ice even when warm.
3. **Helium**, as new materials:
   - **Helium gas:** an air amount, very light, so it rises fast.
   - **Liquid helium:** boils at −269 °C.
   - **Superfluid helium:** below −271 °C.
   - **Solid helium:** only exists when squeezed above about 25 atmospheres and colder than −270 °C.
4. **Superfluid creep.** Superfluid helium:
   - has no viscosity and no friction;
   - clings to any solid strongly enough to beat gravity.

   A thin film climbs a container's walls, goes over the rim, runs down the outside and drips off, so an open cup empties itself. This should emerge from the physics, not be scripted.
5. **Friction and squeeze heat.**
   - Two things sliding against each other warm up by how far they slid against friction, and how hard they were pressed.
   - Anything pushed apart hard warms up too, weighted by mass, so heavy metal grinding on metal heats fastest.
6. **Leaky containers (option).** A world setting, off by default, lets pressure seep out of sealed containers through their walls. When it's on, pressure passes through solid cells at `WALL_LEAK` (a knob), so a sealed boiling box slowly relieves itself instead of holding or bursting. When it's off, today's behaviour stays: sealed holds, with only the small `PRESSURE_FADE`. (Asked for by the user.)
7. **Knobs** for every new behaviour, handed over the usual way: env vars where it's cheap, consts otherwise. The user judges feel; the builder does not.

## Non-goals

- A full per-material phase chart (triple and critical points). The user picked the simple shifting rule.
- The CPU engine. GPU engine only, like the material groups before it.
- Changing melting points with pressure, except water's freeze-under-pressure rule and helium's solid.

## Anti-goals (failures even if it "works")

- **Things at rest warming up.** A pile, a resting block or a stack of metal must not creep warmer from the solver's tiny corrections. Only real sliding or a real hit gives heat.
- **Ordinary scenes changing.** At normal pressure every material changes state exactly where it does today.
- **Runaway helium.** Superfluid helium must not jitter, explode, or climb into open air with no wall to hold.
- **Flicker.** Nothing may flick back and forth between states where pressure flickers. Use the already-smoothed `felt` pressure, and keep the existing gap between a change and its reverse.
- **Costly frames.** Ordinary scenes must not get noticeably slower. Frame times today run 3–35 ms (stone scenes are already the slow ones).

## Constraints and current state

- **Pressure** lives in the air grid: `gb.w` per cell, relative to normal air (0 = normal).
  - `World.gas.felt` is that pressure smoothed over `FELT_TIME` (0.1 s), with `FELT_MIN` (2000) taken off either way (`gas.rs`).
  - Units are the game's own, so a new knob is needed: `ATMOSPHERE`, how many units are one atmosphere.
  - Absolute pressure is `1 + felt / ATMOSPHERE`, clamped to a small floor (thin air, not zero).
- **State changes** come from per-material props (`melt`, `freeze`: a `phase(to, at)`).
  - `change_phases` in `thermal.rs` applies them to particles.
  - Gas condensing in the air is done in `gas.rs` (generic over the `GASES`/`CONDENSING` tables, using each vapour's `freeze`).
  - Both places must use the shifted points.
- **The air grid's gas slots:**
  - `d.w` is the last free slot: helium gas goes there, with a strong positive lift like hydrogen.
  - Fields `a`–`e` are otherwise full.
  - The gas pipeline uses 23 of 24 storage bindings. Helium needs no new binding.
- **Contacts** are solved in `gpu.wgsl`.
  - The contact code (`touch` and `touch_solids`, around the `mu_s`/`mu_k` friction lines) knows each pair's overlap push, its sliding and the masses. That is where heat is measured.
  - The heat goes into a new per-particle buffer, which is read back each frame and added as `temp += heat / heat_capacity`.
  - Storage bindings for the particle pipeline: check the count before adding one.
- **Temperatures:** `ABSOLUTE_ZERO` is −273.15 °C (`sim.rs`). Helium works between −273 and −269 °C, so cold handling must not clamp above that.
- **New materials go in all the usual places:**
  - the `Material` enum, `ALL` and `PROPS` (`sim.rs`);
  - the catalog (`catalog.rs`);
  - names;
  - colours (`scene.rs`, `render.rs`);
  - `on_gpu` (`gpu.rs`).
- **Each new behaviour gets a short headless `--gpu-check` scene in `bench.rs`.**
  - Runs are short, under `timeout 60`, with modest frame counts. A long GPU run once froze the user's desktop.
  - No windows are opened for checks.

## Approaches considered

**Pressure → state**
- **A (picked): shift each boiling point by pressure.** Water gets one freeze-under-pressure rule, and helium freezes only under pressure. Cheap, and covers every material at once.
- **B: a full pressure–temperature chart per material.** More data per material for little visible gain. Rejected.

**Friction heat**
- **A (picked): measure it in the GPU contact solve**, from slip against friction plus push-apart, weighted by mass.
- **B: estimate it on the CPU from neighbour velocities.** It misses heavy loads and is slower. Rejected.

**Superfluid creep**
- **A (picked): no viscosity, no friction, strong cling to solids**, so the film behaviour emerges.
- **B: scripted walking up walls.** Rejected, because it's not emergent and fails on odd shapes.

## Design decisions (made with the user)

- **Weight counts as pressure (user's choice).** Each particle feels two things, and the larger sets its phase:
  - the air pressure in its cell;
  - its own contact pressure: how hard it is pressed by what's around and on top of it, measured in the GPU contact solve (summed push-apart per substep, over mass, smoothed over a few frames like `felt`), in atmospheres through its own knob `CRUSH_ATMOSPHERE`.

  A heavy piston on water can freeze it, and a crushed cup of helium can go solid. Depth under water adds pressure the same way, so a deep pool boils a little hotter at the bottom. A resting pile must not read as crushed enough to change state (`CRUSH_ATMOSPHERE` is tuned so ordinary stacking stays near 1 atm).
- **Helium lasts in a warm scene (user's choice).** Helium is game-tuned: a very large latent heat and very slow heat exchange with the air and its neighbours. A painted cup of superfluid survives long enough in a room-temperature world to creep up and over the rim, then slowly boils off. Boiled-off helium puffs gently into the air, not as a pressure blast.

- **Boiling-point shift** follows the real shape (Clausius–Clapeyron): `1/T = 1/T0 − k·ln(P)`, with T in kelvin and P in atmospheres.
  - A single knob `BOIL_SHIFT` (k) is tuned so water boils near 45 °C at 0.1 atm and near 180 °C at 10 atm.
  - It applies to every liquid→gas boil and every gas→liquid condense.
  - The existing gap between boil and condense stays.
  - *(My call, from the reviewer:)* k is scaled per material by `T_water / T0` (Trouton's rule), so every material shifts by about the same share of its own boiling point. One k for all would send molten iron to vapour at 530 °C in thin air, and stop metals boiling at all above about 5 atm. Water is unchanged by this.
  - *(My call:)* a shifted boiling point never drops below the material's melting point plus a small gap. Melting always comes first.
- **Water under pressure:** above `ICE_PRESSURE` atmospheres, water at or below `ICE_WARMEST` °C freezes to ordinary `Ice`. Released, it melts again at the normal rule.
- **Helium phases:**
  - Helium gas condenses to liquid at about −269 °C (shifted by pressure).
  - Liquid ⇄ superfluid at −271 °C, with a small gap.
  - Liquid or superfluid freezes to solid helium only above `HELIUM_SOLID_PRESSURE` (25 atm) and below −270 °C. Solid helium melts again when pressure drops below that.
- **Superfluid behaviour knobs:**
  - `CLING`: pull toward nearby solids;
  - `FILM_SPEED`: how fast the film may run.
  - Viscosity and friction are zero.
- **Heat knobs:**
  - `FRICTION_HEAT`: heat per slip × press;
  - `SQUEEZE_HEAT`: heat per push-apart × mass;
  - `HEAT_MIN`: contacts below this much work give no heat (the rest-pile anti-goal).

## Left to the builder

- Where exactly in the contact code to measure work, and the formula's units, as long as goals 5 and the anti-goals hold.
- Whether superfluid cling is a new pass or folded into the existing liquid or adhesion code.
- Helium's colours, and its gas lift value.
- Scene layouts for the checks:
  - a vacuum box of water;
  - a sealed boiling box;
  - water crushed under a heavy piston;
  - a cup of superfluid helium;
  - two steel blocks scraped together;
  - a resting stone pile that must not warm.
