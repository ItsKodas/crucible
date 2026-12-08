# Chemistry (GPU engine)

## Why

Crucible is a falling-sand physics sandbox. The user wants things to react with each other: "acids eating through metal, sodium exploding in water". They want this across the materials the game already has, plus new ones.

The point is set-ups you watch unfold:
- acid poured on a steel plate fizzing a hole through it;
- a lump of sodium dropped in a pool skittering, spitting, then going bang.

This is project 2 of 2, built after `2026-12-09-pressure-helium-friction-design.md`.

## Goals

1. **One reaction list (approach A)** that all chemistry goes through.
   - Each entry gives:
     - the two materials that touch (or one material on its own);
     - the lowest temperature it needs;
     - its rate (chance per second per touching pair);
     - what each side becomes (another material, nothing (used up), or unchanged);
     - heat given off or taken in;
     - gas let into the air and how much;
     - a pressure puff;
     - a sound.
   - It runs once a frame over touching neighbours, like `react` in `thermal.rs` does today.
2. **Existing rules move into the list:** iron rusting in water, copper + tin → bronze, iron + coal/coal dust/ash → steel. Their behaviour stays the same.
3. **New materials and reactions** (agreed with the user):
   - **Acid** (liquid):
     - eats metals: the metal is used up, and the acid gives off hydrogen and heat as it's spent into salt water;
     - fizzes on stone and gravel, giving off CO2 and wearing them away;
     - chars wood, fabric, string and coal (to ash, with heat);
     - leaves glass, ceramic, wax and rubber alone, so glass holds it.
   - **Sodium** (soft solid metal):
     - in water it becomes lye and gives off hydrogen and a lot of heat;
     - the heat lights the hydrogen, so it bangs;
     - it skitters on the surface;
     - it can burn in air with an orange flame;
     - it melts low (about 98 °C).
   - **Lye** (liquid, sodium hydroxide in water): lye + acid → salt water + heat.
   - **Salt** (powder):
     - salt + water → salt water (it dissolves);
     - salt + chlorine relation: sodium + chlorine → salt + heat.
   - **Salt water** (liquid):
     - freezes colder (−10 °C);
     - carries current;
     - boiled off, it leaves salt behind;
     - current through it gives chlorine at the + pole and hydrogen at the −.
   - **Chlorine** (gas): green, heavy (it sinks and pools).
4. **Speed sets the drama.** How fast acid eats each metal follows how reactive it is:

   sodium ≫ iron > steel > tin > bronze > copper (very slow).
5. **The reaction list is the tweak sheet** handed to the user: rates, heats and gas amounts, as named consts in one place.

## Non-goals

- Property-based or emergent chemistry (approach B), and running reactions on the GPU (approach C). C is only worth doing later if the CPU pass measures slow.
- Burning stays in `burn.rs`. It's combustion against the air's oxygen field and is already its own system.
- Concentrations or mixing ratios: a particle is acid or it isn't.
- Toxicity or damage to anything living.

## Anti-goals

- **Nothing changes in scenes without the new materials.** Same results, and no measurable slowdown.
- **Acid must not dissolve its container** (glass, ceramic, wax, rubber), and must not eat through stone so fast that a stone basin is useless. Stone wears slowly.
- **Sodium in water must bang, not fizz quietly.** It also must not wipe out the scene: one lump makes one sharp bang.
- **No runaway reactions** from one stray particle filling the screen with gas.

## Constraints and current state

- `react` in `thermal.rs` already walks touching neighbours (within 1.3 diameters) using the GPU engine's fresh neighbour lists. It is called from `gpu_heat` in `sim.rs`. The new list replaces its body.
- **Materials that change kind drop stale links and bonds:** see `drop_stale_bonds`, as rusting does now.
- **Gas goes into the air grid** as amounts. Hydrogen and CO2 already have slots.
  - Chlorine needs a slot, and none is free once helium takes `d.w` in project 1.
  - The gas pipeline uses 23 of 24 storage bindings, so adding field `f` (chlorine, plus three spare slots) needs bindings freed first.
  - My call: merge the per-field source buffers (`srca` … `srce`) into one, which frees four.
- **Electrolysis** exists in `power.rs` (water → H2/O2 by current). Salt water adds a second outcome there.
- **Conductivity** is set per material in `electric.rs`. Salt water, acid and lye conduct well.
- **Explosions:** hydrogen in air with heat already explodes through the existing fire/burn code. Sodium's bang should come from lighting its hydrogen, not from a special explosion.
- **New materials go in all the usual places:**
  - the `Material` enum, `ALL` and `PROPS` (`sim.rs`);
  - the catalog;
  - names;
  - colours;
  - `on_gpu`;
  - the conductivity table;
  - light optics, where clear (acid, lye and salt water are clear liquids).
- **Checks:**
  - Each reaction gets a short headless `--gpu-check` scene in `bench.rs`, under `timeout 60` with modest frame counts (the user's machine froze once on a long run).
  - No windows are opened.
- **Commits:** commit only when the user asks.

## Approaches considered

- **A (picked): a data-driven reaction list on the CPU.** Exact tuning, one place to tweak.
- **B: reactions from material properties** (acidity, reactivity). More emergent, but harder to steer. Rejected.
- **C: A run on the GPU.** Faster for huge scenes, but much more machinery. Deferred.

## Calls made after the builder check (mine, for the user to check)

- **Order:** project 1 lands first. So this plan starts by merging the gas source buffers and adding field `f` for chlorine.
- **Sodium's bang:** the reaction puts its heat (and a flash of fire) straight into the air cell where it happens. That lights the hydrogen it just let out at once. Hydrogen's own behaviour doesn't change, so existing hydrogen scenes stay the same. One lump means a brush dab of roughly 20–60 particles, and gives one sharp bang.
- **Electrolysis of salt water** leaves lye behind, so it chains on: that lye can then neutralise acid.
- **Acid strength:** one acid particle can eat several metal particles (`ACID_BITES`, about 3) before it's spent into salt water. A small puddle can then hole a thin plate. This needs a per-particle counter (the existing `progress` vector) and a "uses" column in the list.
- **Materials not named** (brick, mortar, sand, rust, ice, battery and lamp casings) are left alone by acid. Brick basins hold.

## Left to the builder

- The exact numbers (rates, heats, gas amounts) for each entry, tuned in the check scenes. The user tunes the feel afterwards.
- Colours, densities, heat capacities and freeze/boil points for the new materials (sensible real-world-ish values).
- How sodium "skitters":
  - fine if it comes from its hydrogen pushing on it (pressure and wind already push particles);
  - otherwise a small kick on reacting.
- Check scenes:
  - acid on a steel plate in a glass dish;
  - acid on stone;
  - sodium dropped in a pool;
  - lye + acid;
  - salt into water;
  - electrolysis of salt water;
  - sodium in chlorine.
