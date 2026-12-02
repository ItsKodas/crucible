# Stone, glass and molten glass

## Intent

More of the sandbox should behave like real solids: lava that cools should set into rock you
can smash, and sand that melts and cools should become glass that shatters. Molten materials
should thicken as they cool, so flows slow and stiffen before they set.

## Goals

- **Stone**: lava below its setting point becomes stone, bonded into rigid bodies like ice.
  It cracks and breaks into chunks under stress; pieces smashed down to single particles
  (bodies under `MIN_SOLID`) are loose **rubble**: coarse, grippy, granular like sand, drawn
  as stone. Stone melts back into lava when heated.
- **Glass**: sand above its melting point becomes **molten glass**, a liquid of its own;
  molten glass below its setting point becomes glass, bonded into rigid bodies. Glass is far
  more brittle than stone. Fragments too small to be a solid piece turn back into sand.
  Glass re-melts into molten glass when heated.
- **Temperature-dependent viscosity** for both liquids: runny when hot, thickening steadily to
  a near-solid crawl just above the setting point. Molten glass stays thick and stringy over
  a wider range than lava.
- Stone, glass and molten glass can be painted.

- **Every material has a temperature and its molten/frozen forms, as data.** Each material's
  table entry declares what it melts into above a temperature and what it freezes into below
  one, any latent heat (held at the melting point until absorbed), whether freezing needs a
  seed, its viscosity curve if liquid, and its tensile/compressive strength if it bonds into
  rigid bodies. More liquids are expected, and adding one should be a table entry, not new
  rules in code. (Added by the user after the approach was picked.)

## Non-goals

- Sintering rubble or glass dust back together (only snow sinters).
- Making the static Wall material meltable or breakable.
- Mixed-material bodies: bonds only join particles of the same material.

## Approaches considered

1. **Two separate liquids** (picked): lava cools to stone, molten glass cools to glass. Clear
   and predictable, and each liquid gets its own viscosity curve.
2. One lava, cooling speed decides (quenched lava becomes glass like obsidian, slow cooling
   becomes stone). Fun, but loses the sand to glass path.
3. One lava that secretly remembers what it melted from. Simple, but you can't see which is
   which.

## Decided

- Phase points (my calls, tunable): sand to molten glass above 1700 deg C; molten glass to
  glass below 1400; glass to molten glass above 1500. Lava to stone below 1100; stone to lava
  above 1200. (Lava no longer cools into sand.)
- Rigid bodies, stress, crack growth, crack drawing and the sealed-bit rule generalise from
  ice to any bondable material (ice, stone, glass), with per-material tensile and
  compressive strength. Stone: tough. Glass: low tensile strength, brittle.
- Small bodies of stone are rubble; small bodies of glass become sand.
- Rendering: a fourth field for stone, glass and a molten-glass weight. Moving stone gets a
  texture that travels with it (detail speckle, like sand), so it reads differently from
  static walls. Glass is translucent with bright edges. Molten glass uses the lava look with
  a brighter yellow-orange palette.
- Paint keys: stone, glass and molten glass get keys (heat and cool tools move to other keys
  if needed; shown in the overlay and README).

## Left to the builder

Exact strengths, viscosity curves, colours, densities and friction, tuned against new
headless tests (stone slab dropped, glass pane dropped, lava cooling into stone, sand melted
and cooled into glass, viscosity vs temperature).
