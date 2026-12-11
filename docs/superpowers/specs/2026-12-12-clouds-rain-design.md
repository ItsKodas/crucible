# Clouds that gather, then rain: design

## Why

Rain from condensing steam looks wrong in two ways. It falls as hard dashes out of empty
sky, and you never see a cloud form. The user wants to watch it happen: clear steam
rises, turns into a white cloud as it cools, the cloud builds up, and then it rains
from the thick parts.

## How it works today

Steam below its condensing point (90 °C, shifted by pressure) is already meant to show
as cloud: the air picture passes a "cloud" amount to `GAS_FRAG`. Two things undo that:

- **Steam turns into rain wherever it is cool**, at `STEAM_CONDENSE_RATE` (0.2/s), in
  `Gas` condensing (gas.rs). The cloud is spent as soon as it appears.
- **Each 4×4-cell block drops a raindrop as soon as it has gathered one drop's worth**
  (the `budget`). A thin haze spread over the sky therefore rains evenly everywhere.

Each lone drop is then drawn as a hard spray streak (`draw_spray`, render.rs): nearly
opaque, the same width and length for every drop.

## Approaches

1. Change only the drawing: whiter clouds, softer streaks. Rain would still fall
   evenly out of a thin haze.
2. **Chosen: clouds that gather, then rain.** Cool steam stays cloud until a patch is
   dense enough. Only then does it rain, so rain falls from under the thick parts.
   The drawing changes from approach 1 are included too.

## Design

**Condensing (gas.rs, steam only; other vapours unchanged)**
- How fast a cell of cool steam turns into rain depends on how dense it is:
  - Below `CLOUD_DENSE`, a cell hardly rains at all: only a slow drizzle at
    `CLOUD_DRIZZLE`.
  - Between `CLOUD_DENSE` and twice that, the rate climbs smoothly up to the full
    rate.
  - At twice `CLOUD_DENSE` or more, it rains at the full rate.
- The result is that clouds hang at about the dense threshold, and only the parts
  that build past it rain.
- Each block still drops a raindrop once it has gathered one drop's worth, as now.
- **Change from what I said in chat:** thin wisps don't fade away. A thin cloud
  lingers and drizzles slowly instead. Making it vanish would delete water: a sealed
  jar of steam would slowly dry out, and the totals the engine keeps in step would
  stop matching.

**Drawing clouds (`GAS_FRAG`)**
- Cool steam is drawn thicker and whiter than hot steam, with soft puffy edges.
- Hot steam stays a faint, clear haze.
- So you can watch it turn white as it rises and cools.

**Drawing rain (`draw_spray`, water only)**
- Thinner and more see-through.
- Longer streaks, with a tail that fades out behind the drop instead of a solid
  dash.
- Spray thrown up by waves gets the same look.

**Knobs (env vars)**
- `CLOUD_DENSE`: how thick a cloud must get before it rains.
- `CLOUD_DRIZZLE`: how fast thin cloud still rains.
- `RAIN_WIDTH`, `RAIN_ALPHA`, `RAIN_STREAK`: the drops' look.
- `STEAM_CONDENSE`: the full rate (unchanged).

## Not in this

- Splashes where drops land.
- Clouds blocking light or casting shade.
- Any change to other vapours.

## Left to the builder

- The starting values for the knobs. They get tuned with a bench run:
  lava under open sky, counting cloud cells, drops per second, and where the drops
  start.
- The exact shader curve.

## Checks

- Existing condensing and sealed-jar tests still pass.
- A test where a thin, cool haze rains much less per second than a dense cloud
  holding the same total amount of steam.
