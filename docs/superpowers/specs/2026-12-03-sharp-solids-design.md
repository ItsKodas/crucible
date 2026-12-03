# Sharp solids: design (short)

## Intent

The user said: "I feel things have too bubbly of a look, at least for things like wood, stone,
metal etc. Can we make it look more realistic?" And, on the options: "I was hoping things could
look sharp and jagged depending on what happened to it".

Every particle is drawn as a soft blob about three particles wide, and the blobs merge into one
shape (metaballs). That gives solids lumpy, rounded outlines, and their cracks blur shut.

## Approaches

- **A mesh over what is joined (chosen).** A solid is drawn as triangles between the particles
  that are still joined: rigid bonds, metal links between neighbours, and walls next to each
  other. Freshly made faces are straight and sharp. A crack or tear is a real gap, with the
  zig-zag edge of the break.
- **Tighter blobs.** This is cheap, but it is still scalloped and rounded. It doesn't do "jagged
  depending on what happened".
- **Square pixels, like Powder Toy.** Not realistic.

## Design

- **What is meshed:**
  - Wall, stone, glass, solid ice (not snow), wood, and the metals (iron, steel, copper, tin and
    bronze).
  - Liquids, powders, gases and the soft materials (rubber, wax, string, fabric) stay blobs.
- **How they join:**
  - **Rigid solids:** two particles are joined while their bond holds.
  - **Metal:** joined while their nearest-neighbour link holds.
  - **Walls:** joined when they sit side by side.
- **The mesh:**
  - Every three mutually joined particles make a filled triangle.
  - Along the outline, each edge on the outside is pushed out by about a particle's radius, so
    the solid covers its particles.
  - Each outline corner gets a small fan, so corners stay sharp, rounded by at most a radius.
- **Bevel:** the outline band shades from full inside to half at the rim, so the existing
  shaders' edge lighting gives a narrow chiselled bevel, and the rim itself is a hard edge.
- **Jagged edges, by what happened:**
  - Broken or torn edges follow the break, which runs in a zig-zag along the particles.
  - On top of that, each material roughens its outline by its own amount (per particle, fixed):
    stone a lot, wood some, ice and walls a little, metal barely, and glass not at all.
- **Loose bits:** a meshed material's particle that is joined to nothing (rubble, grit, shavings)
  is an angular chip: a small hexagon, turned at random. It is no longer a round blob.
- **Unchanged:** the textures (grain, speckle), colours, heat glow, charring and the shaders.
  Only what goes into the solids' fields changes.

## Added after: breaks remember they broke

The user said metal didn't look right: "sharp and jaggered when broken but smooth and clean when
in a good structure".
- **The world remembers breaks:** it keeps the ids of the particles a bond or link tore off
  (`World::torn`). The record is undone by undo, and cleared when a particle melts.
- **On a break:**
  - The outline sits a little further in, and each edge grows a tooth: a sharp point of its
    own length and lean, fixed for that pair of particles. Glass and wood get long teeth,
    metal medium, ice and stone short.
  - Notches are never filled on a break.
- **Loose bits:** metal, glass, wood and ice are pointed 3- to 4-point shards. Stone is a
  5-point chip.
- **Intact metal** stays smooth and clean.
- **Demolition scene and `--blast x,y[,power]`:** a scene of things to break, and a flag that
  sets off a blast one second into a screenshot run.

## Left to the builder

The exact widths and roughness amounts.

## Checks

Screenshots of:
- a broken stone wall;
- a bent and torn metal bar;
- split wood;
- the walls.

The full test suite must still pass (rendering isn't covered by tests).
