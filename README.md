# Particles

A 2D physics sandbox prototype in Rust. Sand, water, ice, steam, lava, stone, glass, molten glass,
wood, oil, fire, smoke, ash, gunpowder, TNT, string, fabric, rubber, wax and metals (iron, steel, copper, tin, bronze) are
position-based dynamics particles with real mass, momentum and temperature. Every material has a temperature and a molten or
frozen form.

## Run

```powershell
cargo run --release
```

The sidebar on the left has clickable buttons for everything: the material palette, tools (heat, freeze, erase, fling, drag, wind, blast), brush shape and size, undo/redo, play/pause/step, reset/clear, quality, view mode and the test scenes. Each mouse button has its own tool, as in Powder Toy: click a material or tool with the left, right or middle button to put it on that button. Their outlines and the line at the top show which is which (left red, right blue, middle green; by default sand, erase and fling). Every button also has a key (keys set the left button's tool):

| Input | Action |
|---|---|
| Left / right / middle mouse | Use that button's tool |
| Shift + drag | Straight line: the brush swept from where you pressed to where you let go (shown while held) |
| Ctrl + drag | Rectangle from where you pressed to where you let go |
| Tab | Brush shape: circle / square / triangle |
| Ctrl+Z / Ctrl+Y (or Ctrl+Shift+Z) | Undo / redo the last stroke, scene load or clear (this also rewinds the simulation since) |
| 1-9 | Paint sand / water / wall / ice / steam / lava / stone / glass / molten glass (wood, oil, fire, smoke and ash from the palette) |
| H / F / E / G / D | Heat / freeze / erase / fling / drag tool (drag carries whatever is in the brush and holds it up) |
| W / B | Wind tool (blows air along your stroke, and keeps blowing that way while held still) / blast tool (a burst of pressure on each click, which spreads out as a blast wave) |
| M | Mic tool: click to place the microphone (click or drag again to move it) and hear the world |
| Mouse wheel | Brush size |
| Up / Down | Substeps (quality vs speed) |
| Space | Pause (`.` steps one frame while paused) |
| R / C | Reset the current scene / clear |
| V | Toggle smooth rendering / plain squares |
| T | Heat view (everything coloured by temperature) |
| S | Stress view (every bond in ice, stone and glass: red = tension, blue = compression, brighter = nearer breaking) |
| A | Air view (pressure tinted red above the open air's and blue below, and the wind as streaks, longer and brighter where it is faster) |

**World options** (the WORLD section of the sidebar):
- **Edges:** *Walls* (a solid box, as before), *No edge* (no border: whatever leaves the world is gone, and the air is open all round) or *Loop* (the world wraps round: leave one side and come back on the other). Air, wind, pressure waves and heat all carry on across the join, and solid pieces cross it in one piece.
- **Gravity:** *Gravity* (down), *Floating* (none: things stay where they are put and drift) or *Radial* (everything falls towards the middle, like a little planet). Hot air, steam and smoke rise against whichever way gravity pulls.
- **Pump power:** how hard Pump and Vacuum blocks work, from a tenth to ten times the usual (both the pressure they reach and how fast they get there).
- **Sound:** on or off, the volume, and a level meter (see Sound below).
- **Time:** how fast the world runs, from 0.05× (slow motion) to 2×. Below 1× each frame takes a smaller step, so slow motion is the same physics in finer steps, not a stutter; above 1× extra steps run each frame.

Start with `--loop` or `--void` edges, or `--radial` or `--floating` gravity, too.

Start in a test scene with `--scene smash|steam|beam|snow|stone|glass|erosion|fire|wood|wind|pressure|workshop|foundry` (add `--air` to start in the Air view).

**Palette.** The materials are in six tabs: Powder, Liquid, Gas, Solid, Metal and Special. A tab with a material on one of the mouse buttons is marked.

**String, fabric and rubber** (`src/soft.rs`). These are tied together by links rather than set solid. String ties each bit to at most two others, so it hangs as a rope or chain; fabric ties in a woven pattern, so it drapes and folds; rubber is tied every way, so it squashes and bounces back. String and fabric only pull (they go slack instead of pushing). Every link snaps if stretched too far, so a hard enough jerk breaks a rope. Tied to a wall, string and fabric hang from it, and a solid piece tied to a hanging rope hangs from the rope. They burn and melt like anything else.

**Metals.** Iron, steel, copper, tin and bronze are heavy solids that bend instead of cracking. Each particle is held both by its piece's rigid shape and by its own small cluster (itself and what it is bonded to), so a metal piece can flex; strained past its yield, a bond takes on its new length and the piece keeps the dent or the bend. A knock dents it, a weight landing on a beam bends it, a bar dropped across a post folds over it, and the Drag tool bends metal instead of carrying it whole: grab the middle of a bar and pull. Copper and tin bend most, steel least. Hot metal is softer: as it nears its melting point it holds its rigid shape less and yields sooner, so red-hot steel sags under its own weight and is easy to bend. Metal tears only once it has been bent further than it can take (copper and tin take a lot, iron and bronze less) or is wrenched apart. The brushed texture is stamped per particle and turns with the piece, following a bend. Copper conducts heat fastest. Each melts into its molten form (glowing, glossy) and casts again when it cools. Molten copper and molten tin that meet make bronze; molten iron with ash (carbon) makes steel. Iron left in water slowly rusts into a red-brown powder.

**Wax** melts at about 62 °C into a liquid that floats on water, and sets again as it cools.

**Surface tension.** Liquids pull on each other where they meet (water, lava, molten glass and molten metal most strongly; oil not at all), so drops round up, thin streams bead into droplets and small puddles hold together instead of spreading to a film.

**Sound** (`src/sound.rs`, `src/audio.rs`). Place a microphone with the Mic tool and the world comes out of your speakers. Things make sound where they happen: impacts by what hit (a thud for stone, sand and wood, a clang for metal, a tink for glass and ice, a splash for liquids), bonds cracking and ropes snapping, blasts and explosives, fire crackling, liquids boiling and pumps humming. The sound travels to the mic over a grid of its own (the air's cells) as waves at the simulation's speed of sound, the same as the visible blast waves: far things arrive late and quiet, solids reflect sound and muffle what goes through them, it leaks through gaps and rings round sealed spaces, and the mic hears in stereo by the way the sound arrives. What reaches the mic drives a synthesizer (noise through resonators tuned to each material, then a soft limiter, so nothing clips). Slow motion slows the sound and lowers its pitch, as does a heavy scene that slows the game down; pausing fades it out. With no mic placed none of this runs. Start with a mic in place with `--mic x,y` (world units).

The Workshop scene has a weight on a rope, a fabric banner, a rubber ball, steel and copper beams struck by stones and a copper bar over lava. The Foundry scene has pools of molten copper and tin, molten iron and ash, molten wax and iron in water.

**Fire.** Wood and oil burn where they touch air once they are hot enough (oil catches more easily). Burning, they heat themselves, use up their fuel and feed flame and heat into the air on their open side: wood chars, weakens and crumbles to ash, oil burns away. The flames are a real flame simulation: the air over the world is a grid fluid (`src/flame.rs`) carrying heat, flame and a little smoke, where hot air rises and swirls (vorticity confinement), stays incompressible (a pressure solve) and flows around solids and liquids. Hot air heats what it flows over, so fire climbs; lava sends up heat without flames. Fire eats into wood from the outside, buried fuel only smoulders, and water puts fires out (boiling soaks up a lot of heat, and wet wood can't burn). Wood floats, and oil floats on water as a slick.

**Air.** There is air everywhere (`src/air.rs`): a coarse, always-on grid fluid over the whole world, two units to a cell. Particles and air push each other. Wherever particles fill a cell, that cell is an obstacle moving at their average speed, so a falling block shoves the air out of its way and draws it in behind, and the air flows around piles and walls. In return the air drags particles towards its own speed, each material by how much the wind catches it: smoke, steam and sparks go where the air goes, ash and snow drift, sand only moves in a strong wind, and water and rock hardly notice. Inside a solid piece the air moves with the piece, so only its surface feels the wind, and a block of ice isn't blown about like snow. A wind strong enough to matter keeps grains from falling asleep, so it can pick them up. Fire's heat lifts the air into a rising column that carries smoke and sparks, and the wind carries the flames in turn (the fine flame grid follows the coarse air where it holds heat, flame or smoke), so they lean in a breeze. When nothing moves and nothing is hot the air is skipped, so a scene at rest costs nothing extra.

**Pressure.** The air also holds pressure (`src/air.rs`), which travels as waves at a slowed speed of sound. A blast sends a front outward that bounces off walls; a sealed space keeps its pressure, or its vacuum, for as long as it stays sealed, and air rushes out of (or into) any hole until it evens out. Out in the open, pressure soon spreads away. Pressure pushes on surfaces, so a wall with high pressure on one side is pushed across and cracks: a glass box with a **Pump** (a fixed block that pumps air in) sealed inside bursts, one with a **Vacuum** (which sucks air out) caves in. Gas made inside things pushes outward: water boiling in a sealed jar builds pressure until the jar bursts, and explosives give off a burst of gas. **Gunpowder** carries its own oxygen and burns through a pile (or along a trail laid as a fuse) in a fast rush from where it was lit, throwing what lies on it. **TNT** is a solid charge that goes off all at once when heated or hit by a strong enough blast, which also sets off TNT nearby. The Pressure scene has one of each to try. The pressure under the cursor shows at the bottom of the sidebar.

**Wood grain.** Wood has a grain along its longest axis when placed (a plank's runs its length). Bonds along the grain are strong fibres and bonds across it are weak and also give way when the layers slide past each other, so wood splits lengthwise and splinters instead of cracking into chunks like stone. The grain is drawn as streaks that turn with the wood.

**Erosion.** Water flowing past stone wears it, by how fast it moves (still water does nothing). Worn surface stone breaks off as rubble, and rubble tumbling in the flow wears into sand that the water carries away, so a stream slowly carves channels and undercuts rock until it falls.

The bottom of the sidebar shows FPS, the particle count, and the material and temperature under
the cursor. F3 (or Show stats) adds timings and per-material counts over the world. `--no-ui`
hides the sidebar.

## How it works

### Simulation (`src/sim.rs`)

Each 60 Hz frame is split into substeps (12 by default). Every substep:

1. **Integrate**: apply gravity (steam has negative gravity and drag, so it rises) and the pull of the wind (air drag is towards the air's velocity, worked out once per frame) and predict positions. Under water, steam counts as heavy as water in the liquid solve, so the pressure that holds the water up lifts bubbles at any depth.
2. **Neighbours**: rebuild the spatial grid and a per-particle neighbour list that every later pass reuses.
3. **Liquids** (water, lava, molten glass): Position Based Fluids (Macklin & Müller 2013). Each liquid particle has a density constraint. Solids count towards it, so liquids push on solids and solids push back.
4. **Contacts**: non-penetration for any pair that involves a solid, solved Gauss-Seidel style so piles support themselves. Grid cells are coloured 3×2 so cells of one colour can run in parallel.
5. **Ice bodies** (`src/rigid.rs`): bonds strained too far by this substep's contacts snap, then every bonded group is pulled back to its rigid shape by shape matching (Müller et al. 2005).
6. **Velocity**: derived from the position change, plus XSPH viscosity for liquids. Lava and molten glass thicken as they cool: runny when hot, a slow crawl just above setting, and thick liquids grip what they flow over. Rigid bodies get one shared velocity each.
7. **Friction**: Coulomb friction on velocities, limited by how hard each contact pushed (as in Müller et al. 2020's XPBD rigid bodies).
8. **Sleeping**: dry sand that has been slow and held up by solids for half a second is held still until something pushes it.

Corrections are split by inverse mass, so momentum is conserved: heavy sand sinks through water, ice floats, and water jets shove sand.

### Temperature (`src/thermal.rs`)

Once per frame, heat flows between touching particles based on each material's conductivity and heat capacity, and exposed surfaces drift towards room temperature (20 °C). Then phase changes. These come from each material's entry in the material table in `src/sim.rs` (what it melts and freezes into, latent heat, viscosity curve, strength), so a new material is a new table entry:

| From | To | When |
|---|---|---|
| Water | Ice | below 0 °C, but only next to ice, a cold solid or the box wall, or below −10 °C. Ice grows inward from cold surfaces as a freezing front. |
| Ice | Water | after absorbing its latent heat. It holds at 0 °C while melting, so icebergs last. |
| Water | Steam | above 100 °C (steam condenses back below 90 °C) |
| Sand | Molten glass | above 1700 °C |
| Molten glass | Glass | below 1400 °C (glass re-melts above 1500 °C) |
| Lava | Stone | below 1100 °C (stone melts back into lava above 1200 °C) |

Walls never melt.

### Ice, stone and glass (`src/rigid.rs`)

Ice, stone and glass bond to touching particles of the same material when they set or are painted. Each connected group of bonds is one rigid body that floats, tumbles and can be flung. Stone is tough; glass is brittle and its cracks run fast. Bits too small to be a solid piece are loose: loose ice is snow, loose stone is rubble (coarse and grippy, like sand), and glass grit looks glassy but wears into sand as it tumbles and rubs. Fresh stone and glass stay soft while hot: they don't crack, and touching hot pieces weld together.

**Stress.** Once per frame, each body works out the force in every bond, the way a truss is analysed:
1. Measure the outside forces on each particle (gravity, contacts, water, floor), smoothed over 0.08 s so a gentle landing isn't an infinite force. The pushes say where force acts; their total is scaled each substep to the body's actual change in momentum, because contact pushes alone over-count badly where shape matching fights them.
2. The body moves as one rigid piece, so whatever force a particle needs beyond its own outside force must come through its bonds.
3. Solve the spring network for each bond's tension or compression (conjugate gradients, warm-started each frame, with more steps for bigger and longer bodies; a solve that hasn't converged never snaps anything).
4. Average the bond forces around each particle into a stress tensor, and judge each bond by the normal stress across the plane square to it. (Single bond forces mislead: squashing a triangle of bonds stretches its base, so a block that was only pressed down used to crack everywhere.)

Bonds past their limit snap. Ice is 15× weaker in tension than in compression, and each bond's strength varies ±30%. New cracks start in only one or two places per round; everything else that snaps must be at the tip of an existing crack, where stress concentrates. So breaks grow into running cracks, drawn as thin pale lines, instead of scattering. A long bar sags and cracks in the middle, a heavy load breaks it where it lands, and a hard landing sends cracks up from the impact and splits a block into a few big chunks. Loose bits sealed inside solid ice are drawn as ice and soon sinter back in.

**Sintering.** Snow that is below freezing, nearly still, packed tight and pressed by enough weight above it slowly turns back into ice, faster the deeper it is buried: deep snow, or snow under a block of ice, refreezes over some seconds, while the loose surface stays powder.

When bodies hit the floor, walls or each other, any rebound the position solve creates is cancelled with an impulse on the whole body (as in Müller et al. 2020's XPBD rigid bodies), so ice lands and pivots instead of bouncing.

### Rendering (`src/render.rs`)

Particles are stamped as soft blobs into offscreen buffers, and shaders join touching blobs into smooth bodies:
- water: deeper blue with depth, a lit surface rim and foam
- sand: gritty, with texture that moves with the grains
- walls: textured with bevelled edges
- stone bodies and rubble: rock whose grain moves with it, dark crack seams
- ice: translucent with bright edges
- glass: clear and faintly green with bright edges; grit fades to sand as it wears
- lava: glowing, crusting over as it cools; molten glass is brighter and more golden
- steam: soft and translucent

Anything hotter than about 500 °C glows.

## Testing tools

```powershell
cargo run --release -- --bench      # solver cost at 5k-50k particles
cargo run --release -- --rest       # sand and water scenes that should settle
cargo run --release -- --thermal    # freezing, ice/stone/glass drops, floating, boiling, melting, setting
cargo test --release                # material table: phase changes, viscosity curves, strengths
cargo run --release -- --snapshot   # renders the demo to target/snapshots/*.png (plain squares)
cargo run --release -- --shot target/shot.png 240   # runs the game for 240 frames, saves a screenshot
```

Environment variables override parameters for experiments: `P_SUB`, `P_ITERS`, `P_SOFT`, `P_VISC`, `P_WET`, `P_FRIC`, `P_SLEEP`, `P_DELAY`, `P_COUNTS`, `P_ONLY`, `P_TRACE`.

## Known limits

- CPU only. Measured on a Ryzen 7 9800X3D at 12 substeps: about 12k particles at roughly 50 fps (simulation only).
- A tightly packed slab of sand can float on water as a raft. Grains and water particles are the same size, so water can't seep up through it.
- Ice is lighter than real ice (0.8 instead of 0.92 of water's density), because buoyancy in this model is otherwise too weak to lift it.
- Freezing doesn't release latent heat (only melting absorbs it).
- The air grid is coarse (two units to a cell), so it can't resolve the thin squeeze of air under a block landing on dust: a landing pushes the air around it but doesn't puff dust off the floor. Rising steam and smoke follow the air but don't drive it (only heat does).
- In a looped world the flames (the fine flame grid) stop at the join, though the heat, air and smoke carry on across it. With gravity down as well, whatever falls through the floor comes back in at the top and keeps on falling.
- Snow packs down by the weight of what is above it in straight-down columns, even under radial gravity.
- Moving solids push the wind but don't squeeze pressure: a piston pushed into a sealed box doesn't raise its pressure. Walls need to be about two cells (4 units) thick to seal reliably.
- Stone is much stronger squeezed than stretched, so a blast tends to throw a stone wall whole rather than shatter it. Thin glass can't span much under its own weight.
- Surface tension is cohesion only (liquid pulling on liquid), with no curvature term, which made still pools churn. A long thin strip of water beads up into a row of droplets, as it should.
- Ropes and fabric don't catch the wind (a rope swinging a weight would otherwise drag the air along with it and flail itself to pieces).
- Cold metal is a little springy (it flexes slightly under a hard knock before springing back), since its stiffness comes from how many solver passes run rather than a real elastic modulus.
- Only two alloys: bronze (copper + tin) and steel (iron + ash). There is no zinc, so no brass.
- Sound isn't a real waveform: the sound grid is as coarse as the air's, so it carries how loud each kind of sound is (thud, clang, tink, hiss) and the synthesizer makes the tone. One microphone at a time.
