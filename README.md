<img src="docs/logo.png" alt="Crucible" width="96" align="left">

# Crucible

**Melt, mix, break, build.** A 2D physics sandbox where everything is made of particles, and
everything behaves like what it is.

<br clear="left">

## Download

Get `crucible.exe` from the [latest release](https://github.com/ItsKodas/crucible/releases/latest) and run it (Windows; nothing to install). On startup it checks for a newer release, and if there is one, the settings button (⚙) gets a dot and Settings says so: **Get it** opens the release page in your browser to download it from. (Crucible doesn't download or replace itself: a program that does looks like malware to antivirus software.) From a terminal, `crucible.exe --update` checks and says where to get a newer one, and `crucible.exe --version` says which you have (it opens as a window, so in PowerShell or cmd pipe it, as in `crucible.exe --update | Out-Host`, to have the terminal wait for it). `--no-update-check` skips the check.

A 2D physics sandbox prototype in Rust. Sand, water, ice, steam, lava, stone, glass, molten glass,
wood, oil, coal, fire, smoke, ash, gunpowder, TNT, plasma, string, fabric, rubber, wax, ceramic, oxygen, hydrogen, carbon dioxide
(dry ice) and metals (iron, steel, copper, tin, bronze) are position-based dynamics particles with real mass, momentum and
temperature. Every material has all its states: solids melt, liquids boil (molten metal, glass and rock boil into a glowing
vapour of their own colour that condenses back) and freeze, and anything heated past 8,000 C is plasma. Electricity runs
through metal and water, lightning strikes from the sky, and light (photons) bends through glass and water, reflects off
metal and splits into a rainbow in a prism.

## Run

```powershell
cargo run --release
```

**The screen.** The top bar has the views (1-6) at the left, a search box in the middle, and at the right Creations, the test scenes and, in the corner, the world and sound settings (the gear). Down the left is a rail of the tools, always showing: temperature, erase, fling, drag, wind, blast, the mic, spark and lightning (hover one for its name and key; click it with any mouse button to put it on that button). Down the right is a rail of icons, one per category of materials: Powder (sand, ash, coal dust, rust, mortar), Liquids (water, oil), Solid (iron, steel, copper, tin, bronze, stone, wood, wax, coal, rubber, brick, ceramic, glass, string, fabric), Fire (fire, plasma, gunpowder, TNT), Gas (carbon dioxide, steam, oxygen, hydrogen, smoke), Electricity (battery), Radiation (photon, lamp, laser) and Special (wall, clone, void, pump, vacuum). The category picked shows its materials along a strip above the bottom bar, as in Powder Toy: a block of each one's colour with a code of up to four letters (SAND, WATR, IRON). Hover one, or pick it, and its full name and what it does show just above the strip; click it with any mouse button to put it on that button. A material's other states are a scroll away: hold Alt and scroll to step the held material colder (up) or hotter (down) through its states, sand to glass, molten glass and glass vapour, or water to ice and steam. A faint key at the top left of the world shows the held material among its states, coolest at the top, hottest at the bottom, sliding as you step; the strip's block shows the state you are on. When a category has more than fits, moving the mouse along the strip scrolls it. With Clone or Void on a mouse button, a small panel at the bottom right sets what it makes or eats (and how fast Clone makes it). Or press `/` and type a name: "steam", "cop", "erase" (Enter puts the first match on the left button). The bottom bar shows what each mouse button holds and the brush shape and size, and at the right the frame rate and particle count, then the clear, reset, undo and redo buttons, the time-scale slider, step and play/pause in the corner; a small card at the top right of the world shows what is under the cursor. Crucible draws its own window frame on Windows: a thin title strip along the very top, with Crucible's name and minimise, maximise and close, is free to drag the window by (double-click to maximise), with the toolbar under it (its empty parts drag too); the edges resize as usual. `--native-frame` brings back the system title bar.

Each mouse button has its own tool, as in Powder Toy: click a material or tool with the left, right or middle button to put it on that button (left red, right blue, middle green; by default sand, erase and fling). Tools also have keys (which set the left button's tool):

| Input | Action |
|---|---|
| Left / right / middle mouse | Use that button's tool |
| Shift + drag | Straight line: the brush swept from where you pressed to where you let go (shown while held) |
| Ctrl + drag | Rectangle from where you pressed to where you let go |
| Tab | Brush shape: circle / square / triangle |
| Ctrl+Z / Ctrl+Y (or Ctrl+Shift+Z) | Undo / redo the last stroke, scene load or clear (this also rewinds the simulation since) |
| Ctrl+C / Ctrl+V | Copy: drag over an area (it is highlighted) to copy everything in it. Paste: the copy follows the cursor, see-through; click to put it down (it replaces what is there; solids come out whole, with their bonds, links, heat and lists). Esc or right-click cancels |
| `/` | Search materials and tools by name; Esc closes it (or whatever is open) |
| Alt + left click | Pin: nails the solid bit under the cursor to the world where it is (a silver head shows it). Pinned at one spot a body swings from it; at two it is held fast (the pin's hold doesn't tear out, though the body can still crack elsewhere). Alt + click on a pin takes it out. Liquids and gases can't be pinned |
| H / E / G / D | Temperature / erase / fling / drag tool (drag carries whatever is in the brush and holds it up; metal it bends instead). The Temperature tool heats or cools what it is held on towards the temperature set on its gauge, which shows at the bottom left while the tool is on a mouse button: drag the gauge (or scroll over it) from absolute zero (-273.15 C) at the bottom, through room temperature halfway, to 15 million C (the heat at the core of the Sun) at the top. Things get there in a few seconds, wherever they start; the switch under the gauge turns that to Instant, setting what the tool touches to the temperature at once. The gauge fades almost away while the mouse is off it, so it doesn't hide the world |
| W / B | Wind tool (blows air along your stroke, and keeps blowing that way while held still) / blast tool (a burst of pressure on each click, which spreads out as a blast wave) |
| M | Mic tool: click to place the microphone and hear the world (click elsewhere or drag to move it, click on it to take it away) |
| K | Spark tool: sparks the conductors under it (metal, molten metal, water, plasma; everything else insulates), and lights what burns. A panel at the bottom left sets it to **Pulse** (one spark per click) or **Constant** (sparking all the time it is held), and the **Voltage** (1-10; batteries use it too). A spark runs along what it touches as a pulse; above 4 volts it also jumps small gaps as an arc. Current heats a conductor by its resistance, most where few conductors share it (a thin iron wire glows, a thick bar only warms), lights what burns beside it (gunpowder and TNT go off), and splits water into hydrogen and oxygen, two to one. A **Battery** (Power) keeps sparking what it touches |
| L | Lightning tool: a jagged bolt strikes from the top of the world to where you click, or to the highest metal near it. It heats everything along its path and lights what burns, sends current into what it hits, fuses sand into glass where it lands, and the thunderclap is a blast of air |
| Mouse wheel | Brush size |
| Up / Down | Substeps (quality vs speed) |
| Space | Pause (`.` steps one frame while paused) |
| R / C | Reset the current scene / clear |
| 1 | Look: the normal view |
| 2 | Grid: every particle as a plain square |
| 3 | Heat: everything coloured by temperature, from near-black violet at absolute zero through blue, white, orange and white heat to blue-white and violet at a star's heat |
| 4 | Stress: every bond in ice, stone and glass, and every link in metal (red = tension, blue = compression, brighter = nearer breaking; for metal, nearer bending for good or tearing) |
| 5 | Air: pressure tinted red above the open air's and blue below, and the wind as streaks, longer and brighter where it is faster |
| 6 | Sound: every sound spreads out as a ring at the speed of sound, bending round solids and fading through them (cyan for knocks and cracks, orange for blasts) |
| F3 | Stats (timings and counts over the world) |

**World options** (the gear at the top right):
- **Edges:** *Walls* (a solid box, as before), *No edge* (no border: whatever leaves the world is gone, and the air is open all round) or *Loop* (the world wraps round: leave one side and come back on the other). Air, wind, pressure waves and heat all carry on across the join, and solid pieces cross it in one piece.
- **Gravity:** *Gravity* (down), *Floating* (none: things stay where they are put and drift) or *Radial* (everything falls towards the middle, like a little planet). Hot air, steam and smoke rise against whichever way gravity pulls.
- **Density:** how finely the world is made: Coarse, Normal, Fine or Very fine (bigger particles and fewer of them, or smaller and more, and slower). Changing it starts the scene again, remade from particles of the new size.
- **Air:** Normal, the world is full of air (a fifth of it oxygen): things burn where they touch it, and lit hydrogen burns into steam in it. None, there is no air at all: nothing burns unless oxygen is painted beside it (it burns only as far as that oxygen goes, using it up), gunpowder and TNT still go off (they carry their own oxygen), and gases neither float nor sink.
- **Air density:** on (as in life), a gas floats or sinks by how heavy it is beside air: hydrogen and steam rise, carbon dioxide pools on the floor, oxygen settles slowly. Off, gases neither float nor sink: they just spread where they are.
- **Environment:** the temperature of the world around everything, from absolute zero to 400 C (20 C to start, the button resets it): exposed surfaces drift towards it, the air is that warm where nothing heats it, and anything painted starts at it (unless it has a heat of its own, like lava or fire). Freezing, water left out slowly freezes over; in a hot world, things that melt low go soft.
- **Pump power:** how hard Pump and Vacuum blocks work, from a tenth to ten times the usual (both the pressure they reach and how fast they get there).
- **Quality:** substeps per frame (more is steadier, slower).
- **Sound:** on or off, the volume, and a level meter (see Sound below).
- **Time:** how fast the world runs, from 0.05× (slow motion) to 2×. The physics always takes the same size of step, so slow motion is exactly the same physics: below 1× steps just come less often and the drawing slides smoothly between them; above 1× extra steps run each frame.

Start with `--loop` or `--void` edges, or `--radial` or `--floating` gravity, too.

Start in a test scene with `--scene smash|steam|beam|snow|stone|glass|erosion|fire|wood|wind|pressure|workshop|foundry|machines|demolition|harbour|empty` (add `--air` to start in the Air view).

**String, fabric and rubber** (`src/soft.rs`). These are tied together by links rather than set solid. String ties each bit to at most two others, so it hangs as a rope or chain; fabric ties in a woven pattern, so it drapes and folds; rubber is tied every way, so it squashes and bounces back. String and fabric only pull (they go slack instead of pushing). Every link snaps if stretched too far, so a hard enough jerk breaks a rope. Tied to a wall, string and fabric hang from it, and a solid piece tied to a hanging rope hangs from the rope. They burn and melt like anything else.

**Metals.** Iron, steel, copper, tin and bronze are heavy pieces held together by stiff links between neighbouring particles, so they bend and dent instead of cracking. A link pushed or pulled past the metal's yield takes on its new length and keeps it: a knock leaves a dent, a weight landing on a bar or a drag with the Drag tool (which pulls on the part under the brush) bends it, and it stays bent. Hot metal yields much sooner, so a red-hot bar sags under its own weight. Pulled further than it can stretch (copper and tin furthest, bronze and iron least), metal necks and tears, and a link tears wherever a gap opens up, so metal never holds across empty space. Crushed, it squashes and bulges out at the sides rather than bursting into bits. Metal welds to metal, of any kind (copper to steel too), where pieces slam together hard (a block dropped from about 35 units up or more, or a crash) and wherever two are pressed together white hot (forge welding, from 70% of the way to melting); welded, they are one piece that holds, bends and tears as one. Set down gently and cool, two pieces stay two; a piece's own torn edges join back where they are squeezed together. Copper conducts heat fastest. Each melts into its molten form (glowing, glossy) and casts again when it cools. Molten copper and molten tin that meet make bronze; molten iron with ash (carbon) makes steel. Iron left in water slowly rusts into a red-brown powder. Metal that has been at rest for a second (a steel frame standing, a bar on the floor) falls asleep: nothing about it is worked out until something could move it, which saves most of what metal costs. It wakes, the whole piece at once, when something hits it or moves fast against it, when what it rests on is erased, burns or slides away, when a tool drags, flings or heats it, when a pin goes in or comes out, or when a piece touching it wakes. Hot metal, soft enough to sag, stays awake.

**Rubber** softens as it warms and above 220 °C slumps into a thick, sticky goo (melted rubber): still holding together, it sags and spreads slowly and pulls out into strands, and it sets back into springy rubber as it cools. Hotter still, it burns with thick smoke.

**Wax** melts at about 62 °C into a liquid that floats on water, and sets again as it cools.

**Surface tension.** Liquids pull on each other where they meet (water, lava, molten glass and molten metal most strongly; oil not at all), so drops round up, thin streams bead into droplets and small puddles hold together instead of spreading to a film.

**Sound** (`src/sound.rs`, `src/audio.rs`). Place a microphone with the Mic tool and the world comes out of your speakers, in two parts. The first is real: the mic's two ears sit in the simulated air and record its pressure every pressure step, so blasts, a pump working, things landing and anything else that pushes the air are heard as the air actually carried them, as booms and rumbles, with their real delay, echoes and muffling (steady pressure is no sound; a mic hears changes, and a little overdrive brings the deepest rumble up into hearing). Every hard knock pushes the air with a puff sized by how hard it was, mic or no mic, so a block landing puffs the air around it. The second part is synthesized, because the air grid is far too coarse to carry audible pitches: a solid piece that hits something rings once as the thing would (a metal bar a long ding, glass a short tink, stone a dull thud, wood a knock, rubber a soft thump; lower for a bigger piece, louder for a harder hit), and doesn't strike again while it only settles or grinds. Its sound travels to the mic along the shortest way round whatever is in the way (muffled through solids) at the speed of sound, arriving late and quiet from far off and panned by the direction it comes from, and the more enclosed the mic, the more it echoes. Cracking, the fizz of a burning fuse and the boom of a charge going off, sand pouring, water sloshing, rope and cloth rustling, boiling, fire and pumps all sound too. A limiter keeps even a barrage of explosions loud but clean. Slow motion slows the sound and lowers its pitch; pausing fades it out. Start with a mic in place with `--mic x,y` (world units).

The Workshop scene has a weight on a rope, a fabric banner, a rubber ball, steel and copper beams struck by stones and a copper bar over lava. The Foundry scene has pools of molten copper and tin, molten iron and ash, molten wax and iron in water.

**Fire.** Wood and oil burn where they touch air once they are hot enough (oil catches more easily). Burning, they heat themselves, use up their fuel and feed flame and heat into the air on their open side: wood chars, weakens and crumbles to ash, oil burns away. The flames are a real flame simulation: the air over the world is a grid fluid (`src/flame.rs`) carrying heat, flame and a little smoke, where hot air rises and swirls (vorticity confinement), stays incompressible (a pressure solve) and flows around solids and liquids. Hot air heats what it flows over, so fire climbs; lava sends up heat without flames. Fire eats into wood from the outside, buried fuel only smoulders, and water puts fires out (boiling soaks up a lot of heat, and wet wood can't burn). Wood floats, and oil floats on water as a slick. Oil thrown up into the air as a spray of droplets is a different thing: mixed through the air, a mist of it catches at well under half the heat a pool needs, and once one droplet is alight the flame runs through the whole cloud, which goes up at once in a fireball with a bang (a fuel-air explosion), while a pool of the same oil only burns slowly from its surface.

**Air.** There is air everywhere (`src/air.rs`): a coarse, always-on grid fluid over the whole world, two units to a cell. Particles and air push each other. Wherever particles fill a cell, that cell is an obstacle moving at their average speed, so a falling block shoves the air out of its way and draws it in behind, and the air flows around piles and walls. In return the air drags particles towards its own speed, each material by how much the wind catches it: smoke, steam and sparks go where the air goes, ash and snow drift, sand only moves in a strong wind, and water and rock hardly notice. Inside a solid piece the air moves with the piece, so only its surface feels the wind, and a block of ice isn't blown about like snow. A wind strong enough to matter keeps grains from falling asleep, so it can pick them up. Fire's heat lifts the air into a rising column that carries smoke and sparks, and the wind carries the flames in turn (the fine flame grid follows the coarse air where it holds heat, flame or smoke), so they lean in a breeze. When nothing moves and nothing is hot the air is skipped, so a scene at rest costs nothing extra.

**Creations** (`src/creations.rs`). The **Creations** button in the top bar lists things ready to put down: a **Boat** (a wide wooden hull that floats upright and dry) a **House** (two storeys: brick walls and pillars carrying steel floors and roof) and a **Skyscraper** (twelve storeys: a welded steel frame of columns and floors, glass in every bay above an open lobby, a spire), then anything you have saved. Click one and it follows the cursor like a paste; click to put it down. To save your own, copy it (Ctrl+C), open Creations, type a name and press Save (or Enter); the x next to a saved one deletes it. Saved creations are text files in `%APPDATA%\Particles\creations`, so they last through updates. The Harbour scene has all three.

**Brick and Mortar** (under Build). Painting brick lays a brick wall: courses of bricks with **Mortar** in the joints between them, every other course offset by half a brick, lined up across strokes. Mortar is a material of its own (and can be painted on its own): grey cement that bonds to brick as well as to itself, weak pulled apart but as strong as brick squeezed, so a tall wall stands. Each brick is tough, so a blast or a fall cracks a wall along its mortar: it comes apart in sections and whole bricks, with the mortar crumbling out. Both insulate; brick melts only very hot (1600 C).

**Clone and Void** (`src/machines.rs`). Two more fixed blocks under Build. A **Clone** makes particles out of its open sides (never into whatever it sits against), sending them straight out: its **Flow** slider, under its Makes list, sets how many a second from each side, from a slow ooze (1/s) to a solid jet (60/s); a **Void** removes the particles that touch it. In the Build panel, Clone has a **Makes** list and Void an **Eats** list: click **+** to open a grid of every material and tick what you want (several make a mix), and click a material on the list to take it off. Void's list starts as **All** (everything that moves); walls, pumps and the blocks themselves are never eaten. Each block keeps the list (and flow) it was painted with, so a water clone and a sand clone can sit side by side; hover one to see its list. The Machines scene has both.

**Pressure.** The air also holds pressure (`src/air.rs`), which travels as waves at a slowed speed of sound. A blast sends a front outward that bounces off walls; a sealed space keeps its pressure, or its vacuum, for as long as it stays sealed, and air rushes out of (or into) any hole until it evens out. Out in the open, pressure soon spreads away. Pressure pushes on surfaces, so a wall with high pressure on one side is pushed across and cracks: a glass box with a **Pump** (a fixed block that pumps air in) sealed inside bursts, one with a **Vacuum** (which sucks air out) caves in. Gas made inside things pushes outward: water boiling in a sealed jar builds pressure until the jar bursts, and explosives give off a burst of gas. **Gunpowder** carries its own oxygen and burns through a pile (or along a trail laid as a fuse) in a fast rush from where it was lit, throwing what lies on it. **TNT** is a solid charge that goes off all at once when heated or hit by a strong enough blast, which also sets off TNT nearby. The Pressure scene has one of each to try. The pressure under the cursor shows in the hover card.

**Light** (`src/light.rs`). Photons are specks of light that fly in straight lines and ignore gravity, each a colour (white light is all of them). Under **Power**: painting **Photon** fires them the way you drag the brush; a **Lamp** shines white light every way; a **Laser** shines a straight white beam the way you dragged when you painted it. Light is white as it leaves a lamp or laser; glass, water and ice bend it going in and out, splitting white light into its colours (each bends a slightly different amount), so a glass triangle (the triangle brush) splits a beam into a rainbow; metal reflects it like a mirror; anything else soaks it up and warms a little. It is drawn as glowing rays (a bright core in a soft halo, shimmering), with a flare where it strikes or bounces, and lamps glow.

**Wood grain.** Wood has a grain along its longest axis when placed (a plank's runs its length). Bonds along the grain are strong fibres and bonds across it are weak and also give way when the layers slide past each other, so wood splits lengthwise and splinters instead of cracking into chunks like stone. The grain is drawn as streaks that turn with the wood.

**Erosion.** Water flowing past stone wears it, by how fast it moves (still water does nothing). Worn surface stone breaks off as rubble, and rubble tumbling in the flow wears into sand that the water carries away, so a stream slowly carves channels and undercuts rock until it falls.

The bottom bar shows FPS and the particle count (at its right), and the hover card the material, temperature and air pressure under the cursor. F3 (or Stats in the settings) adds timings and per-material counts over the world. `--no-ui` hides the UI.

## How it works

### Simulation (`src/sim.rs`)

Each 60 Hz frame is split into substeps (12 by default). Every substep:

1. **Integrate**: apply gravity (steam has negative gravity and drag, so it rises) and the pull of the wind (air drag is towards the air's velocity, worked out once per frame) and predict positions. Under water, steam counts as heavy as water in the liquid solve, so the pressure that holds the water up lifts bubbles at any depth.
2. **Neighbours**: rebuild the spatial grid and a per-particle neighbour list that every later pass reuses. The lists are picked out of each particle's candidates, everything within reach plus a small margin, which are only searched for afresh once a step or when something has moved half that margin; a calm pool skips most of the searching.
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
| Molten metals, molten glass, lava, molten wax, molten ceramic | Their vapour | They boil (glass and lava ~2,230 °C, bronze ~2,300, copper ~2,560, tin ~2,600, iron and steel ~2,860, wax ~370, ceramic ~2,980) into a glowing vapour of their colour (copper's green) that rises, cools and condenses back into the liquid. |
| Oil | Oil vapour / frozen oil | Oil boils into a flammable vapour (only when shut off from the air: in the air it lights long before), and freezes into a waxy solid below −40 °C. |
| Ceramic | Molten ceramic | A hard, heat-proof, brittle solid that insulates (heat and electricity); it melts at 1,800 °C and sets again. |
| Oxygen | Liquid / solid oxygen | Liquid below −183 °C, solid below −218 °C. Oxygen makes what burns beside it burn faster and hotter, and is used up. |
| Hydrogen | Liquid / solid hydrogen, steam | Liquid below −253 °C, solid below −259 °C. The lightest gas, rising fast; lit, it burns into steam, the flame running through a cloud at once, and mixed with oxygen it bangs harder (and uses the oxygen up, one for every two). |
| Dry ice | Carbon dioxide | Dry ice turns straight to gas above −78.5 °C (no liquid at everyday pressure); the gas is heavy and pools along the floor, smothers fires it covers, and freezes back below −80 °C. |
| Coal | Ash | A hard, brittle black solid: hard to light, it burns a long time far hotter than wood, to a little ash; smashed, it breaks into lumps and its smallest crumbs are coal dust; its carbon turns molten iron into steel. Without air it turns straight to carbon vapour at 3,642 °C (carbon has no liquid at everyday pressure). |
| Coal dust | (nothing) | Coal ground fine: a black powder that blows in the wind, catches sooner and goes up in a quick flash. |
| Carbon vapour | | Boiled-off carbon; it condenses back into coal dust (soot) as it cools. |
| Anything that moves | Plasma | above 8000 °C: it comes apart into a light, rising gas that sheds its heat fast, a bright violet glow with soft waves of light flowing through it, a smooth violet flame carried up off it by the air just as fire's is, and hot-pink sparks zapping between its bits. Below 7000 °C it turns back into what it was (painted plasma, which was never anything else, cools into smoke). |

Walls never melt, and walls and machines never turn into plasma.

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

Liquids, powders, gases and soft things are stamped as soft blobs into offscreen buffers, and shaders join touching blobs into smooth bodies. Solids (walls, stone, glass, ice, wood and metal) are drawn sharp instead (`src/mesh.rs`): a mesh of triangles between the particles still joined (by bonds, metal links, or walls side by side), its outline pushed out by about a particle's radius with a narrow bevel. Intact, a solid is smooth and clean: a fresh face is straight (walls, metal, glass, ice and wood fill in the notches a row of particles leaves), and stone's outline is rough in facets a few particles across. Where it broke, it is sharp: a crack or tear is a real gap, and the particles a bond or link tore off remember it, so the edge of the break juts in teeth (long splinters of glass and wood, ragged metal, short stone). A bit joined to nothing, on its own, is a pointed shard (metal, glass, wood, ice) or an angular chip of rubble (stone); loose bits in a heap are drawn soft and merged into the heap. The Demolition scene has things to break. Then:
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
cargo run --release -- --scene empty --creation house --shot target/shot.png 240   # --creation NAME [x,y]: start with a creation put down
cargo run --release -- --scene demolition --blast 121,177 --shot target/shot.png 100   # --blast x,y[,power]: a blast there one second in (to see things break); --plasma x,y[,r]: a ball of plasma there; --lightning x,y: lightning aimed there; --paint name,x,y[,r[,tri|square]] (any number of times): a patch of a material; --timings: print where each frame's time goes, once a second; --pin x,y: a pin there
cargo run --release -- --wav target/sound.wav 6 --scene workshop --mic 160,120   # records what a mic hears to a WAV (--ignite x,y lights a spot after a second; --air-only keeps just the real air)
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
- Stone is much stronger squeezed than stretched, so a blast tends to throw a stone wall whole rather than shatter it.
- A solid resting on another solid (a slab on a column) can pick up a few hairline cracks as it first settles: the stress where pieces touch is overstated. Ready-made buildings are built to avoid it (brick only carries weight down; steel spans).
- Surface tension is cohesion only (liquid pulling on liquid), with no curvature term, which made still pools churn. A long thin strip of water beads up into a row of droplets, as it should.
- Ropes and fabric don't catch the wind (a rope swinging a weight would otherwise drag the air along with it and flail itself to pieces).
- A heavy weight resting on a metal bar bends it deep but seldom tears it through: metal tears when it is pulled apart. Metal is solved many times a substep to stay stiff, so a great deal of it costs more than other solids.
- Only two alloys: bronze (copper + tin) and steel (iron + ash). There is no zinc, so no brass.
- Only the low end of the sound is real pressure: the air grid (two units a cell, sound at 150 units/s) carries nothing above about 37 Hz, so the pitched ringing of things struck is synthesized, travelling by a worked-out path rather than as a wave, with echo from how enclosed the mic is. One microphone at a time.

## Releasing

Commit your work, then:

```
.\scripts
elease.ps1 0.2.0 "What's new"
```

It sets the version in `Cargo.toml`, builds, tags `v0.2.0`, pushes, and publishes a GitHub release with `crucible.exe` attached. Every copy of Crucible older than that offers the update (`src/update.rs`).

## License

MIT. See [LICENSE](LICENSE).
