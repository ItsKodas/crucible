# Sound and microphone: design

## Intent

Just for fun: place a microphone in the world and hear what happens there. Sound starts where
things happen (a stone landing, glass shattering, a blast), travels across the world at the
simulation's speed of sound (150 units/s, the same slowed speed as the visible blast waves)
and is heard at the mic. Success is that a smash next to the mic sounds like a smash, and one
across the map arrives late and quiet. Sound bounces around a sealed box, is muffled behind a
thick wall and comes through a gap.

## Goals

- A **Mic tool**: clicking places the single microphone; clicking again moves it. The mic is a
  fixed marker drawn in the world, not a particle, so nothing destroys it. Reset, Clear and Undo
  leave it where it is.
- **Live stereo audio** out of the speakers while a mic is placed: two listening points either
  side of the mic, like ears.
- What sounds:
  - impacts, by material: a thud for stone, sand, wood and other heavy things; a clang for metals;
    a tink for glass and ice; a slap for liquids;
  - cracking and snapping bonds (glass shattering, stone cracking, wood splintering, rope
    snapping);
  - explosions and the Blast tool (a boom);
  - fire (a crackle by how much is burning) and boiling (a hiss);
  - pumps and vacuums (a low hum).
- The sound travels through a **sound grid**:
  - it arrives later the further it has to go, and quieter;
  - solids reflect it and muffle what passes through, so sound bounces and echoes in enclosed
    spaces and leaks through holes;
  - in Loop edges it wraps round; with No edge it leaves the world.
- **Slow motion** (the Time slider) slows the sound and lowers its pitch with it. Pausing fades
  it to silence.
- In the sidebar: a sound on/off toggle, a volume slider and a level meter.

## Non-goals

- Real acoustic audio from the pressure layer. Its cells are 2 units wide and its waves move at
  150 units/s, so it can carry nothing above about 37 Hz: a rumble only.
- More than one mic, recording to a file, or a picture of the sound waves (all could come later).
- Sound from every single particle (each sand grain settling, each water drop): it is gathered
  per air cell per frame.

## Anti-goals

- Noise when nothing is happening: a still scene must be silent. Sleeping sand, resting stacks
  and still water make no sound.
- Clipping or blowing out the speakers: a big explosion must be loud but limited.
- Costing frame rate when no mic is placed: the sound grid and the synthesis run only while a
  mic is placed and sound is on.
- Crashing or blocking when there is no audio device: the game runs silent.

## Approaches

1. **(Chosen.)** A separate sound grid carries loudness, and the tone is synthesized. Events add
   pulses to a wave grid with one layer per voice (thud, clang, tink, hiss). The envelope at the
   mic excites synthesized resonators per voice. Delay, falloff, occlusion, leaking through gaps
   and echoes all come out of the simulation.
2. A direct distance check: delay = distance ÷ speed, falloff with distance, and muffling by
   counting solid cells along the straight line. Simpler, but no echoes and nothing heard round
   corners or through holes.
3. Listen to the existing pressure layer. Rejected: it can only carry sub-bass (see Non-goals).

The user picked approach 1.

## Design

**New dependency:** `tinyaudio` streams audio we generate (macroquad's audio can only play
ready-made clips). This was my call; `cpal` would also work but is much larger.

### Sound grid (`src/sound.rs`)

- **Layout.**
  - Same cells as the air grid: `air::CELL` = 2 units, so 160×90.
  - Four voice layers: `Thud`, `Clang`, `Tink`, `Hiss`.
  - Each layer runs a damped 2D wave equation at speed 150 units/s.
  - Each layer steps 4 times per frame, as the air does. That keeps it stable: c·dt/dx ≈ 0.31,
    under the 0.71 limit.
- **Solids.**
  - The grid uses the air's cover map (`air.solid`).
  - A sound wave reaching a solid cell is mostly reflected.
  - The part that goes into the solid is strongly damped, so a thick wall muffles and a thin one
    lets some through.
- **Edges.** Treated the way the pressure layer treats them (my call):
  - Walls: the floor reflects; the sides and top are open sky and soak sound up with the same
    sponge, so the default world isn't one big echoing box.
  - No edge: every edge soaks.
  - Loop: wrap.
- **Fading.** A light overall damping, so echoes in a box die away in about a second and the
  open air stays quiet.
- **Sources.** Gathered once per frame and added as a smooth bump to the cell where they happened,
  scaled by energy.
  - *Impacts:* each particle's change of velocity over the frame beyond what gravity gave it,
    as ½·m·Δv². A small threshold keeps resting and settling things silent. Summed per cell per
    voice by the particle's material; a rigid body counts its members.
  - *Snapped bonds* (rigid bonds and soft links): each snap adds to its material's voice (glass
    and ice → Tink, metals → Clang, stone and wood → Thud, string and fabric → Hiss).
  - *Explosions:* `blast()` and gunpowder/TNT add a large Thud plus some Hiss.
  - *Fire:* each burning particle adds a little randomly flickering Hiss, which gives a crackle.
  - *Boiling:* water turning to steam adds Hiss.
  - *Pumps:* a steady small Thud.
- **Hearing it.** Each layer is sampled at the mic (bilinearly). The sample is rectified and
  low-passed into an envelope per voice.
- **Stereo** (my call: a clear left/right placement, not just width). Each voice's envelope is
  panned by which way its sound is arriving: the direction of the energy flow at the mic, from
  the layer's gradient and rate of change. That gives a left and a right value, so 4×2 control
  values per frame. Ears a few units apart would hardly differ in level, and a timing gap
  between them would smear rather than place the sound.

### Synth (`src/audio.rs`)

- **Pure DSP, unit-testable:**
  - Each voice is noise × envelope, fed into a set of resonators (two-pole band-pass filters).
  - Thud: low-passed noise plus a low resonator around 70 Hz, low Q.
  - Clang: 4 inharmonic partials of a struck bar at high Q, so it rings on after the hit.
  - Tink: higher, glassy partials, high Q, short.
  - Hiss: high-passed noise, no ringing.
  - Final mix: master volume, then a soft limiter (tanh).
  - The pitch follows the speed the sim actually runs at (sim seconds per real second, my call),
    not the Time slider. That covers the slider and also a heavy scene that slows the game down
    by itself. Pitch scales with that speed (clamped to 0.25–2) and the rings lengthen to match.
- **Hand-off.** The game thread pushes each frame's control values (envelopes, sim speed,
  volume) into a small shared queue. The audio callback interpolates between frames so there is
  no stepping. If the queue runs dry it holds the last values for up to 150 ms, so a slow frame
  doesn't cut the sound out, and only then fades to silence (pause).
- **Output.** The output stream opens lazily the first time a mic is placed. If opening fails,
  sound is off and a note shows in the sidebar.

### App (`src/app.rs`)

- **Tool:** `Tool::Mic`, key `M`. Click places or moves the mic.
- **Drawing:** a small mic icon at its position (in world space, so Loop copies apply).
- **SOUND section in the sidebar:**
  - On/off toggle.
  - Volume slider, 0–2.
  - Level meter showing the louder ear's recent peak.

### Tests

These are headless and need no audio device.

**Grid:**
- A pulse at distance d first reaches the mic at about d/150 s, ±1 frame.
- A wall between source and mic cuts the level by more than 10×, and a gap in it lets more
  through than the solid wall does.
- A pulse in a sealed box is still heard after the open-air pulse has died away (echo).
- A still scene stays silent: resting sand and water, a resting stone, a still pool.
- Loop carries sound across the join.

**Events:**
- Dropping a steel block makes Clang the loudest voice.
- Dropping a glass block makes Tink the loudest.
- A blast makes Thud.

**Synth:**
- An excitation makes Clang ring on after the envelope falls (the energy decays slowly).
- The output is always finite and in [-1, 1].
- Halving the sim speed halves the main frequency.
- A source to the left of the mic is louder on the left.

## Left to the builder

- Exact thresholds, gains, damping rates and resonator frequencies. Tune by ear and by the tests.
- How each source is weighted against the others.
- The mic icon's look.
