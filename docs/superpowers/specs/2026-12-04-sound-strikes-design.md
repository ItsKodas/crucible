# Sound, take two: one strike per collision

## Intent

The first version gathered every particle's lost movement into noise pulses on a wave grid. One
metal landing became dozens of little bangs at varying loudness and pitch. The user expects
"1 loud banging ding when metal collides, not a hundred tiny bangs", carried to the mic as a
sound travelling through the air. They approved this rebuild ("Yes, rebuild sound").

## Design

- **Events.**
  - **Strikes.** A solid piece that hits something makes one strike. Its loud and soft
    surfaces are given by its material:
    - metal: a long ringing ding;
    - glass and ice: a short tink;
    - stone: a dull thud;
    - wood: a knock;
    - rubber, fabric and wax: a soft thump.

    Size sets pitch (bigger is lower), and the movement energy it lost sets loudness. A piece
    that struck can only strike again once it has quietened, or if it is hit much harder, so
    settling doesn't retrigger it.
  - **Cracks.** Bonds snapping are gathered per air cell per frame into a few crack strikes.
  - **Booms.** Blasts and explosives are gathered per cell into booms.
  - **Textures.** These are continuous and stay grainy: sand and powder pouring, liquid
    sloshing and splashing, boiling hiss, fire crackle, and pump hum. They are gathered per
    frame as levels, not strikes.
- **Travel (`sound.rs`).**
  - Each frame the mic's air grid gets a shortest-path field. The path goes through open air
    freely and through solid cells at a high extra cost, so sound goes round corners and
    through gaps.
  - Each cell records the path length, how many solid cells the path crossed, and the
    direction the path leaves the mic in.
  - An event's arrival is delayed by path length ÷ 150 units/s of simulation time. Its volume
    falls with distance, and it is muffled (quieter and duller) for every solid cell crossed.
  - It is panned by the direction it arrives from.
  - Loop edges wrap.
- **Echo.** How enclosed the mic is (the share of 16 rays from it that hit a solid within 60
  units) sets the reverb's wet amount. It replaces the wave grid.
- **Synth (`audio.rs`).**
  - **Strikes** are modal: decaying partials per material, with a short attack click, a
    low-pass filter by muffling, and the pitch and length scaled by sim speed. Up to 64 voices
    play at once, and the quietest is dropped when full.
  - **Textures** are noise layers interpolated between frames: grit, splash, hiss, crackle
    (random clicks) and hum (a low tone). As before, they hold for 150 ms when starved, then
    fade.
  - **Output:** a stereo reverb and a tanh limiter.

## Tests

- **Travel:**
  - arrival delay matches distance;
  - going round a corner takes longer than the straight line;
  - a wall muffles, and a gap leaks;
  - a source on the left is louder in the left ear;
  - Loop carries sound across the join;
  - a sealed box is enclosed and open air isn't;
  - one event gives exactly one arrival;
  - no events give silence.
- **World:**
  - a dropped steel block gives one or two metal strikes, not dozens;
  - glass gives glass strikes;
  - a blast booms;
  - a still scene is silent;
  - particles leaving the world don't break it;
  - with no mic there are no frames.
- **Synth:**
  - a metal strike rings on;
  - a stone strike is short;
  - a bigger piece is lower;
  - the output stays finite and bounded;
  - halving the speed halves the pitch;
  - textures hold, then fade when starved;
  - silence in, silence out;
  - an enclosed strike lingers.
