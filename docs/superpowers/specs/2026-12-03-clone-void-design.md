# Clone and Void: design (short)

## Intent

The user asked for "a clone and void like with the air pressure ones but with particles
instead". You should be able to set which particles a clone makes, one or several. You should
also be able to set which particles a void removes: all of them, one kind, or several.

## Approaches

- **A picker in the Build panel (chosen by the user).** Choosing Clone or Void shows a "Makes"
  or "Eats" list that you add materials to. Each painted block keeps the list it was painted
  with.
- **Learn by touch, like Powder Toy.** A clone copies whatever touches it first, and a void
  eats everything. Rejected: it can't make several materials, or eat only some.
- **Edit each placed block with a tool.** The most flexible, but it needs more UI and an extra
  tool. Painting with the current list covers the need.

## Design

**Materials.** Clone and Void are new fixed blocks under Build, next to Pump and Vacuum. Like
walls, they are immovable and conduct heat a little.

**Clone.** Each clone particle with open space beside it makes particles there, about
`CLONE_RATE` times a second. Each new particle is a material picked at random from the
clone's list, at that material's spawn temperature. The space beside it counts as open when a
spot one spacing away has no particle near it. Interior clone particles are hemmed in, so a
block makes particles from its surface. A clone with an empty list does nothing. New particles
are bonded and linked as painted ones are (so cloned stone is rubble that sets, and cloned
string links up).

**Void.** Every particle that touches a void particle (within about 1.1 diameters) and is on the
void's list is removed. Blocks never are, nor anything fixed (wall, pump, vacuum, clone, void).
"All" eats every movable material.

**Lists.**
- A list is a set of materials (a bitmask).
- The world keeps the current Makes list and the current Eats list. Painting Clone or Void gives
  each new block particle the current list.
- The lists are stored per block particle, by particle id, so they survive reordering and undo.
- The defaults are Makes: Water, and Eats: All.

**Panel.** When Clone or Void is chosen in the Build panel, a "Makes" or "Eats" row appears
under it:
- **The row:** a chip per listed material (click a chip to remove it), and a "+" that opens a
  grid of every movable material to tick on or off.
- **Eats** also has an "All" chip. Ticking a material clears All, and emptying the list puts All
  back.
- **Makes:** if its list is emptied, the clone makes nothing.

**Look.** Drawn like the pump and vacuum (a metal block with a moving hatch):
- **Clone:** yellow, its hatch flowing outward.
- **Void:** dark violet, its hatch flowing inward.

**Hover card.** Over a clone or void, the card names what it makes or eats.

## Added after: flow

The user asked for "a flow rate option to make it jet out particles from unobstructed sides".
- **Flow slider:** under Makes, from 1 to 60 particles a second from each open side (default
  20). Each block keeps the flow it was painted with.
- **Direction:** a clone particle sends particles out away from the fixed things around it
  (its own block and walls), with a little spread, so they never go into what it sits against.
- **Speed:** they leave at flow × spacing units a second, so a stream keeps about a particle
  apart. A high flow is a solid jet, and a low one oozes.

## Left to the builder

The exact rate, the colours and the grid layout.

## Tests

- **A clone making water:** after a second there is water, and the clone blocks are still
  there.
- **A clone making two materials** makes both.
- **A clone with an empty list** makes nothing.
- **A void eating everything:** sand poured on it disappears, and a wall beside it stays.
- **A void eating only water:** water poured on it disappears, but sand stays.
- **Undo:** after undoing, a block keeps its list.
- **Catalogue and search** still hold every material once.
