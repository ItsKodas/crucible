# Crack lines (drawing only)

**Why:** cracks in stone, glass, ice and the rest look speckly and noisy: a separate dash
across every broken join, zig-zagging along the particle grid, plus pits where a spot had lost
over half its joins. Wanted: clean propagation lines like cracked plaster.

**Goal:** each crack drawn as one continuous line (or a branching set) that tapers to hairline
tips, dark in stone and brick, pale in glass and ice. How things break is unchanged.

**Non-goals:** changing the cracking physics (a later, separate step if the break pattern itself
is too scattered); carving the cracks into the solid's own shading (approach B, possible later
on top of this).

**Approaches (picked A):**
- A. Crack lines drawn on top of the solid: broken joins linked into paths, smoothed, drawn as
  tapering strokes with a dark core, a soft shadow and a faint lit lip. Cheap; easy to tune.
- B. Cracks carved into the solid's texture with a shader. Prettier up close, more frame time,
  harder to tune.

**Design:**
- Each broken join (two touching solid particles of one material with no bond) is a crack edge
  running between the two triangles of particles on either side of it; an edge's end is the
  middle of that triangle, so neighbouring edges share ends exactly and link up. Where there's
  no third particle (the surface), the edge runs out to the surface.
- Edges are linked into paths through ends shared by exactly two edges; ends shared by three
  or more are branch points, ends with one are tips. Paths are smoothed (corner cutting) so
  the grid's zig-zag reads as a wandering line.
- Width by how far the crack has opened (two particles just touching: a hairline; pulled
  apart toward the point where they stop touching: wide), tapering to a hairline over the last
  few particles to a tip. A lone short crack (a join or two) is drawn faint.
- One drawing of cracks replaces the two there are now (render.rs's and app.rs's).
- The solid's mesh joins every touching pair across a crack, so no pits show inside a piece;
  only a crack that has really opened (the particles no longer touching) shows as a gap.

**Left to the builder:** exact widths, colours, smoothing passes; all as named constants (the
knobs) at the top of `src/cracks.rs`.
