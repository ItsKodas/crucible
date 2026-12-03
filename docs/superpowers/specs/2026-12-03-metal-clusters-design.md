# Metals that bend: design note

## Intent

You should be able to bend a metal beam, and hot metal should be more malleable. Metal should
bend under any load that would bend it:
- a beam's own weight on its posts (when hot),
- something heavy landing on it,
- dropping it across a post,
- pulling it with the Drag tool.

It should keep the bend. Cold metal should still feel solid: it doesn't sag under its own weight
and keeps its shape when thrown.

The user approved this approach in the conversation ("Yes, rework metals"), after the
stress-driven yield turned out too weak.

## Why the last approach fell short

A solid piece is held by one rigid best-fit of its rest shape, applied every substep, and its
velocities are then made rigid as well. Nothing inside a piece can move relative to the rest of
it, so a steady load never deforms it. Yield driven by the stress solve was the only way in. That
solve piles a support's whole force onto the few bonds touching it, so the result was modest
bending at best.

## Approaches

1. **(Chosen.)** Local clusters blended with the rigid fit, and yield driven by geometry. Each
   metal particle's goal blends two fits:
   - the piece's rigid fit;
   - the best fit of its own small cluster (itself and the particles it is bonded to), which
     only holds the shape locally.

   Velocities blend the same way, so the piece can flex. Once a frame, a bond stretched or
   squeezed past the metal's yield strain takes on part of its new length for good. The piece's
   rest shape is then relaxed to the bonds' lengths, so the piece keeps the bend.

   Heat lowers both:
   - how much the rigid fit holds,
   - the yield strain.

   So hot metal flexes more and yields sooner.
2. Pure cluster shape matching, with no rigid fit for metals. It's the most natural deformation,
   but a long beam becomes jelly unless it gets many more iterations, and the existing
   rigid-body machinery (rebound impulses, the stress solve) assumes a fitted body.
3. Distance constraints along bonds instead of shape matching (like rubber). PBD lattices are
   springy and wobble, which doesn't feel like metal.

## Design

- **Scope.** Only ductile materials (`ductility > 0`) take the new path. Ice, stone, glass and
  wood are unchanged.
- **`match_shapes`.**
  - For a metal body, each particle's goal is
    `w · rigid_goal + (1 − w) · cluster_goal`.
  - The cluster goals are computed from the same positions for every particle first, then all
    applied together.
  - The blend weight is `w = rigidity(temp)`: close to `W_COLD` when cold, falling towards
    `W_HOT` as `metal_strength_at(temp)` falls.
- **`rigidify_velocities`.** For metal, each particle's final velocity is
  `w · rigid_velocity + (1 − w) · its own`.
- **`yield_metal()`** runs once a frame, after the substeps:
  - strain = (current length − `bond.len`) / `bond.len`;
  - the yield strain is `YIELD_STRAIN · metal_strength_at(temp)`;
  - past it, `bond.len` moves towards the current length by the excess times `FLOW`;
  - a piece whose bonds changed has its rest shape relaxed to the bonds' lengths (the existing
    relaxation, moved here).
- **`solve_stress`.** It no longer changes metal shapes. It still judges tearing (only past
  ductility), shows stress, and uses heat-softened strength.
- **Tearing.** It stays as it is: a bond tears when bent past the metal's ductility, or when
  wrenched more than `METAL_WRENCH`.

## Tests

- **A copper bar dropped across a post folds over it:** bend greater than 2. Steel bends less,
  and both keep over 90% of their bonds.
- **Red-hot steel on two posts sags:** greater than 1.5 in 4 s. Cold steel sags less than 0.3.
- **A copper bar held at one end and dragged down at the other keeps a bend** after it is let go.
- **A cold steel block falling freely or flung stays its shape:** its largest bond strain stays
  under 2%.
- **Kept as they are:**
  - dropped metal sheds no grains;
  - struck beams bend (copper more than steel);
  - glass still shatters.
- **Speed:** `--thermal` timings with no metal in the scene are unchanged.

## Left to the builder

The values of `W_COLD`, `W_HOT`, `YIELD_STRAIN` and `FLOW`, and how big a cluster is (one ring of
bonded neighbours to start with).
