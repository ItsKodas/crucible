# UI overhaul: design

## Intent

"Currently I just struggle to find anything." The sidebar holds everything in one long
column: six material tabs, tools, brush, simulation, world options, views, scenes and the
readout. The new UI is built around finding things. Materials are grouped by substance, behind
a rail of category icons, and search can find anything by name. Views are on number keys, as in
Powder Toy. Everything else is moved out of the way.

## Approaches considered

The user saw three mockups:
- **A:** a substance list on the left.
- **B:** an icon rail with fly-outs.
- **C:** a Powder Toy-style bottom tray.

The user picked **B**. They then chose **icons only, with names on hover**, over named icons, and
approved the full-screen mockup ("Looks right, build it").

## Layout

```
┌──────────────────────── top bar ────────────────────────────────────────────┐
│ ▶ ⏭  Time ━●━  ↶ ↷  Reset Clear    [🔍 Search… /]    1 2 3 4 5 6   ⚙  Scenes ▾ │
├──┬───────────────────────────────────────────────────────────────────────────┤
│⛰ │ ┌fly-out──────────┐                                                       │
│💧│ │ Water            │                (the world)                          │
│🔩│ │   Ice Water Steam│                                                       │
│🔥│ │ Oil              │                                  ┌hover card┐        │
│🌿│ └─────────────────┘                                  │Water 24 °C│        │
│🧱│                                                        └──────────┘        │
│  │                                                                           │
│🛠│                                                                           │
├──┴──────────────────────── bottom bar ───────────────────────────────────────┤
│ L·Water  R·Erase  M·Fling                       ● ■ ▲  Size ━━●━━   60 fps 4812│
└──────────────────────────────────────────────────────────────────────────────┘
```

**Bars.**
- The top bar and bottom bar are each about 34 px tall.
- The rail is about 44 px wide.
- The world fits in the space left over.
- `--no-ui` hides all of it.

**Top bar, left to right:**
- Play/Pause (Space), Step (`.`).
- The time-scale slider, 0.05 to 2, log scale.
- Undo and Redo.
- Reset (R) and Clear (C).
- The search box (`/`).
- The view buttons 1 to 6: Look, Grid, Heat, Stress, Air, Sound.
- ⚙ for world settings.
- Scenes ▾.

**Rail.**
- One drawn icon per category, top to bottom: Earth, Water, Metal, Fire, Soft and Build.
- Tools sits at the bottom of the rail. (Changed after building, at the user's request: the tools are always showing, one icon each, stacked down the bottom of the rail, with no Tools fly-out.)
- Hovering an icon shows its name in a tooltip.
- Clicking an icon opens that category's fly-out. Clicking it again, pressing Esc, or clicking
  in the world closes it.

**Fly-out.**
- It lists the category's substances, each with a colour swatch and its name.
- Clicking a substance with the left, right or middle mouse button puts its everyday state on
  that button, and opens a row of its states below it. Clicking a state puts that state on that
  button.
- A substance with only one state shows no row.
- The Tools fly-out lists the tools the same way.
- The fly-out stays open while you pick, so you can try several.

**Bottom bar.**
- What each mouse button holds, in the button colours (left red, right blue, middle green).
- The brush shape (circle, square or triangle; Tab cycles it) and a size slider.
- FPS and the particle count, faint, at the right.

**Hover card.** It sits at the bottom-right corner of the world and shows what is under the
cursor: material and temperature, and the air pressure when it isn't neutral. With stats on (F3),
it also shows the timings.

**⚙ popover**, under the button:
- Edges: walls, no edge or loop.
- Gravity: down, floating or radial.
- Pump power.
- Quality (substeps).
- Sound on or off, volume, and the level meter.
- Stats.

Clicking outside it closes it.

**Scenes ▾.** A drop-down of the 15 scenes. Clicking one loads it.

**Search.**
- `/` or clicking the box focuses it. While it is focused, typing goes to it and every other
  shortcut is off.
- It matches substance names and state names, ignoring case, by substring. "steam" finds
  Water → Steam, and "cop" finds Copper and Molten copper.
- Up to 8 results show in a drop-down under the box.
- Clicking a result (with any mouse button) puts it on that button. Enter puts the first result
  on the left button.
- Esc, or clicking elsewhere, closes it.

## Categories (every material exactly once)

| Category | Substance: states (everyday state first) |
|---|---|
| Earth | Sand: Sand, Molten glass, Glass · Rock: Stone, Lava · Ash |
| Water | Water: Water, Ice, Steam · Oil |
| Metal | Iron: Iron, Molten iron, Rust · Steel: Steel, Molten steel · Copper: Copper, Molten copper · Tin: Tin, Molten tin · Bronze: Bronze, Molten bronze |
| Fire | Fire · Smoke · Gunpowder · TNT |
| Soft | Wood · Wax: Wax, Melted wax · Rubber: Rubber, Melted rubber · String · Fabric |
| Build | Wall · Pump · Vacuum |
| Tools | Heat, Freeze, Erase, Fling, Drag, Wind, Blast, Mic |

## Keys

- **1 to 6:** the views (Look, Grid, Heat, Stress, Air, Sound). This replaces 1 to 9 for
  materials.
- **Tool keys** stay as they are: H, F, E, G, D, W, B, M.
- **The other shortcuts** stay as they are: Space, `.`, R, C, Tab, Ctrl+Z, Ctrl+Y, the mouse
  wheel, Up and Down, and F3.
- **The old view letters** (V, T, S, A) keep working.
- **New:** `/` for search, and Esc to close whatever is open.

## Calls made (not discussed)

- **The fly-out stays open while you paint in the world**, so you can try several materials in a
  row. Esc, its icon, or another category closes it. The ⚙ popover, Scenes ▾ and search close
  on a click anywhere else, and that click doesn't paint.
- **Search covers materials and tools** (both go on mouse buttons), not scenes or settings.
  Matching a substance's name lists all its states ("iron": Iron, Molten iron, Rust), with
  results whose own name matches first.
- **Names** come from the materials' own names (`Material::name`), so the panels, search and
  hover card all agree. "Molten wax" is renamed "Melted wax", to match "Melted rubber".

- **Icons** are drawn as simple shapes in code (`src/icons.rs`). macroquad's font can't show
  emoji, and nothing new has to be shipped.
- **No custom window frame.** macroquad can't drop Windows' title bar, and it would mean changing
  how the window is made. The user was told and didn't ask for it. (Changed later, at the user's
  request: `src/frame.rs` wraps the window's message handler to take the system frame away, and
  the top bar draws its own window buttons and drags the window. `--native-frame` keeps the
  system's.)

## Code

- `src/catalog.rs`: the categories, substances and states as data, and the search.
- `src/icons.rs`: the drawn icons.
- `src/app.rs`: the old `sidebar()` is replaced by the bars, rail, fly-out, popovers and hover
  card. Clicks over any open UI never paint into the world.
- `src/ui.rs`: gains a tooltip and a text field.

## Tests

- **Catalogue:** every material appears exactly once, and each substance's first state is one of
  its own.
- **Search:**
  - "steam" finds Steam;
  - "cop" finds Copper and Molten copper;
  - "zzz" finds nothing;
  - case is ignored.
- **The rest** is checked by screenshots of the new UI with a fly-out, a popover and search open,
  through `--shot` with flags that open them.

## Left to the builder

Exact sizes, colours and icon shapes, and the order of buttons within a bar.
