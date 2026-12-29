# `sprite2glb` — Generic 2D Sprite → Rigged Animated 3D GLB Framework

Converts **any** *DBZ: Buu's Fury* ROM sprite array (or custom 2D PNGs) into a **100% self-contained, Y-up `+Z`-forward, 17-bone rigged glTF 2.0 `.glb`** with **21 baked 30 FPS animations** matching our 2.5D isometric convention (`yaw=35°`, `pitch=-24°`).

## How It Works
1. **Multi-View Visual Hull (Space Carving)** — carves a solid 3D voxel volume from `front × back × side` silhouettes, culls hidden internal faces, and projects exact pixel colors from the nearest visible sprite camera onto each face (`relief` mode also supports single-image beveled extrusion).
2. **Sharp Color Atlas** — packs unique colors into a padded nearest-neighbor PNG atlas embedded directly inside the `.glb` (`external_uris: []`).
3. **Automatic 17-Bone Humanoid Rig** — measures each sprite's real proportions (waist, chest, shoulder span, hip width) so slim, kid, and bulky characters all auto-rig cleanly.
4. **21 Standing-Pose Animations @ 30 FPS** — `idle`, `walk`, `run`, `fly_idle`, `fly_move`, `block`, `punch_1`–`3`, `kick`, `energy_punch`, `ki_charge`, `ki_blast`, `special_charge`, `special_fire`, `transform_ssj`, `hurt`, `knockdown`, `pickup_interact`, `power_pose`, `victory`.

## Usage

```powershell
# 1. Directly from a Buu's Fury ROM sprite array offset:
python sprite2glb\sprite2glb.py --rom-offset 0x427450 --name kid_buu_voxel --out sprite2glb\out

# 2. Custom PNG views (right side auto-mirrors --side if omitted):
python sprite2glb\sprite2glb.py --front f.png --back b.png --side s.png --name custom_hero

# 3. Single front PNG (beveled relief mode):
python sprite2glb\sprite2glb.py --front f.png --mode relief --depth 10 --name npc

# Optional tuning:
#   --preset hero | bulky | quick
#   --height 4.2   (3.1 for kid characters)
```

## Outputs per Character
- `<out>/<name>_animated.glb` (100% self-contained glTF 2.0)
- `<out>/<name>_animation_mapping.json`
- `<out>/previews/<name>_4views.png`
- `<out>/previews/<name>_animations_sheet.png`
- `<out>/previews/<name>_walk.gif`, `<name>_kick.gif`
