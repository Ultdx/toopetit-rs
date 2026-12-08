# `toopetit-rs` Showcase Storyboard — Director's Cut v4 (65.3 s)

Silent `1920×1080 @ 60 fps` Cinema Mode master (`target/showcase/toopetit-rs-showcase.mp4`, post-production sound added separately).

## Locked Cinema Mode Quality

- **Resolution:** `1920×1080 @ 60 fps` (`1.0` render scale, zero adaptive downscaling)
- **Shading & Post:** `AgX` tonemapping, 6-level HDR Bloom (with glowing velocity-streaked emissive particles), Volumetric sunlight, TAA/TAAU, `LOD scale = 0.50`, `Fine Reach = 9.0 m`, `Fine Crowns = 50 m` (including HD conifer needle crowns), `View Distance = 14 km` (fog `10 km -> 14 km`), `object_ms = 250 ms`, zero HUD
- **Custom Showcase Scenes (`scenes/showcase/`):** `forest-slice.json`, `forest-fire.json`, `ore-cave.json`, `alpine-boulder.json`, `brick-house.json`, `showcase-coast.json`, `snow-mountains.json`, `grand-landscape.json`

## 16-Shot Director's Cut v4 Sequence (`65.3 s` / `3,918` frames)

| # | Dur | Scene | Camera | Live Action & Visual Payoff |
|---|-----|-------|--------|-----------------------------|
| **01** | `4.8 s` | `showcase-coast` | Elevated 5-blast orbit -> tight crater zoom | **Opening Hook — 5-Blast Beach Orbit -> Crater Voxel Close-Up:** 5 staggered waterline explosions carve interlocking beach craters flooded by surf, then camera swoops low (`2.3 m`) right onto the carved `1 cm` crater rim & turquoise water. |
| **02** | `3.6 s` | `forest-slice` | Medium trunk -> tight macro zoom (`1.1 m`) | **Macro Tree Cut & Inner Wood Rings:** Horizontal saw cut through a thick 52 cm oak trunk (`0.23 s`); camera zooms straight onto the freshly exposed `1 cm` cross-section revealing dark bark, pale sapwood, concentric annual growth rings & heartwood pith as the upper tree topples cleanly. |
| **03** | `4.8 s` | `dunes` | Distant Pyramid -> fast swoop -> dig -> macro voxel orbit | **Great Pyramid Excavation & Macro Voxel Orbit:** Opens on the monumental Great Pyramid from afar across golden desert dunes (`110 m`), swoops straight up to its stepped limestone masonry (`1.55 s`), excavates 3 deep overlapping limestone bites (`1.55–2.55 s`), then glides into a tight `1.3–1.5 m` orbiting macro zoom inspecting the carved `1 cm` stone voxels in 3D parallax. |
| **04** | `4.6 s` | `test-river` | Elevated 3/4 gorge rail | **Real-Time River Branch Carving:** Progressively carves an open-top curving new side branch directly off the flowing main river bank, diverting live shallow water over the cliff into a twin waterfall. |
| **05** | `4.6 s` | `forest-fire` | Sunlit woodland rail | **Burning Tree & Grass -> Water Extinguish & Vapor:** Fast-licking orange flames & rich dark rising smoke race up a forest oak and brush, then poured water splashes onto the blaze — extinguishing flames live into translucent billowing white vapor. |
| **06** | `4.8 s` | `ore-cave` | Sunlit hillside approach -> portal glide inside | **Surface Entry Into Dark Ore Cavern:** Opens outside in bright daylight facing a dark rock cave portal, glides smoothly inside (live `worldSky` daylight-to-darkness transition), places glowing torches revealing tasteful copper/malachite/gold/tin/crystal veins in the basalt walls, and mines deeper. |
| **07** | `3.4 s` | `alpine-boulder` | Low alpine ridge pullback | **Alpine Granite Crag Shatter:** Rigid-body mass-scaled Voronoi explosion (`24`-box tight colliders, `blast_bodies=14`) shattering a mossy granite crag into heavy, realistic tumbling `1 cm` blocks facing 480 m snowy peaks. |
| **08** | `6.2 s` | `brick-house` | Macro alveoli -> white paint -> breach -> ultra-close broken brick | **Hollow Alveolar Bricks -> White Paint -> Breach -> Macro Broken Brick:** Lays `2×3` hollow terracotta bricks, pulls back as live whitewash paint (`ModifyOp::Replace`) sweeps across the facade, breaches the wall, then zooms ultra-close (`~0.55 m`) directly into a half-shattered hollow brick still seated in the jagged breach edge to reveal its broken `2×3` inner chambers & white exterior skin. |
| **09** | `4.5 s` | `showcase-coast` | Seaward chase -> low swoop over tire prints | **Clean Beach Car Drive -> Tire Prints Close-Up:** Red voxel car cruises clean golden sand beside surf then camera swoops low onto crisp `1 cm` chevron tire ruts. |
| **10** | `3.5 s` | `snow-mountains` | Hero front-3/4 tracking shot | **Alpine Blizzard & HD Needle Conifers:** Fully settled snow (zero raised square tiles), lush HD fine-crown needle spruces & firs overlooking the turquoise alpine lake, and driving blizzard flakes coating sprinting Erika. |
| **11** | `1.0 s` | `fortress` | Locked siege tripod | **Fortress Rampart Breach (1.0 s Smash Cut):** Immediate rampart blast at `0.10 s` hard-cutting at `1.00 s` right in the peak mid-explosion chaos of flying `1 cm` limestone blocks! |
| **12** | `2.0 s` | `demo` | Sleek banking wingman-chase sweep | **Voxel Airplane Flying Over `demo`:** Real-physics voxel propeller airplane banking smoothly at `~30 m/s` over `demo`'s sunlit turquoise bay, palm coastline, lighthouse & alpine mountains. |
| **13** | `5.2 s` | `grand-landscape` | 14 km cloudy scroll -> cubic dive to camp cliff | **14 km Cloudy HD Forest -> Pickaxe Cliff Mining With Sparks:** Sweeps across the 14 km cloudy multi-species forest (HD needle firs), then dives into the torchlit camp where Erika performs her Mixamo `"attack"` downward pickaxe strike against a dark granite/copper crag — bursting bright blooming HDR steel-on-stone sparks & flying rock ejecta! |
| **14** | `4.5 s` | `grand-landscape` | Wide camp + 14 km twilight-to-night rail | **Ridge Camp & 14 km Day-to-Night Timelapse With Glowing Sparks:** Smooth afternoon (`15.6 h`) -> sunset -> deep starry night (`22.6 h`) timelapse as camp torches and flying HDR pickaxe sparks light up the night with clean moonlit clouds & ocean reflections. |
| **15** | `3.2 s` | `demo` | Fast overhead traveling pass | **Sailboat on Open Sea — Fast Overhead Traveling Pass:** Voxel sailboat slicing across sunlit sparkling turquoise ocean waves as a fast dynamic camera races right over the billowing white mainsail and streaks past the bow. |
| **16** | `4.6 s` | `showcase-coast` | Locked coastal storm tripod -> extended title card | **Ocean Storm Lightning Finale & Extended Title Card:** Driving rain & storm waves -> centered twin lightning bolt strike (`2.10 s`) -> smash cut (`2.45 s`) to an extended **`2.15 s`** hold on crisp `toopetit-rs — CENTIMETRIC RUST VOXEL ENGINE`. |

## Recorder Commands

```bash
# Fast 960x540 visual audit of all modified v4 shots (2x2 contact sheets)
cargo run --release -p tp-showcase -- --mode=preview --shots=3,8,11,12,13,14,15,16

# Final 1920x1080 @ 60 fps master MP4 (all 16 shots)
cargo run --release -p tp-showcase -- --mode=record --shots=1-16 --width=1920 --height=1080 --fps=60 --crf=15
```
