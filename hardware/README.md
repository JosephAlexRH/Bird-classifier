# Hardware

Printable parts for the field kit. Everything mounts on a **1.5 in (38 mm)
webbing strap** around a tree, with no strap threaded through any part:

1. Clip the strap around the trunk with its side-release buckle and leave it slack.
2. Slide one **tree plate** per module onto the strap from below, then pull the
   strap tail tight. A swing gate under the channel stops the plate dropping off.
3. Slide a module (camera mount or Pi case) down onto a plate's dovetail until it
   bottoms out. Push a cross pin through it so it can't lift off.

Several plates can share one strap, so cameras can face different directions
around the same trunk with the hub beside them.

GitHub shows a rotatable 3D preview when you open any `.stl` file below.

## Parts

Sizes are bounding boxes in mm (X × Y × Z as exported).

### Tree mount ([`stl/tree_mount/`](stl/tree_mount/))

| File | Part | Size (mm) | Qty | Notes |
|---|---|---|---|---|
| [`tree_plate.stl`](stl/tree_mount/tree_plate.stl) | Tree plate: side-loading strap channel (41 × 4.5 mm), two bark rails on the back, male dovetail (16 → 22 mm wide, 6 mm deep) on the front | 50 × 29.5 × 47 | 1 per module | Captive M5 nut pockets in the sides for the gate bolts |
| [`tree_plate_gate.stl`](stl/tree_mount/tree_plate_gate.stl) | Swing gate that closes the bottom of the strap channel | 50 × 23.5 × 5 | 1 per plate | Pivots on one M5 bolt; the other bolt takes an M5 knob so it opens by hand |

### Camera ([`stl/camera/`](stl/camera/))

| File | Part | Size (mm) | Qty | Notes |
|---|---|---|---|---|
| [`camera_mount_base.stl`](stl/camera/camera_mount_base.stl) | Camera base: female dovetail block, arm with 45° brace, and the rosette the swivel locks onto | 32 × 47.7 × 31 | 1 per camera | Print arm-down, no supports. The cross-pin hole is 14 mm up the block |
| [`camera_mount_swivel.stl`](stl/camera/camera_mount_swivel.stl) | Swivel joint between the base rosette and the case adapter | 26 × 44.5 × 20.1 | 1 per camera | Clamped with an M5 bolt and knob |
| [`camera_mount_adapter.stl`](stl/camera/camera_mount_adapter.stl) | GoPro-style adapter that bolts to the back of the camera case | 40 × 32 × 26.5 | 1 per camera | Two M3 hex-nut pockets on top, 20 mm apart along the 32 mm side; M3 screws come through from inside the case |
| `camera_case_body.stl` *(not included)* | Case body for the Freenove ESP32-S3 WROOM CAM: board pockets, hinge along one long side, latch post on the other | 51.3 × 78.5 × 29.1 | 1 per camera | Not redistributable, see [Third-party parts](#third-party-parts). USB cable exits the open short end |
| `camera_case_lid.stl` *(not included)* | Lid with lens hole, vents and hinge knuckles | 41.4 × 78.5 × 7 | 1 per camera | Not redistributable, see [Third-party parts](#third-party-parts). Print face-down |

### Hub ([`stl/hub/`](stl/hub/))

| File | Part | Size (mm) | Qty | Notes |
|---|---|---|---|---|
| [`pi_case_tray.stl`](stl/hub/pi_case_tray.stl) | Raspberry Pi Zero 2 W tray with standoffs, port cut-outs and an integrated female dovetail underneath | 87.7 × 35.6 × 49.4 | 1 | Print floor-down, no supports. Ports face the ground when mounted |
| [`pi_case_lid.stl`](stl/hub/pi_case_lid.stl) | Lid, hinged on one short end, latched on the other | 77.8 × 35.6 × 7 | 1 | Opens 180° |

### Shared ([`stl/common/`](stl/common/))

| File | Part | Size (mm) | Qty | Notes |
|---|---|---|---|---|
| [`latch_button.stl`](stl/common/latch_button.stl) | Hand-turn latch for the Pi and camera case lids | 17.5 × 9 × 5.7 | 1 per case | Locked: arm over the lid. Open: turn 90°. Only lifts off its post at 180° |
| [`knob_m5.stl`](stl/common/knob_m5.stl) | Knob for an M5 bolt head | 23.5 × 23.5 × 8 | 1 per plate gate + 1 per camera swivel | Lets the gate and swivel be adjusted without tools |

### Suet feeder ([`stl/feeder/`](stl/feeder/))

A suet cage for the second feeding station, giving the models a different scene
and different visitors from the hanging seed feeder.

| File | Part | Size (mm) | Qty | Notes |
|---|---|---|---|---|
| [`suet_feeder_cage.stl`](stl/feeder/suet_feeder_cage.stl) | Cage body | 118 × 121 × 41 | 1 | |
| [`suet_feeder_door.stl`](stl/feeder/suet_feeder_door.stl) | Grid door birds feed through | 115 × 112.5 × 3.5 | 1 | |
| [`suet_feeder_turn_button.stl`](stl/feeder/suet_feeder_turn_button.stl) | Turn button that holds the door shut | 10 × 26 × 3.5 | 1 | |

## Other hardware you need

| Item | Qty | Used for |
|---|---|---|
| 1.5 in (38 mm) webbing strap with side-release buckle | 1 per tree | Holds every plate on the trunk |
| M5 bolt + captive M5 nut | 2 per tree plate | Gate pivot and gate lock |
| M5 bolt | 1 per camera | Swivel clamp (with `knob_m5`) |
| M3 bolt, about 35 mm (or a printed/filament pin) | 1 per module | Cross pin that locks a module onto its plate |
| M3 screw + M3 nut | 2 per camera | Case to `camera_mount_adapter` (nuts sit in the adapter's hex pockets) |
| 1.75 mm filament offcut | 1 per hinge | Hinge pin (2.0 mm holes); cut to the lid length |

## Printing

- Prototypes were printed in PLA. **Use PETG for anything left outdoors**, as
  PLA softens in summer sun.
- The dovetail clearance is 0.2 mm, tested in PLA. Print one plate and one
  module first when switching material or printer, and check the slide.

## Third-party parts

The camera case is my own design apart from its **front face plate**, which
comes from xian's
[ESP32S3 Camera Dev Board case](https://makerworld.com/en/models/1602543-esp32s3-camera-dev-board)
on MakerWorld. That model is under MakerWorld's **Standard Digital File
License**, which doesn't allow its files or modified versions to be shared, so
the case body and lid (and the retired snap-fit pair) are **not in this
repository**.

Until the face plate is replaced with my own, you can use xian's original case:
drill two M3 holes 20 mm apart on the back and bolt on
`camera_mount_adapter.stl`, with the nuts in the adapter's hex pockets.

Everything else in this folder is my own design and MIT-licensed, like the code.
