# ESP32 Bird Classifier

[![CI](https://github.com/JosephAlexRH/Bird-classifier/actions/workflows/build.yml/badge.svg)](https://github.com/JosephAlexRH/Bird-classifier/actions/workflows/build.yml)

Low-cost, offline bird monitoring for the field. ESP32-S3 cameras strap onto
trees and stream to a Raspberry Pi Zero 2 W hub. The hub finds the bird, crops
it, identifies the species and groups the captures into visits, with no
internet and no cloud model.

<!-- TODO(media): hero.gif. -->
![Field kit at a garden feeder: two ESP32-S3 cameras strapped to a tree, the Pi Zero 2 W](docs/media/field_rig.jpg)

## Why

Bird surveys are usually manual counts or expensive trail cameras whose
footage someone still has to sort through. The aim is a kit cheap enough to
deploy several cameras per site, which produces records you can analyse: who
visited, when, and how often. That is the raw material for things like
assessing a build site's effect on local wildlife or spotting sudden
population changes.

![two house sparrows and a tufted titmouse](docs/media/target_tracking.png)

The goal is a system that finds **every** bird in the scene, follows each one
from frame to frame, and labels it. The output is then a count of individual
birds and their species rather than a pile of photos.

## At a glance

| | |
|---|---|
| **Cameras** | Mixed fleet of Freenove ESP32-S3 WROOM CAM and AI Thinker ESP32-CAM boards, OV2640 and OV5640 sensors |
| **Hub** | Raspberry Pi Zero 2 W with its own Wi-Fi hotspot, a USB drive for captures and a PiRTC clock. Runs fully offline |
| **Models** | Three int8/uint8 TFLite stages: bird localiser (128 px, 249 KB), isBird gate (224 px, 2.7 MB) and species classifier (31 local species, 2.8 MB) |
| **Data** | About 6,900 hand-reviewed frames from my own cameras across 23 camera/framing sessions, plus CUB-200-2011 and iNaturalist 2021 with machine-generated bounding boxes |
| **Engineering** | Auto-registering camera fleet with mDNS discovery and health telemetry (crash, watchdog and brownout counters); about 370 Python tests; CI builds firmware for both boards |
| **Enclosures** | 3D-printed, tool-free modules that slide onto a 1.5 in tree strap. See [Hardware](#hardware) |

## How it works

```mermaid
flowchart LR
    subgraph Fleet["Camera fleet · strapped around the site"]
        direction TB
        C1["Camera 1<br/>ESP32-S3 · OV5640"]
        C2["Camera 2<br/>ESP32-S3 · OV5640"]
        C3["Camera 3<br/>ESP32-CAM · OV2640"]
        CN["Camera N<br/>any board + sensor mix"]
    end

    subgraph Hub["Raspberry Pi Zero 2 W hub · offline Wi-Fi hotspot"]
        direction TB
        IN["Fleet intake<br/>auto-registration · health · per-camera background"]
        L["Localiser<br/>where is the bird?"]
        G["isBird gate<br/>drop empty crops"]
        S["Species classifier<br/>31 local species"]
        V["Visit grouping<br/>same camera + time window"]
        D[("USB drive<br/>original JPEG + JSON sidecars")]
        IN -->|motion crop| L --> G --> S --> V --> D
    end

    Fleet ==>|JPEG frames + heartbeats over Wi-Fi| Hub
    Hub -->|visits to review| UI["Review dashboard<br/>+ hand labelling"]
    UI -->|labels| T["Laptop<br/>retrain + evaluate"]
    T -.->|new TFLite models| Hub
```

![A tufted titmouse lands on a cable between two captures: what changed, the isBird gate, the species crop and the species prediction](docs/media/pipeline_stages.png)

*A real arrival, 2 s apart, run through the deployed v5 models. The gate
correctly calls it a bird, but the species model, trained mostly on birds at
the feeder, ranks this backlit view of a titmouse on a cable as a Blue Jay.*

1. Cameras register with the hub by heartbeat and find it as `birdhub.local`,
   so every camera can carry the same config file.
2. The hub keeps a background for each camera and crops the region where
   something moved.
3. The localiser boxes candidate birds and the isBird gate rejects empty
   crops. The species model then labels each bird.
4. The original JPEG and its acquisition metadata are saved untouched. Motion,
   inference and review results go in separate sidecar files, so the evidence
   can always be re-scored by a newer model.
5. Captures from the same camera and time window become a **visit**, which is
   the unit reviewed in the dashboard and used for evaluation.

![Bird Hub dashboard with two cameras registered, showing a saved frame where the hub found a bird](docs/media/dashboard.png)

## Results

All numbers come from a **frozen holdout**: 15% of my own captures, chosen
by 15-minute time blocks with a 60-second buffer either side so that
near-identical burst frames can't leak between training and test. The holdout
was frozen on 28 Nov 2026, and every model since is scored against the same
frames.

| Stage | Metric | Holdout result |
|---|---|---|
| isBird gate | Recall / false-positive rate / precision | **93.2% / 2.4% / 98.0%** (1,000 bird and 794 empty frames) |
| Localiser | Hand-drawn boxes found | **75.3%** of 1,872. Puts at least one false box on 29.8% of empty frames |
| Species, full pipeline | Top-1 / macro recall | **75.2% / 64.3%** (1,796 crops) |
| Species, per visit | Top-1 | **76.2%** (63 visit tracks) |

![Confusion matrix of the v5 species classifier on the frozen holdout](docs/media/confusion_v5.png)

Most of the errors are birds called **House Sparrow**, the most common
species at my feeder. They make up 78% of test boxes, and the model leans
towards them. Nuthatches, chickadees and titmice lose the most to it as they share a similar profile.

### What doesn't work yet

**New scenes.** When I moved a camera, the previous models' isBird recall
fell to **31.9%** and the localiser's to **12.0%** on the new session
(2,750 frames). Their precision stayed at 99.7%: the models had learned what a
bird looks like *at that feeder*, not what a bird looks like. The titmouse in the
figure above is the same problem at the species level. My next steps:

- Collect from more trees, angles and backgrounds. A strapped-on bait station
  and multi-camera rigs exist mainly for this.
- Report a leave-one-scene-out score next to the holdout score.
- Pre-label new sessions with a large off-the-shelf detector so I only correct
  boxes rather than draw them.
- Current hardware-enclosures not weatherproof. The enclosures must be airtight while also allowing heat reduction on the Pi, I am currently working on a design using aluminum sheets as a way to draw heat.

**Automatic labelling.** I want the system to remove most of the manual
species labelling. No species currently reaches the 95% precision I set for
auto-accepting a label, so every visit still goes to review. The goal is
selective automation: auto-accept the species that clear the bar and queue
the rest. This not only will save me hours of labelling, but may also open the door to automated improvement as captures are taken. 

<!-- TODO(media): results.png -->

## Hardware

Every module (Pi hub case, camera mount, battery cradle) has a female dovetail
that slides onto a plate clipped to a 1.5 in webbing strap. A cross pin
locks it in place. Plates slip onto a slack strap from below, so several
cameras can sit at different angles around one trunk without threading the
strap through anything. Lids use a printed hinge (with a 1.75 mm filament
pin) and a hand-turn latch, so nothing needs tools once it's up a ladder.

<!-- TODO(media): enclosure_exploded.jpg. Shot 5 in docs/media/README.md -->
![Printed parts laid out: tree plate, Pi case, camera base and case](docs/media/enclosure_exploded.jpg)

STL files, quantities, print notes and the bolts you need are in
[`hardware/README.md`](hardware/README.md).

| Part                                                       | Status |
|------------------------------------------------------------|---|
| Tree plate with side-loading strap channel and dovetail    | Printed and tested |
| Pi Zero 2 W case with integrated dovetail, hinge and latch | Printed and tested |
| Camera base (articulated M5 swivel) and camera case        | Printed and tested |
| Modular suet feeder (cage, door, turn button)              | Printed and in use |
| Battery cradle                                             | Planned |
| Solar Panel module                                         | Planned |

Print in PETG versions so it doesn't melt in the summer.

## Quick start

### 1. Flash a camera

1. Install PlatformIO.
2. Copy `data/config.example.json` to the root of a FAT32 microSD card as
   `config.json`, and set the 2.4 GHz Wi-Fi credentials.
3. Build and upload:

   ```powershell
   pio run -e freenove_s3 -t upload   # Freenove ESP32-S3 WROOM CAM
   pio run -e esp32cam -t upload      # AI Thinker ESP32-CAM
   pio device monitor
   ```

See the [ESP32-S3 bring-up and field guide](docs/esp32-s3-bringup.md) and the
[camera firmware guide](docs/camera-firmware.md).

### 2. Test from a laptop

```powershell
python -m pip install -r .\server\requirements.txt
python .\server\laptop_test_server.py --camera-url http://CAMERA_IP
```

Open `http://127.0.0.1:5000` to preview frames, edit settings, draw a motion
ROI and save test captures.

### 3. Run the Pi hub

```bash
sudo bash deploy/install_pi_hub.sh
```

For a site with no router, the Pi runs its own `BirdHub` network (hub at
`192.168.4.1`). A jumper on GPIO pins 39–40 selects field mode at boot, so
deploying is: jumper on, USB drive in, power the hub, then the cameras. See
the [server and deployment guide](server/README.md).

### Run the tests

```bash
python -m pip install -r server/requirements.txt pandas pytest
python -m pytest
```

## Repository layout

| Path | Purpose |
|---|---|
| `src/`, `include/`, `data/` | Camera firmware (ESP32-CAM and ESP32-S3) and example configuration |
| `server/` | Laptop receiver, Pi hub, dashboards, inference and monitoring |
| `deploy/` | Pi service, hotspot, collection, backup and update helpers |
| `Models/` | Training notebooks, model contracts, manifests and evaluation runs |
| `Notebooks/` | Dataset preparation (CUB-200-2011, iNaturalist bounding boxes, capture manifests) |
| `scripts/` | Labelling, bounding-box review, evaluation, backup and archive tools |
| `hardware/` | Enclosure STLs|
| `test/` | Python unit and integration tests |

## Roadmap

- [ ] Weatherproof enclosures. Design the battery cradle
- [ ] Multi-day unattended field test: power budget, survival of a power pull, uptime log
- [ ] Deployment in field including, woods, national parks, marshes. After explicit permission from whoever's land it is. 
- [ ] Selective auto-labelling at 95% precision
- [ ] Export visits as a standard camera-trap dataset (Camtrap DP) that records camera effort

## Security

The camera and hub APIs have no authentication. Keep them on a trusted LAN or
the private hub hotspot, and never forward their ports to the internet.

## Credits

- [CUB-200-2011](https://www.vision.caltech.edu/datasets/cub_200_2011/), Wah et al., Caltech
- [iNaturalist 2021](https://github.com/visipedia/inat_comp/tree/master/2021) competition dataset
- The ESP32-S3 camera case is adapted from this ESP32S3 Camera Dev Board by : xian ([source](https://makerworld.com/en/models/1602543-esp32s3-camera-dev-board#profileId-1689379)).
  I modified it in Blender by adding a latch on the lid and making it compatible with the Gopro .
- Early architecture and quantisation choices followed *TinyML* by Pete Warden
  and Daniel Situnayake.

## License

Code and my own hardware designs are [MIT](LICENSE). The ESP32-S3 camera case
is adapted from xian's MakerWorld model, whose licence doesn't allow
redistribution, so it isn't included; see [`hardware/README.md`](hardware/README.md#third-party-parts).
