# ML Challenge · Round 2: Dark Fleet 🚢

**48 hours · Thursday 10 Dec 2026, 10:00 AM IST → Saturday 12 Dec 2026, 10:00 AM IST**
**Prizes: ₹50,000 · ₹25,000 · ₹15,000 · ₹5,000 · ₹5,000**, plus internship opportunities for the top 5.

---

## The story

Every large ship at sea broadcasts its position every few minutes over **AIS** (Automatic Identification System): where it is, how fast it is going, which way it is pointing, and what it says it is doing.

Most ships are honest. Some are not. They **switch off their transponders** to fish where they shouldn't, **fake their GPS position**, **swap identities** with another ship, or **meet in the middle of the ocean** to move fuel or catch where no one is watching. Coast guards can't board every ship. They need a model that reads the tracks and says *what each ship was really doing*.

You are building that model.

You get labelled tracks from the **Arabian Sea (June–August 2026)**. You will be tested on ships in a **different sea, the Bay of Bengal (October–November 2026)**: a different fleet, different weather, different reporting, and a different mix of behaviours. You also get **25,000 unlabelled tracks from the Bay of Bengal**. Use them if you can.

> The data is synthetic, built for this challenge. It looks and behaves like real AIS data, but you can't look the answers up anywhere.

---

## The task

For every ship in the test set, predict **one of 18 behaviours**:

| # | Label | What the ship was doing |
|---|---|---|
| 1 | `cargo_transit` | Cargo ship sailing a normal route |
| 2 | `tanker_transit` | Tanker sailing a normal route |
| 3 | `sanctions_tanker` | Tanker moving cargo for a sanctioned network: hides its route, keeps changing flags and owners |
| 4 | `at_anchor` | Waiting at anchor near a port |
| 5 | `rendezvous_wait` | Loitering far offshore, waiting to meet someone |
| 6 | `drifting_breakdown` | Engine failure, drifting with the current |
| 7 | `trawling` | Fishing with a trawl net |
| 8 | `longlining` | Fishing with longlines (set, soak, haul) |
| 9 | `purse_seining` | Fishing by encircling a school of fish |
| 10 | `research_survey` | Scientific survey vessel running survey lines |
| 11 | `mpa_fishing` | Fishing **inside a protected zone** |
| 12 | `unlicensed_fishing` | Fishing **without a valid licence** for that sector, date or gear |
| 13 | `fuel_transfer` | Ship-to-ship fuel transfer at sea (both ships get this label) |
| 14 | `catch_transshipment` | Fishing vessel moves its catch to a refrigerated cargo ship at sea (both ships) |
| 15 | `rescue_assist` | A ship broke down and another ship came to tow or assist it (both ships) |
| 16 | `gps_spoofing` | The ship broadcasts a **fake position** for part of its track |
| 17 | `identity_swap` | Two ships **swap AIS identities** partway through (both IDs get this label) |
| 18 | `going_dark` | The ship **deliberately switches off AIS** to hide what it does |

Some behaviours only show up when you look at **more than one ship at a time**, or when you **join the side tables** (registry, licences, protected zones, port calls).

---

## Evaluation

**Macro-F1 over all 18 classes.** Every class counts equally: getting the rare ones right matters as much as getting cargo ships right.

- The leaderboard shows your **Public** score, on about 30% of the test ships.
- Final ranking uses the **Private** score, on the other 70%. It is revealed when the round ends.
- Your last valid upload counts. Daily upload limits are shown on the leaderboard page.

> This is a hard problem on purpose. A strong score here is **well below 0.5**. Don't be discouraged by your first numbers: every 0.01 counts.

---

## Files

| File | What's in it |
|---|---|
| `train_pings.parquet` | ~4.4 M AIS messages from **25,000 labelled ships** (Arabian Sea) |
| `train_labels.csv` | `ship_id,label` for the training ships. ⚠️ Labels come from field reports and **about 1 in 10 is wrong**. |
| `unlabelled_pings.parquet` | ~3.0 M messages from **25,000 unlabelled ships** (Bay of Bengal) |
| `test_pings.parquet` | ~1.8 M messages from **15,000 test ships** (Bay of Bengal) |
| `vessels.csv` | Ship registry for every ship: type, flag, length, tonnage, year built, owner, IMO number present |
| `registry_history.csv` | Past changes of flag and name |
| `port_calls.csv` | Port calls in the 90 days before the track |
| `licences.csv` | Fishing licences: sector, gear and valid dates |
| `ports.csv` | Ports and offshore anchorages |
| `protected_zones.csv` | Protected-zone polygons (vertices in order) |
| `sectors.csv` | Fishing sector grid (lat/lon boxes) |
| `sample_submission.csv` | The format to upload |

### AIS message columns (`*_pings.parquet`)

| Column | Meaning |
|---|---|
| `ship_id` | Ship identifier |
| `ts` | Unix time (seconds, UTC) |
| `lat`, `lon` | Reported position |
| `sog` | Speed over ground (knots) |
| `cog` | Course over ground (degrees) |
| `heading` | Where the bow points (degrees; `511` = not available) |
| `rot` | Rate of turn (`-128` = not available) |
| `nav_status` | Navigation status the crew set: 0 under way, 1 at anchor, 2 not under command, 5 moored, 7 fishing, 8 sailing, 15 undefined |
| `draught` | Reported draught (m) |
| `msg_type` | AIS message type (1/2/3 class A, 18 class B) |
| `receiver` | `T` terrestrial station or `S` satellite |
| `rssi` | Received signal strength (dBm) |
| `ais_class` | Transponder class A or B |
| `dim_bow`, `dim_stern` | Antenna distance to bow and stern (m) |
| `destination` | Declared destination port |
| `wind_speed`, `wave_height` | Weather at that point (m/s, m) |
| `current_speed`, `current_dir` | Ocean current (knots, degrees, direction it flows towards) |
| `depth_m` | Sea depth (m) |
| `dist_shore_km` | Distance from the coast (km) |
| `is_night` | 1 if local night time |
| `firmware` | Transponder firmware version |

Real AIS data is messy, and so is this: some messages are **duplicated**, some fields are **missing**, positions have **GPS noise**, and there are **gaps** where no receiver heard the ship.

---

## Submission format

A CSV with **one row per test ship** and exactly these columns:

```
id,label
V000C24Q,trawling
V001K8MZ,cargo_transit
...
```

- `id` = the test `ship_id`. All 15,000 test ships must be present.
- `label` = one of the 18 labels above, spelled exactly.

---

## Rules

- Use only the data provided. **No external AIS or labelled data.** Pre-trained models and open-source libraries are fine.
- No hand-labelling the test set.
- One account per person. Teams of up to 4. Don't share code or predictions between teams during the round.
- The top 5 teams must share their **code and a short write-up** within 24 hours of the round ending. Results must be reproducible.
- Any team that breaks the rules is disqualified.

---

## Hints

- A ship's **speed and turning pattern** tells you a lot, but not everything. Many behaviours look alike on their own.
- **Ships that meet** are close together at the same time. The IDs don't tell you who met whom.
- **What a ship says** (destination, status, position) and **what it does** (course, speed, who heard it) don't always agree.
- The test sea is different. **Validate like it's a new sea**, not with a random split of the training data.
- Training labels are noisy. A model that believes every label will learn the mistakes too.

Good luck. Find the dark fleet. 🌊
