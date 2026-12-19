# signd models (proof of concept)

- `sign_detector.onnx`: YOLO11n sign detector at 416x416, two classes (0 speed limit sign, 1 road work sign), trained
  with Ultralytics (AGPL-3.0). Training data includes Mapillary imagery (CC BY-SA 4.0). Not upstream-clean; to be replaced
  by a clean detector.
- `sign_detector_local.onnx`: the same detector weights exported at 160x160, for re-finding a tracked sign.
- `school_classifier.onnx` (optional): school zone check on 40x60 crops of the area above a speed sign (none / school
  pentagon), trained on Mapillary school zone photos (CC BY-SA 4.0, eye-checked) shrunk to 3X sizes, and negatives above
  ordinary speed signs from Mapillary and own drives.
- `worker_classifier.onnx` (optional): work zone check on 44x44 crops of a detected sign (other / road work sign: Ontario
  TC-2 orange diamond with a person digging, flagger signs), trained on Mapillary roadworks photos (CC BY-SA 4.0) and
  eye-labelled own-drive crops cut from raw camera frames as signd sees them. 44, not 40: the 3X compiler fails on 32,
  40 and 48 inputs.
- `sign_classifier.onnx`: value classifier on 64x96 panel+tab crops (10..130 km/h step 5, reject, end of zone), trained on synthetic signs,
  own drives and Mapillary crops (CC BY-SA 4.0).

Negatives (classifier v7, 2026-11-04): licence plates were read as signs at red lights, and a Highway 416 crown shield
as 40. The classifier now also trains on licence plates found in own drives while stopped or slow (OWLv2, reviewed by
eye), plates signd actually misread, and synthetic King's Highway shields, all as 'reject'. On held-out drives
(incl. the 2026-11-04 drive): 35/36 signs read (was 33), no plate, shield or end-of-zone accepts (was one plate). A
detector retrained with the same plates was tried and not shipped: it found more signs but read a dusk "50 AREA ENDS"
as 50 and lost another sign.

Classifier v9 (2026-11-10): retrained with signs from the 2026-11-08/09 drives (416, city, dusk), reviewed by eye.
Yellow advisory signs, "ahead" signs (up arrow), green guide signs and route shields on those drives are trained as
'reject'. Crops OCR could not read are no longer trained as 'reject' (v8 did, and learned to reject real dusk signs).
Every accepted limit over all 28 drives was checked by eye: 200 correct (v7: 179), on held-out drives 58 (v7: 52) of
64 signs found by any version; the only wrong accept is an "ahead" 80 on a Highway 416 off-ramp, which v7 also makes
(v7 additionally accepted an "ahead" 60 and a county road shield as 15). Detector unchanged.

Classifier v10 (2026-11-12): retrained with ~2x the Mapillary signs (Ottawa, 416/417/401 corridors; OCR-verified,
10.8k) and synthetic signs with condition plates (times/days/school/community safety zone) and TRUCKS plates as
'reject'. Replayed over all 29 drives with the filter's plausibility rules: 204 correct accepts graded before (v9: 200)
plus 2 new ones checked by eye, and the same single wrong accept (the "ahead" 80 on the Highway 416 work zone). It reads
a "MAXIMUM 40 ... ENDS" sign as end of zone where v9 accepted 40; it misses a night 80 and a 40 with plates below
that v9 reads. Without the plausibility rules it reads county road markers as 15/45 (as v9 seeds 0 and 2 do):
Mapillary-capped and synthetic county marker retrains did not fix that.

School check v1 (2026-11-23): own drives (never trained on) 15/15 school sign crops found, 0 false; Mapillary held-out
129/129 found, 10/563 false (a yellow curve + advisory plate, dark night photos). The filter needs 2 school readings of
the held limit's value (p >= 0.6) within 4 s. Replayed over the two school drives (Greenbank 50, 4a 40): the plate went on
at each school sign and off ~500 m later.

Detector v7 + classifier v12 (2026-11-23): the black NCC parkway signs (white on black, Kichi Zibi Mikan). The detector
retrained on all labelled drives (rounds 11-14) plus hand-boxed black sign frames now finds them; the classifier adds 551
eye-checked crops of 11 black signs (drives 36/50 trained, drive 52 held out) and three misreads as training samples (a
no-U-turn sign and a stacked 100/60 as reject, a school zone 60 read as 40). Colour-inverted white signs as extra
training data were tried and dropped: they added misreads of distant white signs (60 as 80). Replayed over all 63
drives and checked by eye: no wrong limit changes (v10: none); signs shown 90% on held-out drives (v10: 86%); the 9
black sign sightings all shown (v10: none); 17 school plates, all at real school signs. Classifier seeds still differ a
lot (two siblings of the shipped one made 3 wrong changes each): pick by the full replay, never by validation metrics.

Detector v9 + work zone check v3 (2026-11-26): the detector gains a road work sign class (Mapillary roadworks windows and
own-drive frames with the whole orange diamond boxed), fine-tuned from detector v7 so its speed sign features stay (v8,
trained from scratch, lost speed signs with plates below, read a 50 as 60 and turned a red store sign into a work zone).
Replayed over all 66 drives and checked by eye: 30 work zones (v7 with the work zone check: 11), 29 at worker signs and
one at an orange lane shift sign in a construction zone; no wrong speed limits; vs v7 about 10 signs gained (night,
40 AREA) and 8 lost (other 40 AREA signs, two night signs), ~15 short 40 flickers at "40 AREA ... ENDS" signs gone.
Orange temporary limits are no longer read (never trained on). On the 3X: detector 72 ms (416) / 14 ms (160), work zone
check 5 ms, about 1% of signd's GPU jobs.

Work zone check v5 (2026-11-27): only the person digging sign (TC-2) and flaggers count; other orange signs (lane ends,
lane shift, merge, signal ahead, pedestrian detour) are other. Adds 1372 crops cut by signd itself in a replay (the
exact 44x44 inputs, eye-labelled), with the orange non-worker signs as hard negatives. Held-out drives: non-worker
orange sign crops >= 0.7 0/91 (v3/v4: 27/91), worker sign crops 306/319 (316/319). Replayed over all 68 drives: the
three false work zones (lane ends, lane shift at night, pedestrian detour) are gone, 2 weak real zones are lost (a
sign seen at a steep angle, a small dim sign at dusk), no speed limit changes.

Work zone check v6 (2026-11-28): adds 423 signd crops from drives 61-64 (eye-labelled), with the red round lights and
the orange arrow diamond that started false zones as hard negatives, and small shift/scale augmentation. Signd crops
held out: worker 306/319 >= 0.7, other 0/91. Replayed over all 72 drives: both false zones (red light, arrow diamond)
are gone, all real zones are kept, no speed limit changes.

Work zone check v7 (2026-12-03): adds 440 signd crops from drives 65-6b (eye-labelled), with daylight orange and
yellow lane-shift diamonds and a diagonal-arrow diamond as hard negatives. Held-out drives: worker crops 363/385
>= 0.7, other 3/8853. Replayed over all 79 drives: both false zones (lane shifts on Richmond Rd and the 417) are gone,
all real zones are kept. One borderline speed sign (backlit 40, reads 0.53-0.73 vs the 0.6 threshold) is lost because
the reader's frame schedule shifted; same reads with v6 and v7 when replayed on its own.

Classifier v13 (2026-12-09): night and dusk. Adds 5224 crops cut by signd itself from the night and dusk drives
(eye-labelled tracks; signs with an "ahead" arrow and orange advisory plates are reject), plus hard cases from the
replays: "40 AREA ... ENDS" stacks as end of zone (269 crops, also seen small and far away), "AREA BEGINS" stacks as
their value, a MAXIMUM 100 / MINIMUM 60 pair as 100, and as reject the 416 guide sign, a Quebec autoroute shield and
school AHEAD plates. Replayed over all 101 drives (1533 segments): night speed signs shown 63/78 (v12: 48), dusk 58/60
(51), no ahead or advisory sign read as a limit at night. Day: ~3 min of "40 AREA ENDS" shown as 40 and school AHEAD
shown as 50 are gone; left are ~1 min of 40 at four AREA ENDS signs (one cut off by the top of the frame) and an
"ahead" 40 shown 10 s early; one 110 and one 50 BEGINS are missed.

Detector v11 (2026-12-11): night and dusk. Fine-tuned gently from detector v9 (10 epochs, lr0 0.001) with 2096 own-drive
night and dusk frames of the eye-labelled speed sign tracks, boxes snapped to detector v9's own box shape where it saw the
sign at all (a first try with the scan's raw boxes, twice the night weight and 20 epochs lowered daytime scores by ~0.1
and lost daytime signs). Held-out night drives: signs found at score >= 0.3 64% (v9: 24%), >= 0.5 49% (12%); held-out
own-drive daytime frames unchanged (85% / 85%). On the 3X: 68.8 ms (416), 12.5 ms (local 160). Replayed over all 105
drives with classifier v13: ~25 more real night and dusk signs shown, a 110, a 50 BEGINS and a 49 s "40 AREA ENDS" from
the backlog fixed, a 3 min "ahead" 60 gone; two daytime signs read too few times to show (a 60 seen only close up at a
turn, a 40 BEGINS). Left for the classifier: a county road shield "20" on a green guide sign (v13 reads it 0.91; shown
for a minute in this replay) and blurry dusk 60s read as 80 close up.
REVERTED to detector v9 (2026-12-13): on the first highway drives (401, 417) v11 boxed 110 signs seen far away
(19-32 px) at dusk and night, which classifier v13 read as 80 with high confidence; with no later sign read to replace
it, 80 stayed on the 110 highway for up to 16 min. v9 doesn't box those signs. To come back after the classifier learns
to skip far, blurry signs.

Classifier v14 + detector v11 back (2026-12-14). Classifier v14 learns to skip the far signs that made detector v11 fail
on the highway: night and dusk speed sign crops under 26 px tall, which v13 trained as their value (287 of them as 80),
are now reject, and so are 916 eye-labelled crops from the 401/417/416 highway drives (small ones reject, legible 100s
and 110s as their value), 1500 synthetic King's Highway crown shields, and 78 green guide sign and route shield crops
plus pedestrian countdown timers from own drives. Replayed over all 123 drives with detector v11, against what the car
ran (detector v9 + classifier v13): on the 2026-12-11..13 highway drives the time a too-low limit was shown on a
100+ km/h road drops from 8.0 min to 0, the Highway 16/49 shields are no longer read as 10/40 and a 417 crown shield
not as 40, and more night and dusk signs are read. Left: motion-blurred close-ups of dusk 60s still read as 80 (v13
does the same; up to 22 s shown where the map also says 80), an "Adopt a Roadway" sign read as 50 (32 s), and a small
100 BEGINS on the 417 is missed (v13 too).

Classifier v15 (2026-12-19): reads night 100s, and no longer calls a white panel without digits 110 (v14 read 77 of 211
digit-wiped 110s as 110, v15 none). Trained with synthetic overexposed night signs whose digits are still visible (blank
ones are reject), crops of the 2026-12-17/18 drives, real and synthetic "ahead" arrow signs as reject, and label fixes: 59
Mapillary arrow signs were labelled with their value, 10 night 110s had no legible digits. Held out: night 100s on the 417
21/22 (v14: 1/22), highway signs 47/53 (29/53), arrow and stop signs read as a limit 0/35 (7/35). Replayed over all 168
drives with detector v11; the longer changes against v14 on 155 drives checked by eye. Gained: 100s on the 417 and 416
(one for 3 min where the map still said 110), several 40s and 60s. Three filter rules came out of it: min_map_ratio (a
private 10 beside an 80 road), end_window (the last view of a "40 AREA ENDS" sign, its ENDS tab out of the frame) and
low_hold_distance_map_agreed. Left: night signs smeared by motion still read as 110, a Highway 33 marker read as 30 (5 s),
a store sign read as 50, a 60 read too few times to show (v14 shows it), an orange 60 missed (v14 too).
