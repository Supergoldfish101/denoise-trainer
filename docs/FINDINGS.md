# Findings

What was measured while building the app, in December 2026, on one Sony A1 II and one PC (RTX 4080 SUPER). Most tests are one run each.
How the app works is in [HOW-IT-WORKS.md](HOW-IT-WORKS.md).

**Which LightCraft:** unless a table says otherwise, results "in LightCraft" come from a development build of 22 December 2026. It has Sony lens
corrections that the 0.23.0 release does not have yet, and they make its built-in denoiser much weaker. See "The release against
the development build" for the numbers in 0.23.0.

Two sizes of model are compared below. **Standard** (32 channels wide) is the one in the app. **Full quality** or **Large** (64 wide) was in
earlier versions and has been taken out: it took 12.5 hours of training and 3.5 times as long on each photo, and was not clearly better.

## Reading A1 II raws

- **LibRaw reads a real Lossless Comp (L) file correctly** (checked 23 December 2026, LibRaw 0.22.2). It gives an empty
  picture for the generated ones, which it does not recognise by name. So the app reads the file directly, and only if that
  comes out empty tries again with a copy in memory in which the camera is called `ILCE-1`. See `arw.py`.
- **rawpy lets go of a file in memory after the raw data is read.** Asking for the preview after that reads memory that is
  no longer there and crashes. The app takes the preview first and keeps the copy until the file is closed.
- As a safety net, the app refuses a file that decodes to nothing, and compares each decode with the camera's own preview.
- Found and tested on **generated** files that follow the A1 II layout: 8672 × 5784 sensor pixels, black 512, white 16383,
  512 × 512 lossless tiles. LightCraft decodes the same files to the same picture. Real files have confirmed it since.

## What 58 real A1 II raws show (all lossy Compressed, December 2026)

- LibRaw reads them correctly: 8672 × 5784, crop 8640 × 5760 from (12, 12), black 512, 14-bit steps in every file.
  APS-C crop files are 5664 × 3768.
- **LightCraft reads the same sensor values.** Two real photos (ISO 100 and ISO 12800) were developed twice: the camera's
  file, and a copy with only the pixels swapped for the values this app reads. All 50 million pixels came out identical.
- Clipped highlights in a Compressed file can decode to slightly more than white (16,628 seen). Training caps them at white.
- **Noise from light** is in step with ISO: `a = 2.05e-7 × ISO` on the 0 to 1 scale, from the
  12 photos at ISO 6400 and up, where fine texture cannot disturb the reading.
- **Noise from the camera** (read noise) drops at a switch between ISO 500 and 640: about 0.014 × ISO raw steps below it and
  0.0033 × ISO above. Lens-cap frames on one side say nothing about the other, so the app never mixes them.
- All 30 photos at ISO 100 to 200 are sharp by eye, and all pass the app's blur check (lowest 0.33, limit 0.31).

## The first real Uncompressed raw (a lens-cap frame, 23 December 2026, ISO 100)

- 8672 × 5784, black 512, 14 bit, one strip of plain 16-bit words. LibRaw's values are the same as the words in the file.
- Read noise 1.48 raw steps by the first, coarse way of measuring (1.7 by the better one below).
- It went through sorting, preparing and 100 training steps.

## The first real Lossless Comp (L) raw (a lens-cap frame, 23 December 2026, ISO 100)

- 49 MB. The header says 8704 × 6144: the 8672 × 5784 sensor pixels are filled up with zeros to whole 512 × 512 tiles. Each
  tile is a lossless JPEG of four 256 × 256 planes, 14 bit, predictor 1. Generated files now follow this.
- A second decoder, written only for this check, gave the same values as LibRaw on all four tiles tried.
- Hot pixels are in the same places as in the Uncompressed frame taken five minutes earlier: 96 matches, against 1 by chance.
- LightCraft gives the same picture, on every pixel, for the camera's file and for a copy whose tiles hold this app's values.
- Bright areas were checked later on two tripod frames, in the same way: identical on every pixel.

## The camera's own noise, from 160 lens-cap frames (23 December 2026)

20 frames at each ISO, all Lossless Comp (L), 1/100 s, f/16. In raw steps (white is 15,871 steps above black):

| ISO | Noise | Assumed before | Rows, part of the noise | Far-out pixels (beyond 5 times the noise) |
|---|---|---|---|---|
| 100 | 1.69 | 1.40 | 10% | 0.14% |
| 200 | 3.56 | 2.80 | 10% | 0.14% |
| 400 | 6.83 | 5.60 | 6% | 0.13% |
| 640 | 2.37 | 2.11 | 9% | 0.32% |
| 1600 | 6.62 | 5.28 | 9% | 0.24% |
| 6400 | 23.2 | 21.1 | 6% | 0.28% |
| 12800 | 44.8 | 42.2 | 6% | 0.27% |
| 25600 | 75.2 | 84.5 | 6% | 0.008% |

- The switch to the cleaner readout is confirmed: ISO 640 is less noisy than ISO 200.
- **Real noise has far more far-out pixels than plain (Gaussian) noise**, which would have about 0.0001%. Only 14 to 18% of
  them are far out again in another frame of the same ISO, so most jump around and no fixed list of hot pixels covers them.
  Training adds these frames themselves to the clean photos, so the model sees this noise as it is.
- **At ISO 25600 the far-out pixels are nearly gone**, the noise is lower than twice that of ISO 12800, and neighbouring
  pixels of one colour are slightly alike (0.05 to 0.07, against 0.01 to 0.03 at 12800). That looks like cleaning inside the
  camera before the raw is written. This is a guess from the numbers, not something Sony documents here.
- The noise is measured as a spread with the far-out pixels limited to 5 times the median reading. The median reading alone
  moves in whole raw steps and gave 1.48, 2.97, 5.93 for most low ISOs.

### Do these frames make a better model? Not clearly, in the Quick test

Three pairs of Quick runs (100,000 squares, a little over 2 minutes each), with 18 frames per ISO and with made-up noise only.
Scored on 3 held-back photos with noise from the 2 frames per ISO that no run had seen. Average over 7 ISOs, in dB, higher is better:

| Random start | With the frames | Without |
|---|---|---|
| 1 | 48.30 | 48.88 |
| 2 | 48.87 | 48.82 |
| 3 | 48.82 | 48.74 |

- **Two equal runs can differ by 0.5 dB by chance**, so one run of each says nothing about a difference smaller than that. This
  also holds for the single runs that were used to choose the training settings below.
- In pairs 2 and 3 the frames help a little at ISO 12800 and 25600 (0.1 to 0.3 dB), most around far-out pixels (0.3 to 0.5 dB).
  In pair 1 the run with frames was worse everywhere, also on plain noise.
- The models with frames leave fewer false specks at far-out pixels in 5 of 6 comparisons, but 1 to 39% more false specks overall.
- Longer runs (Standard, Full quality) were not compared.

## The 18 real tripod scenes (23 December 2026)

54 frames, all Lossless Comp (L), electronic shutter, 20-70mm at f/5.6. Each scene at ISO 100, 3200 (once 1600) and 12800.
Indoors and one outdoors, 1/32000 s to 6 s.

- **The camera moved between the shots** in nearly every scene: by 0.1 to 24 pixels, median 4. It is a plain shift, with up
  to 0.04 % zoom and 0.03 % turn in scenes 1, 2 and 6. `align.py` measures and undoes this. After that, all 36 pairs fit to
  about 0.1 pixel in the middle of the picture.
- **Without lining up, the scores were useless.** On simply developed raws, the detail score of 27 of the 36 noisy shots was
  below 0.5 (some below 0). Lined up, 34 of 36 are above 0.75.
- **The light changed too**, mostly by up to 9 %, once by 85 % (the shutter stops at 1/32000 s). The ISO 100 shot is developed
  brighter or darker to match, and broad differences across the picture are left out of the likeness score.
- **At ISO 12800 the corners are darker than at ISO 100**: by about 10 % at 70mm, 14 % at 36mm and 42 % at 23mm. At ISO 1600 and
  3200 there is no such difference, except 10 % at 23mm. It is a factor, equal in dark and bright places, it follows the focal
  length and not the shutter speed, and the lens-cap frames do not have it. So the camera seems to brighten the corners in
  the raw (its Shading Comp. setting would do that) and to do so less at high ISO. That cause is a guess. The comparison only
  uses the middle of the picture, where little of it is left.
- Noise from light is in step with ISO here as well: 2.07e-7 × ISO at ISO 12800 and 2.10e-7 at ISO 3200 (medians).
- White balance is the same for all shots of a scene, except scene 18 (5 %). High-ISO shots still come out of LightCraft a
  trace greener than the ISO 100 shot (2 to 4 of 255 steps), with and without denoising. Cause not looked into.

### The first fair exam: a Quick test model on real high-ISO shots

One Quick test (27 clean photos from one day, 160 lens-cap frames, 144 s of training), in stock LightCraft at Amount 100.
Seven scenes: four at ISO 12800, two at 3200, one at 1600. The model saw none of them.

| | Noise removed | Detail kept | Likeness |
| --- | --- | --- | --- |
| No denoising | 0 % | 100 % | 28.6 dB |
| LightCraft built-in | 28 % | 99 % | 29.8 dB |
| Quick test model | 75 % | 68 % | 34.0 dB |

- By eye: the grain is gone and lettering stays readable, but fine hair, fur and fabric turn soft at ISO 12800.
- At ISO 1600 the photo without denoising scores higher than the model (33.0 against 31.8 dB): the loss of detail outweighs the
  little noise there is.
- The built-in denoiser leaves most of the grain in these shots too.
- Comparing takes a little over 4 minutes for these 7 scenes and 3 more photos.

### The first complete Standard model, and what was wrong with it

Trained on 27 photos of one day (2,500,000 squares, 56 minutes of training). In LightCraft on 7 tripod scenes:

| | Noise removed | Detail kept | Likeness |
| --- | --- | --- | --- |
| LightCraft built-in | 28 % | 99 % | 29.8 dB |
| Quick test model | 75 % | 68 % | 34.0 dB |
| Standard model | 63 % | 86 % | 34.9 dB |

At ISO 12800 it is clearly the best of the three. It had two faults, both seen by eye first:

- **Fine grain left on smooth walls at ISO 1600 to 3200.** The last 15 % of training asked for as much fine texture as the clean
  photo has, and the clean photo has some grain of its own. A smaller part: real noise is slightly like that of the pixel
  beside it (0.009 to 0.011) and above it (0.005 to 0.010), and 8 % stronger in red and green than the app's. Shuffling the pixels of
  the real noise made most of the extra grain go away.
- **Thin red letters came out orange** at ISO 12800, while larger red areas were right. Of the clean photos' area, 0.09 % was
  strongly red, 0.01 % blue and 0.00 % green.

Short runs that carry on from that model, scored on all 36 pairs of the 18 scenes. This uses a simple development outside LightCraft,
so the numbers are not comparable with the table above. "Real detail" is how much of the ISO 100 shot's finest detail is
there; "invented" is fine texture that is not in the ISO 100 shot, as a share of the real detail. Both at ISO 12800.

| Change | Grain left on walls, ISO 1600 to 3200 | Real detail | Invented | Red against green in the letters (true: 1.74) |
| --- | --- | --- | --- | --- |
| none (the Standard model) | 18 % | 54 % | 72 % | 1.45 |
| no texture step | 11 % | 52 % | 61 % | 1.45 |
| texture step without the photo's own grain, camera-like noise, stronger | 11 % | 55 % | 73 % | |
| no texture step, camera-like noise, painted colours | 8 % | 52 % | 60 % | 1.76 |
| **all three: honest texture step, camera-like noise, painted colours** | 10 % | **55 %** | **69 %** | **1.75** |
| the same, four times as long | 11 % | 56 % | 71 % | 1.78 |

The app now trains with all three. Four times as long made no difference, so this size of model had learned what it could from
those 27 photos.

### More clean photos from ISO 250 to 2000

Only 41 of the 2,953 A1 II photos at hand were at ISO 200 or less, all from one day. Shrinking a photo averages its noise away:
by two, 36 % of the variance is left, by four 12 %. So the app now shrinks sharp photos up to ISO 640 by two and up to ISO 2000
by four, and learns from those as well. That took the set from 27 to 141 photos, with sports jerseys in strong green and orange.
In a two-minute run it was slightly better on the tripod scenes: detail score 115 instead of 110 % at ISO 12800 and 135 instead of
131 % at ISO 1600 to 3200, grain on walls 9 instead of 10 %. One run each.

75 more were shot for this (ISO 200, f/8, 20-70mm, Lossless L), all of them sharp enough. 13 show the same things as a tripod scene
and were left out (the `leave_out` list in `data/settings.json`), so that the exam stays fair.

### Which size of model

Trained from nothing on the 141 photos, 250,000 squares each, one run each. Detail and invented as in the table above.

| Network | Weights | Squares a second | Real detail, ISO 12800 | ISO 1600 to 3200 | Invented, ISO 12800 | In LightCraft, a photo |
| --- | --- | --- | --- | --- | --- | --- |
| width 32 (Standard) | 4.6 M | 740 | 48 % | 60 % | 73 % | 1.4 s |
| width 48 | 10.4 M | 467 | 49 % | 61 % | 72 % | 3.2 s |
| width 64 (Full quality) | 18.4 M | 368 | 50 % | 63 % | 72 % | 5.0 s |

**The large network needs smaller steps.** The first long run at width 64 used the rate of the small one (9e-4). Its score on the
held-back photos rose to 43.9 dB at 177,000 squares and then swung between 38 and 42 dB, so it was stopped at 430,000. Trials
from nothing, with the rate held after a warm-up of 40,000 squares:

| Rate | Photos | Score at 128,000 | At 192,000 | Strongest pull (gradient) after the warm-up |
| --- | --- | --- | --- | --- |
| 9e-4 | the earlier 141 | swings: 38.0 to 43.5 dB | not run | 25,000,000 |
| 4.5e-4 | all 200 | 43.7 dB | 44.4 dB | 4.6 |
| 3e-4 (used now) | all 200 | 43.6 dB | 44.3 dB | 5.9 |

The blow-ups came with the earlier photos too, so the new ones are not the cause. (Scores of the two sets of photos cannot be
compared with each other.) The table of sizes above was made at 9e-4, so it may show the larger two as worse than they are.
Training now also keeps its best save. When the score stays 0.7 dB below its best for three looks, it goes back to that save and
halves the rate.

Likeness was the same for all three within 0.1 dB. The lead of the largest is small, and whether it grows with a long training is
not known yet. The time in LightCraft is for the card alone; each start of LightCraft also spends several seconds on setting a
large model up.

### The first complete Full quality model (24 December 2026)

14 million squares, then 2 million more with LightCraft's colour fringe correction in the training (at 2.5e-4, falling as usual),
because the first part alone left grain near the edges of a photo in LightCraft. 12.5 hours in all.

In LightCraft, seven tripod shots at ISO 1600 to 12800, Denoise 100, against the ISO 100 shots:

| | Noise removed | Detail kept | Likeness |
| --- | --- | --- | --- |
| no denoising | 0 % | 100 % | 28.6 dB |
| LightCraft's built-in | 28 % | 99 % | 29.8 dB |
| first Standard model | 63 % | 86 % | 34.9 dB |
| Full, 14 million, no fringe correction in the training | 30 % | 102 % | 30.5 dB |
| Full, before the texture step | 83 % | 88 % | 35.8 dB |
| **Full, finished** | 82 % | 92 % | 35.6 dB |

- By eye the last two are nearly the same. The finished one was chosen because it keeps more texture. It also leaves more fine
  grain at ISO 1600 to 3200 (about 10 to 20 % of it, against 11 %).
- Grain left no longer depends on the fringe correction: 4 to 10 % at ISO 12800 for every shift tried (first model: 9 to 59 %).
- Thin red letters: red against green +1.80 stops (true: +1.74; first model: +1.45).
- **Thin dark lines on a bright ground come out green** (hair before white: 1.9 % of the pixels there clearly green, 0.04 % in the
  ISO 100 shot). A fault of the training, found and fixed on 24 December; this model still has it. See the next section.
  LightCraft's Defringe (Green Amount 5, hues 10 to 90) takes most of it away: 0.12 % left.
- Sharpening after denoising, by eye on one ISO 12800 photo: at Denoise 75, LightCraft's own 40 is enough and 70 or more brings the
  grain up; at Denoise 100, 70 still looks clean.
- With training and four LightCrafts on the card at once, one LightCraft did not write its picture, and once one was so slow that it was
  stopped after 300 s. The cause was not found. (Not LightCraft's crash marker: its command line ignores that.)

### Green lines, and a better demosaic for the clean pictures (24 December 2026)

To make a training pair, the two colours that each pixel of a clean raw did not record are filled in first, through their
difference from green. That only works when grey means the same number in all three colours, and in a raw red and blue are much
weaker than green. So on thin dark lines red and blue came out far too dark, and the line green. The first model was small and
trained briefly, and hardly learned it; the more training, the more of it.

Now red and blue are brought to the level that green has around them (34 pixels across) before the comparing, and back after it.
Judged on 200 real photos shrunk by two, where all three colours are recorded for real:

| | Likeness | Thin dark lines, too green by | Error in strong colours |
| --- | --- | --- | --- |
| before | 36.8 dB | +0.41 stops | 2.13 |
| now | 39.0 dB | -0.01 stops | 1.71 |
| fixed white balance of the photo | 38.9 dB | -0.03 stops | 1.77 |

The photos from ISO 250 to 2000, which are shrunk with the same step, are made anew by the next Prepare. Scores on the held-back
photos cannot be compared with those of earlier runs. The tables above that were made without LightCraft used the old way for the ISO 100
shot too, so their figures for detail and colour in fine lines are a little off.

### The Standard model with all fixes (24 December 2026, the one in use)

Width 32, 8 million squares at 9e-4 on the 200 photos, 3 h 25 min. "Standard" in the app is this recipe now (it was 2.5 million).

In LightCraft, the same seven tripod shots at Denoise 100. Time is for a 50 MP photo with nothing else on the card:

| | Noise removed | Detail kept | Likeness | A photo |
| --- | --- | --- | --- | --- |
| LightCraft's built-in | 28 % | 99 % | 29.8 dB | |
| first Standard model | 63 % | 86 % | 34.9 dB | 1.5 s |
| Large, finished | 82 % | 92 % | 35.6 dB | 5.5 s |
| **Standard, all fixes** | 83 % | 85 % | 35.8 dB | 1.5 s |

Outside LightCraft, all 36 tripod pairs and the held-back photos, everything made with the new demosaic:

| | first Standard | Large | Standard, all fixes |
| --- | --- | --- | --- |
| held-back photos | 44.0 dB | 45.5 dB | 45.9 dB |
| likeness, ISO 1600 to 3200 | 38.5 dB | 38.9 dB | 40.2 dB |
| likeness, ISO 12800 | 37.3 dB | 37.8 dB | 38.2 dB |
| finest real detail there, ISO 12800 | 49 % | 53 % | 54 % |
| finest invented detail, ISO 12800 | 67 % | 62 % | 70 % |
| grain left in calm places, ISO 1600 to 3200 (green) | 25 % | 10 % | 10 % |
| hair on a bright ground, clearly green | 1.0 % | 10.4 % | 0.0 % |
| thin red letters, red against green (true +1.74 stops) | +1.40 | +1.74 | +1.79 |

- **This is not a fair race between the sizes.** The Large model learned the green fault and this one did not, so a Large model
  trained now could well be a little better. It was not tried: the small one is good enough and much faster, so the large one was taken
  out of the app.
- "Detail kept" in LightCraft is lower than for the Large model (85 against 92 %), while the finest real detail outside LightCraft is
  the same. The figure counts everything fine in the picture, green lines and leftover grain too. By eye the two look the same.
- The score was 45.7 dB after 2.1 million squares already, and the texture step at the end costs 0.1 dB on purpose, for 4 points more of
  the finest detail (and 14 points more invented detail at ISO 12800).

### The release against the development build

The same model, photos and settings (seven tripod shots, Amount 100):

| | LightCraft 0.23.0, noise removed | Detail kept | Likeness | Development build, noise removed | Detail kept | Likeness |
| --- | --- | --- | --- | --- | --- | --- |
| no denoising | 0 % | 100 % | 26.6 dB | 0 % | 100 % | 28.6 dB |
| LightCraft's built-in | 74 % | 84 % | 31.1 dB | 28 % | 99 % | 29.8 dB |
| **Standard, all fixes** | 84 % | 82 % | 34.3 dB | 83 % | 85 % | 35.8 dB |

The development build moves red and blue to correct colour fringes before it denoises (see "LightCraft" below). The built-in denoiser suffers
from that. Models from this app are trained for both ways. In the release, at ISO 1600 to 3200, the built-in denoiser came out
further from the ISO 100 shot than no denoising on two of three photos (by 1.1 and 3.8 dB). This model was as close or closer on all three.

A library that the development build has written cannot be opened by the release. The app now starts its private test folder afresh
whenever the LightCraft program is another one.

## Lossy Compressed raws

- `lossy.py` rebuilds the camera's step. Three real files put through it again come back the same in 99.94 % to 99.99 % of
  pixels, and LibRaw gives the same values for generated files on every pixel.
- The camera rounds **down** to the coarse steps next to hard edges, so those pixels come out slightly dark on average.
- Cost, on real picture content: at ISO 100 it adds 1 to 3 % to the noise that is there anyway, and in the worst 1 % of
  small areas (hard edges) its error is about half as large as that noise. From ISO 1600 up it adds less than 0.1 %.
- So Compressed photos are good enough as clean photos. Lens-cap frames are better lossless, because at ISO 100 the
  noise (1.7 steps) is smaller than the 2-step grid of a Compressed file.
- In training, half of the pictures go through this step, so the model knows both kinds of raw.

## Training speed (RTX 4080 SUPER, PyTorch 2.16, measured on the real photos)

| Network | Squares a second, batch 16 | batch 32 | batch 64 |
| --- | --- | --- | --- |
| width 16 | 731 | 1128 | 1100 |
| width 32 (Quick test, Standard) | 651 | 749 | 725 |
| width 48 | 429 | 496 | 473 |

A square is 256 × 256 sensor pixels. Making the noisy pictures alone runs at 2,400 a second, so it does not hold training up.

The presets were chosen by what is learned in the same time, about 35 seconds each. The number is the likeness to the clean
photo on held-back photos, where no denoising scores 36.7 dB:

| Network | Batch | Learning rate | Likeness |
| --- | --- | --- | --- |
| width 16 | 16 | 0.0008 | 43.7 dB |
| width 16 | 32 | 0.0012 | 44.1 dB |
| width 32 | 16 | 0.0004 | 45.3 dB |
| width 32 | 32 | 0.0006 | 45.4 dB |
| **width 32** | **32** | **0.0009** | **46.0 dB** |
| width 32 | 32 | 0.0014 | 45.0 dB |
| width 32 | 32 | 0.0020 | 44.4 dB |
| width 48 | 32 | 0.0009 | 45.3 dB |

These are one run each, with added noise and without lens-cap frames. They rank settings for short runs. They do not say how
good a finished model is.

The first complete Quick test on real photos (28 photos trained on, 100,000 squares, 142 s of training) went from 36.1 to
46.3 dB. In LightCraft, on two held-back photos with added noise:

| | Noise removed | Detail kept | Likeness |
| --- | --- | --- | --- |
| LightCraft built-in | 75 % | 50 % | 41.4 dB |
| Quick test model | 85 % | 43 % | 43.4 dB |

The added noise comes from the same noise model the training uses, which favours our model. Tripod scenes are the fair test.
On five real high-ISO photos, judged by eye, the model takes the grain out and keeps lettering and edges, but smooths cloth.

While LightCraft denoises on the same card, training drops from 651 to 538 squares a second and LightCraft is not slower.

PyTorch cannot index unsigned 16-bit numbers on the card, so the pools hold signed ones. Raw values stay below 17,221.

## LightCraft (0.23.0 and the development build of 22 December 2026)

- Installing a model runs LightCraft's self-test first and **refuses the model if it does not lower noise** to under 0.8 of
  what it was. An untrained network fails that. Ours therefore starts as an exact plain demosaic, which passes.
- The same model id cannot be installed twice. Every export gets an id of its own, so a newer model can be installed next
  to the older one, and photos developed with the older one keep it.
- `lightcraft-cli render` cannot denoise, because denoising needs a library on disk. The app uses `run` with a library that
  is thrown away and a copy of the photo.
- **The development build corrects colour fringes before it denoises.** From the lens's table in the raw it moves the red and blue samples by a
  fraction of a pixel, more towards the edges (up to about 2 pixels in the corners of the photos looked at), mixing the four
  nearest samples of the same colour. That softens the noise of red and blue and makes it blotchy, and denoisers no longer
  take it for noise. The first Full quality model left fine grain of 6.2 in the corner of tripod scene 11 (ISO 12800; 7.5
  without denoising), and 0.72 with that correction switched off. Training now does the same to 80 % of the squares.
- The built-in denoiser suffers from it too, in that build. Grain left in the smooth parts of four real photos (ISO 8000 and 12800):
  70 to 103 % with the correction, 17 to 24 % without. That is why it seemed to do nothing on three of the first five photos.
- `LIGHTCRAFT_CONFIG_DIR` and `LIGHTCRAFT_DENOISE_MODELS` keep all of this away from the user's own LightCraft.

## Windows

- A program that waits for input on a pipe blocks anything else that touches that pipe. NumPy and PyTorch touch standard
  input while loading, so the background worker hung at `import numpy` until its order pipe was moved. See
  `_own_orders` in `worker.py`; `tests/test_worker.py` guards it.
