# What to shoot

Three kinds of photos teach the app about your Sony A1 II. **Short on time?** Start with these, in this order:

1. **20 lens-cap frames at each of 8 ISO settings** (15 minutes)
2. **50 sharp photos** of many different things. Older ones up to ISO 2000 count, so you may have them already.
3. **3 tripod scenes**, each at ISO 100, 3200 and 12800 (10 minutes)

The app shows the same instructions, counts what you have and says why a photo cannot be used.

## One camera setting for everything

**RAW File Type: Lossless Comp, size L.** Uncompressed is just as good, but the files are twice as large. Compressed works for
the clean photos. **Lossless M and S do not work.** Also set:

- File Format: RAW
- Long Exposure NR: Off
- The full frame, not APS-C crop

After this shoot you can go back to your usual raw type. The model is trained for Compressed as well.

## 1. Lens-cap frames

Pictures of nothing. A noisy photo has two kinds of noise. One comes from the light, and that can be calculated. The other
comes from the camera: faint stripes, hot pixels and its own pattern. With the cap on, it is all there is. The app lays these
frames over your clean photos to make realistic noisy ones.

- **20 frames at each of these: ISO 100, 200, 400, 640, 1600, 6400, 12800 and 25600.** That is 160 frames, about 8 GB.
- Any lens. Lens cap on, aperture at f/16, viewfinder covered with a cloth, in a dim room. Any light that leaks in spoils a frame.
- Manual exposure and manual focus, or the camera may not fire. Shutter speed 1/100 s.
- Drive Mode: Continuous Shooting, Lo.
- Shutter Type: the one you use for your high-ISO photos. Tell the app which one it is.
- Do it when the camera is warm from use, not straight out of a cold bag.

ISO 400 and 640 are both there on purpose: the camera switches to a cleaner mode between ISO 500 and 640.

Without these frames the app uses typical A1 II values. In 2-minute tests both ways came out about equal. Whether real frames
help more in a long training has not been tested.

## 2. Clean photos

They teach the model what real detail looks like. It can only learn detail that is really in them.

- **At least 50, better 300,** sharp and well lit. **ISO 100** is best, and up to 200 is as good. Up to ISO 2000 works too:
  the app makes those smaller, which takes their noise away.
- **As many different things as you can:** people and hair, fur and feathers, leaves and grass, fabric, buildings, small text,
  water, skies, a night scene on a tripod.
- **Strong colours matter:** jerseys, flowers, signs, print. A model that saw almost only snow, rock and fur turned thin red letters
  orange.
- A few under violet or blue stage or neon light. Denoisers often fail there.
- Aperture about f/4 to f/8. Expose bright, but keep the highlights. Leave out anything shaken or out of focus.
- Mix in the kind of photo that you want to denoise later.

## 3. Tripod scenes: the exam

They show how good the model really is. It never trains on them.

- **3 to 10 scenes** with something that does not move at all. Indoors is best.
- **3 shots of each: ISO 100, ISO 3200 and ISO 12800,** within 15 minutes. Change nothing but ISO and shutter speed.
- Keep them equally bright. For example 1/4 s at ISO 100, 1/125 s at ISO 3200, 1/500 s at ISO 12800.
- Same aperture, manual focus, SteadyShot off, Self-timer 2 s. A lens that is not a zoom is best, because a zoom can creep.
- Light from a window, with the room lights off. LED lamps flicker, which shows as bands at 1/500 s.
- Pick things with fine detail: feathers, fur, fabric, wood, books, plants. Include a dark one and a colourful one.
- **Not the same things as in your clean photos.** Otherwise the model has seen the answers.

A small nudge between the shots is fine. The app lines them up.
