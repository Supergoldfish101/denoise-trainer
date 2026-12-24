"""The words of the shooting guide. Menu names are the A1 II's own (MENU, Shooting tab)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Kind:
    key: str
    title: str
    unit: str
    why: str
    steps: tuple[str, ...]
    settings: tuple[tuple[str, str], ...]


ALWAYS = (("File Format", "RAW"), ("RAW File Type", "Lossless Comp (L) or Uncompressed is best. Compressed also works."), ("Long Exposure NR", "Off"))

CLEAN = Kind(
    "clean", "Clean photos", "photos",
    "These show the model what a perfect picture looks like. The app adds your camera's noise to them, and the model learns to take it "
    "off again. It can only learn detail that is really in them, so they must be sharp and well lit.",
    ("Shoot many different things: people and hair, fur and feathers, leaves and grass, fabric, buildings, small text, skies, night scenes, stars.",
     "Include some violet and blue stage or neon light. That is where denoisers often go wrong.",
     "Expose bright, but keep the highlights. A little to the right is good.",
     "Use a sharp lens around f/4 to f/8, and a tripod or a fast shutter speed. Throw out anything shaken.",
     "Older photos count too, up to ISO 2000. Above ISO 200 the app makes them smaller, which takes their noise away. Compressed ones are fine.",
     "Mix in what you want to denoise later, with strong colours: team jerseys, flowers, signs. A model that only saw snow and fur gets thin red lettering wrong."),
    (("ISO", "100 is best. Up to 2000 works."), ("Shutter speed", "Fast enough to be sharp, or use a tripod"), ("Aperture", "About f/4 to f/8"), ("Drive Mode", "Single Shooting")))

DARK = Kind(
    "dark", "Lens-cap frames", "frames",
    "Pictures of nothing. They record the noise your own camera makes, with its real stripes and hot pixels, at each ISO. This is what "
    "makes the model yours and not a general one.",
    ("Put the body cap or lens cap on, cover the viewfinder with a cloth and work in a dim room. Any light that leaks in spoils the frame.",
     "Shoot 20 frames at each ISO: 100, 200, 400, 640, 1600, 6400, 12800 and 25600.",
     "Use the shutter type you use for high-ISO photos, and tell the app which one it is. A second series with the other type is optional.",
     "Let the camera be as warm as it is on a normal shoot."),
    (("ISO", "One of the list, fixed"), ("Shutter speed", "1/100 s"), ("Focus Mode", "Manual Focus, or it will not fire"),
     ("Shutter Type", "The one you use at high ISO"), ("Drive Mode", "Continuous Shooting: Lo")))

TEST = Kind(
    "test", "Tripod test scenes", "scenes",
    "The exam. The model never trains on these. The ISO 100 shot is the right answer, and the high-ISO shot shows how close each denoiser gets.",
    ("Put the camera on a tripod in front of something that does not move, indoors or without wind.",
     "Take one shot at ISO 100, then the same view at ISO 3200 and ISO 12800, all within 15 minutes. A small nudge is fine: the app lines them up.",
     "Change only ISO and shutter speed, so that all of them are equally bright.",
     "Use window light with the room lights off. LED lamps flicker, which shows as bands at short shutter speeds.",
     "Do this for about 10 scenes with fine detail: feathers, fur, fabric, wood, books, plants."),
    (("ISO", "100, then 3200, then 12800"), ("Shutter speed", "Shorter as ISO rises, for example 1/4 s, 1/125 s, 1/500 s"),
     ("Aperture", "The same for the whole scene"), ("Focus Mode", "Manual Focus"), ("SteadyShot", "Off on a tripod"), ("Drive Mode", "Self-timer, 2 s")))

KINDS = (CLEAN, DARK, TEST)

FIRST = ("Short on time? Start with these three things, in this order. They are enough for a first real result.",
         ("20 lens-cap frames at each of 8 ISO settings. This takes about 15 minutes.",
          "50 sharp photos of many different things, colourful ones too. Older ones up to ISO 2000 count.",
          "3 tripod scenes, each at ISO 100, 3200 and 12800."))
