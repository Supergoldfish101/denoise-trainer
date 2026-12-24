# How it works

For people who want to know what happens inside, or to change it. What was measured along the way is in [FINDINGS.md](FINDINGS.md).

## The idea

To learn denoising, a network needs pairs: a noisy picture and the same picture without noise. Two real photos never match exactly.
So the app takes your clean photos and adds noise to them, as your own camera would make it:

- **Noise from light** follows from physics (Poisson). Its strength per ISO is measured from your photos.
- **Noise from the camera** comes from your lens-cap frames: stripes, hot pixels and all.

The network sees the noisy raw and has to give back the clean, full-colour picture. After some hours of that it can do the same with
photos that it has never seen.

## The steps in the code

| Step in the app | Files | What happens |
| --- | --- | --- |
| Photos | `photos.py`, `arw.py`, `guide.py` | Reads each raw, sorts it, and refuses what cannot be used, with a reason |
| Prepare | `prepare.py`, `noise.py`, `lossy.py` | Measures noise, cuts photos into squares of 640 × 640 raw pixels and stores them |
| Train | `train.py`, `synth.py`, `pools.py`, `model.py` | Makes noisy and clean pairs on the graphics card and trains on them |
| Compare | `compare.py`, `align.py`, `lightcraft.py` | Lines up the tripod shots, develops them in LightCraft and scores the results |
| Use it | `export.py`, `network.py`, `lightcraft.py` | Writes the ONNX file and has LightCraft test it |

The window (`denoise_trainer/ui`) never does heavy work. It starts `denoise_trainer/worker.py` for each task and reads its messages,
one JSON object per line, so a crash in training cannot take the window down.

## What the model looks like to LightCraft

A folder with an `.onnx` file and a `denoise-model.json`, of the kind (`domain`) `bayerToRgb`:

- **In:** `[1, 4, 512, 512]`, the four raw colour planes (RGGB), black subtracted, white = 1, not white balanced.
- **Out:** `[1, 3, 1024, 1024]`, linear camera RGB on the same scale. So the model fills in the colours (demosaics) as well.
- It is not told the ISO. It has to judge the noise from the picture.

LightCraft runs it on the graphics card only if the network keeps to these rules. Otherwise it falls back to the much slower processor:

- Convolutions of 3 × 3 or 1 × 1, up-convolutions of 2 × 2, max pooling, leaky ReLU, and a join that feeds a convolution. No `Add`.
- Channel counts are multiples of 4.
- The end is a 1 × 1 convolution to 12 channels and a pixel shuffle (`DepthToSpace`).

`network.py` holds the whole network as one list of layers: a U-Net with four levels, 32 channels wide, 4.6 million weights. Training
and export both use that list, so what is trained is what LightCraft gets. It starts out as a plain demosaic, not as random numbers.

## What makes the training pairs realistic

All of this is in `synth.py`. Each point was added because a model without it did something wrong on real photos.

- ISO from 100 to 25600, with the A1 II's change to a cleaner readout between ISO 500 and 640.
- Half of the pictures go through the camera's lossy "Compressed" step.
- LightCraft's correction of colour fringes moves red and blue a little before denoising, which changes their noise. 80 % of the
  pictures go through the same.
- Strong colours are painted into some shapes, so that thin red letters stay red.
- The colours of the clean picture are filled in with red and blue at the level of green, so that thin dark lines stay grey.
- For the last 15 % of the training the loss also asks for fine texture, less the clean photo's own grain. Without this, results
  are slightly closer to the truth in numbers, but look smoother.

## Adding another camera

The app is only for the Sony A1 II (ILCE-1M2), and refuses raws from other cameras. That is not a formality. These are A1 II facts:

- `arw.py`: the camera name, sensor size, crop, black and white level, and how the raw types are stored
- `noise.py`: the typical noise per ISO, and the ISO at which the readout changes
- `lossy.py`: the curve of the "Compressed" raw type
- `synth.py`: small ways in which this sensor's noise is not plain
- `photos.py` and `guide.py`: which ISO settings to shoot

Another Sony camera with a Bayer sensor and 14-bit raws is probably the easiest next step. It needs real lens-cap frames, clean
photos and tripod scenes from that camera to measure and check with.

## Rules for contributions

- Do not train on, or score against, the output of other companies' denoisers. Adobe's and Topaz's terms do not allow it.
- Do not copy code or weights from darktable's or RawNIND's denoiser. They are GPL-3.0, this project is MIT.
- Photos stay out of the repository. `data/` is ignored by git. Tests make their own raws (`fakeraw.py`).
