# Denoise Trainer

**Train an AI noise remover on your own Sony A1 II photos, and use it in [LightCraft](https://github.com/storytold/lightcraft).**
You shoot the photos, the app does the rest on your graphics card. Your photos never leave your PC.

![The same crops without denoising, with LightCraft's built-in denoiser, with a model trained by this app, and at ISO 100](docs/images/before-after.jpg)

*A plush toy, a wig and a mannequin, at full size. The model never saw them. All developed in LightCraft with the same settings.*

## Will it work for me?

| | You need |
| --- | --- |
| **Camera** | **Sony A1 II (ILCE-1M2) only.** Raws from other cameras are refused, see [why](docs/HOW-IT-WORKS.md#adding-another-camera). |
| **Graphics card** | NVIDIA GeForce RTX 20 series or newer, with 6 GB of memory or more |
| **PC** | Windows 11, 64-bit |
| **Disk space** | 4 GB for the app (8 GB free during setup), plus about 7 GB for 200 photos and 160 lens-cap frames. An SSD is best. |
| **Software** | [LightCraft](https://github.com/storytold/lightcraft/releases/latest) 0.23 or newer (free). The setup takes care of the rest. |
| **Time** | About an hour of shooting, then 3 to 4 hours of training on an RTX 4080 SUPER. You can pause at any time. |

So far it has been used by one photographer, with one camera, on one PC (RTX 4080 SUPER with 16 GB, 64 GB of RAM). Training was also tried
with the card's memory limited to 6 GB (full speed) and 4 GB (a little slower). Other cards have not been tried.

## Start

1. Install **[LightCraft](https://github.com/storytold/lightcraft/releases/latest)**: the file that ends in `windows-x64.msi`.
2. **Download this app:** the green **Code** button above, then **Download ZIP**. Right-click the ZIP, choose **Extract All**, and put the
   folder where it can stay, for example `C:\DenoiseTrainer`. Not in OneDrive.
3. Double-click **Open Denoise Trainer** in that folder.

The first start checks your PC, tells you what it will download (about 2.4 GB) and asks before it does. It also offers to install Python
3.12 if you don't have it. After that the app opens, and there is a shortcut on your desktop.

*Windows may warn about a file from the internet. Choose **More info**, then **Run anyway**. The start file and
[setup.ps1](setup.ps1) are short and readable, if you want to check them first.*

## The five steps

The app guides you through them, on the left of the window.

1. **Photos.** Shows what to shoot, with the exact camera settings. Add your folders, and the app sorts the photos, counts what you have,
   and says why any photo cannot be used.
2. **Prepare.** Measures your camera's noise and gets the photos ready for fast training.
3. **Train.** Try **Quick test** first (about 2 minutes) to see that everything works, then **Standard** (3 to 4 hours). You can pause, close
   the app or restart the PC, and carry on later. A live before-and-after picture shows how it is doing.
4. **Compare.** Your test photos in LightCraft, side by side: your model, the built-in denoiser, the camera's own JPEG and the ISO 100 shot.
5. **Use it.** Makes the model, has LightCraft test it, and shows how to install it.

| Step 3, Train | Step 4, Compare |
| --- | --- |
| ![Train](docs/images/train.jpg) | ![Compare](docs/images/compare.jpg) |

## What to shoot

The short version. The full list with all the settings is in the app and in **[docs/SHOT-LIST.md](docs/SHOT-LIST.md)**.

| | How many | Why |
| --- | --- | --- |
| **Lens-cap frames** | 20 at each of 8 ISO settings | The noise that your own camera makes |
| **Clean, sharp photos** | 50 or more, better 300. ISO 100 is best, older ones up to ISO 2000 count | What real detail looks like |
| **Tripod scenes** | 3 to 10, each at ISO 100, 3200 and 12800 | The exam. The model never trains on these. |

Set **RAW File Type** to **Lossless Comp (L)** for these. The finished model works on Lossless Comp (L), Uncompressed and Compressed raws.
It does not work on Lossless M and S, or on JPEGs.

## Using your model in LightCraft

1. Go to **Settings ▸ AI Denoise** and press **Install from file…**
2. Choose `model.onnx`. Step 5 in the app opens its folder.
3. Press **Set as Default** next to your model.
4. On a photo: **Edit ▸ Detail ▸ AI Denoise**.

**Try Amount at 75 first.** At 100 the noise is gone, but fabric and skin can look too smooth. At 75 a little fine grain stays, and it looks
much like the camera's own noise reduction.

## How good is it?

One Standard model (200 clean photos, 160 lens-cap frames, 3 h 25 min of training), judged in LightCraft 0.23.0 on seven tripod shots at ISO 1600
to 12800, with Amount at 100:

| | Noise removed | Detail kept | Likeness to the ISO 100 shot |
| --- | --- | --- | --- |
| No denoising | 0 % | 100 % | 26.6 dB |
| LightCraft's built-in denoiser | 74 % | 84 % | 31.1 dB |
| **Model trained with this app** | **84 %** | **82 %** | **34.3 dB** |

It takes about 1.5 seconds for a 50-megapixel photo on that card.

- Very fine texture, such as hair, fur and cloth, gets softer at ISO 12800.
- Your result depends on your photos. The more variety, the better.
- It has not been compared with Lightroom, Topaz or other denoisers. The terms of some do not allow using their output for this.

More numbers, and what went wrong along the way: [docs/FINDINGS.md](docs/FINDINGS.md).

## Privacy and safety

- **Your photos are only read.** The app never moves, renames, changes or deletes them.
- **Nothing is uploaded.** The app goes online only once, to download its parts during setup.
- **Your own LightCraft is not touched.** All tests use separate settings and a separate library. You install the model yourself.
- Everything the app makes is in its `data` folder. Delete that folder to start from nothing. Delete the whole app folder and the desktop
  shortcut to remove the app.
- The model file holds no photos. It is yours: share it or keep it.

## If something goes wrong

| | |
| --- | --- |
| **"No NVIDIA graphics card was found"** | Training needs one. AMD and Intel cards do not work. |
| **"PyTorch cannot use the graphics card"** | Update the driver from [nvidia.com/drivers](https://www.nvidia.com/drivers), then open the app again. |
| **The download stops** | Double-click **Open Denoise Trainer** again. |
| **The app does not open** | Double-click **Open Denoise Trainer** instead of the shortcut. It repairs the setup. |
| **"LightCraft is needed for this step"** | Install LightCraft, or press **Choose its folder…** if you use the portable version. |
| **The PC is slow while training** | Tick **Leave room for other programs**, or press **Pause**. |
| **My photos are not used** | The list on the Photos page says why, for each photo. |

Details of errors are in `data\log.txt`. For help, open an [issue](../../issues) and add the end of that file. It can contain the names of
your folders, so look through it first.

**To update the app:** download the ZIP again and copy its files over the old ones. Your `data` folder stays as it is.

## For developers

Python 3.12, PyTorch, PySide6. [docs/HOW-IT-WORKS.md](docs/HOW-IT-WORKS.md) explains the approach, the code and what another camera would need.

```powershell
.\setup.ps1                               # sets up .venv in this folder
.venv\Scripts\python.exe -m denoise_trainer
.venv\Scripts\python.exe -m pytest -q     # about 2 minutes, needs no photos
```

Tests that need an NVIDIA card or LightCraft are skipped without them. Set `LIGHTCRAFT_CLI` to use a LightCraft that you built yourself.

## Licence

[MIT](LICENSE). The setup downloads PyTorch, NVIDIA CUDA, PySide6, rawpy, onnx, NumPy and Pillow from their makers, each under its own licence.

Not affiliated with Sony or with the makers of LightCraft.
