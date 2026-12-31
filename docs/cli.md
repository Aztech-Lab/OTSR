# The command line

`otsr` runs the engine of the web app in Node: the same TypeScript and WGSL files, on the graphics card through
[Dawn](https://github.com/dawn-gpu/node-webgpu), Chrome's WebGPU implementation. It needs no browser and no display.

## Setup

```bash
git clone https://github.com/Aztech-Lab/OTSR.git
cd OTSR
npm install
npm link        # puts "otsr" on the PATH; without it: node tools/cli.mjs ...
```

- [Node.js](https://nodejs.org) 22.2 or newer.
- A GPU driver: Vulkan on Linux, Metal on macOS, D3D12 on Windows. On Linux, `vulkaninfo --summary` should list the
  card. Without a GPU, Mesa's software driver works (Debian / Ubuntu: `apt install mesa-vulkan-drivers`), slowly.

## Use

```
otsr <input> [-o output] [options]
```

| option | meaning | default |
|---|---|---|
| `<input>` | PNG, PNM (P5 / P6) or a saved `.otsr` model; `-` reads stdin | |
| `-o`, `--output` | `.png` = the enlarged picture, `.otsr` = the model, `-` = PNG to stdout; may be given more than once | `<input>_x<scale>.png` |
| `-s`, `--scale` | magnification, any number > 0 | 4 |
| `-t`, `--tier` | `turbo`, `fast`, `standard`, `best`, as in the app | `standard` |
| `--kpp`, `--steps` | Gaussians per pixel and optimisation steps, instead of the tier's | |
| `--loss` | `l2` or `l1` | `l2` |
| `--no-edges` | plain Gaussian render, without the sharp-edge pass | |
| `--gpu` | part of the name of the graphics card, e.g. `4090` | the fastest |
| `-q`, `--quiet` | only errors | |

Messages go to stderr, so the picture can go through a pipe. Exit code 0 is success, 1 an error while running, 2 a wrong
call or an unreadable file. Other picture formats go through a converter:

```bash
magick photo.jpg png:- | otsr - -s 4 -o - > big.png
for f in *.png; do otsr "$f" -t fast -s 2; done
```

A `.otsr` file made here opens in the web app and the other way round ([format](file-format.md)). Transparency is
ignored, as in the app.
