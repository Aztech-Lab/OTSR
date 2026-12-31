#!/usr/bin/env node
// OTSR on the command line: the engine of the web app in Node, on the GPU through Dawn (Vulkan / Metal / D3D12). No browser, no display.
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';
import { decodeImage, encodePng } from './png.mjs';

const HELP = `otsr - upscale a picture with Gaussians placed by optimal transport

usage:  otsr <input> [-o output] [options]

  <input>             PNG, PNM (P5 / P6) or a saved .otsr model;  - reads stdin
  -o, --output FILE   .png = the enlarged picture, .otsr = the model;  - writes PNG to stdout;  may be given twice
                      (default: <input>_x<scale>.png)
  -s, --scale N       magnification, any number > 0                              (default 4)
  -t, --tier NAME     turbo | fast | standard | best                             (default standard)
      --kpp N         Gaussians per pixel, instead of the tier's
      --steps N       optimisation steps, instead of the tier's
      --loss NAME     l2 | l1                                                    (default l2)
      --no-edges      plain Gaussian render, without the sharp-edge pass
      --gpu NAME      part of the name of the graphics card, e.g. 4090
  -q, --quiet         only errors
  -h, --help          this text

examples:
  otsr drawing.png -s 8 -o big.png
  otsr drawing.png -o drawing.otsr -o big.png          keep the model as well ...
  otsr drawing.otsr -s 16 -o huge.png                  ... and render it again without fitting
  magick photo.jpg png:- | otsr - -s 2 -o - > out.png  pipes; messages go to stderr
  for f in *.png; do otsr "$f" -t fast -s 2; done
`;

const fail = (m) => { process.stderr.write(`otsr: ${m}\n`); process.exit(2); };
let cli;
try {
  cli = parseArgs({
    allowPositionals: true,
    options: {
      output: { type: 'string', short: 'o', multiple: true }, scale: { type: 'string', short: 's', default: '4' }, tier: { type: 'string', short: 't', default: 'standard' },
      kpp: { type: 'string' }, steps: { type: 'string' }, loss: { type: 'string', default: 'l2' }, 'no-edges': { type: 'boolean' }, gpu: { type: 'string' },
      quiet: { type: 'boolean', short: 'q' }, help: { type: 'boolean', short: 'h' },
    },
  });
} catch (e) { fail(`${e.message}\ntry: otsr --help`); }
const { values: o, positionals } = cli;
if (o.help || !positionals.length) { process.stdout.write(HELP); process.exit(o.help ? 0 : 2); }
if (positionals.length > 1) fail('one input at a time (use a shell loop for more)');
const input = positionals[0], scale = Number(o.scale);
if (!(scale > 0)) fail('--scale must be a number > 0');
if (!['l1', 'l2'].includes(o.loss)) fail('--loss is l1 or l2');
const outputs = o.output ?? [input === '-' ? '-' : path.join(path.dirname(input), `${path.basename(input, path.extname(input))}_x${o.scale}.png`)];
for (const f of outputs) if (f !== '-' && !/\.(png|otsr)$/i.test(f)) fail(`${f}: the output is .png, .otsr or -`);
const say = (s) => { if (!o.quiet) process.stderr.write(s); };

let data;
try { data = fs.readFileSync(input === '-' ? 0 : input); } catch (e) { fail(`cannot read ${input}: ${e.message}`); }
const isModel = data.toString('latin1', 0, 4) === 'OTSR';
let image = null;
if (!isModel) try { image = decodeImage(data); } catch (e) { fail(e.message); }

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
let vite, wg;
try { [vite, wg] = await Promise.all([import('vite'), import('webgpu')]); } catch { fail(`the packages are missing: run "npm install" in ${root}`); }
Object.assign(globalThis, wg.globals);
const gpu = wg.create(o.gpu ? [`adapter=${o.gpu}`] : []);
Object.defineProperty(globalThis, 'navigator', { value: { gpu }, configurable: true });
// Vite's module runner loads the TypeScript engine and its WGSL kernels as they are, without a build
const server = await vite.createServer({ root, configFile: false, server: { middlewareMode: true }, optimizeDeps: { noDiscovery: true }, logLevel: 'error' });
let code = 0;
try {
  const engine = await server.ssrLoadModule('/src/engine/index.ts');
  const { encodeOtsr, decodeOtsr } = await server.ssrLoadModule('/src/core/fileformat.ts');
  const { PRESETS, TIERS } = await server.ssrLoadModule('/src/app/presets.ts');
  const { imageFromRgba8, MAX_PIXELS } = await server.ssrLoadModule('/src/app/image.ts');
  if (!TIERS.includes(o.tier)) throw new Error(`--tier is one of ${TIERS.join(', ')}`);
  const kpp = Number(o.kpp ?? PRESETS[o.tier].kPerPx), steps = Number(o.steps ?? PRESETS[o.tier].steps);
  if (!(kpp > 0) || !(steps >= 1)) throw new Error('--kpp and --steps must be positive');
  const ctx = await engine.acquireDevice(gpu);
  ctx.onError = (m) => { code = 1; process.stderr.write(`otsr: GPU error: ${m}\n`); };
  const pipes = await engine.createPipelines(ctx.device);
  say(`GPU      ${[ctx.info.vendor, ctx.info.architecture, ctx.info.device].filter(Boolean).join(' ')} (${ctx.info.description})${ctx.info.isFallback ? '  (software, slow)' : ''}\n`);

  let model;
  if (isModel) {
    model = decodeOtsr(data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength));
    say(`model    ${model.W} x ${model.H}, ${model.N} Gaussians\n`);
  } else {
    const { W, H } = image;
    if (W * H > MAX_PIXELS) throw new Error(`${W} x ${H} is too large (the limit is ${MAX_PIXELS / 1e6} megapixels)`);
    const img = imageFromRgba8(image.rgba, W, H, path.basename(input)), t0 = performance.now();
    const init = await engine.otInit(ctx, pipes, img.rgb, W, H, { K: Math.round(kpp * W * H) });
    say(`layout   ${W} x ${H}, ${init.count} Gaussians by optimal transport, ${((performance.now() - t0) / 1000).toFixed(2)} s\n`);
    let last = null;
    const line = (p) => `fit      step ${p.step} / ${steps}, ${p.psnr.toFixed(1)} dB`;
    const fit = await engine.runFit(ctx, pipes, init.params, W, H, img.rgba, { steps, loss: o.loss, logEvery: 100, onProgress: (p) => { last = p; if (process.stderr.isTTY) say(`\r${line(p)}`); } });
    say(`${process.stderr.isTTY ? '\r' : ''}${last ? line(last) : 'fit      done'}, ${fit.seconds.toFixed(2)} s\n`);
    model = { W, H, N: init.count, params: fit.params, meta: { name: img.name, k_per_px: kpp, steps, psnr: last?.psnr, seconds: fit.seconds, adapter: ctx.info.description, loss: o.loss } };
  }
  let png = null;
  for (const f of outputs) {
    let bytes;
    if (/\.otsr$/i.test(f)) bytes = Buffer.from(encodeOtsr(model));
    else {
      if (!png) {
        const t = performance.now(), params = engine.uploadBuffer(ctx.device, model.params, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
        const r = await engine.renderImage(ctx, pipes, params, model.N, model.W, model.H, scale, { edges: !o['no-edges'] });
        png = encodePng(r.rgba, r.width, r.height);
        say(`render   ${r.width} x ${r.height}, ${((performance.now() - t) / 1000).toFixed(2)} s with the PNG\n`);
      }
      bytes = png;
    }
    if (f === '-') await new Promise((ok, no) => process.stdout.write(bytes, (e) => (e ? no(e) : ok())));
    else { fs.writeFileSync(f, bytes); say(`wrote    ${f} (${(bytes.length / 1e6).toFixed(1)} MB)\n`); }
  }
} catch (e) {
  code = 1;
  process.stderr.write(`otsr: ${e.message}\n`);
} finally {
  await server.close();
  delete globalThis.navigator;
}
process.exit(code);
