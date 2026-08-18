# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

The browser-based counterpart to `../desktop_version` (Tkinter + scikit-learn). Same product —
draw a digit, get a prediction — running as a static, client-side-only web app. No backend: the
model runs in-browser via `onnxruntime-web` (loaded from a CDN `<script>` tag in `index.html`).

## Commands

```bash
# Serve locally (fetch() of model.onnx requires http(s), not file://)
python -m http.server 8765
# then open http://localhost:8765/index.html
```

There is no build step, bundler, or `package.json` — `index.html`/`app.js`/`style.css` are
served as-is. There is no JS test suite; verify changes by loading the page and drawing.

```bash
# Regenerate model.onnx from ../desktop_version/model.joblib (after retraining the desktop model)
pip install skl2onnx onnx onnxruntime
python convert_model.py
```

`convert_model.py` also re-verifies the conversion (compares sklearn vs ONNX predictions on
random input) and raises if they diverge — treat a failure here as a real bug, not something to
work around.

## Architecture

- **Model provenance**: `model.onnx` is *not* trained here. It's `desktop_version/model.joblib`
  (a scikit-learn `MLPClassifier`) converted via `skl2onnx.to_onnx(..., options={id(model):
  {"zipmap": False}})`. The `zipmap: False` option matters — without it, skl2onnx wraps the
  probability output in a list-of-dicts structure that's awkward to consume from JS; with it,
  the ONNX graph's two outputs are `[predicted_label, probability_array]`, matched positionally
  in `app.js` (`session.outputNames[1]`). If the desktop model is retrained, rerun
  `convert_model.py` to refresh `model.onnx` — there is no auto-sync between the two.
- **Preprocessing must mirror `desktop_version/app.pyw`'s `DigitRecognizerApp.preprocess()`
  exactly**, or predictions will be inaccurate even with a correctly-converted model — the MLP
  was trained on MNIST's specific normalization, not raw canvas pixels. `app.js`'s `preprocess()`
  reimplements the same steps client-side: invert canvas pixels to ink-on-black, threshold noise
  (<30 → 0), find the ink bounding box, crop with 20px padding, scale the longest side to 20px
  (via an offscreen `<canvas>` with `imageSmoothingQuality: "high"` — not pixel-identical to
  Python's PIL LANCZOS resize, but close enough in practice), then center-paste into a black
  28×28 canvas and normalize to `[0, 1]`. There's no shared code between the Python and JS
  preprocessing — if one changes, update the other by hand.
- **No parallel drawing surface.** Unlike the desktop version (which draws to both a `tk.Canvas`
  and an offscreen `PIL.Image` in lockstep), the web version has only the one visible `<canvas>`
  — `preprocess()` reads pixels directly from it via `getImageData`.
- **Inference**: `onnxruntime-web` runs with the `wasm` execution provider (set explicitly in
  `ort.InferenceSession.create`), not WebGL/WebGPU — simplest cross-browser default for a model
  this small. `session.run()` is async; `predict()` awaits it per click, no debouncing needed
  since the MLP forward pass is fast.
- **Deployment**: any static file host works (no server-side code) — copy `index.html`, `app.js`,
  `style.css`, `model.onnx` as-is. `convert_model.py` and its `../desktop_version` dependency are
  a build-time-only concern and don't need to ship.
