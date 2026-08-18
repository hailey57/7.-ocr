# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

The Windows desktop version of the handwriting digit recognizer (손글씨 숫자 인식). Draw a digit
with the mouse on a Tkinter canvas; a scikit-learn MLP classifier trained on MNIST predicts the
digit. See `../web_version/CLAUDE.md` for the browser-based counterpart — the two versions do not
share code; `model.joblib` here is scikit-learn-specific and is not usable by the web version.

## Commands

Run from this directory (`desktop_version/`):

```bash
# Install dependencies
pip install numpy scikit-learn pillow joblib pandas

# Train (downloads MNIST via fetch_openml, ~1-2 min; writes model.joblib)
python train_model.py

# Run the app directly (console visible, useful for debugging errors)
python app.pyw

# Run the app as an end user would (no console)
pythonw app.pyw
```

There is no test suite, lint config, or build step — this is a two-script utility app.

To verify changes to the recognition pipeline without driving the GUI, reproduce
`DigitRecognizerApp.preprocess()` against a synthetic PIL image and call
`model.predict_proba()` directly: render a digit with `ImageDraw`, run it through `preprocess`,
check `np.argmax(probs)`.

## Architecture

- `train_model.py` — one-shot script. Fetches MNIST (`sklearn.datasets.fetch_openml`,
  requires pandas), trains an `MLPClassifier(hidden_layer_sizes=(128, 64))`, prints test
  accuracy, and saves the fitted model to `model.joblib` via `joblib.dump`. Not imported by
  anything; rerun manually to regenerate the model.
- `app.pyw` — the GUI. Loads `model.joblib` at startup (exits with a message box if missing).
  Two things are drawn in parallel on every mouse stroke: the visible `tk.Canvas` and an
  in-memory `PIL.Image` (`ImageDraw`) of the same size — the PIL copy is what gets fed to the
  model, the canvas is only for display. `DigitRecognizerApp.preprocess()` reproduces MNIST's
  own normalization so the classifier sees data shaped like its training set: invert to
  ink-on-black, crop to the drawn bounding box with padding, downscale the longest side to
  20px, and paste centered into a blank 28×28 frame before flattening to a `(1, 784)` feature
  vector. Changing canvas size, brush radius, or the crop/resize constants in `preprocess()`
  changes prediction accuracy — the 20px-into-28px centering mirrors how MNIST digits were
  originally normalized, so keep both in sync when adjusting either.
- `model.joblib` — the only artifact connecting the two scripts. Delete it and rerun
  `train_model.py` to retrain from scratch; there's no versioning or migration to worry about.
- `숫자인식_실행.bat` — Explorer double-click launcher. It resolves `python.exe`/`pythonw.exe`
  by an absolute path under `%LOCALAPPDATA%\Programs\Python\Python313\` first (falls back to
  PATH lookup) because the interpreter is not guaranteed to be on PATH when Explorer spawns a
  process. It auto-runs `train_model.py` if `model.joblib` is missing, then launches
  `app.pyw` via `pythonw` (no console window). Uses `%~dp0` throughout, so it stays correct
  regardless of where this folder is moved. **Must use CRLF line endings and a
  `goto`-based control flow, not multi-line `if (...) (...)` parenthesized blocks** — LF line
  endings inside a parenthesized block make `cmd.exe` mis-parse the script when launched from
  Explorer (this broke it once; see the `goto found` / `goto train` / `goto launch` structure
  as the pattern to preserve when editing).
