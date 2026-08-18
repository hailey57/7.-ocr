# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A handwritten digit recognition project, split into two independent implementations that share
no code:

- `desktop_version/` — Windows desktop app (Tkinter GUI + scikit-learn MLP trained on MNIST).
  See `desktop_version/CLAUDE.md`.
- `web_version/` — browser-based, client-side-only counterpart. The same trained model, converted
  to ONNX and run in-browser via `onnxruntime-web`; no backend. See `web_version/CLAUDE.md`.

The web version's model is derived from the desktop version's (`web_version/convert_model.py`
converts `desktop_version/model.joblib` to `web_version/model.onnx`) — if you retrain the
desktop model, reconvert before the web version will reflect it.

Read the CLAUDE.md inside whichever folder you're working in — it has the actual commands and
architecture details. This root file is just an index.
