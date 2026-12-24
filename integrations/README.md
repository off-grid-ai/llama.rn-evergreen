# Integrations

`whisper.rn+0.7.4.patch`: Android arm64 speech without a ggml of its own; it links to the core library llama.rn
picked for the phone (`RNLlama.loadedCore`). Goes into the app's `patches/` in the same change that moves the app
to an engine version with `loadedCore`; with an older engine the app does not build.
