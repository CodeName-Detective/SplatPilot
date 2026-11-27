# Changelog

## v0.1.0: initial public release

- HUGSIM + EMD scene reconstruction for KITScenes: preparation, recording-vehicle
  PCA, corrected ground training, world training with EMD actors, resumable
  checkpoints, portable renderer-asset export.
- Actor extraction with the original settings and an `improved` preset (box
  completion, world-frame tracking, LiDAR motion test, ego-hull guard, more
  vehicle classes).
- Runtime renderer API with ego-pose and per-actor pose overrides.
- SplatPilot Interactive Driving Simulator (browser) and desktop client.
- Lateral-shift robustness evaluation, lateral sweep and actor counterfactual
  rendering scripts.
- Experimental physical actor layer with gradient routing (opt-in, not used for
  the published scenes).
