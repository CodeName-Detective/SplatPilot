# Media

Images and GIF previews used by the project README and documentation. Every
file is real SplatPilot output: recorded KITScenes frames and renders of the
published scenes. Nothing is synthesized or retouched. `manifest.json` maps each
file to its scene, describes what it shows and links the full-resolution video.

| Folder | Content |
|---|---|
| `hero/` | Scene 06: three-camera GIF and six-camera still, recorded image over render |
| `gallery/` | one preview per scene: front camera, recorded image over render, seconds 1–4 of the clip |
| `lateral/` | per scene: front camera shifted 0/1/2/3 m right and left, and six cameras at +2 m, labelled with the evaluation verdict |
| `lateral_sweeps/` | lateral sweeps (scene time fixed) for an open and a dense scene |
| `actor_control/` | recorded vs counterfactual actor trajectory |
| `demos/` | frames streamed by the web simulator while driving |

Full-resolution MP4 videos (six-camera reconstructions, lateral sweeps, actor
control, driving) are attached to the GitHub release instead of the repository.

## License

All media here are derived from the KITScenes dataset (https://kitscenes.com) and
licensed under CC BY-NC 4.0 (https://creativecommons.org/licenses/by-nc/4.0/),
subject to the KITScenes dataset terms. Changes: recordings were reconstructed
with 3D Gaussian Splatting, re-rendered, cropped, resized, composed and
annotated. Non-commercial use only. Credit KITScenes and link
https://kitscenes.com when you reuse them.
