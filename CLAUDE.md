# jetson-nvr-vlm-distill

Distill a 32B VLM teacher into a 2B–4B student for NVR event descriptions on
Jetson. Plan and status: [README.md](README.md); design: [docs/design.md](docs/design.md).

## Rules
- **No footage-derived data in git, ever:** frames, crops, video, captions,
  labels, per-image predictions. Aggregate metrics only. Check `git status`
  before every commit; `make privacy` must pass.
- No IP addresses, VLAN layout, RTSP paths, camera names or household details in
  any committed file. Household specifics belong in untracked `*.local.*` files.
  Use public-dataset images for docs.
- Footage stays on the LAN: label with local models; never send frames to cloud
  APIs without the owner's explicit OK.
- Report numbers as measured, including ones that weaken the result.
- Diagrams are Mermaid in Markdown so they render on GitHub.
