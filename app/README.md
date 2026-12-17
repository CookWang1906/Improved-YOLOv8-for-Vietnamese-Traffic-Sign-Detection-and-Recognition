# Streamlit app

Run the app from the repository root:

```powershell
streamlit run app/main.py
```

Checkpoints loaded by the app, including the default model and uploaded `.pt` files, are archived under `app/model_checkpoints/`. Files use their full SHA-256 digest as the filename, so identical checkpoints are stored once. The checkpoint files are ignored by Git.

The app's image and video inference results are displayed in tables with centered cell content. For repeated runs, the current result table appears above the previous result table.

## Default model on Streamlit Community Cloud

The app can load its default trained checkpoint from a public GitHub Release, so the
large `.pt` file does not need to be committed to the repository's normal Git history.

### Publish the checkpoint

1. Locate the trained file:
   `runs/detect/baseline_yolov8n_640_adamw/weights/best.pt` (baseline 640) or
   `runs/detect/baseline_yolov8n_1024_adamw/weights/best.pt` (baseline 1024) or
   `runs/detect/yolov8n_p2_1024_seed0/weights/best.pt` (P2).
2. Open the repository's **Releases** page and create a release with the exact tag
   `model-v1.0.0`.
3. Attach the checkpoint with the exact asset filename:
   `yolov8n-vietnamese-traffic-signs-640-best.pt` (for baseline 640) or
   `yolov8n-vietnamese-traffic-signs-1024-best.pt` (for baseline 1024/P2).
4. Publish the release (it must not remain a draft).

The loader reads the asset's `browser_download_url`, `size`, and `digest`
(SHA-256) from GitHub's public Release API. It downloads the asset to a temporary
file, checks the downloaded size and SHA-256 digest, then atomically places the
verified checkpoint in `app/model_checkpoints/`. It will not load a partial or
checksum-mismatched download.

The release tag and asset name are intentionally pinned in
`app/components/model_loader.py`. To publish a replacement model, publish a new
release tag and update the corresponding constant in that file in the same code
change.

### Runtime behavior

- A local default checkpoint at the path configured in `app/main.py` is preferred.
- If it is absent, the app downloads the pinned GitHub Release asset.
- The downloaded file is cached under its SHA-256 filename in
  `app/model_checkpoints/`; subsequent Streamlit reruns in the same runtime can
  reuse the verified copy.
- A user-uploaded `.pt` checkpoint continues to take precedence over the default.
- If the release or asset is unavailable, the app displays the download error and
  the sidebar still allows a user to upload a model manually.

The app can be started before the release is published, but default-model loading
will fail until the release exists. A manual model upload remains available in the
meantime.
