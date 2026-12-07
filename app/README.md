# Streamlit app

Run the app from the repository root:

```powershell
streamlit run app/main.py
```

Checkpoints loaded by the app, including the default model and uploaded `.pt` files, are archived under `app/model_checkpoints/`. Files use their full SHA-256 digest as the filename, so identical checkpoints are stored once. The checkpoint files are ignored by Git.

The app's image, video, and camera inference results are displayed in tables with centered cell content. For repeated runs, the current result table appears above the previous result table.