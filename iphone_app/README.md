# Nexus AI for iPhone

This is the small web app bundle for publishing Nexus AI. It includes the dashboard, its analysis modules, the existing news master, and the app icon/PWA metadata. It leaves out the large research datasets and trained model files.

## Publish

Streamlit Community Cloud deploys from a GitHub repository. Create a repository for the contents of this folder, upload these files while preserving the folder structure, then choose `dashboard.py` as the app entrypoint in Community Cloud. Do not upload personal secrets. The app uses public market/news sources and the bundled news snapshot.

## Add it to iPhone

After deployment gives the app an HTTPS `streamlit.app` address:

1. Open that address in Safari on the iPhone.
2. Tap **Share**.
3. Tap **Add to Home Screen** and confirm.

The PDF file itself cannot install an app. The hosted HTTPS page and its web manifest provide the home-screen shortcut and Nexus AI icon.

## Local preview

```powershell
python -m pip install -r requirements.txt
python -m streamlit run dashboard.py
```
