# LandmarkLens AI — Free Local CLIP Edition

A Streamlit capstone starter that compares uploaded photos with a curated collection of landmarks using the open-source CLIP image-text model. It does not need a Google API key or cloud billing.

## Requirements
- Windows 10/11
- Python 3.11 or 3.12 recommended
- Internet connection for the first model download
- 8 GB RAM recommended (16 GB is more comfortable)

## Run in VS Code (PowerShell)
Open this folder in VS Code, then run:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m streamlit run app.py
```

If Python 3.11 is not installed, install it from https://www.python.org/downloads/ and select “Add Python to PATH”.

## How it works
1. Upload a landmark image.
2. CLIP compares the image with text descriptions for every landmark in `data/landmarks.json`.
3. The app shows the five closest matches and location details from the local catalogue.
4. Google Maps is only opened as a normal web link; no Google API key is used.

## Add more landmarks
Edit `data/landmarks.json` and add an object with:
- `name`
- `city`
- `state`
- `country`
- `description`

Restart Streamlit after editing the catalogue.

## Important limitations
- This starter has a curated catalogue, not every landmark on Earth.
- CLIP ranks only the candidates in the catalogue. It may return a wrong closest match if the correct landmark is not included.
- The displayed score is a relative similarity score, not a verified probability or guaranteed confidence.
- The first run downloads the CLIP model files. After download, the model can work offline from the local cache.
- This is a useful capstone prototype, not a guaranteed universal landmark identification service.
