import json
from pathlib import Path
import streamlit as st
from PIL import Image
import torch
from transformers import CLIPModel, CLIPProcessor

ROOT = Path(__file__).parent
DATA_PATH = ROOT / "data" / "landmarks.json"
MODEL_ID = "openai/clip-vit-base-patch32"

st.set_page_config(page_title="LandmarkLens AI", page_icon="🌍", layout="wide")
st.markdown("""
<style>
.stApp {background:linear-gradient(135deg,#10162f,#202b55 58%,#39245b);color:#fff}
.hero {padding:28px;border-radius:22px;background:linear-gradient(110deg,#5559d9,#a94bc5);margin-bottom:18px}
.hero h1 {color:white;margin:0;font-size:2.5rem}
.hero p {color:#f4edff;margin:8px 0 0}
div[data-testid="stMetric"] {background:#ffffff12;padding:12px;border-radius:14px}
</style>
<div class="hero"><h1>🌍 LandmarkLens AI</h1>
<p>Free local landmark recognition powered by OpenAI CLIP. No Google API key or cloud billing.</p></div>
""", unsafe_allow_html=True)

@st.cache_data
def load_landmarks():
    return json.loads(DATA_PATH.read_text(encoding="utf-8"))

@st.cache_resource(show_spinner=False)
def load_model():
    processor = CLIPProcessor.from_pretrained(MODEL_ID)
    model = CLIPModel.from_pretrained(MODEL_ID)
    model.eval()
    return processor, model

landmarks = load_landmarks()
st.info("First launch downloads the open-source CLIP model (about a few hundred MB). After it is cached, recognition can run locally without an API key.")

tab1, tab2 = st.tabs(["📸 Identify a landmark", "🔎 Explore landmark collection"])

with tab1:
    upload = st.file_uploader("Upload a clear landmark photo", type=["jpg","jpeg","png","webp"])
    if upload:
        image = Image.open(upload).convert("RGB")
        st.image(image, caption="Uploaded image", use_container_width=True)
        if st.button("✨ Recognize landmark", type="primary"):
            try:
                with st.spinner("Loading local AI model and comparing landmark candidates..."):
                    processor, model = load_model()
                    prompts = [
                        f"a photograph of {item['name']}, a landmark in {item['city']}, {item['country']}"
                        for item in landmarks
                    ]
                    inputs = processor(text=prompts, images=image, return_tensors="pt", padding=True)
                    with torch.no_grad():
                        outputs = model(**inputs)
                        probs = outputs.logits_per_image.softmax(dim=1)[0]
                    top = torch.topk(probs, k=min(5, len(landmarks)))
                    st.subheader("Recognition results")
                    for rank, (idx, score) in enumerate(zip(top.indices.tolist(), top.values.tolist()), 1):
                        item = landmarks[idx]
                        with st.container(border=True):
                            st.markdown(f"**{rank}. {item['name']}**")
                            st.write(f"{item['city']}, {item['state']}, {item['country']}")
                            st.progress(float(score), text=f"CLIP similarity score: {score*100:.1f}%")
                            st.caption(item["description"])
                            if rank == 1:
                                query = f"{item['name']} {item['city']}"
                                st.link_button("Open in Google Maps", "https://www.google.com/maps/search/?api=1&query=" + query.replace(" ", "+"))
                    st.caption("Scores are relative similarities among the landmarks in this collection, not calibrated probabilities. If your landmark is missing from the collection, the model may choose a similar candidate.")
            except Exception as e:
                st.error("The model could not load or run. Check your internet connection for the first model download and use Python 3.11 or 3.12.")
                st.code(str(e))

with tab2:
    countries = sorted(set(x["country"] for x in landmarks))
    selected_country = st.selectbox("Filter by country", ["All countries"] + countries)
    city_text = st.text_input("Or filter by city", placeholder="e.g. Tirupati")
    filtered = landmarks
    if selected_country != "All countries":
        filtered = [x for x in filtered if x["country"] == selected_country]
    if city_text.strip():
        filtered = [x for x in filtered if city_text.lower() in x["city"].lower()]
    st.write(f"Showing {len(filtered)} landmarks")
    for item in filtered:
        with st.container(border=True):
            st.markdown(f"**{item['name']}**")
            st.write(f"{item['city']}, {item['state']}, {item['country']}")
            st.caption(item["description"])
            q = (item["name"] + " " + item["city"]).replace(" ", "+")
            st.link_button("Find on Google Maps", f"https://www.google.com/maps/search/?api=1&query={q}")

st.divider()
st.caption(f"Local collection: {len(landmarks)} landmarks. CLIP recognition is limited to this candidate collection; add entries to data/landmarks.json to expand it.")
