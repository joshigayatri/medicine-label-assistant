import json

import pandas as pd
import streamlit as st
from google import genai
from google.genai import types
from rapidfuzz import fuzz, process

PROMPT = """Read the medicine package in this image. Use only text you can actually see.
Do not guess from colour or shape. Return JSON with these keys:
brand (string or null), ingredients (list of generic names, without strengths),
form (tablet, capsule, syrup, etc. or null), readable (true or false)."""


@st.cache_data
def load_db():
    return pd.read_csv("medicines.csv")


def read_label(image_bytes, mime_type):
    client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])
    response = client.models.generate_content(
        model=st.secrets["GEMINI_MODEL"],
        contents=[types.Part.from_bytes(data=image_bytes, mime_type=mime_type), PROMPT],
        config=types.GenerateContentConfig(response_mime_type="application/json"),
    )
    return json.loads(response.text)


def lookup(name, db):
    # High cut-off on purpose: a wrong medicine is worse than no answer.
    match = process.extractOne(
        name.lower().strip(), db["ingredient"].tolist(), scorer=fuzz.ratio, score_cutoff=90
    )
    return None if match is None else db.iloc[match[2]]


st.title("Medicine Label Assistant")
st.warning("For learning only. Always confirm with a pharmacist or doctor before taking any medicine.")

upload = st.file_uploader("Photo of the strip, box or bottle", type=["jpg", "jpeg", "png"])
camera = st.camera_input("Or take a photo") if st.toggle("Use camera") else None
image = camera or upload

if image and st.button("Identify"):
    try:
        with st.spinner("Reading the label..."):
            result = read_label(image.getvalue(), image.type)
    except Exception as error:
        st.error(f"Could not read the image: {error}")
        st.stop()

    if not result.get("readable") or not result.get("ingredients"):
        st.error("I can't read the ingredient name clearly. Retake the photo in good light.")
        st.stop()

    st.subheader(result.get("brand") or "Brand not visible")
    st.write("Form:", result.get("form") or "not clear")

    db = load_db()
    for name in result["ingredients"]:
        row = lookup(name, db)
        st.markdown(f"**{name}**")
        if row is None:
            st.info("Not in the verified database yet. Please ask a pharmacist.")
        else:
            st.write("Type:", row["type"])
            st.write("Commonly used for:", row["use"])
            st.write("Caution:", row["caution"])