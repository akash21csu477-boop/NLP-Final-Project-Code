#!/usr/bin/env python
# coding: utf-8

# In[1]:


get_ipython().system('pip install streamlit')


# In[5]:


get_ipython().system('python -m streamlit --version')


# In[6]:


pip install streamlit transformers torch Pillow pandas openpyxl


# In[3]:


pip install streamlit vaderSentiment pillow pandas openpyxl


# In[1]:


import streamlit as st
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from PIL import Image
import pandas as pd
import io

st.set_page_config(layout="wide", page_title="Text & Image Sentiment Lab (VADER)")

st.title("Text & Image Sentiment Lab (VADER Version)")

# --- Load sentiment analyzer ---
@st.cache_resource
def load_analyzer():
    return SentimentIntensityAnalyzer()

analyzer = load_analyzer()

# --- Helper functions ---
def text_sentiment(text):
    scores = analyzer.polarity_scores(text)
    compound = scores['compound']
    label = "POSITIVE" if compound >= 0.05 else "NEGATIVE" if compound <= -0.05 else "NEUTRAL"
    return {"label": label, "score": compound}

def image_caption_to_sentiment(img: Image.Image):
    # Simple heuristic: describe image as neutral text
    caption_text = "This image looks neutral"
    return text_sentiment(caption_text)

# --- Tabs ---
tabs = st.tabs(["Single Text", "Excel Batch", "Image", "Text+Image Fusion"])

with tabs[0]:
    st.subheader("Single Text Input")
    txt = st.text_area("Enter text here", height=100)
    if st.button("Analyze Text"):
        if txt.strip():
            result = text_sentiment(txt)
            st.write("Text sentiment:", result)
        else:
            st.warning("Please enter some text.")

with tabs[1]:
    st.subheader("Excel / CSV Batch Processing")
    uploaded = st.file_uploader("Upload Excel (.xlsx/.xls) or CSV", type=["xlsx", "xls", "csv"])
    colname = st.text_input("Column name containing text", value="text")
    if uploaded:
        try:
            if uploaded.name.endswith(".csv"):
                df = pd.read_csv(uploaded)
            else:
                df = pd.read_excel(uploaded)
            st.write("Preview:", df.head())
            if st.button("Analyze File"):
                results = []
                for _, row in df.iterrows():
                    t = str(row.get(colname, ""))
                    res = text_sentiment(t) if t else {"label": None, "score": None}
                    results.append({"text": t, "sentiment": res.get("label"), "score": res.get("score")})
                out_df = pd.DataFrame(results)
                st.dataframe(out_df)
                # download
                towrite = io.BytesIO()
                out_df.to_excel(towrite, index=False, engine='openpyxl')
                towrite.seek(0)
                st.download_button("Download Results", data=towrite,
                                   file_name="sentiment_results.xlsx",
                                   mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        except Exception as e:
            st.error(f"Error reading file: {e}")

with tabs[2]:
    st.subheader("Image Sentiment (Caption-based)")
    im_file = st.file_uploader("Upload image", type=["png", "jpg", "jpeg"])
    if im_file:
        img = Image.open(im_file).convert("RGB")
        st.image(img, caption="Uploaded image", use_column_width=True)
        result = image_caption_to_sentiment(img)
        st.write("Image sentiment (via caption heuristic):", result)

with tabs[3]:
    st.subheader("Text + Image Fusion")
    txt = st.text_area("Enter text here", height=80, key="fusion_txt")
    im_file = st.file_uploader("Upload image for fusion", type=["png", "jpg", "jpeg"], key="fusion_img")
    if st.button("Analyze Fusion"):
        text_score = 0.0
        image_score = 0.0
        if txt.strip():
            res = text_sentiment(txt)
            st.write("Text sentiment:", res)
            text_score = res.get("score")
        if im_file:
            img = Image.open(im_file).convert("RGB")
            res = image_caption_to_sentiment(img)
            st.write("Image sentiment:", res)
            image_score = res.get("score")
        fused = 0.6 * text_score + 0.4 * image_score
        st.metric("Fused sentiment (-1..1)", f"{fused:.3f}")


# In[ ]:




