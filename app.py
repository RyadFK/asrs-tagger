"""streamlit run app.py -- <run folder>"""

import sys

import streamlit as st

from asrs_tagger.predict import Tagger

st.title("ASRS report tagger")
st.caption("Research demo on public NASA ASRS reports. Not an operational safety tool.")
tagger = st.cache_resource(Tagger)(sys.argv[1])

text = st.text_area("Narrative", height=250)
if text.strip():
    tags = tagger.tag(text)
    if not tags:
        st.write("No tag reaches its threshold.")
    for label, probability in tags:
        with st.expander(f"{label} ({probability:.0%})"):
            effects = sorted(tagger.explain(text, label), key=lambda e: -e[1])
            for sentence, drop in effects[:3]:
                st.write(f"{drop:+.2f}  {sentence}")
