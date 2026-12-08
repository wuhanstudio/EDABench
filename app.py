import os
from pathlib import Path

import streamlit as st

if __name__ == "__main__":
    st.set_page_config(page_title="EDABench", page_icon=":robot_face:")

    if not os.path.exists("designs"):
        os.makedirs("designs")

    if not os.path.exists("temp"):
        os.makedirs("temp")

    st.title("EDABench")

    pages = {
        "EDABench": [
            st.Page("st_page_librelane.py", title="LibreLane"),
            st.Page("st_page_training.py", title="ML Training"),
            st.Page("st_page_inference.py", title="ML Inference"),
        ],
    }

    pg = st.navigation(pages)
    pg.run()
