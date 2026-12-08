import os
from pathlib import Path

import streamlit as st

if __name__ == "__main__":
    # ML Model Training 
    st.subheader("ML Training", divider=True)

    designs_dir = Path("designs")
    design_files = [f.name for f in designs_dir.iterdir() if f.is_dir()]
