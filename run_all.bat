@echo off
REM Run the full pipeline on Windows (from this folder)
pip install -r requirements.txt
python 01_clean_eda.py
python 02_model.py
streamlit run app.py
