@echo off
python train_model.py
python lime_explanation.py
streamlit run app.py
pause
