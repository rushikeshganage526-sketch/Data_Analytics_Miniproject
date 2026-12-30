# Crop Yield Prediction and Crop Recommendation System
**Department of Information Technology | T.Y. B.Tech (Semester V, 2026-2027)**
**Zeal College of Engineering and Research (ZCOER), Narhe, Pune**
**Student:** Rushikesh Ganage (Roll No: IT3153)
**Activity:** Activity 5 & 6 — End-to-End Data Analytics Mini Project

## Dataset
Download `Crop_recommendation.csv` from Kaggle:
https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset

Place `Crop_recommendation.csv` inside this project root directory.

## Installation & Execution
1. Install required dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run data cleaning, EDA, statistical tests (ANOVA), model training, and hyperparameter tuning:
   ```bash
   python train_model.py
   ```
3. Launch the interactive Streamlit web application:
   ```bash
   streamlit run app.py
   ```

## Output Artifacts
- `models/`: Saved best ML model (`best_model.pkl`), `StandardScaler`, `LabelEncoder`, metadata, and comparison CSV.
- `plots/`: Generated `correlation_heatmap.png` and `model_comparison.png`.
