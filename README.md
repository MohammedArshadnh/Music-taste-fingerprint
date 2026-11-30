# Music Taste Fingerprint 

## About the Project
**Music Taste Fingerprint (MTF) is a Machine Learning project that analyzes a user's music preferences, identifies listening patterns, and predicts whether a song matches their taste.**

## Technologies Used
- Python
- MySQL
- Pandas
- NumPy
- Scikit-learn
- Random Forest Classifier
- Streamlit

## Features
- Load and manage song datasets
- Label songs as liked or skipped
- Analyze music features
- Predict music preferences using Machine Learning
- Search songs by name or artist
- Export results

## Machine Learning Algorithm
Random Forest Classifier

The model uses features such as tempo, energy, valence, danceability, and acousticness to predict music preferences.

## Project Files
- `load_data.py` – Loads music data
- `labeling_app.py` – Labels songs
- `taste_analysis.py` – Analyzes music preferences
- `music_platform.py` – Music platform interface
- `music_predict.py` – Machine Learning prediction
- `export_results.py` – Exports results
- `my_songs.csv` – Song dataset
- `liked_vs_skipped.png` – Analysis visualization
- `taste_fingerprint.png` – Project visualization

## Installation

Install the required libraries:

```bash
pip install pandas numpy pymysql scikit-learn streamlit
```

## Configuration
Configure your local MySQL database and set the `DB_PASSWORD` environment variable before running the application.

**Important:** Never upload your database password or other secret credentials to GitHub.

## Author
Mohammed Arshad NH
##  Project Structure
```text
Music-taste-fingerprint/
├── data/
│   └── my_songs.csv
├── images/
│   ├── taste_fingerprint.png
│   └── liked_vs_skipped.png
├── src/
│   ├── export_results.py
│   ├── labeling_app.py
│   ├── load_data.py
│   ├── music_platform.py
│   ├── music_predict.py
│   └── taste_analysis.py
└── README.md
