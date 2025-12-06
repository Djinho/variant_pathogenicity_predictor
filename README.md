# Variant Pathogenicity Predictor

A web application that predicts whether genetic variants are pathogenic (disease-causing) or benign using machine learning.

## Features

- **Variant Input**: Enter chromosome, position, reference and alternate alleles
- **Automatic Score Fetching**: Fetches SIFT, PolyPhen-2, and REVEL scores from myvariant.info API
- **ML Prediction**: Random Forest model predicts pathogenicity with confidence scores
- **Score Interpretation**: Visual bars showing where each score falls on the damaging scale
- **Gene Information**: Displays gene name and rsID when available
- **External Links**: Quick links to dbSNP, ClinVar, and GeneCards
- **API Endpoint**: JSON API at `/api/predict` for programmatic access

## Project Structure

```
variant_pathogenicity_predictor/
├── app/
│   └── app.py              # Flask web application
├── model/
│   ├── train_model.py      # Model training script
│   └── model.pkl           # Trained Random Forest model
├── data/
│   └── ml_ready.csv        # Training data with features
├── features/
│   └── get_features.py     # Feature extraction from APIs
├── data_cleaning/
│   └── data_cleaning.py    # Data preprocessing
└── EDA/
    └── eda.py              # Exploratory data analysis
```

## Model

- **Algorithm**: Random Forest Classifier (100 trees)
- **Features**: SIFT score, PolyPhen-2 score, REVEL score
- **Target**: Binary classification (Pathogenic=1, Benign=0)

## Installation

```bash
pip install flask numpy pandas scikit-learn requests
```

## Usage

### Web Interface

```bash
cd app
python app.py
```

Visit http://localhost:5000

### API

```bash
curl "http://localhost:5000/api/predict?chrom=18&pos=2697939&ref=A&alt=T"
```

Response:
```json
{
  "variant_id": "chr18:g.2697939A>T",
  "gene": "SMCHD1",
  "prediction": "Pathogenic",
  "confidence": 0.92,
  "scores": {
    "sift": 0.007,
    "polyphen2": 0.993,
    "revel": 0.118
  }
}
```

## Data Sources

- Training data: ClinVar variants
- Score annotations: [myvariant.info](https://myvariant.info) API (dbNSFP)
