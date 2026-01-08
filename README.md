# Recipe Recommendation API

An ML-powered REST API that recommends recipes based on user-provided ingredients.
The system uses TF-IDF vectorization and cosine similarity to identify relevant recipes from an Indian food dataset.

## Features
- Ingredient-based recipe recommendations
- Machine Learning–driven similarity matching
- RESTful API built with Flask
- Clean separation of ML logic and API layer

## Tech Stack
- Python
- Flask
- Pandas
- scikit-learn

## How It Works

Recipe ingredients are preprocessed and vectorized using TF-IDF.
User-provided ingredients are transformed into the same vector space.
Cosine similarity is used to find the most relevant recipes.
Top recommendations are returned via a REST API.

## API Usage
### Endpoint
POST /recommend

### Sample Request
    {
    "ingredients": ["tomato", "onion", "garlic"]
    }

### Sample Response
    {
    "recommendations": [
        { "recipe_name": "Akuri Recipe (Parsi Style Seasoned Scrambled Eggs)" },
        { "recipe_name": "Healthy Tomato Carrot Onion Soup Recipe" }
        ]
    }

## Setup Instructions

- Clone the repository
- Create and activate a virtual environment
- Install dependencies
    pip install -r requirements.txt
- Place the dataset CSV inside the data/ directory
- Run the application
    python app.py

## Dataset

Cleaned Indian Food Dataset (Kaggle)
Dataset is not committed to the repository due to size considerations

## Project Scope

This project demonstrates end-to-end ML system development, from data preprocessing and model logic to serving predictions via a REST API.
The focus is on clarity, modularity, and real-world applicability rather than UI or large-scale deployment.