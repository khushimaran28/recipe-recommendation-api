from flask import Flask, request, jsonify
import pandas as pd

from model.recommender import (
    load_data,
    preprocess_ingredients,
    build_tfidf_matrix,
    recommend_recipes
)

app = Flask(__name__)

# Load data and prepare model once at startup
df = load_data("data/Cleaned_Indian_Food_Dataset.csv")
df = preprocess_ingredients(df, "Cleaned-Ingredients")

vectorizer, tfidf_matrix = build_tfidf_matrix(df["ingredients_text"])

@app.route("/recommend", methods=["POST"])
def recommend():
    data = request.get_json()

    if not data or "ingredients" not in data:
        return jsonify({"error": "Please provide ingredients list"}), 400

    user_ingredients = data["ingredients"]

    recommendations = recommend_recipes(
        user_ingredients,
        df,
        vectorizer,
        tfidf_matrix
    )

    result = []
    for _, row in recommendations.iterrows():
        result.append({
            "recipe_name": row["TranslatedRecipeName"]
        })

    return jsonify({"recommendations": result})

if __name__ == "__main__":
    app.run(debug=True)