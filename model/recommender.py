import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def load_data(csv_path):
    """
    Load recipe dataset from CSV.
    """
    df = pd.read_csv(csv_path)
    return df

def preprocess_ingredients(df, ingredient_col):
    """
    Convert ingredient lists / strings into clean text.
    """
    df[ingredient_col] = df[ingredient_col].astype(str)
    df["ingredients_text"] = df[ingredient_col].apply(
        lambda x: x.lower().replace(",", " ")
    )
    return df

def build_tfidf_matrix(ingredient_texts):
    """
    Create TF-IDF matrix from ingredient text.
    """
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(ingredient_texts)
    return vectorizer, tfidf_matrix

def recommend_recipes(
    user_ingredients,
    df,
    vectorizer,
    tfidf_matrix,
    top_n=5
):
    """
    Recommend recipes based on user-provided ingredients.
    """
    user_input = " ".join(user_ingredients).lower()
    user_vector = vectorizer.transform([user_input])

    similarities = cosine_similarity(user_vector, tfidf_matrix).flatten()

    top_indices = similarities.argsort()[-top_n:][::-1]

    recommendations = df.iloc[top_indices][
        ["TranslatedRecipeName", "ingredients_text"]
    ]

    return recommendations

if __name__ == "__main__":
    df = load_data("data/Cleaned_Indian_Food_Dataset.csv")

    # Use the correct ingredient column
    df = preprocess_ingredients(df, "Cleaned-Ingredients")

    vectorizer, tfidf_matrix = build_tfidf_matrix(df["ingredients_text"])

    sample_input = ["tomato", "onion", "garlic"]
    results = recommend_recipes(
        sample_input,
        df,
        vectorizer,
        tfidf_matrix
    )

    print(results[["TranslatedRecipeName", "ingredients_text"]])