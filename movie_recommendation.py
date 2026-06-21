import pandas as pd
import ast

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ==========================
# LOAD DATASETS
# ==========================

movies = pd.read_csv("tmdb_5000_movies.csv")
credits = pd.read_csv("tmdb_5000_credits.csv")

# Merge datasets
movies = movies.merge(credits, on="title")

# ==========================
# SELECT REQUIRED COLUMNS
# ==========================

movies = movies[
    [
        "movie_id",
        "title",
        "overview",
        "genres",
        "keywords",
        "cast",
        "crew"
    ]
]

# ==========================
# REMOVE MISSING VALUES
# ==========================

movies.dropna(inplace=True)

# ==========================
# HELPER FUNCTIONS
# ==========================

def convert(obj):
    L = []
    for i in ast.literal_eval(obj):
        L.append(i["name"])
    return L

def fetch_cast(obj):
    L = []
    counter = 0

    for i in ast.literal_eval(obj):
        if counter < 3:
            L.append(i["name"])
            counter += 1
        else:
            break

    return L

def fetch_director(obj):
    L = []

    for i in ast.literal_eval(obj):
        if i["job"] == "Director":
            L.append(i["name"])

    return L

# ==========================
# FEATURE ENGINEERING
# ==========================

movies["genres"] = movies["genres"].apply(convert)
movies["keywords"] = movies["keywords"].apply(convert)
movies["cast"] = movies["cast"].apply(fetch_cast)
movies["crew"] = movies["crew"].apply(fetch_director)

movies["overview"] = movies["overview"].apply(lambda x: x.split())

movies["genres"] = movies["genres"].apply(
    lambda x: [i.replace(" ", "") for i in x]
)

movies["keywords"] = movies["keywords"].apply(
    lambda x: [i.replace(" ", "") for i in x]
)

movies["cast"] = movies["cast"].apply(
    lambda x: [i.replace(" ", "") for i in x]
)

movies["crew"] = movies["crew"].apply(
    lambda x: [i.replace(" ", "") for i in x]
)

# ==========================
# CREATE TAGS
# ==========================

movies["tags"] = (
    movies["overview"]
    + movies["genres"]
    + movies["keywords"]
    + movies["cast"]
    + movies["crew"]
)

new_df = movies[["movie_id", "title", "tags"]].copy()

new_df["tags"] = new_df["tags"].apply(
    lambda x: " ".join(x)
)

new_df["tags"] = new_df["tags"].apply(
    lambda x: x.lower()
)

# ==========================
# TF-IDF VECTORIZATION
# ==========================

tfidf = TfidfVectorizer(
    max_features=5000,
    stop_words="english"
)

vectors = tfidf.fit_transform(new_df["tags"])

# ==========================
# COSINE SIMILARITY
# ==========================

similarity = cosine_similarity(vectors)

# ==========================
# RECOMMENDATION FUNCTION
# ==========================

def recommend(movie_name):

    movie_name = movie_name.lower()

    movie_list = new_df[
        new_df["title"].str.lower() == movie_name
    ]

    if movie_list.empty:
        print("Movie not found!")
        return

    idx = movie_list.index[0]

    distances = list(enumerate(similarity[idx]))

    distances = sorted(
        distances,
        key=lambda x: x[1],
        reverse=True
    )

    print("\nTop 5 Recommended Movies:\n")

    for i in distances[1:6]:
        print(new_df.iloc[i[0]].title)

# ==========================
# USER INPUT
# ==========================

movie = input("Enter movie name: ")
recommend(movie)