from flask import Flask, render_template, request, jsonify, send_file
import json
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import os

app = Flask(__name__)

# Charger modèle IA
model = SentenceTransformer('all-MiniLM-L6-v2')

# Charger dataset
with open("data/files.json", "r", encoding="utf-8") as f:
    files = json.load(f)

# Calcul embeddings
descriptions = [f["description"] for f in files]
embeddings = model.encode(descriptions)

# --- FONCTIONS ---

def keyword_score(query, text):
    query_words = query.lower().split()
    text = text.lower()
    score = sum(1 for word in query_words if word in text)
    return score / len(query_words) if query_words else 0


def search(query, top_k=5, file_type=None):
    query_embedding = model.encode([query])
    results = []
    for i, file in enumerate(files):
        # Filtre type
        if file_type and file["type"] != file_type:
            continue
        # Score IA
        ai_score = cosine_similarity([query_embedding[0]], [embeddings[i]])[0][0]
        # Score classique
        kw_score = keyword_score(query, file["description"])
        # Fusion
        final_score = (0.7 * ai_score) + (0.3 * kw_score)
        results.append({
            "title": file["title"],
            "type": file["type"],
            "path": file["path"],
            "ai_score": round(float(ai_score), 3),
            "kw_score": round(float(kw_score), 3),
            "final_score": round(float(final_score), 3)
        })

    results = sorted(results, key=lambda x: x["final_score"], reverse=True)
    return results[:top_k]


# --- ROUTES ---

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/search", methods=["POST"])
def search_route():
    query = request.form.get("query")
    file_type = request.form.get("type")

    results = search(query, file_type=file_type if file_type else None)

    return jsonify(results)


@app.route("/api/search", methods=["POST"])
def api_search():
    data = request.json
    query = data.get("query")
    top_k = data.get("top_k", 5)

    results = search(query, top_k=top_k)

    return jsonify(results)


@app.route("/file")
def serve_file():
    path = request.args.get("path")
    return send_file(path)


if __name__ == "__main__":
    app.run(debug=True)