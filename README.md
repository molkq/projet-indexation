# Smart Student Helper
Search course PDFs and images by asking a question in plain language.
Results are ranked using sentence embeddings (all-MiniLM-L6-v2)
and keyword matching on each file's description.

**Stack:** Python, Flask, Sentence Transformers, Scikit-learn

## Run locally
    pip install flask sentence-transformers scikit-learn numpy
    python app.py
