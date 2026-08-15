"""
build_index.py

Reads recipes.json, converts each recipe into a text chunk, embeds it using
a sentence-transformer model, and stores the embeddings in a local ChromaDB
vector database.

Run this ONCE (or whenever recipes.json changes) before starting the app:
    python build_index.py
"""

import json
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

RECIPES_PATH = Path("recipes.json")
CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "recipes"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # small, fast, free, runs locally


def recipe_to_text(recipe: dict) -> str:
    """Turn a structured recipe into a single text block for embedding."""
    ingredients = ", ".join(recipe["ingredients"])
    steps = " ".join(recipe["steps"])
    diet = ", ".join(recipe["diet"])
    return (
        f"Recipe: {recipe['title']}. "
        f"Cuisine: {recipe['cuisine']}. "
        f"Diet: {diet}. "
        f"Ingredients: {ingredients}. "
        f"Steps: {steps}"
    )


def main():
    print("Loading recipes...")
    recipes = json.loads(RECIPES_PATH.read_text())
    print(f"Loaded {len(recipes)} recipes.")

    print(f"Loading embedding model ({EMBEDDING_MODEL})...")
    model = SentenceTransformer(EMBEDDING_MODEL)

    print("Setting up Chroma vector store...")
    client = chromadb.PersistentClient(path=CHROMA_DIR)

    # Fresh start each time this script runs, so re-running is safe.
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    collection = client.create_collection(COLLECTION_NAME)

    texts = [recipe_to_text(r) for r in recipes]
    ids = [r["id"] for r in recipes]
    metadatas = [
        {
            "title": r["title"],
            "cuisine": r["cuisine"],
            "diet": ",".join(r["diet"]),
            "time_minutes": r["time_minutes"],
            "ingredients": ",".join(r["ingredients"]),
            "steps": " | ".join(r["steps"]),
        }
        for r in recipes
    ]

    print("Generating embeddings...")
    embeddings = model.encode(texts, show_progress_bar=True).tolist()

    print("Writing to vector store...")
    collection.add(
        ids=ids,
        embeddings=embeddings,
        documents=texts,
        metadatas=metadatas,
    )

    print(f"Done. Indexed {len(recipes)} recipes into '{CHROMA_DIR}/'.")


if __name__ == "__main__":
    main()
