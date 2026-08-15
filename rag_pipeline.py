"""
rag_pipeline.py

The core RAG logic:
  1. Retrieve: embed the user's query and pull the most relevant recipes
     from the Chroma vector store (optionally filtered by diet).
  2. Generate: pass ONLY those retrieved recipes to an LLM and ask it to
     recommend and explain, so the answer stays grounded in the dataset
     instead of the model inventing recipes.
"""

import chromadb
from sentence_transformers import SentenceTransformer

CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "recipes"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

_embedder = None
_collection = None


def _get_embedder():
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(EMBEDDING_MODEL)
    return _embedder


def _get_collection():
    global _collection
    if _collection is None:
        client = chromadb.PersistentClient(path=CHROMA_DIR)
        _collection = client.get_collection(COLLECTION_NAME)
    return _collection


def retrieve_recipes(user_ingredients: str, diet_filter: str | None = None, k: int = 3):
    """Return the top-k most relevant recipes for the given ingredients."""
    embedder = _get_embedder()
    collection = _get_collection()

    query_embedding = embedder.encode([user_ingredients]).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=k * 3 if diet_filter and diet_filter != "Any" else k,
    )

    retrieved = []
    for i in range(len(results["ids"][0])):
        meta = results["metadatas"][0][i]
        if diet_filter and diet_filter != "Any":
            if diet_filter.lower() not in meta["diet"].lower():
                continue
        retrieved.append(
            {
                "id": results["ids"][0][i],
                "title": meta["title"],
                "cuisine": meta["cuisine"],
                "diet": meta["diet"],
                "time_minutes": meta["time_minutes"],
                "ingredients": meta["ingredients"].split(","),
                "steps": meta["steps"].split(" | "),
                "distance": results["distances"][0][i],
            }
        )
        if len(retrieved) == k:
            break

    return retrieved


def build_prompt(user_ingredients: str, retrieved: list) -> str:
    """Build a grounded prompt using only the retrieved recipes as context."""
    context_blocks = []
    for r in retrieved:
        block = (
            f"Recipe: {r['title']}\n"
            f"Cuisine: {r['cuisine']}\n"
            f"Diet: {r['diet']}\n"
            f"Time: {r['time_minutes']} minutes\n"
            f"Ingredients: {', '.join(r['ingredients'])}\n"
            f"Steps: {' '.join(r['steps'])}"
        )
        context_blocks.append(block)

    context = "\n\n---\n\n".join(context_blocks)

    prompt = f"""You are a helpful cooking assistant. A user has these ingredients available:
"{user_ingredients}"

Below are recipes retrieved from the recipe database. Use ONLY these recipes to answer.
Do not invent a recipe that is not listed below.

{context}

Based only on the recipes above:
1. Recommend the single best matching recipe for the user's ingredients.
2. Explain briefly why it's the best match (which ingredients overlap, what's missing if anything).
3. List the ingredients and steps clearly.
4. If none of the recipes are a good match, say so honestly instead of forcing a recommendation.

Keep the response clear and easy to follow."""
    return prompt


def generate_recommendation(user_ingredients: str, retrieved: list, client) -> str:
    """
    Call the LLM (Groq client, OpenAI-compatible) with a prompt grounded in
    the retrieved recipes only.
    """
    if not retrieved:
        return "No matching recipes were found in the database for those ingredients."

    prompt = build_prompt(user_ingredients, retrieved)

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {"role": "system", "content": "You are a grounded recipe recommendation assistant. Only use the provided context."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.3,
        max_tokens=600,
    )
    return response.choices[0].message.content