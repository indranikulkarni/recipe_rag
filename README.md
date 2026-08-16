# RecipeRAG – AI-Powered Recipe Recommendation Assistant Using RAG

Give the app a list of ingredients you have at home, and it recommends a real recipe from a curated recipe database — grounding its answer in actual data instead of guessing.

## How it works

1. **Embed**: every recipe in `recipes.json` is converted into a TF-IDF vector (a numerical representation based on word importance) using scikit-learn. This is lightweight and needs no big model download.
2. **Store**: those vectors are saved to a local index file (`recipe_index.pkl`) using pickle.
3. **Retrieve**: when you type your ingredients, they're vectorized the same way, and the closest matching recipes are found using cosine similarity.
4. **Generate**: only those retrieved recipes are handed to an LLM (Llama 3.1 via Groq), which writes a clear recommendation and explanation — grounded strictly in the retrieved data, not invented.

This retrieve-then-generate pattern is what makes it "RAG" (Retrieval-Augmented Generation): the LLM never answers from its own general knowledge alone, only from what was retrieved.

> **Note on the embedding approach:** this version uses TF-IDF (via scikit-learn) instead of a neural embedding model (like sentence-transformers), specifically to avoid a large PyTorch download. TF-IDF is a classic, well-understood retrieval technique and is genuinely appropriate for a small, keyword-rich dataset like recipes. If asked in your viva why you chose it, this is an honest and defensible answer: it keeps the project fast to set up and easy to explain, while still demonstrating the full retrieve-then-generate RAG pattern.

## Project files

| File | Purpose |
|---|---|
| `recipes.json` | The recipe knowledge base (20 recipes, easy to extend) |
| `build_index.py` | One-time script: embeds recipes and builds the vector store |
| `rag_pipeline.py` | Core RAG logic: retrieval + grounded prompt + generation |
| `app.py` | Streamlit UI |
| `requirements.txt` | Python dependencies |

## Setup

1. **Get a free Groq API key** at [console.groq.com](https://console.groq.com) (free tier, fast inference, no credit card needed).

2. **Install dependencies:**
   ```
   pip install -r requirements.txt
   ```
   This is lightweight (streamlit, scikit-learn, groq, numpy) — no PyTorch, so it installs quickly even on a slow connection.

3. **Build the index** (run once, or again if you edit `recipes.json`):
   ```
   python build_index.py
   ```
   This runs instantly — no model download needed.

4. **Run the app:**
   ```
   streamlit run app.py
   ```

5. Paste your Groq API key into the sidebar, type your ingredients, and click "Find a recipe."

## Deploying to Streamlit Community Cloud

1. Push this folder to a GitHub repo.
2. On [share.streamlit.io](https://share.streamlit.io), create a new app pointing to `app.py`.
3. Add `GROQ_API_KEY` as a secret in the app settings (Settings → Secrets) instead of typing it in the sidebar each time — you can then read it with `os.environ.get("GROQ_API_KEY")` as already set up in `app.py`.
4. Note: you'll need to run `build_index.py` and commit the resulting `chroma_db/` folder to your repo (or run indexing as a startup step), since Streamlit Cloud starts from a fresh copy of your repo each deploy.

## How to explain this in your demo / viva

Judges will likely ask about architecture, technical depth, and Q&A handling. Talking points in plain language:

- **What is RAG?** Instead of relying purely on an LLM's training data (which can be outdated or made up), you retrieve real, relevant documents first, then let the LLM generate an answer using only that retrieved content. It reduces hallucination and keeps answers grounded in your own data.
- **Why embeddings?** Embeddings turn text into vectors so we can measure "how similar" two pieces of text are mathematically (cosine distance), which is how retrieval finds the closest matching recipes even if the user's wording doesn't exactly match the recipe text.
- **Why ChromaDB?** It's a lightweight, open-source vector database that's easy to run locally without needing a paid service — good for a student project.
- **Why Groq/Llama instead of GPT?** Groq offers a genuinely free, fast tier, useful for demos without worrying about API costs during a live presentation.
- **Grounding, not memorization:** highlight that the LLM is explicitly instructed to only use the retrieved recipes and to say "no good match" honestly if nothing fits — this shows you understand grounding, not just prompting.

### Suggested live demo flow (fits the 15 min + 5 min Q&A format)
1. Ingredients that clearly match one recipe (e.g. "paneer, tomato, onion") — show a confident recommendation.
2. Ingredients with a dietary filter applied (e.g. vegan + "chickpeas, cucumber") — show filtering working.
3. Odd/limited ingredients (e.g. "just eggs and bread") — show the system either finding the closest match or honestly saying nothing fits well, to demonstrate it isn't hallucinating.

## Extending it further (optional, if you have time)
- Swap the 20-recipe JSON for a larger public dataset (Kaggle's Food.com or RecipeNLG).
- Add substitution suggestions when 1-2 ingredients are missing.
- Add a "why this recipe" similarity score shown to the user for transparency.