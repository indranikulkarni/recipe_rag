"""
app.py

Streamlit UI for RecipeRAG.
Run with:  streamlit run app.py

Requires a free Groq API key set as an environment variable GROQ_API_KEY,
or entered in the sidebar at runtime.
"""

import os

import streamlit as st
from groq import Groq

from rag_pipeline import retrieve_recipes, generate_recommendation

st.set_page_config(page_title="RecipeRAG", page_icon="🍳", layout="centered")

st.title("🍳 RecipeRAG")
st.caption("AI-powered recipe recommendations, grounded in a real recipe database using RAG.")

with st.sidebar:
    st.header("Settings")
    api_key_input = st.text_input(
        "Groq API Key",
        type="password",
        value=os.environ.get("GROQ_API_KEY", ""),
        help="Get a free key at console.groq.com",
    )
    diet_filter = st.selectbox(
        "Dietary preference",
        ["Any", "vegetarian", "vegan", "non-vegetarian", "gluten-free"],
    )
    top_k = st.slider("Number of recipes to retrieve", 1, 5, 3)

    st.divider()
    st.markdown(
        "**How this works**\n\n"
        "1. Your ingredients are converted into an embedding.\n"
        "2. The closest matching recipes are retrieved from a vector database.\n"
        "3. Only those retrieved recipes are sent to the LLM to generate a grounded recommendation."
    )

user_input = st.text_area(
    "What ingredients do you have?",
    placeholder="e.g. paneer, tomato, onion, garam masala",
    height=80,
)

if st.button("Find a recipe", type="primary"):
    if not api_key_input:
        st.error("Please enter your Groq API key in the sidebar.")
    elif not user_input.strip():
        st.warning("Please enter at least one ingredient.")
    else:
        with st.spinner("Retrieving matching recipes..."):
            retrieved = retrieve_recipes(user_input, diet_filter=diet_filter, k=top_k)

        if not retrieved:
            st.warning("No matching recipes found in the database for that combination. Try different ingredients or a different diet filter.")
        else:
            with st.expander("Retrieved recipes (the RAG grounding context)", expanded=False):
                for r in retrieved:
                    st.markdown(f"**{r['title']}** — {r['cuisine']} · {r['diet']} · {r['time_minutes']} min")
                    st.write(", ".join(r["ingredients"]))

            with st.spinner("Generating recommendation..."):
                try:
                    client = Groq(api_key=api_key_input)
                    answer = generate_recommendation(user_input, retrieved, client)
                    st.subheader("Recommendation")
                    st.markdown(answer)
                except Exception as e:
                    st.error(f"Something went wrong calling the LLM: {e}")

st.divider()
st.caption("RecipeRAG — built with sentence-transformers, ChromaDB, and Groq (Llama 3.1). Project for upGrad Project Presentation Showcase 2026.")
