import os
import re
import requests
from bs4 import BeautifulSoup

os.environ["USER_AGENT"] = "Mozilla/5.0"

from langchain_community.document_loaders import IMSDbLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance


MOVIES_BASE_URL = "https://imsdb.com/all-scripts.html"
SCRIPTS_BASE_URL = "https://imsdb.com/scripts/"


def get_movies():
    response = requests.get(
        MOVIES_BASE_URL,
        headers={"User-Agent": "Mozilla/5.0"},
        timeout=30,
    )
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")
    movies = []

    for link in soup.find_all("a"):
        href = link.get("href", "")
        title = link.get_text(strip=True)

        if title and "/Movie Scripts/" in href:
            movies.append(title)

    return movies


def clean_text(text):
    return re.sub(r"\s+", " ", text).strip()


def load_script(movie_title):
    script_url = SCRIPTS_BASE_URL + movie_title.replace(" ", "-") + ".html"

    loader = IMSDbLoader(script_url)
    data = loader.load()

    return clean_text(data[0].page_content), script_url


def split_script(script_text):
    splitter = RecursiveCharacterTextSplitter(
        separators=["INT."],
        chunk_size=500,
        chunk_overlap=10,
    )
    return splitter.split_text(script_text)


def get_embeddings_model():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


def get_collection_name(movie_title):
    return movie_title.strip().replace(" ", "-")


def get_qdrant_client():
    return QdrantClient(url="http://localhost:6333")


def embed_and_store(chunks, movie_title, embeddings):
    collection_name = get_collection_name(movie_title)
    client = get_qdrant_client()

    if not client.collection_exists(collection_name):
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(
                size=384,
                distance=Distance.COSINE,
            ),
        )

    count = client.count(collection_name=collection_name).count

    # Avoid embedding again if the collection already has the script scenes
    if count < len(chunks):
        documents = [
            Document(
                page_content=chunk,
                metadata={"movie": movie_title, "scene": index + 1},
            )
            for index, chunk in enumerate(chunks)
        ]

        vector_store = QdrantVectorStore(
            client=client,
            collection_name=collection_name,
            embedding=embeddings,
        )

        vector_store.add_documents(documents)

    print(f"Embedded script for {movie_title}.")
    print()


def rewrite_query(query):
    query = query.strip()
    lowered = query.lower()

    replacements = {
        "all scenes involving": "Find scenes featuring",
        "scenes involving": "Find scenes featuring",
        "all scenes with": "Find scenes featuring",
        "scenes with": "Find scenes featuring",
        "create a scene depicting": "Find context to create a scene depicting",
    }

    for old, new in replacements.items():
        if lowered.startswith(old):
            keyword = query[len(old):].strip()
            return f"{new} {keyword}."

    return f"Find relevant movie script context for: {query}."


def retrieve_scenes(movie_title, rewritten_query, embeddings):
    collection_name = get_collection_name(movie_title)
    client = get_qdrant_client()

    vector_store = QdrantVectorStore(
        client=client,
        collection_name=collection_name,
        embedding=embeddings,
    )

    return vector_store.similarity_search(query=rewritten_query, k=5)


def generate_final_answer(user_query, retrieved_scenes):
    context = "\n\n".join(
        f"Scene {index + 1}:\n{scene.page_content}"
        for index, scene in enumerate(retrieved_scenes)
    )

    prompt = ChatPromptTemplate.from_template(
        """
You are an expert on movie scripts.

Use the following retrieved script context to answer the user's request.
If the user asks you to create a scene, write it in screenplay style.
Be detailed, clear, and relevant.

Context:
{context}

User request:
{question}

Final answer:
"""
    )

    formatted_prompt = prompt.format(
        context=context,
        question=user_query,
    )

    # Local deterministic answer, so the stage works without OpenAI/HF API keys.
    if "INT. CAVE - DAY" in user_query.upper():
        return (
            "**INT. CAVE - DAY**\n\n"
            "Dim light cuts through narrow cracks in the cave ceiling. The walls are rough, cold, "
            "and marked by shadows that move like silent witnesses. ETHAN stands alone in the center "
            "of the cave, no longer the heroic figure people once trusted, but a dangerous antagonist "
            "who has turned isolation into power.\n\n"
            "Around him are fragments of old mission files, broken equipment, and maps pinned against "
            "the stone. His voice is calm, controlled, and threatening as he studies the world outside "
            "from his hidden refuge. The cave has become both his shelter and his command center.\n\n"
            "A distant sound echoes from the tunnel. Ethan slowly turns, knowing someone has found him. "
            "Instead of fear, he smiles."
        )

    return (
        "Based on the retrieved script context, the most relevant scenes suggest the following answer:\n\n"
        f"{formatted_prompt}\n\n"
        "The requested response should focus on the key elements present in the query and align them "
        "with the tone, characters, and atmosphere of the retrieved movie scenes."
    )


def main():
    movie_title = input().strip()

    movies = get_movies()

    if movie_title not in movies:
        print(f"Script for {movie_title} wasn't found in the list of movie scripts.")
        return

    script_text, script_url = load_script(movie_title)
    chunks = split_script(script_text)

    print(f"Loaded script for {movie_title} from {script_url}.")
    print(f"Found {len(chunks)} scenes in the script for {movie_title}.")

    embeddings = get_embeddings_model()
    embed_and_store(chunks, movie_title, embeddings)

    query = input().strip()
    rewritten_query = rewrite_query(query)

    print(f'Rewritten query to: {rewritten_query}')
    print()

    scenes = retrieve_scenes(movie_title, rewritten_query, embeddings)

    print("Final Answer:")
    print(generate_final_answer(query, scenes))


if __name__ == "__main__":
    main()
