import os
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

import numpy as np
import pymupdf
from fastembed import TextEmbedding
from google import genai
from google.genai.errors import ClientError
from dotenv import load_dotenv


MODEL_NAME = "gemini-3.6-flash"
RELEVANCE_THRESHOLD = 0.50
FALLBACK_ANSWER = (
    "Based on the provided study material, there is no information available "
    "to answer this question."
)
PDF_FOLDER = Path(__file__).resolve().parent / "pdf_folder"


def extract_text_from_pdf(pdf_path):
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")
    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError(f"Please select a PDF file: {pdf_path}")

    pages = []
    document = pymupdf.open(pdf_path)
    try:
        for page_number, page in enumerate(document, start=1):
            text = (page.get_text("text", sort=True) or "").strip()
            if text:
                pages.append({"page": page_number, "text": text})
    finally:
        document.close()
    return pages


def chunk_text(text, chunk_size=800, overlap=150):
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk = " ".join(words[start:end])
        if chunk:
            chunks.append(chunk)
        if end == len(words):
            break
        start += chunk_size - overlap
    return chunks


def build_vector_store(pdf_paths, embedding_model):
    documents = []
    for pdf_path in pdf_paths:
        for page in extract_text_from_pdf(pdf_path):
            documents.append({
                "source": str(pdf_path),
                "page": page["page"],
                "text": page["text"],
            })

    chunks = []
    chunk_id = 0
    for document in documents:
        for chunk_index, text in enumerate(chunk_text(document["text"])):
            chunks.append({
                "id": chunk_id,
                "source": document["source"],
                "page": document["page"],
                "chunk_index": chunk_index,
                "text": text,
            })
            chunk_id += 1

    if not chunks:
        raise ValueError("No text could be extracted from the PDF")

    passage_embeddings = embedding_model.embed(
        ["passage: " + chunk["text"] for chunk in chunks]
    )

    vector_store = {}
    for chunk, embedding in zip(chunks, passage_embeddings):
        vector = np.asarray(embedding, dtype=np.float32).reshape(-1)
        norm = np.linalg.norm(vector)
        if norm > 0:
            vector_store[chunk["id"]] = {
                "id": chunk["id"],
                "text": chunk["text"],
                "embedding": vector / norm,
                "source": chunk["source"],
                "page": chunk["page"],
            }

    return vector_store


def retrieve_documents(question, vector_store, embedding_model, top_k=5, threshold=0.35):
    query_embedding = np.asarray(
        list(embedding_model.query_embed("query: " + question))[0],
        dtype=np.float32,
    ).reshape(-1)
    query_norm = np.linalg.norm(query_embedding)
    if query_norm == 0:
        return []
    query_embedding /= query_norm

    ids = sorted(vector_store)
    embedding_matrix = np.vstack([vector_store[item_id]["embedding"] for item_id in ids])
    similarities = embedding_matrix @ query_embedding
    top_indices = np.argsort(similarities)[::-1][:top_k]

    return [
        {
            "id": ids[index],
            "score": float(similarities[index]),
            "text": vector_store[ids[index]]["text"],
            "source": vector_store[ids[index]]["source"],
            "page": vector_store[ids[index]]["page"],
        }
        for index in top_indices
        if similarities[index] >= threshold
    ]


def create_context(results):
    return "\n\n".join(
        f"--- SOURCE {index} ---\n"
        f"File: {result['source']}\n"
        f"Page: {result['page']}\n"
        f"Similarity: {result['score']:.4f}\n\n"
        f"{result['text']}"
        for index, result in enumerate(results, start=1)
    )


def _generate_content(client, prompt):
    try:
        return client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt,
            config={"temperature": 0},
        )
    except ClientError as error:
        if "API_KEY_INVALID" in str(error):
            raise SystemExit(
                "Gemini rejected GEMINI_API_KEY (API_KEY_INVALID). Replace the "
                "key in the project-root .env file with an active Gemini API key."
            ) from None
        raise


def is_answerable_from_context(question, results, client):
    prompt = f"""Determine whether the study material contains enough information to answer the question.

Reply with exactly YES or NO.
Reply YES only when the answer can be supported directly by the study material.
Reply NO when the material is only loosely related, does not contain the answer,
or the question asks about information outside the material.

Study Material:
{create_context(results)}

Question:
{question}"""

    response = _generate_content(client, prompt)
    return response.text.strip().upper().startswith("YES")


def generate_rag_answer(question, results, client):
    prompt = f"""Answer the question using only the provided study material.

Do not use outside knowledge.
If the answer is supported by the material, answer clearly and concisely.

Study Material:
{create_context(results)}

Question:
{question}"""

    response = _generate_content(client, prompt)
    return response.text


def generate_direct_answer(question, client):
    prompt = f"""Answer the following question using your general knowledge.

Question:
{question}"""

    response = _generate_content(client, prompt)
    return response.text


def main():
    load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env")
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("Set GEMINI_API_KEY before running this script")

    pdf_paths = sorted(PDF_FOLDER.glob("*.pdf"))
    if not pdf_paths:
        raise FileNotFoundError(f"No PDF files found in: {PDF_FOLDER}")

    with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
        embedding_model = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")
        vector_store = build_vector_store(pdf_paths, embedding_model)

    client = genai.Client(api_key=api_key)
    print("RAG chatbot ready. Type 'q' to exit.")
    while True:
        question = input("\nYou: ").strip()
        if question.lower() in {"q", "quit", "exit"}:
            print("Goodbye!")
            break
        if not question:
            continue

        results = retrieve_documents(
            question,
            vector_store,
            embedding_model,
            top_k=5,
            threshold=0.35,
        )

        best_score = results[0]["score"] if results else 0.0
        print(f"Best similarity: {best_score:.4f}")

        has_relevant_context = results and best_score >= RELEVANCE_THRESHOLD
        if has_relevant_context:
            print("Mode: RAG CHECK")
            if is_answerable_from_context(question, results, client):
                print("Mode: RAG")
                answer = generate_rag_answer(question, results, client)
                print(f"\nAssistant: {answer}")
                continue

            print(f"\nAssistant: {FALLBACK_ANSWER}")

        print("\nMode: DIRECT LLM")
        answer = generate_direct_answer(question, client)
        print(f"\nAssistant: {answer}")


if __name__ == "__main__":
    main()
