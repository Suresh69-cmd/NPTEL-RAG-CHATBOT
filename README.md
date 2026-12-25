# NPTEL RAG CHATBOT

A lightweight Retrieval-Augmented Generation (RAG) chatbot that lets you ask questions about PDF study material. The application extracts text from local PDFs, creates semantic embeddings, retrieves the most relevant passages, and gives that context to an LLM as the reasoning and answer-generation layer.

The result is a small, transparent RAG pipeline that is easy to run locally and useful for study notes, lecture material, textbooks, and exam preparation.

## How It Works

![RAG pipeline](pipeline.png)

1. **Ingest** - PDF files are loaded from `pdf_folder/`.
2. **Extract** - Text and page metadata are extracted with PyMuPDF.
3. **Chunk** - Long pages are divided into overlapping text chunks.
4. **Embed** - Chunks are converted into semantic vectors with `BAAI/bge-small-en-v1.5`.
5. **Retrieve** - The user question is embedded and compared with the stored vectors using cosine similarity.
6. **Check answerability** - Gemini checks whether the retrieved passages actually contain enough information to answer the question.
7. **Generate** - Gemini either creates a grounded response from the study material or answers directly using general knowledge when the material is insufficient.

Similarity is used to select candidate passages, but it is not treated as proof that the answer exists in the documents. The vector store is kept in memory for the duration of the run.

## Features

- Reads multiple PDF files from a local directory
- Preserves source file and page metadata for retrieved passages
- Uses overlapping chunks to retain surrounding context
- Performs normalized vector search with NumPy
- Checks retrieved context for answerability before generating a grounded response
- Falls back to Gemini general knowledge when the answer is not in the study material
- Provides an interactive terminal chat loop

## Project Structure

```text
.
├── rag.py             # Application entry point
├── requirements.txt   # Python dependencies
├── pipeline.png       # RAG architecture diagram
├── pdf_folder/        # Place PDF files here
└── README.md          # Project documentation
```

## Prerequisites

- Python 3.9 or newer
- A Gemini API key
- One or more text-readable PDF files

## Installation

Clone the repository, create a virtual environment, and install the dependencies:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

macOS or Linux:

```bash
source .venv/bin/activate
pip install -r requirements.txt
```

## Configuration

Create a `.env` file in the project root and set `GEMINI_API_KEY`:

```dotenv
GEMINI_API_KEY=your_api_key_here
```

The application loads this file automatically. A `GEMINI_API_KEY` already set
in the environment takes precedence over the value in `.env`.

Windows PowerShell:

```powershell
$env:GEMINI_API_KEY="your_api_key_here"
```

macOS or Linux:

```bash
export GEMINI_API_KEY="your_api_key_here"
```

Do not commit API keys to GitHub. The local `.env` file is excluded from Git.

## Add Source Documents

Create the `pdf_folder/` directory in the project root if it does not already exist:

Windows PowerShell:

```powershell
New-Item -ItemType Directory -Path pdf_folder -Force
```

macOS or Linux:

```bash
mkdir -p pdf_folder
```

Copy the PDF files you want to search into this directory. For example:

```text
pdf_folder/
├── data-structures.pdf
├── machine-learning-notes.pdf
└── lecture-material.pdf
```

The application processes every `.pdf` file in `pdf_folder/` when it starts. It extracts text from each page, creates searchable embeddings, and uses the most relevant passages to answer your questions. Use PDFs with a selectable text layer for the best results; image-only scanned documents may require OCR before they can be searched effectively.

Personal study PDFs are excluded from Git tracking by `.gitignore`, so they will remain on your local machine when you push the project to GitHub.

## Usage

1. Confirm that your source PDFs are inside `pdf_folder/`.
2. Start the chatbot:

   ```bash
   python rag.py
   ```

3. Enter a question in the terminal:

   ```text
   You: What is the main idea of this chapter?
   ```

4. Type `q`, `quit`, or `exit` to stop the application.

The terminal displays the best similarity score and the selected response mode:

- `RAG CHECK` - Gemini is checking whether the retrieved passages contain the answer.
- `RAG` - The answer is generated using only the retrieved study material.
- `DIRECT LLM` - No sufficient answer was found in the material, so Gemini responds using general knowledge. When retrieved passages were rejected by the answerability check, the chatbot first displays a short study-material notice before the direct answer.

For example, an unrelated question may produce:

```text
Best similarity: 0.7632
Mode: RAG CHECK

Assistant: Based on the provided study material, there is no information available to answer this question.

Mode: DIRECT LLM

Assistant: [Gemini's general-knowledge response]
```

## Models

The application uses:

- **Generation model:** `gemini-3.6-flash`
- **Embedding model:** `BAAI/bge-small-en-v1.5`

## Limitations

- The vector store is rebuilt in memory every time the application starts.
- Scanned PDFs without an embedded text layer may not produce useful extracted text.
- The project is intended as a local learning and personal-use prototype, not a production document platform.
- Answer quality depends on PDF text quality, chunking, retrieval similarity, and the configured LLM.

## Troubleshooting

### No PDF files found

Confirm that at least one `.pdf` file is inside the directory named exactly:

```text
pdf_folder/
```

### Missing API key

Confirm that the project-root `.env` file contains a nonempty
`GEMINI_API_KEY=...` entry, or set `GEMINI_API_KEY` in the same terminal
session used to run `rag.py`.

### Invalid API key

If Gemini reports `API_KEY_INVALID`, replace the value in `.env` with an active
Gemini API key from Google AI Studio. Do not share the key or commit `.env`.

### Import errors

Activate the virtual environment and reinstall the dependencies:

```bash
pip install -r requirements.txt
```

## License

No license has been specified for this project yet.
