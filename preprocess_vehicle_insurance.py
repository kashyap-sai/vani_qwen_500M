import os
import pickle
import faiss
import numpy as np
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()

genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

GUIDELINES_PDF_PATH = "guide_docs/Selling_Vehicle_Insurance_.pdf"
EMBEDDING_PATH = "vehicle_insurance_index.faiss"
CHUNKS_PATH = "vehicle_insurance_chunks.pkl"

def load_and_chunk_pdf(pdf_path):
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    return splitter.split_documents(documents)

def get_embeddings(texts):
    embeddings = []
    for doc in texts:
        try:
            response = genai.embed_content(
                model="models/embedding-001",
                content=doc.page_content,
                task_type="retrieval_document",
            )
            if response and "embedding" in response:
                embeddings.append(response["embedding"])
        except Exception as e:
            print(f"Embedding error: {e}")
            continue
    return embeddings

def save_index_and_chunks():
    chunks = load_and_chunk_pdf(GUIDELINES_PDF_PATH)
    embeddings = get_embeddings(chunks)

    if not embeddings:
        print("No embeddings generated. Aborting.")
        return

    # Save FAISS index
    embeddings_np = np.array(embeddings, dtype=np.float32)
    index = faiss.IndexFlatL2(embeddings_np.shape[1])
    index.add(embeddings_np)
    faiss.write_index(index, EMBEDDING_PATH)

    # Save chunks
    with open(CHUNKS_PATH, "wb") as f:
        pickle.dump(chunks, f)

    print("✅ Vehicle Insurance SOP preprocessed and saved successfully.")

if __name__ == "__main__":
    save_index_and_chunks() 