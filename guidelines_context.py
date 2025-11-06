# import os
# import faiss
# import numpy as np
# from langchain.text_splitter import RecursiveCharacterTextSplitter
# from langchain_community.document_loaders import PyPDFLoader
# import google.generativeai as genai

# genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

# # def load_and_chunk_pdf(pdf_path):
# #   """Load PDF and split into text chunks."""
# #   try:
# #       loader = PyPDFLoader(pdf_path)
# #       documents = loader.load()
# #       text_splitter = RecursiveCharacterTextSplitter(
# #           chunk_size=1000, chunk_overlap=200
# #       )
# #       return text_splitter.split_documents(documents)
# #   except Exception as e:
# #       print(f"Error loading PDF: {e}")
# #       return []

# # def get_embeddings(texts):
# #   """Generate embeddings for text chunks."""
# #   embeddings = []
# #   for doc in texts:
# #       try:
# #           response = genai.embed_content(
# #               model="models/embedding-001",
# #               content=doc.page_content,
# #               task_type="retrieval_document",
# #           )
# #           if response and "embedding" in response:
# #               embeddings.append(response["embedding"])
# #       except Exception as e:
# #           print(f"Error generating embedding for text chunk: {e}")
# #           continue
# #   return embeddings

# def initialize_faiss(pdf_file_path):
#   """Initialize FAISS index with document embeddings."""
#   text_chunks = load_and_chunk_pdf(pdf_file_path)

#   if not text_chunks:
#       print("Warning: No text chunks found. Check the PDF file.")
#       return None, None

#   embeddings = get_embeddings(text_chunks)
#   if not embeddings:
#       print("Error: No embeddings generated. Check the document content.")
#       return None, None

#   embeddings_np = np.array(embeddings, dtype=np.float32)
#   faiss_index = faiss.IndexFlatL2(embeddings_np.shape[1])
#   faiss_index.add(embeddings_np)
#   print(f"FAISS index initialized successfully for {pdf_file_path}!")
#   return faiss_index, text_chunks

# GUIDELINES_PDF_PATH = "guidelines.pdf"
# def get_guidelines_context():
#     guidelines_index, guidelines_chunks = initialize_faiss(GUIDELINES_PDF_PATH)

#     if guidelines_chunks:
#         all_guideline_texts = [chunk.page_content for chunk in guidelines_chunks]
#         guidelines_context = "\n\n".join(all_guideline_texts)

#         if not guidelines_context.strip():
#             print("Warning: Guidelines context is empty after joining chunks. PDF might contain no text or only whitespace.")
#             return "No specific guidelines were loaded. Please act professionally."

#         return guidelines_context
#     else:
#         print(f"Warning: guidelines_chunks is empty or guidelines_index failed to initialize. Ensure '{GUIDELINES_PDF_PATH}' exists and is readable.")
#         return "No guidelines loaded. Please check the PDF file and path. Adhere to general customer service best practices."
    




import os
import pickle
import faiss

    
EMBEDDING_PATH = "guidelines_index.faiss"
CHUNKS_PATH = "guidelines_chunks.pkl"

def load_saved_guidelines():
    if not os.path.exists(EMBEDDING_PATH) or not os.path.exists(CHUNKS_PATH):
        print("Error: Saved guidelines data not found. Please run preprocessing.")
        return None, None

    index = faiss.read_index(EMBEDDING_PATH)
    with open(CHUNKS_PATH, "rb") as f:
        chunks = pickle.load(f)
    return index, chunks

def get_guidelines_context():
    index, chunks = load_saved_guidelines()
    if chunks:
        all_texts = [chunk.page_content for chunk in chunks]
        context = "\n\n".join(all_texts)
        if not context.strip():
            return "No specific guidelines were loaded. Please act professionally."
        return context
    return "No guidelines loaded. Please check the saved files."