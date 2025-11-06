import os
import pickle
import faiss

EMBEDDING_PATH = "personal_loan_index.faiss"
CHUNKS_PATH = "personal_loan_chunks.pkl"

def load_saved_personal_loan_data():
    if not os.path.exists(EMBEDDING_PATH) or not os.path.exists(CHUNKS_PATH):
        print("Error: Personal loan data not found. Please run preprocessing.")
        return None, None

    index = faiss.read_index(EMBEDDING_PATH)
    with open(CHUNKS_PATH, "rb") as f:
        chunks = pickle.load(f)
    return index, chunks

def get_personal_loan_context():
    index, chunks = load_saved_personal_loan_data()
    if chunks:
        all_texts = [chunk.page_content for chunk in chunks]
        context = "\n\n".join(all_texts)
        if not context.strip():
            return "No specific personal loan info loaded. Please act professionally."
        return context
    return "No personal loan data loaded. Please check the saved files." 