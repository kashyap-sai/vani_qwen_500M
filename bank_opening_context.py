import os
import pickle
import faiss

EMBEDDING_PATH = "Opening_New_Account_.faiss"
CHUNKS_PATH = "Opening_New_Account_.pkl"

def load_saved_bank_opening_data():
    if not os.path.exists(EMBEDDING_PATH) or not os.path.exists(CHUNKS_PATH):
        print("Error: Bank opening data not found. Please run preprocessing.")
        return None, None

    index = faiss.read_index(EMBEDDING_PATH)
    with open(CHUNKS_PATH, "rb") as f:
        chunks = pickle.load(f)
    return index, chunks

def get_bank_opening_context():
    index, chunks = load_saved_bank_opening_data()
    if chunks:
        all_texts = [chunk.page_content for chunk in chunks]
        context = "\n\n".join(all_texts)
        if not context.strip():
            return "No specific bank account opening info loaded. Please act professionally."
        return context
    return "No bank opening data loaded. Please check the saved files."

