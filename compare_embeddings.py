from rag.config import EMBEDDING_MODEL_CANDIDATES
from rag.embeddings import CacheHuggingFaceEmbeddings

TEST_QUERIES = [
    "What optimizer is used?",
    "Explain attention mechanism.",
    "What is positional encoding?",
]


TEST_TEXTS = [
    "The model uses the Adam optimizer with beta values.",
    "Attention maps queries and keys to weighted values.",
    "Positional encoding injects sequence order into embeddings.",
]

def cosine_similarity(vector_a, vector_b):
    return sum(a*b for a, b in zip(vector_a,vector_b))

for model_label, model_name in EMBEDDING_MODEL_CANDIDATES.items():
    print(f"\nModel:{model_label} ->{model_name}")

    embedding_model = CacheHuggingFaceEmbeddings(model_name=model_name)

    text_vectors = embedding_model.embed_documents(TEST_TEXTS)

    for query in TEST_QUERIES:
        query_vector = embedding_model.embed_query(query)

        scores = [
            cosine_similarity(query_vector,text_vector)
            for text_vector in text_vectors
        ]

        best_index = max(range(len(scores)),key=lambda index :scores[index])
        print(f"Query:{query}")
        print(f"Best:{TEST_TEXTS[best_index]}")
        print(f"Score:{scores[best_index]:.4f}")
