
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from rag.embeddings import CacheHuggingFaceEmbeddings
from pathlib import Path
from rag.artifact_integrity import assert_artifacts_verified, save_artifact_manifest
from rag.config import INDEX_METADATA_PATH, VERIFY_INDEX_ARTIFACTS
from rag.index_metadata import save_json

embedding_model = CacheHuggingFaceEmbeddings()


def faiss_index_exists(path):
    path = Path(path)
    return (
        (path/"index.faiss").exists()
        and (path/"index.pkl").exists()
    )


def load_vector_store(path):
    if VERIFY_INDEX_ARTIFACTS:
        assert_artifacts_verified()

    return FAISS.load_local(
        path,
        embedding_model,
        allow_dangerous_deserialization=True
    )


def save_vector_store_with_metadata(vector_store,path,metadata):
    vector_store.save_local(path)
    save_json(metadata,INDEX_METADATA_PATH)
    save_artifact_manifest(path)

def create_embeddings(chunks):
    texts=[chunk["text"] for chunk in chunks]
    vectors = embedding_model.embed_documents(texts)
    for chunk , vector in zip(chunks,vectors):
        chunk["embedding"]=vector
    return chunks    

def store_data_to_vectordb(chunks):
    documents = [
        Document(
            page_content=chunk['text'],
            metadata={
                "chunk_id": chunk.get("chunk_id"),
                "document_id": chunk.get("document_id"),
                "file_hash": chunk.get("file_hash"),
                "file_name": chunk.get("file_name"),
                "page": chunk.get("page"),
                "page_start": chunk.get("page_start"),
                "page_end": chunk.get("page_end"),
                "heading": chunk.get("heading"),
                "source": chunk.get("source"),
                "parent_id" : chunk.get("parent_id"),
                "chunk_type" : chunk.get("chunk_type"),
                "section_path":chunk.get("section_path"),
                "extraction_method": chunk.get("extraction_method"),
                "extraction_methods": chunk.get("extraction_methods"),
                "page_types": chunk.get("page_types"),
                "ocr_confidence": chunk.get("ocr_confidence"),
                "table_count": chunk.get("table_count"),
                "image_count": chunk.get("image_count"),
                "drawing_count": chunk.get("drawing_count"),
                "ocr_error_count": chunk.get("ocr_error_count"),
                "ocr_skipped_count": chunk.get("ocr_skipped_count"),
                "token_count": chunk.get("token_count"),
                "parent_token_count" : chunk.get("parent_token_count")
            }
        )
        for chunk in chunks
    ]
    vector_store = FAISS.from_documents(
        documents,
        embedding_model
    )    
    return vector_store
    
def save_vector_store(vector_store, path):
    vector_store.save_local(path)   
