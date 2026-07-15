import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from langchain_core.embeddings import Embeddings
from langchain_huggingface import HuggingFaceEmbeddings

from rag.config import (
    EMBEDDING_BATCH_SIZE,
    EMBEDDING_CACHE_PATH,
    EMBEDDING_MODEL_NAME,
    HUGGINGFACE_LOCAL_FILES_ONLY,
    NORMALIZE_EMBEDDINGS
)

def hash_text(text):
    return hashlib.sha256((text or "").encode("utf8")).hexdigest()

class CacheHuggingFaceEmbeddings(Embeddings):
    def __init__(
        self,
        model_name = EMBEDDING_MODEL_NAME,
        cache_path = EMBEDDING_CACHE_PATH,
        batch_size = EMBEDDING_BATCH_SIZE, 
        normalize_embeddings = NORMALIZE_EMBEDDINGS):

        self.model_name = model_name
        self.cache_path = Path(cache_path)
        self.batch_size = batch_size
        self.normalize_embeddings = normalize_embeddings
        self._embedding_model = None
        self.cache_path.parent.mkdir(parents=True,exist_ok=True)

        self._init_cache()

    def _get_embedding_model(self):
        if self._embedding_model is None:
            self._embedding_model = HuggingFaceEmbeddings(
                model_name=self.model_name,
                model_kwargs={"local_files_only": HUGGINGFACE_LOCAL_FILES_ONLY},
                encode_kwargs={'normalize_embeddings': self.normalize_embeddings},
            )
        return self._embedding_model

    def _connect(self):
        return sqlite3.connect(self.cache_path)

    def _init_cache(self):
        with closing(self._connect()) as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS embeddings(
                model_name TEXT NOT NULL,
                text_hash TEXT NOT NULL,
                vector_json TEXT NOT NULL,
                PRIMARY KEY (model_name, text_hash)
                )
"""
            )    
            connection.commit()

    def _get_cached_vectors(self,texts):
        text_hashes = [hash_text(text) for text in texts]
        cached = {}

        with closing(self._connect()) as connection:
            for text_hash in text_hashes:
                row = connection.execute(
                    """
                SELECT vector_json
                FROM embeddings
                WHERE model_name = ? AND text_hash = ?

                """,
                (self.model_name,text_hash)
                ).fetchone()

                if row :
                    cached[text_hash] = json.loads(row[0])
        return cached

    def _save_vectors(self,texts,vectors):
        with closing(self._connect()) as connection:
            connection.executemany(
                """
                INSERT OR REPLACE INTO embeddings (
                model_name , 
                text_hash , 
                vector_json
                )

                VALUES (?,?,?)

                """,
                [
                    (
                        self.model_name,
                        hash_text(text),
                        json.dumps(vector),
                    )
                    for text,vector in zip(texts,vectors)
                ],
            )
            connection.commit()

    def embed_documents(self,texts):
        cached = self._get_cached_vectors(texts)

        vectors = [None] * len(texts)
        missing_texts = []
        missing_indices = []

        for index,text in enumerate(texts):
            text_hash = hash_text(text)

            if text_hash in cached:
                vectors[index] = cached[text_hash]
            else:
                missing_texts.append(text)
                missing_indices.append(index)

        for start in range(0,len(missing_texts),self.batch_size):
            batch_texts = missing_texts[start:start+self.batch_size]
            batch_indices = missing_indices[start:start+self.batch_size]

            batch_vectors = self._get_embedding_model().embed_documents(batch_texts)

            self._save_vectors(batch_texts,batch_vectors)

            for index , vector in zip(batch_indices,batch_vectors):
                vectors[index] = vector

        return vectors

    def embed_query(self,text):
        return self.embed_documents([text])[0]

    def __call__(self, text):
        return self.embed_query(text)
                                                    

