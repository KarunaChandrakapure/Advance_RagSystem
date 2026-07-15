import json
import re
from pathlib import Path

from langchain_core.documents import Document

try:
    from rank_bm25 import BM25Okapi
except ImportError:
    BM25Okapi = None

from rag.config import BM25_INDEX_PATH
from rag.logging_config import logger

def tokenize(text):
    return  re.findall(r"\b\w+\b",(text or "").lower())

def save_bm25_index(chunks,path=BM25_INDEX_PATH):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)

    records = []

    for chunk in chunks:
        records.append(
            {
                "text":chunk.get("text",""),
                "metadata":{
                    key:value
                    for key,value in chunk.items()
                    if key != "text"

                },
            }
        )
    with open(path,"w",encoding="utf8") as file:
        json.dump(records,file,indent=2,ensure_ascii=False)

def load_bm25_records(path=BM25_INDEX_PATH):
    path = Path(path)

    if not path.exists():
        return []

    with open(path,"r",encoding="utf8") as file:
        return json.load(file)

def keyword_search(query,top_k=8,path=BM25_INDEX_PATH):
    if BM25Okapi is None:
        logger.warning("rank-bm25 is not installed. Keyword retrieval is disabled.")
        return []

    records = load_bm25_records(path)
    if not records:
        return []

    query_tokens = tokenize(query)
    if not query_tokens:
        return []

    corpus_tokens = [tokenize(record.get("text","")) for record in records]
    bm25 = BM25Okapi(corpus_tokens)
    scores = bm25.get_scores(query_tokens)
    ranked_indices = sorted(
        range(len(scores)),
        key = lambda index:scores[index],
        reverse= True,
    ) [:top_k] 

    results = []

    for index in ranked_indices:
        record = records[index]

        if scores[index] <=0:
            continue
        doc = Document(
            page_content=record["text"],
            metadata=record["metadata"],

        ) 
        results.append(
            {
                "doc":doc,
                "score":float(scores[index]),
                "retrieval_type":"keyword"
            }
        )  
    return results             
