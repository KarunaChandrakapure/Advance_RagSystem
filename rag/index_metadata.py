import json
from pathlib import Path
from datetime import datetime , timezone

from rag.config import EMBEDDING_MODEL_NAME, INDEX_VERSION , PIPELINE_VERSION

def utc_now_iso():
    return datetime.now(timezone.utc).isoformat()

def load_json(path):
    path = Path(path)
    if not path.exists():
        return None
    with open(path,"r",encoding="utf8") as file:
        return json.load(file)

def save_json(data,path):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)

    with open(path,"w",encoding="utf8") as file:
        json.dump(data,file,indent=2,ensure_ascii=False)   

def build_source_manifest(pdf_paths,hash_function):
    sources = []

    for pdf_path in pdf_paths:
        pdf_path = Path(pdf_path)
        file_hash = hash_function(pdf_path)


        sources.append(
            {
                "source" : str(pdf_path),
                "file_name" : pdf_path.name,
                "file_hash" : file_hash,
                "file_size": pdf_path.stat().st_size,
                "modified_time" : pdf_path.stat().st_mtime,
            }
        )    
    return sorted(sources,key=lambda item: item["source"])        

def build_index_metadata(
        sources,
        chunk_count,
        vector_count,
):
    return {
        "index_version": INDEX_VERSION,
        "pipeline_version" : PIPELINE_VERSION,
        "embedding_model":EMBEDDING_MODEL_NAME,
        "created_at":utc_now_iso(),
        "chunk_count":chunk_count,
        "vector_count":vector_count,
        "sources": sources
    }
def sources_are_same(old_metadata,new_sources):
    if not old_metadata:
        return False
    return old_metadata.get("sources") == new_sources

def index_config_is_same(old_metadata):
    if not old_metadata:
        return False
    return (
        old_metadata.get("index_version") == INDEX_VERSION
        and old_metadata.get("pipeline_version") == PIPELINE_VERSION
        and old_metadata.get("embedding_model") == EMBEDDING_MODEL_NAME
    )
def index_is_current(old_metadata,new_sources):
    return (
        sources_are_same(old_metadata,new_sources)
        and index_config_is_same(old_metadata)
    )
