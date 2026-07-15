import json
from pathlib import Path

from langchain_core.documents import Document

from rag.config import PARENT_SECTIONS_PATH

def load_parent_sections(path=PARENT_SECTIONS_PATH):
    path = Path(path)
    if not path.exists():
        return {}
    
    with open(path,"r",encoding="utf8") as file:
        parents = json.load(file)
    return {
        parent["parent_id"]: parent
        for parent in parents
    }   

def expand_with_parent_context(docs,path=PARENT_SECTIONS_PATH):
    parents = load_parent_sections(path)
    expanded_docs = []

    seen_parent_ids = set()

    for doc in docs:
        parent_id = doc.metadata.get("parent_id")

        if not parent_id or parent_id in seen_parent_ids:
            expanded_docs.append(doc)
            continue
        parent = parents.get(parent_id)
        if not parent:
            expanded_docs.append(doc)
            continue

        metadata = dict(doc.metadata)
        metadata["context_type"] = "parent_section"

        expanded_docs.append(
            Document(
                page_content=parent.get("text",doc.page_content),
                metadata=metadata,
            )
        )
        seen_parent_ids.add(parent_id)
    return expanded_docs    
