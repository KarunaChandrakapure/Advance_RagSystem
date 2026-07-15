def metadata_matches(metadata,filters):
    if not filters:
        return True
    
    for key,expected_value in filters.items():
        actual_value = metadata.get(key)

        if expected_value is None:
            continue
        if isinstance(expected_value,(list,tuple,set)):
            if actual_value not in expected_value:
                return False
        else:
            if actual_value != expected_value:
                return False
    return True

def filter_documents(documents,filters=None):
    if not filters:
        return documents

    return [
        doc 
        for doc in documents
        if metadata_matches(doc.metadata,filters)
    ]            