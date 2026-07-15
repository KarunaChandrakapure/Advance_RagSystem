from rag.query_service import answer_query

query = "What is the selection process ?"
response = answer_query(query)
print(response["answer"])
