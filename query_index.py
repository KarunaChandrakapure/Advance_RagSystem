import sys

from rag.query_service import answer_query


def configure_terminal_encoding():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def print_rag_result(response):
    width = 88
    border = "=" * width
    divider = "-" * width

    print("", flush=True)
    print(border, flush=True)
    print("RAG QUERY RESULT", flush=True)
    print(border, flush=True)
    print(f"QUERY: {response['query']}", flush=True)
    print(f"RETRIEVED CHUNKS: {response['retrieved_count']}", flush=True)
    print(divider, flush=True)
    print("ANSWER AND EVIDENCE", flush=True)
    print(divider, flush=True)
    print(response["answer"].strip(), flush=True)
    print(border, flush=True)
    print("END OF RAG QUERY RESULT", flush=True)
    print(border, flush=True)


def main():
    query = "What are the symptoms of depression?"
    configure_terminal_encoding()
    response = answer_query(query)
    print_rag_result(response)


if __name__ == "__main__":
    main()
