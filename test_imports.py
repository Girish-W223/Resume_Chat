try:
    from langchain.retrievers.ensemble import EnsembleRetriever
    print("✅ EnsembleRetriever loaded!")
    from langchain_community.retrievers import BM25Retriever
    print("✅ BM25Retriever loaded!")
except ImportError as e:
    print(f"❌ Still broken: {e}")