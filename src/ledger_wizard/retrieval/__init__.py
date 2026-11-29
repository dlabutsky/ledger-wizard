"""Semantic retrieval over scenario documents: token-aware chunking, BGE embeddings, Qdrant.

Independent of the accounting engine and the agent loop; it reads only
``ingestion.Scenario`` documents (never gold answers or mock responses).
"""
