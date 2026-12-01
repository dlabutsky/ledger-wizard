"""Standalone question answering over a scenario's documents (retrieval-augmented generation).

    question ─► retrieve (search.retrieve) ─► build context (context.py) ─► one generation call
             ─► validate citations (citations.py) ─► RagResult (pipeline.py)

Independent of the accounting agent: it never creates, changes or approves journal entries.
"""
