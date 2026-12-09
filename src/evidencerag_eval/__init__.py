"""EvidenceRAG evaluation framework.

Architecturally separate from the product: it imports the product's services (the code under test)
but the product never imports this package. Retrieval can be evaluated without any LLM.
"""
