class Retriever:

    def __init__(
        self,
        embedding_model,
        vector_store
    ):

        self.embedding_model = embedding_model
        self.vector_store = vector_store

    def retrieve(
        self,
        query: str,
        top_k: int = 3
    ) -> list:

        # Convert user question into embedding
        query_embedding = (
            self.embedding_model.embed_query(query)
        )

        # Search relevant document chunks
        results = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=top_k
        )

        retrieved_documents = []

        if not results["documents"]:
            return retrieved_documents

        documents = results["documents"][0]
        metadatas = results["metadatas"][0]

        distances = results["distances"][0]

        for document, metadata, distance in zip(
            documents,
            metadatas,
            distances
        ):

            retrieved_documents.append({
                "text": document,
                "source": metadata["source"],
                "distance": distance
            })

        return retrieved_documents