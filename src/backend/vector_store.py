import chromadb
from pathlib import Path


class VectorStore:

    def __init__(
        self,
        db_path: str = "vector_db",
        collection_name: str = "documents"
    ):

        Path(db_path).mkdir(
            parents=True,
            exist_ok=True
        )

        self.client = chromadb.PersistentClient(
            path=db_path
        )

        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )

    def add_documents(
        self,
        chunks: list[str],
        embeddings: list[list[float]],
        source: str
    ):

        if not chunks:
            return

        if len(chunks) != len(embeddings):
            raise ValueError(
                "Chunks and embeddings must have equal lengths"
            )

        # Replace existing chunks from this source
        self.collection.delete(
            where={"source": source}
        )

        ids = [
            f"{source}_{index}"
            for index in range(len(chunks))
        ]

        metadatas = [
            {
                "source": source,
                "chunk_index": index
            }
            for index in range(len(chunks))
        ]

        self.collection.add(
            ids=ids,
            documents=chunks,
            embeddings=embeddings,
            metadatas=metadatas
        )

        print(f"Stored {len(chunks)} chunks from {source}")

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 3
    ) -> dict:

        return self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(
                top_k,
                self.collection.count()
            )
        )