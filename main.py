from src.backend.load import load_documents
from src.backend.clean_text import clean_text

from src.backend.chunk_text import chunk_text

from src.backend.embedding_model import EmbeddingModel

from src.backend.vector_store import VectorStore

from src.backend.retriever import Retriever

from src.backend.generate_answer import AnswerGenerator


def main():

    print("\nInitializing AI document assistant...")

    # 1. Load documents
    documents = load_documents(
    r"C:\Users\Rishabh\Desktop\model\Backend\raw"
    )
    if not documents:
        print("No documents found in data/raw")
        return

    # 2. Initialize embedding model
    embedding_model = EmbeddingModel()

    # 3. Initialize vector database
    vector_store = VectorStore()

    # 4. Process documents
    for document in documents:

        print(f"\nProcessing: {document['source']}")

        cleaned = clean_text(document["text"])

        chunks = chunk_text(
            cleaned,
            chunk_size=500,
            overlap=80
        )

        embeddings = embedding_model.embed_documents(
            chunks
        )

        vector_store.add_documents(
            chunks=chunks,
            embeddings=embeddings,
            source=document["source"]
        )

    # 5. Initialize retriever
    retriever = Retriever(
        embedding_model,
        vector_store
    )

    # 6. Initialize LLM
    answer_generator = AnswerGenerator(
        model_name="llama3.2"
    )

    print("\nAI Assistant is ready!")
    print("Ask questions about your documents.")
    print("Type 'exit' to quit.")

    # 7. Chat loop
    while True:

        question = input("\nYou: ").strip()

        if question.lower() in ["exit", "quit"]:
            print("Goodbye!")
            break

        if not question:
            continue

        # Retrieve relevant information
        context = retriever.retrieve(
            query=question,
            top_k=3
        )

        # Generate answer
        answer = answer_generator.generate_answer(
            question=question,
            context=context
        )

        print("\nAI:", answer)


if __name__ == "__main__":
    main()