import ollama


class AnswerGenerator:

    def __init__(
        self,
        model_name: str = "llama3.2"
    ):

        self.model_name = model_name

    def generate_answer(
        self,
        question: str,
        context: list
    ) -> str:

        if not context:
            return "I could not find relevant information in your documents."

        # Build context from retrieved chunks
        context_text = ""

        for index, item in enumerate(context, start=1):

            context_text += (
                f"\n[Source {index}: {item['source']}]\n"
                f"{item['text']}\n"
            )

        prompt = f"""
You are a helpful AI assistant.

Answer the user's question using ONLY the
provided document context.

Rules:
1. Do not invent information.
2. If the answer is not present in the context,
   clearly say that you cannot find the answer.
3. Give clear and understandable answers.
4. Mention the source when possible.
5. Use the conversation context only when it
   is supported by the provided documents.

DOCUMENT CONTEXT:
{context_text}

USER QUESTION:
{question}

ANSWER:
"""

        response = ollama.chat(
            model=self.model_name,
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            options={
                "temperature": 0.2
            }
        )

        return response["message"]["content"]