import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY not found in .env")

client = genai.Client(api_key=api_key)

question = "What is Retrieval-Augmented Generation (RAG)?"

interaction = client.interactions.create(
    model="gemini-3.7-flash",
    input=question
)

print("\n===== BASELINE LLM =====")
print("Question:", question)
print("\nAnswer:")
print(interaction.output_text)