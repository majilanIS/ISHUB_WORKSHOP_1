import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq

# -----------------------------
# Step 1: Load Environment Variables
# -----------------------------
load_dotenv()

groq_api_key = os.getenv("GROQ_API_KEY")

if not groq_api_key:
    raise ValueError("GROQ_API_KEY not found in .env file")

# -----------------------------
# Step 2: Simulate Documents in File
# -----------------------------
documents = [
            {
                "title": "About Me",
                "content":"I am student of Information Science at Addis Abeba!" 
                        "I am a passionate learner interested in web development, data science and Machine Learning. "
                        "I enjoy learning JavaScript, React, NumPy, and data visualization tools like Matplotlib and Seaborn. "
                        "My goal is to become a skilled developer and data professional."
            },
            {
                "title": "My Learning Journey",
                "content": "I am focused on improving my programming skills step by step. "
                        "I am practicing problem solving, working with Python, SQL, and front-end technologies. "
                        "I aim to apply my skills in real-world projects and internships."
            }
    ]

# -----------------------------
# Step 3: Simple Retriever
# -----------------------------
def retrieve_doc(query):
    for doc in documents:
        if query.lower() in doc["title"].lower():
            return doc["content"]
    return "No document found."

# -----------------------------
# Step 4: Initialize Groq LLM
# -----------------------------
llm = ChatGroq(
    model_name="llama-3.1-8b-instant",
    temperature=0,
    groq_api_key=groq_api_key
)

# -----------------------------
# Step 6: RAG Demo
# -----------------------------
print("\n=== RAG Demo: About Me and in explained way ===\n")

user_question = "who am I? in explained way"

# WITHOUT retrieval
print("Answer WITHOUT retrieval:\n")
print(llm.invoke(user_question).content)

# WITH retrieval
context = retrieve_doc("About Me")

rag_prompt = f"""
Answer the question using ONLY the context below.
If the answer is not in the context, say "I don't know".

Context:
{context}

Question:
{user_question}
"""

print("\nAnswer WITH retrieval (RAG):\n")
print(llm.invoke(rag_prompt).content)

# -----------------------------
# Step 7: Workflow Visualization
# -----------------------------
print("\n=== RAG Workflow ===\n")
print("""
User Question
      ↓
Retriever (search documents list)
      ↓
Retrieved Context
      ↓
Context + Question → Prompt
      ↓
Groq LLM
      ↓
Final Answer
""")