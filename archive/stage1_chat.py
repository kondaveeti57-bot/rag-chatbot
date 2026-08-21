"""
Stage 1: Just prove the Groq API connection works.
No RAG yet — just a plain back-and-forth chat.
"""

from groq import Groq

# Paste your Groq API key here (get one free at console.groq.com)
API_KEY = "gsk_your_real_key_here"
client = Groq(api_key=API_KEY)

print("Simple chatbot. Type 'quit' to exit.\n")

while True:
    user_input = input("You: ")
    if user_input.lower() == "quit":
        break

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",  # free, fast Groq model
        messages=[
            {"role": "user", "content": user_input}
        ],
    )

    reply = response.choices[0].message.content
    print(f"\nBot: {reply}\n")