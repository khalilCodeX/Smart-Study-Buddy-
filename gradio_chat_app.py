import gradio as gr
from chat import chat


# Initialize the chatbot
study_buddy = chat()

def chat_function(message, history):
    return study_buddy.create_chain(message, history)


demo = gr.ChatInterface(
    fn=chat_function,
    title="This is a chatbot study buddy",
    description="Ask me any questions about machine learning book",
    examples=[
        "What is the difference between supervised and unsupervised learning?",
        "Can you explain the concept of overfitting in machine learning?",
        "How does a neural network learn from data?",
        "What are some common techniques for feature selection in machine learning?",
    ],
)

if __name__ == "__main__":
    demo.launch(share=True)  # share=True gives you a public URL