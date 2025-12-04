import management as ma
import vectorstore as vs
import datastore as ds
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage

class chat:
    def __init__(self):
        self.management = ma.management()
        self.vectorestore = vs.vectorstore(self.management.pinecone_client)
        self.datastore = ds.datastore()
        self.system_prompt = self.load_system_prompt()
        self.llm = ChatOpenAI(model="gpt-5-nano", temperature=0.4)

    def embed_documents(self):
        all_chunks = self.datastore.lazy_load_data()
        self.vectorestore.upsert_doc(all_chunks)

    def load_system_prompt(self):
        with open('system_prompt.md', "r") as f:
            return f.read()
        
    def format_doc(self, docs):
        if not docs or not docs.result:
            return "No relevant context found."
        context_parts = []
        for hit in docs.result.hits:
            # Get the text field from the record
            text = hit.fields.get("text", "")
            page = hit.fields.get("page", "N/A")
            context_parts.append(f"[Page {page}]: {text}")
        return "\n\n".join(context_parts)

    def create_chain(self, query, chat_history=None):
        
        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", self.system_prompt),
                MessagesPlaceholder(variable_name="history"),
                ("user", "{user_prompt}"),
            ]
        )

        similar_docs = self.vectorestore.query_doc(query)
        context = self.format_doc(similar_docs)

        chain = prompt | self.llm | StrOutputParser()
        
        history = []
        if chat_history:
            for msg in chat_history:
                if isinstance(msg, dict):
                    # New Gradio format: {"role": "user/assistant", "content": "..."}
                    if msg.get("role") == "user":
                        history.append(HumanMessage(content=msg.get("content", "")))
                    elif msg.get("role") == "assistant":
                        history.append(AIMessage(content=msg.get("content", "")))

        response = chain.invoke({"history": history, "context": context, "user_prompt": query})

        return response



def __main():
    chatbot = chat()
    #chatbot.embed_documents()
    while True:
        question = input("Enter your question (or q to quit): ")
        if question.lower() == 'q':
            break
        answer = chatbot.create_chain(question)
        print(f"AI: {answer}\n")

if __name__ == "__main__":
    __main()