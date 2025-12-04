import os
import openai
import getpass
from dotenv import load_dotenv
from pinecone import Pinecone
load_dotenv()

class management:

    def __init__(self):        
        self.openai_client = self.initialize_openai()
        self.pinecone_client = self.initialize_pinecone()

    def initialize_openai(self):
        api_key = os.getenv("OPEN_AI_KEY")

        if api_key is None:
            api_key = getpass.getpass("Please enter your OpenAI API key: ")

        os.environ["OPENAI_API_KEY"] = api_key

        return openai.OpenAI(api_key=api_key)

    def initialize_pinecone(self):
        api_key = os.getenv("PINECONE_KEY")
        if api_key is None:
            api_key = getpass.getpass("Please enter your Pinecone API key: ")
        
        os.environ["PINECONE_API_KEY"] = api_key
        return Pinecone(api_key=api_key)