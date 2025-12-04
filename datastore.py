from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


class datastore:
    def __init__(self):
        self.file_path = "./andrew-ng-machine-learning-yearning.pdf"
        self.loader = PyPDFLoader(self.file_path)


    def lazy_load_data(self):
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000, 
            chunk_overlap=200,
            length_function=len,
            add_start_index=True,)
        
        all_chunks = []
        page_count = 0
        for doc in self.loader.lazy_load():
            chunks = text_splitter.split_documents([doc])
            all_chunks.extend(chunks)
            page_count += 1
        print(f"Loaded {len(all_chunks)} chunks from {page_count} pages")
        return all_chunks

    

    