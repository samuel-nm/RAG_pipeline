from langchain_chroma import Chroma
from langchain_community.document_loaders import JSONLoader
import os
from langchain_text_splitters import RecursiveJsonSplitter
import json
from main import embeddings

def ingest():
    json_path = "./data/crrsa-services.json"

    if not os.path.exists(json_path):
        print(f"Please place a '{json_path}' file in this directory first.")

        return

    # loader = JSONLoader(json_path, jq_schema=".[]", text_content=False)
    # doc = loader.load()

    # text = "Chroma links these pieces together so that your workflow is highly efficient. When you eventually query the database, you don't want to get back an unreadable string of numbers (the embedding). Instead, Chroma uses the numbers to find the closest match, but it instantly hands you back the raw text chunk and metadata associated with that number."

    with open(file=json_path, mode="r") as file:
        json_data = json.load(file)

    text_splitter = RecursiveJsonSplitter(max_chunk_size=1000)
    # text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000)

    splits = text_splitter.create_documents(json_data, convert_lists=True)

    vector_store = Chroma.from_documents(
        documents=splits, 
        embedding=embeddings, 
        persist_directory="./chroma.db"
    )
