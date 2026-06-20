warnings.filterwarnings("ignore", category=DeprecationWarning)
## this filter is for lang chain community pacakges 

import os
import warnings
from dotenv import load_dotenv


import json
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
    RecursiveJsonSplitter,
)
from langchain_community.document_loaders import PyPDFLoader, JSONLoader
from langchain_ollama.embeddings import OllamaEmbeddings
from langchain_ollama.chat_models import ChatOllama

# from langchain_community.vectorstores import Chroma
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate


load_dotenv()


embeddings = OllamaEmbeddings(
        model="nomic-embed-text:latest", base_url=os.environ.get("MODEL_HOST")
    )

llm = ChatOllama(model="llama3.2:1b", temperature=0)

def query_rewrite(user_question):
    system_prompt = """
        RULES:
        - Do NOT answer the question
        - Do NOT explain anything
        - Do NOT give advice
        - Output ONLY the rewritten query
        - No extra text
        
        Example:

        Input: How do I register a divorce ?
        Output: divorce registration requirements

        Input: What documents are needed for adoption?
        Output: adoption registration documents requirements

        CONTEXT:
        {context}
        """

    prompt_template = ChatPromptTemplate.from_messages(
        [("system", system_prompt), ("human", "{question}")]
    )

    vector_store = Chroma(
        embedding_function=embeddings,
        persist_directory="./chroma.db"
    )

    retriever = vector_store.as_retriever(search_kwargs={"k": 2})

    relevent_docs = retriever.invoke(user_question)

    formated_prompt = prompt_template.format_messages(
        context=relevent_docs, question=user_question
    )

    result = llm.invoke(formated_prompt)
    return result.content

def ask_rag(user_question):
    # json_path = "./crrsa-services.json"

    # if not os.path.exists(json_path):
    #     print(f"Please place a '{json_path}' file in this directory first.")

    #     return

    # loader = JSONLoader(json_path, jq_schema=".[]", text_content=False)
    # doc = loader.load()

    # text = "Chroma links these pieces together so that your workflow is highly efficient. When you eventually query the database, you don't want to get back an unreadable string of numbers (the embedding). Instead, Chroma uses the numbers to find the closest match, but it instantly hands you back the raw text chunk and metadata associated with that number."

    # with open(file=json_path, mode="r") as file:
    #     json_data = json.load(file)

    # text_splitter = RecursiveJsonSplitter(max_chunk_size=1000)
    # text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000)

    # splits = text_splitter.create_documents(json_data, convert_lists=True)
    # splits = text_splitter.split_text(text)

    # print(splits)

    # return

    # embeddings = OllamaEmbeddings(
    #     model="nomic-embed-text:latest", base_url="http://localhost:11434"
    # )

    # sample_vector = embeddings.embed_query("Hello world")

    # vector_store = Chroma.from_texts(texts=splits, embedding=embeddings)
    # vector_store = Chroma.from_documents(text=splits, embeddings=embeddings)

    vector_store = Chroma(
        embedding_function=embeddings,
        persist_directory="./chroma.db"
    )

    retriever = vector_store.as_retriever(search_kwargs={"k": 2})
    # relevant_docs = retriever.invoke("What is the document about?")

    # context relevance
    system_prompt = """
        You are a strict legal document assistant.

        Answer using ONLY the provided context.

        If the answer is not present,
        say:
        'I don't know based on the provided document.'

        Context:
        {context}
        """

    # system_prompt = (
    #     "You are a strict legal document assistant.\n"
    #     "Answer the user's question using ONLY the provided context below. "
    #     "Do not use any outside knowledge.\n"
    #     "If you do not know the answer or if it is not explicitly stated in the context, "
    #     "respond exactly with: 'I don't know based on the provided document.'\n\n"
    #     "Context:\n{context}"
    # )

    prompt_template = ChatPromptTemplate.from_messages(
        [("system", system_prompt), ("human", "{question}")]
    )

    # user_question = "where is addis mesob located ?"

    relevent_docs = retriever.invoke(user_question)
    # print(relevent_docs)

    formated_prompt = prompt_template.format_messages(
        context=relevent_docs, question=user_question
    )

    llm_response = llm.invoke(formated_prompt)

    return {
        "question": user_question,
        "contexts": [doc.page_content for doc in relevent_docs],
        "answer": llm_response.content,
    }

result = query_rewrite("can i certify my death")
print(result)
