from flashrank import Ranker
import os
import shutil
import traceback
from typing import List
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.documents import Document

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma 
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever, ContextualCompressionRetriever
from langchain_community.document_compressors.flashrank_rerank import FlashrankRerank
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

CHROMA_PATH = "chroma_db"
COLLECTION_NAME = "multi_pdf_rag"
EMBEDDING_MODEL = "models/gemini-embedding-001" 
LLM_MODEL = "gemini-2.5-flash"

embeddings = GoogleGenerativeAIEmbeddings(
    model=EMBEDDING_MODEL,
    task_type="retrieval_document"
)

vector_store = Chroma(
    collection_name=COLLECTION_NAME,
    embedding_function=embeddings,
    persist_directory=CHROMA_PATH
)

llm = ChatGoogleGenerativeAI(model=LLM_MODEL, temperature=0.1)

history_store = {}
bm25_retriever = None

def get_session_history(session_id: str):
    if session_id not in history_store:
        history_store[session_id] = InMemoryChatMessageHistory()
    return history_store[session_id]

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

def get_hybrid_rerank_retriever():
    global bm25_retriever
    
    vector_retriever = vector_store.as_retriever(search_kwargs={"k": 10})
    
    
    if bm25_retriever is None:
        all_docs = vector_store.get()
        if all_docs and all_docs['documents']:
            from langchain_core.documents import Document
            doc_objs = [Document(page_content=d, metadata=m) for d, m in zip(all_docs['documents'], all_docs['metadatas'])]
            bm25_retriever = BM25Retriever.from_documents(doc_objs)
            bm25_retriever.k = 5
        else:
            return vector_retriever

    ensemble_retriever = EnsembleRetriever(
        retrievers=[bm25_retriever, vector_retriever],
        weights=[0.3, 0.7] 
    )
    
    # Semantic Reranking
    compressor = FlashrankRerank(model="ms-marco-MiniLM-L-12-v2")
    compression_retriever = ContextualCompressionRetriever(
        base_compressor=compressor, 
        base_retriever=ensemble_retriever
    )
    return compression_retriever

prompt = ChatPromptTemplate.from_messages([
    ("system", "Answer based ONLY on context but in human way: {context}"),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{question}"),
])

context_chain = (lambda x: x["question"]) | RunnablePassthrough() | (lambda q: get_hybrid_rerank_retriever().invoke(q)) | format_docs

base_chain = (
    {
        "context": context_chain,
        "question": lambda x: x["question"],
        "history": lambda x: x["history"]
    }
    | prompt 
    | llm 
    | StrOutputParser()
)

rag_with_history = RunnableWithMessageHistory(
    base_chain,
    get_session_history,
    input_messages_key="question",
    history_messages_key="history",
)

class ChatRequest(BaseModel):
    question: str
    session_id: str

@app.post("/upload")
async def upload_pdfs(files: List[UploadFile] = File(...)):
    global bm25_retriever
    if not os.path.exists("temp"): os.makedirs("temp")
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    
    all_new_chunks = []
    for file in files:
        temp_path = f"temp/{file.filename}"
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        try:
            loader = PyPDFLoader(temp_path)
            docs = loader.load()
            chunks = splitter.split_documents(docs)
            for c in chunks: c.metadata["source"] = file.filename
            all_new_chunks.extend(chunks)
            vector_store.add_documents(chunks)
        finally:
            if os.path.exists(temp_path): os.remove(temp_path)
    
    all_stored = vector_store.get()
    from langchain_core.documents import Document
    full_docs = [Document(page_content=d, metadata=m) for d, m in zip(all_stored['documents'], all_stored['metadatas'])]
    bm25_retriever = BM25Retriever.from_documents(full_docs)
    bm25_retriever.k = 5
                
    return {"status": "Success", "files_added": len(files)}

@app.post("/chat")
async def chat(request: ChatRequest):
    config = {"configurable": {"session_id": request.session_id}}
    try:
        print(f"--- Processing Question: {request.question} ---")
        answer = rag_with_history.invoke(
            {"question": request.question}, 
            config=config
        )
        return {"answer": answer}
    except Exception as e:
        traceback.print_exc() 
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/clear")
async def clear_data():
    global vector_store, bm25_retriever
    if os.path.exists(CHROMA_PATH):
        shutil.rmtree(CHROMA_PATH)
    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=CHROMA_PATH
    )
    bm25_retriever = None 
    history_store.clear()
    return {"status": "Database and Session History Reset"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)