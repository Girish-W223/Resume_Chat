import os
import shutil
import traceback
from typing import List
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

from pinecone import Pinecone
from langchain_pinecone import PineconeVectorStore
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.documents import Document

from langchain_classic.retrievers import EnsembleRetriever, ContextualCompressionRetriever

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.retrievers import BM25Retriever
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

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
INDEX_NAME = os.getenv("PINECONE_INDEX_NAME") 
EMBEDDING_MODEL = "models/gemini-embedding-001" 

LLM_MODEL = "gemini-flash-latest"

embeddings = GoogleGenerativeAIEmbeddings(
    model=EMBEDDING_MODEL,
    task_type="retrieval_document",
    output_dimensionality=768
)

vector_store = PineconeVectorStore(
    index_name=INDEX_NAME,
    embedding=embeddings,
    pinecone_api_key=PINECONE_API_KEY
)

os.environ["GOOGLE_API_VERSION"] = "v1"

llm = ChatGoogleGenerativeAI(
    model=LLM_MODEL,
    temperature=0.1,
    google_api_key=os.getenv("GOOGLE_API_KEY")
)

history_store = {}
bm25_retriever = None

class ChatRequest(BaseModel):
    question: str
    session_id: str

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
        try:
            all_docs = vector_store.similarity_search(" ", k=1000) 
            if all_docs:
                bm25_retriever = BM25Retriever.from_documents(all_docs)
                bm25_retriever.k = 5
            else:
                return vector_retriever
        except Exception:
            return vector_retriever

    ensemble_retriever = EnsembleRetriever(
        retrievers=[bm25_retriever, vector_retriever],
        weights=[0.3, 0.7] 
    )
    
    compressor = FlashrankRerank(model="ms-marco-MiniLM-L-12-v2")
    compression_retriever = ContextualCompressionRetriever(
        base_compressor=compressor, 
        base_retriever=ensemble_retriever
    )
    return compression_retriever

prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a professional Resume Analysis Assistant. 
    Use the provided context to answer questions about the candidate accurately. 
    If the answer isn't in the context, say you don't know based on the documents provided.
    
    Context:
    {context}"""),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{question}"),
])

context_chain = (
    {"question": lambda x: x["question"]} 
    | RunnablePassthrough() 
    | (lambda x: get_hybrid_rerank_retriever().invoke(x["question"])) 
    | format_docs
)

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

#API ENDPOINTS
@app.post("/upload")
async def upload_pdfs(files: List[UploadFile] = File(...)):
    global bm25_retriever
    if not os.path.exists("temp"): os.makedirs("temp")
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    
    for file in files:
        temp_path = f"temp/{file.filename}"
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        try:
            loader = PyPDFLoader(temp_path)
            docs = loader.load()
            chunks = splitter.split_documents(docs)
            for c in chunks: c.metadata["source"] = file.filename
            vector_store.add_documents(chunks)
        finally:
            if os.path.exists(temp_path): os.remove(temp_path)
    
    all_stored = vector_store.similarity_search(" ", k=2000)
    bm25_retriever = BM25Retriever.from_documents(all_stored)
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
    global bm25_retriever
    vector_store.delete(delete_all=True)
    bm25_retriever = None 
    history_store.clear()
    return {"status": "Pinecone Index and Session History Reset"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)