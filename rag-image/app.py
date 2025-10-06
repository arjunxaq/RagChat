from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel
import uvicorn
import os
import shutil

# --- Env vars (move to docker-compose.yml in real projects) ---
os.environ["TOGETHER_API_KEY"] = "together api"
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_API_KEY"] = "langchain api"
os.environ["LANGCHAIN_PROJECT"] = "ragchat"

# --- LangChain / Together setup ---
from langchain_together import Together, ChatTogether, TogetherEmbeddings
from langchain_core.output_parsers import StrOutputParser
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import chromadb
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableAssign, RunnableLambda

# Models
llm = Together(model="meta-llama/Llama-3.3-70B-Instruct-Turbo-Free", max_tokens=50)
chat_model = ChatTogether(model="meta-llama/Llama-3.3-70B-Instruct-Turbo-Free")

# Global components
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
embeddings = TogetherEmbeddings(model="BAAI/bge-base-en-v1.5")

UPLOAD_DIR = "uploaded_files"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Persistent vector DB
persistent_client = chromadb.PersistentClient(path="/content/vectorstore")

# Initialize with empty collection
persistent_client.get_or_create_collection("my_collection")
vector_store_from_client = Chroma(
    client=persistent_client,
    collection_name="my_collection",
    embedding_function=embeddings,
)
retriever = vector_store_from_client.as_retriever()

# Prompt
prompt = ChatPromptTemplate([
    ("system", "You are a helpful assistant for research papers."),
    ("human", """
    Answer the following question:
    {query}
    Relevant context:
    {context}
    """),
])

def retrieve(state):
    query = state["query"]
    results = retriever.invoke(query)
    return " ".join([doc.page_content for doc in results])

chain = (
    RunnableAssign({"context": RunnableLambda(retrieve)})
    | prompt
    | chat_model
    | StrOutputParser()
)

# --- FastAPI app ---
app = FastAPI()

class Query(BaseModel):
    query: str

@app.post("/upload")
def upload_file(file: UploadFile = File(...)):
    """Upload a PDF and rebuild the vectorstore"""
    file_path = os.path.join(UPLOAD_DIR, file.filename)
    
    # Save the uploaded file
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # Clear old collection
    persistent_client.delete_collection("my_collection")
    persistent_client.get_or_create_collection("my_collection")
    global vector_store_from_client, retriever
    vector_store_from_client = Chroma(
        client=persistent_client,
        collection_name="my_collection",
        embedding_function=embeddings,
    )
    retriever = vector_store_from_client.as_retriever()

    # Load and index
    loader = PyPDFLoader(file_path)
    docs = loader.load()
    chunks = text_splitter.split_documents(docs)
    retriever.add_documents(chunks)

    return {"message": f"File {file.filename} uploaded and indexed successfully!"}

@app.post("/ask")
def ask_question(item: Query):
    """Ask a question against the uploaded PDF"""
    try:
        response = chain.invoke({"query": item.query})
        return {"answer": response}
    except Exception as e:
        return {"answer": f"⚠️ Error: {str(e)}"}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
