import streamlit as st
import requests

BACKEND_URL = "http://backend:8000"

st.set_page_config(page_title="RAG Chat", page_icon="🤖", layout="wide")
st.title("📄 RAG Chat")

# --- Sidebar ---
with st.sidebar:
    st.header("Uploaded Document")
    if "uploaded_file" in st.session_state:
        st.write(f"📄 {st.session_state.uploaded_file}")
    else:
        st.write("No file uploaded yet.")
    if st.button("Clear Chat"):
        st.session_state.history = []

# --- File upload ---
uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])
if uploaded_file:
    files = {"file": (uploaded_file.name, uploaded_file, "application/pdf")}
    res = requests.post(f"{BACKEND_URL}/upload", files=files)
    if res.status_code == 200:
        st.session_state.uploaded_file = uploaded_file.name
        st.success(f"Uploaded {uploaded_file.name} successfully!")
        st.session_state.history = []
    else:
        st.error("Upload failed!")

# --- Initialize chat history ---
if "history" not in st.session_state:
    st.session_state.history = []

# --- Chat input ---
query = st.chat_input("Ask something about your document...")

if query:
    with st.spinner("Thinking..."):
        res = requests.post(f"{BACKEND_URL}/ask", json={"query": query})

    if res.status_code == 200:
        answer = res.json()["answer"]
        # Save conversation
        st.session_state.history.append({"role": "user", "text": query})
        st.session_state.history.append({"role": "assistant", "text": answer})
    else:
        st.error("Query failed!")

# --- Display chat history ---
for msg in st.session_state.history:
    if msg["role"] == "user":
        st.chat_message("user").write(msg["text"])
    else:
        st.chat_message("assistant").markdown(msg["text"])

# --- Footer ---
st.markdown("---")
st.caption("⚡ Built with LangChain + TogetherAI + Streamlit")
