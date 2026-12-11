import os
import tempfile
import streamlit as st

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI

from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda


# ---------------- FRONTEND ----------------

st.set_page_config(
    page_title="AI PDF Chatbot",
    page_icon="📚",
    layout="wide"
)

st.title("📚 AI PDF Chatbot")
st.write("Upload your PDF and ask questions from its content.")

with st.sidebar:
    st.header("Upload Document")

    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type=["pdf"]
    )

    process_button = st.button(
        "Process PDF",
        use_container_width=True
    )


# ---------------- BACKEND ----------------

@st.cache_resource
def load_embedding_model():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


def process_pdf(pdf_file):

    # Temporary PDF file
    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=".pdf"
    ) as temp_file:

        temp_file.write(pdf_file.getvalue())
        temp_path = temp_file.name

    try:
        # 1. Load PDF
        loader = PyPDFLoader(temp_path)
        documents = loader.load()

        # 2. Split documents into chunks
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=30
        )

        chunks = splitter.split_documents(documents)

        if not chunks:
            raise ValueError("PDF se text extract nahi hua.")

        # 3. Create embeddings
        embeddings = load_embedding_model()

        # 4. Create FAISS vector database
        vectorstore = FAISS.from_documents(
            documents=chunks,
            embedding=embeddings
        )

        # 5. Create retriever
        retriever = vectorstore.as_retriever(
            search_kwargs={"k": 3}
        )

        return retriever

    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


# ---------------- RAG CHAIN ----------------

def create_rag_chain(retriever):

    prompt = PromptTemplate(
        template="""
You are a helpful PDF assistant.

Answer the question using ONLY the provided context.
If the answer is not available in the context,
say: "This information is not available in the uploaded PDF."

Context:
{context}

Question:
{question}

Answer:
""",
        input_variables=["context", "question"]
    )

    api_key = st.secrets.get("GEMINI_API_KEY") or os.getenv(
        "GEMINI_API_KEY"
    )

    if not api_key:
        raise ValueError("GEMINI_API_KEY is missing.")

    llm = ChatGoogleGenerativeAI(
        model="gemini-3.8-flash",
        google_api_key=api_key,
        temperature=0
    )

    def format_docs(docs):
        return "\n\n".join(
            doc.page_content for doc in docs
        )

    rag_chain = (
        {
            "context": retriever | RunnableLambda(format_docs),
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain


# ---------------- PROCESS BUTTON ----------------

if process_button:

    if uploaded_file is None:
        st.warning("Please upload a PDF first.")

    else:
        try:
            with st.spinner("Processing your PDF..."):

                retriever = process_pdf(uploaded_file)

                st.session_state.retriever = retriever
                st.session_state.rag_chain = create_rag_chain(
                    retriever
                )

                st.session_state.messages = []

            st.success("PDF processed successfully!")

        except Exception as e:
            st.error(f"Error: {e}")


# ---------------- CHATBOT FRONTEND ----------------

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])


user_question = st.chat_input("Ask a question about your PDF...")

if user_question:

    if "rag_chain" not in st.session_state:

        st.warning("Please upload and process a PDF first.")

    else:

        st.session_state.messages.append({
            "role": "user",
            "content": user_question
        })

        with st.chat_message("user"):
            st.markdown(user_question)

        with st.chat_message("assistant"):

            with st.spinner("Finding answer..."):

                try:
                    answer = st.session_state.rag_chain.invoke(
                        user_question
                    )

                    st.markdown(answer)

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer
                    })

                except Exception as e:
                    st.error(f"Error: {e}")