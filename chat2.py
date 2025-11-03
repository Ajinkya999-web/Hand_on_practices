
# ===== IMPORTS =====
import os
import uuid
import logging
import tempfile
import chardet
import time
from flask import Flask, render_template, request, jsonify
from langchain_huggingface import HuggingFaceEndpoint, HuggingFaceEndpointEmbeddings
from werkzeug.utils import secure_filename
from huggingface_hub import InferenceClient
from langchain_openai import AzureChatOpenAI, AzureOpenAIEmbeddings
from langchain_classic.text_splitter import RecursiveCharacterTextSplitter
from langchain_classic.memory import ConversationBufferMemory, FileChatMessageHistory
from langchain_classic.chains import LLMChain
from langchain_classic.prompts import HumanMessagePromptTemplate, ChatPromptTemplate
from langchain_core.messages import SystemMessage
from langchain_pinecone import PineconeVectorStore
from langchain.chains import RetrievalQA
import pinecone
from httpx import HTTPStatusError
from PyPDF2 import PdfReader

# ===== CONFIGURATION =====
AZURE_OPENAI_ENDPOINT = " "
AZURE_OPENAI_KEY = ""
DEPLOYMENT_NAME = "gpt-4o"
HUGGINGFACEHUB_API_TOKEN = ""
PINECONE_API_KEY = ""
UPLOAD_FOLDER = os.path.join(os.getcwd(), "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
ALLOWED_EXTENSIONS = {"pdf", "txt", "doc", "docx", "png", "jpg", "jpeg"}
repo_id = "mistralai/Mistral-7B-Instruct-v0.2"

# ===== LOGGING SETUP =====
logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("app.log"),
        logging.StreamHandler()
    ]
)

# ===== FLASK APP SETUP =====
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Initialize  azure openai clients globally
client = AzureChatOpenAI(
    azure_endpoint=AZURE_OPENAI_ENDPOINT,
    openai_api_key=AZURE_OPENAI_KEY,
    azure_deployment=DEPLOYMENT_NAME,
    api_version="2024-05-01-preview",
    temperature=0
)

# Initialize  hugging face clients globally
client_hf = InferenceClient(model=repo_id, token=HUGGINGFACEHUB_API_TOKEN)

# ===== UTILITY FUNCTIONS =====
def allowed_file(filename):
    """Check if the file has an allowed extension."""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# Function to handle retries with exponential backoff
def retry_with_backoff(func, retries=5, initial_delay=1):
    """Retries a function with exponential backoff on HTTP 429 errors."""
    delay = initial_delay
    for attempt in range(retries):
        try:
            return func()
        except HTTPStatusError as e:
            if e.response.status_code == 429:
                logging.warning(f"429 Too Many Requests: Retrying in {delay} seconds...")
                time.sleep(delay)
                delay *= 2  # Exponential backoff
            else:
                raise  # Re-raise other HTTP errors
    raise Exception("Max retries exceeded for function.")

# Function to extract text from a PDF file
def extract_text_from_pdf(file_path):
    """Extracts text from a PDF file using PyPDF2."""
    text = ""
    try:
        reader = PdfReader(file_path)
        for page in reader.pages:
            text += page.extract_text()
    except Exception as e:
        logging.error(f"Error extracting text from PDF: {e}")
    return text

# ===== ROUTES =====
@app.route("/")
def index():
    return render_template("index2.html")

@app.route("/upload_pdf", methods=["POST"])
def upload_pdf():
    file = request.files.get("file")
    if not file:
        return jsonify({"message": "No file uploaded"}), 400
    filename = secure_filename(file.filename)
    unique_name = f"{uuid.uuid4()}_{filename}"
    file_path = os.path.join(app.config['UPLOAD_FOLDER'], unique_name)
    file.save(file_path)
    logging.info(f"File saved to: {file_path}")
    return jsonify({"message": f"File {filename} uploaded successfully", "file_path": file_path})

@app.route("/chat", methods=["POST"])
def chat():
    try:
        data = request.json
        user_message = data.get("message", "")
        system_message = data.get("system_message", "")
        model = data.get("model", "")
        rag_enabled = data.get("rag_enabled", False)

        logging.info(f"Incoming chat request | Model: {model} | RAG Enabled: {rag_enabled}")
        logging.debug(f"User message: {user_message}")

        if not user_message:
            logging.warning("Empty user message received")
            return jsonify({"reply": "Error: Empty message"}), 400

        if rag_enabled:
            # RAG Flow
            logging.info("RAG flow started...")
            uploaded_files = os.listdir(app.config['UPLOAD_FOLDER'])
            if not uploaded_files:
                logging.error("No file uploaded for RAG")
                return jsonify({"reply": "Error: No file uploaded for RAG"}), 400

            file_path = os.path.join(app.config['UPLOAD_FOLDER'], uploaded_files[-1])
            logging.info(f"Using file for RAG: {file_path}")

            # Check if the file is a PDF and extract text
            if file_path.endswith('.pdf'):
                text = extract_text_from_pdf(file_path)
            else:
                # Handle other file types
                with open(file_path, 'rb') as f:
                    raw_data = f.read()
                    result = chardet.detect(raw_data)
                    detected_encoding = result['encoding']

                with open(file_path, 'r', encoding=detected_encoding, errors='replace') as f:
                    text = f.read()

            logging.debug(f"File content length: {len(text)} characters")

            text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=20)
            chunks = text_splitter.create_documents([text])
            logging.info(f"Text split into {len(chunks)} chunks")

            
            def get_embedding_model(model_choice):
                if model_choice == "huggingface":
                    logging.info("Using Hugging Face embeddings")
                    return HuggingFaceEndpointEmbeddings(
                        model="sentence-transformers/all-mpnet-base-v2",
                        huggingfacehub_api_token=HUGGINGFACEHUB_API_TOKEN
                    )
                else:
                    logging.info("Using Azure OpenAI embeddings")
                    return AzureOpenAIEmbeddings(
                        deployment="text-embedding-3-small",
                        model="text-embedding-3-small",
                        openai_api_type="azure",
                        openai_api_key=AZURE_OPENAI_KEY,
                        azure_endpoint=AZURE_OPENAI_ENDPOINT,
                        openai_api_version="2023-05-15"
                    )
            embedding_model = get_embedding_model(model)


            logging.info("Embeddings generated successfully")

            os.environ['PINECONE_API_KEY'] = PINECONE_API_KEY
            pc = pinecone.Pinecone(api_key=PINECONE_API_KEY)
            index_name = "ajinkya999"
            if index_name not in pc.list_indexes().names():
                logging.info(f"Creating Pinecone index: {index_name}")
                pc.create_index(
                    name=index_name,
                    dimension=1536,
                    metric="cosine",
                    spec=pinecone.ServerlessSpec(cloud="aws", region="us-east-1")
                )
            logging.info("Pinecone index ready")

            vectorstore = PineconeVectorStore.from_documents(chunks, index_name=index_name, embedding=embedding_model)
            logging.info("Vector store created successfully")

            retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 5})
            chain = RetrievalQA.from_chain_type(llm=client, chain_type="stuff", retriever=retriever)
            answer = chain.invoke({"query": user_message})
            logging.info(f"RAG answer generated: {answer['result']}")
            return jsonify({"reply": answer['result']})

        if model == "huggingface":
            logging.info("Using HuggingFace model")
            response = client_hf.chat_completion(
                messages=[
                    {"role": "system", "content": system_message},
                    {"role": "user", "content": user_message}
                ]
            )
            logging.info(f"HuggingFace response generated {response}")
            return jsonify({"reply": response.choices[0].message["content"]})

        elif model == "azure-openai":
            logging.info("Using Azure OpenAI model")
            prompt = ChatPromptTemplate.from_messages([
                SystemMessage(content=system_message),
                HumanMessagePromptTemplate.from_template("{user_input}")
            ])
            history = FileChatMessageHistory("chat_history.json")
            memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True, chat_memory=history)
            chain = LLMChain(llm=client, prompt=prompt, memory=memory)
            reply = chain.invoke({"user_input": user_message})
            logging.info("Azure OpenAI response generated")
            return jsonify({"reply": reply.get('text')})

    except Exception as e:
        logging.exception("Error occurred in /chat route")
        return jsonify({"reply": f"Error: {str(e)}"}), 500

# ===== MAIN EXECUTION =====
if __name__ == "__main__":
    app.run(debug=True)

