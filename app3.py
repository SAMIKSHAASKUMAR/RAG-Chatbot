import gradio as gr #For UI
import os
import time 
import uuid # For creating unique file names

# --- IMPORTS ---
# Core LangChain components
from langchain_classic.chains import ConversationalRetrievalChain 
from langchain_classic.text_splitter import RecursiveCharacterTextSplitter

# Components moved to core/community
from langchain_community.vectorstores import Chroma
from langchain_community.document_loaders import TextLoader

# FIX: Changed to use a memory that limits conversation history length to avoid token limit errors
from langchain_classic.memory import ConversationBufferWindowMemory 

# Dedicated Google/Gemini Integration Package
from langchain_google_genai import ChatGoogleGenerativeAI 

# Dedicated Hugging Face Integration Package (used only for embeddings, which are still local and free)
from langchain_huggingface import HuggingFaceEmbeddings

# --- GLOBAL STATE ---
global QA_CHAIN, API_KEY
QA_CHAIN = None

# API Key Placeholder: Set this variable to your Gemini API Key.
# If left empty, the application relies on the runtime environment (e.g., GEMINI_API_KEY environment variable).
API_KEY = "AIzaSyBSTX_VPxYEUZkDUmWSrgfiO4PJGfvvBh8" 

UPLOAD_DIR = "uploaded_docs"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# --- CHATBOT SETUP FUNCTIONS ---

def setup_chatbot(file_path):
    """Sets up the RAG system based on a given file path and API key."""
    
    global API_KEY
        
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found at {file_path}")

    print(f"Loading and processing document: {file_path}")

    # 1. Load and Split Documents
    loader = TextLoader(file_path)
    docs = loader.load()
    split_docs = RecursiveCharacterTextSplitter(
        chunk_size=800, 
        chunk_overlap=250 
    ).split_documents(docs)

    # 2. Embeddings & Vector Store
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vector_store = Chroma.from_documents(split_docs, embedding=embeddings)

    # 3. Chat Setup using Gemini API (Using the provided key)
    # The ChatGoogleGenerativeAI constructor will use the API_KEY if provided, 
    # or fall back to environment variables/ADC if API_KEY is empty.
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash", 
        temperature=0.0,
        google_api_key=API_KEY 
    )

    memory = ConversationBufferWindowMemory(
        memory_key="chat_history", 
        return_messages=True,
        k=4 
    )
    
    retriever = vector_store.as_retriever(search_kwargs={"k": 5}) 

    # Create the Conversational Retrieval Chain
    qa_chain = ConversationalRetrievalChain.from_llm(
        llm=llm, 
        retriever=retriever, 
        memory=memory,
    )
    
    return qa_chain

# Function signature updated to accept file path string
def process_file_and_setup(file_path_str):
    """
    Handles file upload, saves it, sets up the RAG chain, and updates global state.
    """
    global QA_CHAIN
    
    current_chat_history = [] 

    if file_path_str is None:
        return gr.update(interactive=False, placeholder="Please upload a document first."), current_chat_history

    unique_filename = f"{uuid.uuid4()}.txt"
    destination_path = os.path.join(UPLOAD_DIR, unique_filename)
    display_filename = os.path.basename(file_path_str)

    try:
        # Copy the uploaded file data
        with open(file_path_str, 'r', encoding='utf-8') as src, \
             open(destination_path, 'w', encoding='utf-8') as dst:
            dst.write(src.read())
            
        # Initialize the RAG Chain with the new document
        QA_CHAIN = setup_chatbot(destination_path)
        
        # Clean up the temporary file after indexing
        os.remove(destination_path)

        success_msg = f"✅ Document '{display_filename}' processed successfully! Chat is enabled."
        current_chat_history.append({'role': 'assistant', 'content': success_msg})
        
        # Return success message and enable the chat input
        return (
            gr.update(
                interactive=True, 
                placeholder="Ask your comparative question now..."
            ), 
            current_chat_history
        )
        
    except Exception as e:
        error_msg = f"❌ Error processing file: {e}"
        print(f"Error during file processing and setup: {e}")
        QA_CHAIN = None
        
        current_chat_history.append({'role': 'assistant', 'content': error_msg})

        return (
            gr.update(
                interactive=False, 
                placeholder="Upload failed. Check console for details. (Likely API Key issue)"
            ), 
            current_chat_history
        )

# --- PREDICTION FUNCTION ---

def predict(message, history):
    """
    Function to handle a new user message and generate a response using the RAG chain.
    """
    global QA_CHAIN

    if QA_CHAIN is None or not message:
        yield "", history 
        return
    
    # --- NEW: Handle Quit/Exit Command ---
    if message.lower() in ["quit", "exit"]:
        # Append user message first
        history.append({'role': 'user', 'content': message})
        # Append assistant goodbye message
        history.append({'role': 'assistant', 'content': "👋 Goodbye! The chat session is ended."})
        # Yield the updated history and stop processing
        yield "", history
        return
    # -----------------------------------
    
    # 1. Append user message and yield immediately
    history.append({'role': 'user', 'content': message})
    yield "", history 
        
    # 2. Process Query using RAG Chain
    try:
        result = QA_CHAIN.invoke({"question": message})
        response = result["answer"]
        history.append({'role': 'assistant', 'content': response})
        
    except Exception as e:
        response = f"An error occurred while generating the response: {e}"
        print(f"Error during chain invocation: {e}")
        history.append({'role': 'assistant', 'content': response})

    time.sleep(1) 
    
    # 3. Yield the final state
    yield "", history

# --- GRADIO INTERFACE SETUP ---

welcome_message = """
<center style="padding: 20px;">
    <h1 style="color: #6a1b9a;"> RAG Chatbot</h1>
    <p style="margin-bottom: 25px; color: #aaa;">
        I'm your RAG Chatbot. Use the <b> Upload Document</b> button below to upload a document and activate the knowledge base.
    </p>
    <div style='background-color: #ffffff11; padding: 15px; border-radius: 8px; max-width: 450px; margin: 0 auto;'>
        <h4 style="color: #fff;">💡 Try Complex, Comparative Questions:</h4>
        <ul style='list-style: none; padding: 0; text-align: left; font-family: monospace; font-size: 0.9em; line-height: 1.8;'>
            <li>Which school is cheaper and has the better career outlook?</li>
            <li>What is the maximum cache timeout allowed in production?</li>
        </ul>
    </div>
</center>
"""

with gr.Blocks(title="RAG Chatbot", theme="soft") as demo:
    gr.HTML("<h1 style='text-align: center; margin-bottom: 10px; color: #7f58af;'>RAG Chatbot</h1>")

    # 1. Chatbot Component
    chatbot_component = gr.Chatbot(
        placeholder=welcome_message,
        height=500,
        label="Chatbot",
        type='messages' 
    )

    # 2. Input/Upload Row
    with gr.Row(variant="compact", equal_height=False):
        
        upload_btn = gr.UploadButton(
            "📁 Upload Document", 
            file_types=[".txt"], 
            type="filepath", 
            size="sm",
            scale=0, 
            min_width=150,
            interactive=True
        )

        message_input = gr.Textbox(
            label="Message", 
            interactive=False, # Starts disabled
            placeholder="Upload a document to enable chat...",
            scale=1,
        )
        
        send_btn = gr.Button("Send", scale=0, min_width=50)


    # --- Event Bindings ---
    
    # Bind the Upload button to the processing function
    upload_btn.upload(
        fn=process_file_and_setup,
        inputs=[upload_btn],
        outputs=[message_input, chatbot_component], 
        queue=False
    )
    
    # Bind Send/Submit
    message_input.submit(
        fn=predict,
        inputs=[message_input, chatbot_component],
        outputs=[message_input, chatbot_component]
    )
    
    send_btn.click(
        fn=predict,
        inputs=[message_input, chatbot_component],
        outputs=[message_input, chatbot_component]
    )


demo.launch(share=False)
