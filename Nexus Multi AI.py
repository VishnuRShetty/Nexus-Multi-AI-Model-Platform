import os
import tempfile
import streamlit as st
from PIL import Image

from transformers import (
    pipeline,
    ViTImageProcessor,
    ViTForImageClassification
)

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings


st.set_page_config(
    page_title="Nexus Multi-AI",
    layout="wide",
    page_icon="⚡"
)



if 'page' not in st.session_state:
    st.session_state.page = "Dashboard"


st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    background-color: #0f172a;
}

.stApp {
    background: radial-gradient(circle at top right, #1e293b, #0f172a);
}

.header-text {
    text-align: center;
    background: linear-gradient(90deg, #60a5fa, #c084fc);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-size: 3.5rem;
    font-weight: 800;
    margin-bottom: 10px;
}

.card-box {
    background: rgba(255, 255, 255, 0.04);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 20px;
    padding: 30px;
    text-align: center;
    transition: 0.3s;
    height: 280px;
    display: flex;
    flex-direction: column;
    justify-content: center;
    align-items: center;
    backdrop-filter: blur(10px);
}

.card-box:hover {
    transform: translateY(-6px);
    border: 1px solid #60a5fa;
}

.card-icon {
    font-size: 45px;
    margin-bottom: 15px;
}

.stButton > button {
    border-radius: 12px;
    font-weight: 600;
    height: 45px;
    background: linear-gradient(90deg, #2563eb, #7c3aed);
    color: white;
    border: none;
}

.stButton > button:hover {
    opacity: 0.9;
}

h3 {
    color: white;
}

</style>
""", unsafe_allow_html=True)



@st.cache_resource
def load_all_models():

    # Sentiment Analysis
    sentiment = pipeline(
        "sentiment-analysis",
        model="distilbert-base-uncased-finetuned-sst-2-english"
    )

    # TEXT GENERATION (FIXED)
    text_gen = pipeline(
        "text-generation",
        model="gpt2"
    )

    # Image Classification
    processor = ViTImageProcessor.from_pretrained(
        "google/vit-base-patch16-224"
    )

    classifier = ViTForImageClassification.from_pretrained(
        "google/vit-base-patch16-224"
    )

    img_pipe = pipeline(
        "image-classification",
        model=classifier,
        image_processor=processor
    )

    # Speech Recognition
    speech = pipeline(
        "automatic-speech-recognition",
        model="openai/whisper-small"
    )

    # Embeddings
    embeds = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    return sentiment, text_gen, img_pipe, speech, embeds


sentiment_pipe, text_pipe, image_pipe, speech_pipe, embeddings = load_all_models()


def go_home():
    st.session_state.page = "Dashboard"

def navigate_to(page_name):
    st.session_state.page = page_name



if st.session_state.page == "Dashboard":

    st.markdown(
        '<h1 class="header-text">Multi AI Model</h1>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<p style="text-align:center; color:#94a3b8;">Select a module to begin analysis</p><br>',
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    modules = [
        {
            "id": "Sentiment",
            "name": "Sentiment Analysis",
            "icon": "🎭",
            "desc": "Detect emotional tone in text data.",
            "col": col1
        },
        {
            "id": "TextGen",
            "name": "Text Generation",
            "icon": "✍️",
            "desc": "AI-powered creative writing and completion.",
            "col": col2
        },
        {
            "id": "ImageClass",
            "name": "Image Vision",
            "icon": "👁️",
            "desc": "Advanced object identification in images.",
            "col": col3
        },
        {
            "id": "Speech",
            "name": "Audio-to-Text",
            "icon": "🎙️",
            "desc": "Transcribe speech with OpenAI Whisper.",
            "col": col1
        },
        {
            "id": "RAG",
            "name": "Document Intelligence",
            "icon": "📑",
            "desc": "Context-aware QA over PDF documents.",
            "col": col2
        },
    ]

    for m in modules:

        with m["col"]:

            st.markdown(f"""
            <div class="card-box">
                <div class="card-icon">{m['icon']}</div>
                <h3>{m['name']}</h3>
                <p style="color:#94a3b8; font-size:14px;">
                    {m['desc']}
                </p>
            </div>
            """, unsafe_allow_html=True)

            if st.button(
                f"Enter {m['name']}",
                key=m['id'],
                use_container_width=True
            ):
                navigate_to(m['id'])
                st.rerun()



else:

    if st.button("← Back to Dashboard"):
        go_home()
        st.rerun()

    st.divider()

    

    if st.session_state.page == "Sentiment":

        st.subheader("🎭 Sentiment Analysis")

        user_input = st.text_area(
            "Analyze Text",
            "The performance of this model is spectacular!"
        )

        if st.button("Run Analysis"):

            res = sentiment_pipe(user_input)[0]

            st.metric(
                "Detected Sentiment",
                res['label'],
                f"{round(res['score'] * 100, 2)}% Confidence"
            )


    elif st.session_state.page == "TextGen":

        st.subheader("✍️ AI Text Generation")

        prompt = st.text_area(
            "Enter your prompt",
            "The future of artificial intelligence is"
        )

        length = st.slider(
            "Generation Length",
            50,
            300,
            150
        )

        if st.button("Generate Content"):

            with st.spinner("Generating AI content..."):

                try:

                    result = text_pipe(
                        prompt,
                        max_length=length,
                        do_sample=True,
                        temperature=0.8,
                        truncation=True
                    )

                    generated_text = result[0]['generated_text']

                    st.write("### Generated Result")
                    st.success(generated_text)

                except Exception as e:
                    st.error(f"Error: {str(e)}")

    

    elif st.session_state.page == "ImageClass":

        st.subheader("👁️ Image Vision")

        img_file = st.file_uploader(
            "Upload Image",
            type=['jpg', 'png', 'jpeg']
        )

        if img_file:

            img = Image.open(img_file)

            st.image(
                img,
                width=400,
                caption="Uploaded Image"
            )

            if st.button("Identify Objects"):

                results = image_pipe(img)

                st.write("### Predictions")

                for r in results[:5]:

                    st.write(
                        f"**{r['label']}** - {round(r['score'] * 100, 2)}%"
                    )

                    st.progress(float(r['score']))

  

    elif st.session_state.page == "Speech":

        st.subheader("🎙️ Audio Transcription")

        audio_file = st.file_uploader(
            "Upload Audio",
            type=['mp3', 'wav']
        )

        if audio_file:

            st.audio(audio_file)

            if st.button("Start Transcription"):

                with st.spinner("Processing audio..."):

                    try:

                        with tempfile.NamedTemporaryFile(
                            delete=False,
                            suffix=".wav"
                        ) as tmp_audio:

                            tmp_audio.write(audio_file.read())
                            audio_path = tmp_audio.name

                        res = speech_pipe(audio_path)

                        st.success("Transcription Complete")

                        st.text_area(
                            "Text Output",
                            res['text'],
                            height=200
                        )

                    except Exception as e:
                        st.error(f"Error: {str(e)}")

    

    elif st.session_state.page == "RAG":

        st.subheader("📑 Document Intelligence (RAG)")

        pdf = st.file_uploader(
            "Upload PDF Knowledge Base",
            type=['pdf']
        )

        if pdf:

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=".pdf"
            ) as tmp:

                tmp.write(pdf.read())
                path = tmp.name

            loader = PyPDFLoader(path)

            documents = loader.load()

            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=500,
                chunk_overlap=50
            )

            docs = text_splitter.split_documents(documents)

            vectorstore = FAISS.from_documents(
                docs,
                embeddings
            )

            st.success("Document Indexed Successfully")

            query = st.text_input(
                "Ask a question about this document"
            )

            if query:

                with st.spinner("Searching document..."):

                    related_docs = vectorstore.similarity_search(
                        query,
                        k=3
                    )

                    context = "\n\n".join(
                        [doc.page_content for doc in related_docs]
                    )

                    prompt = f"""
                    Context:
                    {context}

                    Question:
                    {query}

                    Answer:
                    """

                    result = text_pipe(
                        prompt,
                        max_length=200,
                        do_sample=True
                    )

                    answer = result[0]['generated_text']

                    st.write("### AI Response")
                    st.success(answer)



st.markdown(
    "<br><br><p style='text-align:center; color:#475569; font-size:12px;'>Unified AI Intelligence Platform</p>",
    unsafe_allow_html=True
)

