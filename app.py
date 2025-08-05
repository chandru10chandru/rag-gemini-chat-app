import streamlit as st
import os
from dotenv import load_dotenv
from pdf_query import load_pdf_retriever
from web_query import load_web_retriever
from QandA import build_chain
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

# Page config
st.set_page_config(
    page_title="RAG + Chatbot App",
    page_icon="🤖",
    layout="wide"
)

st.markdown("<h1 style='text-align:center;'>🤖 Smart AI Assistant</h1>", unsafe_allow_html=True)
st.divider()

# Tabs
tab1, tab2 = st.tabs(["💬 Chatbot", "📂 RAG (PDF/Website)"])

# ------------------------------------------
# 💬 TAB 1: Standalone Gemini Chatbot
# ------------------------------------------
with tab1:
    st.subheader("💬 Ask Anything (Gemini Chatbot)")

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # Show conversation history
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    def get_chatbot():
        return ChatGoogleGenerativeAI(
            model="gemini-2.0-flash-exp",
            temperature=0,
            google_api_key=os.getenv("GOOGLE_API_KEY")
        )

    if prompt := st.chat_input("Type your message here..."):
        st.session_state.chat_history.append({"role": "user", "content": prompt})

        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    llm = get_chatbot()
                    response = llm.invoke(prompt)
                    clean_output = response.content
                except Exception as e:
                    clean_output = f"⚠️ Error: {e}"

                st.markdown(clean_output)
                st.session_state.chat_history.append({"role": "assistant", "content": clean_output})

# ------------------------------------------
# 📂 TAB 2: PDF/Website RAG Q&A
# ------------------------------------------
with tab2:
    st.subheader("📂 RAG Q&A: PDF & Website")

    # Session init
    if 'retriever' not in st.session_state:
        st.session_state.retriever = None
    if 'source_loaded' not in st.session_state:
        st.session_state.source_loaded = False
    if 'source_type' not in st.session_state:
        st.session_state.source_type = None

    # Sidebar source selector
    with st.sidebar:
        st.header("📂 Data Source")
        option = st.radio("Select source type:", ["PDF Document", "Website"])

        if option == "PDF Document":
            st.subheader("📄 Upload PDF")
            uploaded_file = st.file_uploader("Choose a PDF file", type="pdf")

            if uploaded_file and (st.session_state.source_type != "pdf" or not st.session_state.source_loaded):
                with st.spinner("Processing PDF..."):
                    try:
                        with open("uploaded.pdf", "wb") as f:
                            f.write(uploaded_file.read())

                        st.session_state.retriever = load_pdf_retriever("uploaded.pdf")
                        st.session_state.source_loaded = True
                        st.session_state.source_type = "pdf"
                        st.success("✅ PDF processed successfully!")

                        os.remove("uploaded.pdf")

                    except Exception as e:
                        st.error(f"❌ Error processing PDF: {str(e)}")
                        st.session_state.source_loaded = False

        elif option == "Website":
            st.subheader("🌐 Enter Website URL")
            url = st.text_input("Website URL", placeholder="https://example.com")

            if url and (st.session_state.source_type != "web" or not st.session_state.source_loaded):
                if st.button("Load Website", type="primary"):
                    with st.spinner("Loading website content..."):
                        try:
                            st.session_state.retriever = load_web_retriever(url)
                            st.session_state.source_loaded = True
                            st.session_state.source_type = "web"
                            st.success("✅ Website loaded successfully!")
                        except Exception as e:
                            st.error(f"❌ Error loading website: {str(e)}")
                            st.session_state.source_loaded = False

    # Main content for RAG
    col1, col2 = st.columns([2, 1])

    with col1:
        st.header("💬 Ask Your Question")

        if st.session_state.source_loaded:
            source_name = "PDF Document" if st.session_state.source_type == "pdf" else "Website"
            st.info(f"📊 Ready to answer questions from: {source_name}")
        else:
            st.warning("⚠️ Please load a data source first (PDF or Website)")

        question = st.text_area(
            "Your question:",
            placeholder="What would you like to know about the document/website?",
            height=100,
            disabled=not st.session_state.source_loaded
        )

        ask_button = st.button(
            "🔍 Get Answer",
            type="primary",
            disabled=not (st.session_state.source_loaded and question.strip()),
            use_container_width=True
        )

    with col2:
        st.header("ℹ️ Instructions")
        st.markdown("""
        **How to use:**
        1. Choose a data source (PDF or Website)
        2. Upload or enter URL
        3. Wait for processing
        4. Ask your question
        5. Get smart AI answers!

        **Tips:**
        - Ask about actual content from the source
        - Use specific questions
        """)

    # Show answer
    if ask_button and st.session_state.retriever and question.strip():
        st.header("🎯 Answer")

        with st.spinner("Thinking... 🤔"):
            try:
                chain = build_chain(st.session_state.retriever)

                if hasattr(chain, 'invoke'):
                    result = chain.invoke({"query": question})
                else:
                    result = chain({"query": question})

                answer = result.get('result', result.get('answer', str(result))) if isinstance(result, dict) else str(result)

                st.success("✅ Answer generated!")
                st.markdown("### Response:")
                st.write(answer)

            except Exception as e:
                st.error(f"❌ Error generating answer: {str(e)}")
                st.info("💡 Try rephrasing your question or check your data source.")

# Footer
st.markdown("---")
st.markdown("*Powered by Google Gemini 2.0 Flash, LangChain, and Streamlit*")
