import os
import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

load_dotenv()

st.title("📚 RAG Code Assistant - Document QA")

# التحقق من مفتاح الـ API
api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    st.warning("⚠️ يجيب ضبط مفتاح OPENAI_API_KEY داخل ملف .env أولاً.")
else:
    # تحميل المستندات من مجلد docs
    @st.cache_resource
    def load_and_vectorize():
        loader = DirectoryLoader('./docs', glob="./*.pdf", loader_cls=PyPDFLoader)
        docs = loader.load()
        
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        splits = text_splitter.split_documents(docs)
        
        embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        vectorstore = Chroma.from_documents(documents=splits, embedding=embeddings)
        return vectorstore.as_retriever()

    try:
        retriever = load_and_vectorize()
        
        # واجهة الأسئلة
        query = st.text_input("اسأل أي سؤال عن الملفات الموجودة في مجلد docs:")
        
        if query:
            llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
            
            prompt_template = """إليك السياق التالي للإجابة على السؤال:
            {context}

            السؤال: {question}
            الإجابة:"""
            
            prompt = ChatPromptTemplate.from_template(prompt_template)
            
            def format_docs(docs):
                return "\n\n".join(doc.page_content for doc in docs)
                
            rag_chain = (
                {"context": retriever | format_docs, "question": RunnablePassthrough()}
                | prompt
                | llm
                | StrOutputParser()
            )
            
            with st.spinner("جاري البحث عن الإجابة..."):
                response = rag_chain.invoke(query)
                st.write(response)
                
    except Exception as e:
        st.error(f"حدث خطأ أثناء تحميل الملفات: {e}")
        