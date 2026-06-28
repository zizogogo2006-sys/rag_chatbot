import os
import streamlit as st
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain
from dotenv import load_dotenv

load_dotenv()

# Configuration
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "internal-company-wiki")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

st.set_page_config(page_title="Internal Knowledge AI", page_icon="🤖")

@st.cache_resource
def setup_rag_chain():
    """
    Initializes the connection to Pinecone and sets up the LangChain RAG pipeline.
    This is cached by Streamlit so it doesn't re-initialize on every user interaction.
    """
    # 1. Setup Embeddings
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    
    # 2. Connect to Vector Database
    vectorstore = PineconeVectorStore(index_name=PINECONE_INDEX_NAME, embedding=embeddings)
    
    # 3. Create Retriever
    retriever = vectorstore.as_retriever(search_kwargs={"k": 5})
    
    # 4. Setup LLM
    llm = ChatOpenAI(model="gpt-4o", temperature=0)
    
    # 5. Define System Prompt
    system_prompt = (
        "You are an internal company assistant. Use the following retrieved context "
        "to answer the question. If you don't know the answer, say that you don't know. "
        "Always cite the source document name and URL at the end of your answer. "
        "Do not make up information that is not present in the context."
        "\n\n"
        "Context: {context}"
    )
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])
    
    # 6. Build Chains
    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, question_answer_chain)
    
    return rag_chain

def main():
    st.title("Company Knowledge Base AI")
    st.markdown("Ask questions about company policies, SOPs, and internal engineering docs.")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Handle user input
    if prompt := st.chat_input("Ask something (e.g., 'What is the travel expense policy?')"):
        # Add user message to state and display
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Generate AI response
        with st.chat_message("assistant"):
            with st.spinner("Searching company documents..."):
                rag_chain = setup_rag_chain()
                response = rag_chain.invoke({"input": prompt})
                
                answer = response.get("answer", "I could not find an answer.")
                st.markdown(answer)
                
                # In a full implementation, we can also expose the source documents retrieved
                with st.expander("View Source Documents"):
                    for doc in response.get("context", []):
                        st.write(f"- {doc.metadata.get('source', 'Unknown Source')}")

        st.session_state.messages.append({"role": "assistant", "content": answer})

if __name__ == "__main__":
    main()
