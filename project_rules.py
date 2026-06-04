import os

# Open AI 
from openai import OpenAI

# Loader de documentos PDF
from langchain_community.document_loaders import PyPDFLoader

# Divisão de texto em blocos
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Embeddings
from langchain_openai import OpenAIEmbeddings

# Banco vetorial
from langchain_community.vectorstores import Chroma

# LLM
from langchain_openai import ChatOpenAI

# Cadeia RAG

from langchain.chains import RetrievalQA # type: ignore

# Ler PDF
caminho_pdf = '/Users/lucasarruda/Study/Alura/RAG_com_LLM_LangChain/projeto1/regras_futebol.pdf'

loader = PyPDFLoader(caminho_pdf)
documents = loader.load()
len(documents)

# Chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500, chunk_overlap = 100)

chunks = text_splitter.split_documents(documents)

len(chunks)

#inicializa embeddings
embeddings = OpenAIEmbeddings(
    model = 'text-embedding-3-small',
    #Ja exclui a chave
    openai_api_key = ''
)
llm = ChatOpenAI(
    model="gpt-4o-mini",
    #ja exclui a chave
    api_key=''
)



# Crie um Banco vetorial

vectorstore = Chroma.from_documents( documents=chunks,
    embedding=embeddings,
    persist_directory="/Users/lucasarruda/Study/Alura/RAG_com_LLM_LangChain/projeto1/regras_futebol.pdf"
)



# Cria retrevier

retriviever = vectorstore.as_retriever(
    search_type = 'similarity',
    search_kwargs={"k":3}
)

qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriviever,
    return_source_documents=True
)


# Pergunta

pergunta_user = 'Um jogador pode usar a mao para marcar um gol?'

resposta = qa_chain.invoke(
    {"query": pergunta_user}
)

print(f"Pergunta:\n{pergunta_user}")

# resposta
print(f'resposta agente\n{resposta["result"]}')

# metodo de resposta
for i, doc in enumerate(resposta["source_documents"], start=1):
    print(f"--- trecho {i}---")
    print(f"Pagina: {doc.metadata.get('source', 'Documento desconhecido')}")
    print(f'Pagina: {doc.metadata.get('page', 'N/A')}')
    print('Conteudo:\n{doc.page_content}')
