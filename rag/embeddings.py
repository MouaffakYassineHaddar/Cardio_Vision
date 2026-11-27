from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

from config import CHROMA_DIR, EMBEDDING_MODEL


def get_embedding_model():
    '''
    Charge le modèle d'embedding.
    Il transforme les textes en vecteurs numériques.
    '''

    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def create_vector_database(chunks):
    '''
    Crée la base vectorielle ChromaDB à partir des chunks.
    '''

    embeddings = get_embedding_model()

    db = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(CHROMA_DIR),
    )

    print("Base ChromaDB créée avec succès.")
    return db


def load_vector_database():
    '''
    Recharge la base ChromaDB existante.
    '''

    embeddings = get_embedding_model()

    db = Chroma(
        persist_directory=str(CHROMA_DIR),
        embedding_function=embeddings,
    )

    return db
