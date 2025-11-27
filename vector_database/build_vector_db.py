import logging
import os
import pickle
import uuid

import boto3
from langchain.retrievers.multi_vector import MultiVectorRetriever
from langchain.schema.document import Document
from langchain.storage import InMemoryStore
from langchain.vectorstores import Chroma
from langchain_aws.embeddings import BedrockEmbeddings


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_pickle(path, label):
    if not os.path.exists(path):
        raise FileNotFoundError(f"No se encontro el archivo requerido: {path}")
    logger.info("Cargando %s desde %s", label, path)
    with open(path, "rb") as f:
        return pickle.load(f)


def main():
    db_name = input("Nombre base (sin extension): ").strip()
    if not db_name:
        raise ValueError("Debes ingresar un nombre base valido.")
    chroma_dir = os.environ.get("CHROMA_DIR", "./chroma_db")

    base_dir = db_name
    summary_candidates = [
        os.path.join(base_dir, f"description_{db_name}.pkl"),
        f"description_{db_name}.pkl",
        "resumen_total.pkl",
    ]
    docs_candidates = [
        os.path.join(base_dir, f"doc_texto_{db_name}.pkl"),
        f"doc_texto_{db_name}.pkl",
        "doc_texto.pkl",
    ]
    ids_candidates = [
        os.path.join(base_dir, f"doc_ids_{db_name}.pkl"),
        f"doc_ids_{db_name}.pkl",
    ]

    summary_path = next((p for p in summary_candidates if os.path.exists(p)), None)
    docs_path = next((p for p in docs_candidates if os.path.exists(p)), None)

    if not summary_path or not docs_path:
        raise FileNotFoundError(
            "No se encontraron los archivos de resumenes y textos. "
            "Verifica que existan description_*.pkl y doc_texto_*.pkl o los archivos legacy."
        )

    summaries = load_pickle(summary_path, "resumenes")
    doc_texts = load_pickle(docs_path, "textos originales")

    if len(summaries) != len(doc_texts):
        raise ValueError(
            f"La cantidad de resumenes ({len(summaries)}) no coincide con la de textos ({len(doc_texts)})."
        )

    logger.info("Inicializando cliente de Bedrock y embeddings.")
    session = boto3.Session()
    bedrock_client = session.client("bedrock-runtime", region_name="us-east-1")
    embeddings = BedrockEmbeddings(
        model_id="amazon.titan-embed-text-v2:0",
        client=bedrock_client,
    )

    logger.info("Creando vectorstore Chroma.")
    vectorstore = Chroma(
        collection_name="aws_multi_modal_rag",
        embedding_function=embeddings,
        persist_directory=chroma_dir,
    )

    retriever = MultiVectorRetriever(
        vectorstore=vectorstore,
        docstore=InMemoryStore(),
        id_key="doc_id",
    )

    logger.info("Indexando documentos (%s items).", len(summaries))
    ids_path = next((p for p in ids_candidates if os.path.exists(p)), None)
    if ids_path:
        doc_ids = load_pickle(ids_path, "doc_ids")
        if len(doc_ids) != len(summaries):
            raise ValueError(
                f"Cantidad de doc_ids ({len(doc_ids)}) distinta a resumenes ({len(summaries)})."
            )
        logger.info("Usando doc_ids existentes desde %s", ids_path)
    else:
        doc_ids = [str(uuid.uuid4()) for _ in summaries]
        ids_path = os.path.join(base_dir, f"doc_ids_{db_name}.pkl")
        os.makedirs(base_dir, exist_ok=True)
        with open(ids_path, "wb") as f:
            pickle.dump(doc_ids, f)
        logger.info("doc_ids generados y guardados en %s", ids_path)

    summary_docs = [
        Document(page_content=summary, metadata={"doc_id": doc_id})
        for summary, doc_id in zip(summaries, doc_ids)
    ]

    retriever.vectorstore.add_documents(summary_docs)
    retriever.docstore.mset(list(zip(doc_ids, doc_texts)))

    vectorstore.persist()
    logger.info("Vectorstore persistido en: %s", os.path.abspath(chroma_dir))
    logger.info("Listo. Documentos indexados: %s", len(summary_docs))


if __name__ == "__main__":
    main()
