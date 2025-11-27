"""
Playground script for the Solarity RAG pipeline.
- Extract PDFs into chunks with `unstructured`.
- Summarize chunks with Bedrock Nova Pro via LangChain.
- Build and persist a Chroma vector store with Titan embeddings.

No credentials or hardcoded profiles are included; everything is driven by
environment variables and defaults suitable for local experimentation.
Nothing heavy runs automatically; call the functions from a REPL/notebook.
"""

import logging
import os
import pickle
import uuid
from typing import Iterable, List, Tuple

import boto3
from tqdm import tqdm
from unstructured.partition.pdf import partition_pdf
from unstructured.documents.elements import CompositeElement, Text, Table
from langchain.prompts import ChatPromptTemplate
from langchain_aws import ChatBedrock
from langchain.schema.output_parser import StrOutputParser
from langchain_aws.embeddings import BedrockEmbeddings
from langchain.vectorstores import Chroma
from langchain.storage import InMemoryStore
from langchain.retrievers.multi_vector import MultiVectorRetriever
from langchain.schema.document import Document

# ---------------------------------------------------------------------------
# Config (env-driven)
# ---------------------------------------------------------------------------
DATA_INPUT_DIR = os.environ.get("DATA_INPUT_DIR", "data")
CHROMA_DIR = os.environ.get("CHROMA_DIR", "./chroma_db")
CHROMA_COLLECTION = os.environ.get("CHROMA_COLLECTION", "aws_multi_modal_rag")
AWS_REGION = os.environ.get("AWS_REGION", "us-east-1")
EMBEDDING_MODEL_ID = os.environ.get("EMBEDDING_MODEL_ID", "amazon.titan-embed-text-v2:0")
CHAT_MODEL_ID = os.environ.get("CHAT_MODEL_ID", "amazon.nova-pro-v1:0")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def save_pickle(path: str, obj) -> None:
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def load_pickle(path: str):
    with open(path, "rb") as f:
        return pickle.load(f)


def join_elements(elements: Iterable) -> str:
    """Concatenate text/table elements from unstructured chunks."""
    text = ""
    for element in elements:
        if isinstance(element, (CompositeElement, Text)):
            text += element.text
        elif isinstance(element, Table):
            text += element.metadata.text_as_html
    return text


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------
def extract_pdfs_to_chunks(
    input_dir: str = DATA_INPUT_DIR,
    output_pickle: str = "chunks.pkl",
) -> List[list]:
    """
    Walk PDFs in input_dir, partition with unstructured, and persist chunk list.
    """
    pdf_files = []
    for root, _, files in os.walk(input_dir):
        for file in files:
            if file.lower().endswith(".pdf"):
                pdf_files.append(os.path.join(root, file))

    if not pdf_files:
        raise FileNotFoundError(f"No PDFs found under {input_dir}")

    chunk_list: List[list] = []
    for pdf in pdf_files:
        logger.info("Processing %s", pdf)
        chunks = partition_pdf(
            filename=pdf,
            infer_table_structure=True,
            strategy="hi_res",
            extract_image_block_types=["Image"],
            extract_image_block_to_payload=True,
            chunking_strategy="by_title",
            max_characters=1200,
            combine_text_under_n_chars=100,
            new_after_n_chars=400,
        )
        for chunk in chunks:
            chunk.metadata.filename = os.path.basename(pdf)
        chunk_list.append(chunks)
        logger.info("Chunks: %s", len(chunks))

    save_pickle(output_pickle, chunk_list)
    logger.info("Saved chunks to %s", output_pickle)
    return chunk_list


# ---------------------------------------------------------------------------
# Summarization
# ---------------------------------------------------------------------------
SUMMARY_PROMPT = ChatPromptTemplate.from_template(
    """
Eres un asistente encargado de describir documentos con detalle.
Entrega una descripcion concisa y bien estructurada del contenido, conectando ideas.

Texto:
{text}

Resumen:
""".strip()
)


def build_summarizer(
    model_id: str = CHAT_MODEL_ID,
    region: str = AWS_REGION,
):
    session = boto3.Session()
    bedrock_client = session.client("bedrock-runtime", region_name=region)
    model = ChatBedrock(
        model_id=model_id,
        client=bedrock_client,
        model_kwargs={"temperature": 0.2, "max_tokens_to_sample": 100000},
    )
    return SUMMARY_PROMPT | model | StrOutputParser()


def summarize_chunks(
    chunk_list: List[list],
    summarizer=None,
) -> Tuple[List[str], List[str]]:
    """
    Summarize each document (list of elements) into text summaries.
    Returns (summaries, raw_texts).
    """
    if summarizer is None:
        summarizer = build_summarizer()

    summaries: List[str] = []
    raw_texts: List[str] = []

    progress = tqdm(enumerate(chunk_list), total=len(chunk_list), desc="Summarizing")
    for idx, doc in progress:
        progress.set_description(f"Doc {idx+1}/{len(chunk_list)}")
        text = join_elements(doc)
        raw_texts.append(text)
        try:
            summaries.append(summarizer.invoke({"text": text}) if hasattr(summarizer, "invoke") else summarizer(text))
        except Exception as e:  # noqa: BLE001
            logger.error("Error summarizing doc %s: %s", idx + 1, e)
            summaries.append("ERROR")
    return summaries, raw_texts


# ---------------------------------------------------------------------------
# Vector store build
# ---------------------------------------------------------------------------
def build_vector_store(
    summaries: List[str],
    raw_texts: List[str],
    chroma_dir: str = CHROMA_DIR,
    collection: str = CHROMA_COLLECTION,
    embedding_model: str = EMBEDDING_MODEL_ID,
    region: str = AWS_REGION,
):
    if len(summaries) != len(raw_texts):
        raise ValueError("summaries and raw_texts length mismatch")

    session = boto3.Session()
    bedrock_client = session.client("bedrock-runtime", region_name=region)
    embeddings = BedrockEmbeddings(
        model_id=embedding_model,
        client=bedrock_client,
    )

    vectorstore = Chroma(
        collection_name=collection,
        embedding_function=embeddings,
        persist_directory=chroma_dir,
    )
    retriever = MultiVectorRetriever(
        vectorstore=vectorstore,
        docstore=InMemoryStore(),
        id_key="doc_id",
    )

    doc_ids = [str(uuid.uuid4()) for _ in summaries]
    summary_docs = [
        Document(page_content=summary, metadata={"doc_id": doc_id})
        for summary, doc_id in zip(summaries, doc_ids)
    ]

    retriever.vectorstore.add_documents(summary_docs)
    retriever.docstore.mset(list(zip(doc_ids, raw_texts)))
    vectorstore.persist()
    logger.info("Persisted Chroma DB to %s", os.path.abspath(chroma_dir))
    return retriever, doc_ids


if __name__ == "__main__":
    # This module is intended as a playground; use the functions interactively.
    print("demo_aurora.py is a playground. Import and call the functions you need.")
