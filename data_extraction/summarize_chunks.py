
# 1. CONFIGURACIÓN INICIAL
# ------------------------------------------
import boto3
import os
import pickle
import logging
from tqdm import tqdm
from unstructured.documents.elements import CompositeElement, Text, Table
from langchain.prompts import ChatPromptTemplate
from langchain_aws import ChatBedrock
from langchain.schema.output_parser import StrOutputParser


# 2. INGRESO Y VALIDACIÓN DEL ARCHIVO
# ------------------------------------------
db_filename = input("Ingrese el nombre del archivo .pkl (sin extensión): ").strip()
pkl_file = f"{db_filename}.pkl"
if not os.path.exists(pkl_file):
    raise FileNotFoundError(f"El archivo {pkl_file} no existe en el directorio actual.")

output_dir = db_filename
os.makedirs(output_dir, exist_ok=True)


# 3. CONFIGURACIÓN DE LOGS
# ------------------------------------------
log_filename = os.path.join(output_dir, f"{db_filename}.log")
logging.basicConfig(
    filename=log_filename,
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger(__name__)
logger.info("========== EJECUCIÓN INICIADA ==========")
logger.info(f"Nombre de base de datos: {db_filename}")


# 4. CARGA DEL ARCHIVO DE DOCUMENTOS
# ------------------------------------------
with open(pkl_file, "rb") as f:
    chunk_list = pickle.load(f)
logger.info(f"Cantidad de documentos cargados: {len(chunk_list)}")


# 5. DEFINICIÓN DEL PROMPT
# ------------------------------------------
prompt_text_v2 = """
Eres un asistente encargado de describir documentos con mucho detalle. 
Tu tarea es entregar una descripción concisa y detallada del contenido. 
Conecta las ideas en un texto fluido. El objetivo es resumir el contenido para un informe.

Texto: {text}

Resumen:
"""


# 6. FUNCIÓN PARA UNIFICAR ELEMENTOS
# ------------------------------------------
def join_elements(elements):
    text = ""
    for element in elements:
        if isinstance(element, (CompositeElement, Text)):
            text += element.text
        elif isinstance(element, Table):
            text += element.metadata.text_as_html
    return text


# 7. CONFIGURACIÓN DEL MODELO BEDROCK
# ------------------------------------------
session = boto3.Session()
bedrock_client = session.client("bedrock-runtime", region_name="us-east-1")

prompt_v2 = ChatPromptTemplate.from_template(prompt_text_v2)
model_pro = ChatBedrock(
    model_id="amazon.nova-pro-v1:0",
    client=bedrock_client,
    model_kwargs={"temperature": 0.2, "max_tokens_to_sample": 100000}
)
summarize_chain = prompt_v2 | model_pro | StrOutputParser()

# Silenciar logs de bajo nivel de Langchain AWS
logging.getLogger("langchain_aws.chat_models.bedrock_converse").setLevel(logging.WARNING)


# 8. CARGA O INICIALIZACIÓN DE AUTOSAVES
# ------------------------------------------
resumen_file = os.path.join(output_dir, f"description_{db_filename}.pkl")
doc_texto_file = os.path.join(output_dir, f"doc_texto_{db_filename}.pkl")
autosave_resumen = os.path.join(output_dir, "resumen_autosave.pkl")
autosave_doc_texto = os.path.join(output_dir, "doc_texto_autosave.pkl")

if os.path.exists(autosave_resumen) and os.path.exists(autosave_doc_texto):
    with open(autosave_resumen, "rb") as f:
        resumen_total = pickle.load(f)
    with open(autosave_doc_texto, "rb") as f:
        doc_texto = pickle.load(f)
    start_index = len(resumen_total)
    logger.info(f"Reanudando desde el documento {start_index + 1}")
else:
    resumen_total = []
    doc_texto = []
    start_index = 0
    logger.info("Iniciando desde el principio")


# 9. PROCESAMIENTO DE DOCUMENTOS
# ------------------------------------------
progress_bar = tqdm(enumerate(chunk_list[start_index:], start=start_index), total=len(chunk_list), desc="Procesando documentos...")

for i, documento in progress_bar:
    progress_bar.set_description(f"Documento {i + 1}/{len(chunk_list)}")

    joined_text = join_elements(documento)
    doc_texto.append(joined_text)

    try:
        result = summarize_chain.invoke(joined_text)
        resumen_total.append(result)
        progress_bar.set_postfix({"Estado": "Completado"})
        logger.info(f"Documento {i + 1} procesado exitosamente.")
    except Exception as e:
        resumen_total.append("ERROR")
        progress_bar.set_postfix({"Estado": "Error"})
        logger.error(f"[Error] Documento {i + 1}: {e}")

    # Guardado incremental
    if (i + 1) % 10 == 0 or (i + 1) == len(chunk_list):
        with open(autosave_resumen, "wb") as f:
            pickle.dump(resumen_total, f)
        with open(autosave_doc_texto, "wb") as f:
            pickle.dump(doc_texto, f)
        logger.info(f"Guardado incremental realizado al documento {i + 1}")


# 10. GUARDADO FINAL Y LIMPIEZA
# ------------------------------------------
with open(resumen_file, "wb") as f:
    pickle.dump(resumen_total, f)
with open(doc_texto_file, "wb") as f:
    pickle.dump(doc_texto, f)

try:
    os.remove(autosave_resumen)
    os.remove(autosave_doc_texto)
    logger.info("Archivos autosave eliminados después del guardado final.")
except Exception as e:
    logger.warning(f"No se pudieron eliminar los autosaves: {e}")

logger.info(f"Total documentos procesados: {len(resumen_total)}")
logger.info(f"Errores detectados: {resumen_total.count('ERROR')}")
logger.info("========== EJECUCIÓN FINALIZADA ==========")
