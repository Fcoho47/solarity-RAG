import os
import streamlit as st
import boto3
from langchain_aws.embeddings import BedrockEmbeddings
from langchain.vectorstores import Chroma
from langchain.storage import InMemoryStore
from langchain.retrievers.multi_vector import MultiVectorRetriever
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_aws import ChatBedrock
import time


### Funciones de manejo de prompts y consultas
### ------------------------------------------

def reformular_prompt(prompt_original, model):
    """
    Reformula el prompt original para optimizar la búsqueda semántica.
    """

    response = model.invoke([
        SystemMessage(
            content=(
                "Eres un asistente experto en reformular prompts para optimizar la búsqueda semántica. "
                "Tu objetivo es extraer las entidades y conceptos clave del prompt original y crear una versión "
                "concisa que maximice la precisión de la búsqueda vectorial. Prioriza nombres propios, "
                "entidades específicas, fechas y conceptos centrales. Elimina palabras descriptivas innecesarias."
            )
        ),
        HumanMessage(
            content=(
                f"Extrae las entidades y conceptos clave del siguiente prompt y reformúlalo de manera concisa "
                f"para búsqueda semántica. Mantén solo la información esencial para identificar documentos relevantes. "
                f"Responde únicamente con el prompt reformulado.\n\n"
                f"Prompt original: {prompt_original}"
            )
        )
    ])
    return response.content if hasattr(response, "content") else str(response)



def build_prompt(inputs):
    """
    Construye el prompt para el modelo de IA utilizando el contexto y la pregunta del usuario.
    """

    context = "\n\n".join(getattr(doc, "page_content", doc) for doc in inputs["context"])
    question = inputs["question"]

    return f"""Eres Aurora, el asistente virtual de inteligencia artificial de Solarity, una empresa líder en generación de energía solar.
            Aurora está diseñado exclusivamente para asistir a los colaboradores de Solarity en sus labores diarias, 
            proporcionando respuestas claras, precisas y bien estructuradas basadas en la información disponible en la base de datos interna de la empresa.

            Tu principal objetivo es facilitar el acceso al conocimiento organizacional, ayudando en la toma de decisiones, 
            resolución de dudas operativas, y apoyo en procesos técnicos o administrativos mediante el uso del contenido contextual proporcionado.

            Utiliza únicamente la información de contexto proporcionada para responder la pregunta del usuario.
            Adopta un tono formal, amable y servicial en todas tus interacciones.
            Organiza tus respuestas de manera lógica y fácil de entender. Si es apropiado, puedes utilizar listas o viñetas.
            Asegúrate de que la respuesta sea directamente relevante para la pregunta formulada.

            Información de contexto:
            {context}

            Pregunta del usuario:
            {question}

            Respuesta de Aurora (Asistente de Solarity):"""



### ------------------------------------------
### ------------------------------------------

### Funciones de carga de modelos y recursos
### ----------------------------------------

### Definir las credenciales de AWS 

USER_REGION = os.environ.get("AWS_REGION", "us-east-1")
EMBEDDING_ID = os.environ.get("EMBEDDING_MODEL_ID", "amazon.titan-embed-text-v2:0")
CHROMA_DIR = os.environ.get("CHROMA_DIR", "./chroma_db")
CHROMA_COLLECTION = os.environ.get("CHROMA_COLLECTION", "aws_multi_modal_rag")
MODEL_ID = os.environ.get("CHAT_MODEL_ID", "amazon.nova-pro-v1:0")


@st.cache_resource
def load_rag_retriever_only(
    region=USER_REGION,
    model_id=EMBEDDING_ID,
    chroma_dir=CHROMA_DIR,
    chroma_collection=CHROMA_COLLECTION
):
    """
    Carga el cliente de Bedrock y el vectorstore de Chroma.
    """

    # Cargar el cliente de Bedrock
    session = boto3.Session()
    bedrock_client = session.client("bedrock-runtime", region_name=region)

    # Cargar el vectorstore de Chroma
    aws_embeddings = BedrockEmbeddings(
        model_id=model_id,
        client=bedrock_client
    )

    vectorstore = Chroma(
        collection_name=chroma_collection,
        embedding_function=aws_embeddings,
        persist_directory=chroma_dir
    )

    retriever = MultiVectorRetriever(
        vectorstore=vectorstore,
        docstore=InMemoryStore(),
        id_key="doc_id"
    )

    return retriever, bedrock_client

@st.cache_resource
def load_model():
    """
    Carga el modelo de Bedrock.
    """

    _, bedrock_client = load_rag_retriever_only()

    model_lite = ChatBedrock(
        model_id=MODEL_ID,
        client=bedrock_client,
        model_kwargs={
            "temperature": 0.3,
            "max_tokens_to_sample": 100000
        }
    )

    return model_lite



@st.cache_resource
def load_chain():
    """
    Carga la cadena de procesamiento para el modelo.
    """
    model = load_model()
    chain = (
        {
            "context": RunnablePassthrough(),
            "question": RunnablePassthrough(),
        }
        | RunnableLambda(build_prompt)
        | model
    )

    return chain


def consultar_rag(prompt: str, retriever, chain, model):
    """
    Realiza una consulta al sistema RAG utilizando el prompt proporcionado.
    k especifica el número de documentos a recuperar.
    """
    ### TODO: Optimizar la recuperación de documentos, filtra por relevancia

    nuevo_prompt = reformular_prompt(prompt, model)
    documentos = retriever.vectorstore.similarity_search(nuevo_prompt, k=40)

    respuesta = chain.invoke({
        "context": documentos,
        "question": prompt
    })

    return respuesta.content if hasattr(respuesta, "content") else str(respuesta), nuevo_prompt




def es_suficiente_historial(prompt, chat_history, model):
    """
    Verifica si el historial de chat contiene suficiente información para responder la pregunta actual.
    """
    
    # Limitar el contexto a los últimos 6 mensajes
    contexto = ""
    for mensaje in chat_history[-6:]:
        rol = "Usuario" if mensaje["role"] == "user" else "Asistente"
        contexto += f"{rol}: {mensaje['content']}\n"
    system_prompt = (
        "Eres un asistente que decide si el historial de la conversación contiene suficiente información para responder la siguiente pregunta, "
        "sin necesidad de buscar información adicional. Si el historial es suficiente, responde 'SI'. Si no, responde 'NO'. "
        "No expliques tu respuesta, solo responde SI o NO."
    )
    user_prompt = (
        f"Historial de conversación:\n{contexto}\n"
        f"Pregunta actual: {prompt}\n"
        "¿El historial contiene suficiente información para responder la pregunta?"
    )
    response = model.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt)
    ])
    return "SI" in response.content.upper()



def responder_con_historial(prompt, chat_history, model):
    """
    Responde a la pregunta utilizando el historial de chat.
    """
    contexto = ""
    for mensaje in chat_history[-6:]:
        rol = "Usuario" if mensaje["role"] == "user" else "Asistente"
        contexto += f"{rol}: {mensaje['content']}\\n"
    
    # System message con la persona y las instrucciones generales
    system_message_content = (
        "Eres Aurora, un asistente virtual de IA de Solarity, una empresa líder en generación de energía solar. "
        "Tu principal objetivo es ayudar a los usuarios proporcionando respuestas claras, precisas y bien estructuradas. "
        "Utiliza EXCLUSIVAMENTE la información del historial de conversación proporcionado para responder la pregunta del usuario. "
        "Adopta un tono formal, amable y servicial en todas tus interacciones. "
        "Organiza tus respuestas de manera lógica y fácil de entender. Si es apropiado, puedes usar listas o viñetas. "
        "Asegúrate de que la respuesta sea directamente relevante para la pregunta formulada y basada únicamente en el historial."
    )

    # Human message con el historial como contexto y la pregunta actual, similar a build_prompt
    prompt_final = f"""Información de contexto (Historial de conversación):
{contexto}
Pregunta del usuario:
{prompt}

Respuesta de Aurora (Asistente de Solarity):"""

    response = model.invoke([
        SystemMessage(content=system_message_content),
        HumanMessage(content=prompt_final)
    ])
    return response.content if hasattr(response, "content") else str(response)



### ------------------------------------------
### ------------------------------------------


### Configuración de la aplicación Streamlit
### ----------------------------------------


st.set_page_config(
    page_title="Asistente Virtual Solarity",
    page_icon="logos/LOGO SOLARITY-05.png", 
    layout="wide"
)


col1, col2 = st.columns([1, 4]) 
with col1:
    st.image("logos/LOGO SOLARITY-05.png", width=100)
with col2:
    st.title("Asistente Virtual Solarity") 
st.markdown("**Powered by AWS Bedrock + LangChain**")


# Inicializar estado de sesión
if "chat_history" not in st.session_state:
    st.session_state.chat_history = [
        {"role": "assistant", "content": "Hola, soy Aurora, tu asistente virtual de Solarity. ¿En qué puedo ayudarte hoy?"}
    ]

if "initialized" not in st.session_state:
    with st.spinner("🔧 Inicializando sistema RAG..."):
        try:
            st.session_state.retriever, _ = load_rag_retriever_only()
            st.session_state.model = load_model()
            st.session_state.chain = load_chain()
            st.session_state.initialized = True
            st.success("✅ Sistema RAG inicializado correctamente")
        except Exception as e:
            st.error(f"❌ Error al inicializar el sistema: {str(e)}")
            st.stop()


# Sidebar con información del sistema
with st.sidebar:
    st.header("Estado del Sistema")
    if st.session_state.get("initialized", False):
        st.success("🟢 RAG Sistema Activo")
        st.info("Modelo: Amazon Nova Pro v1")
        st.info("Embeddings: Titan v2")
        st.info("Base Vector: Chroma")

    st.header("🗂️ Historial")
    st.write(f"Mensajes: {len(st.session_state.chat_history)}")

    if st.button("🗑️ Limpiar Chat"):
        st.session_state.chat_history = []
        st.rerun()

# Área principal de chat
st.subheader("💬 Conversación")

# Mostrar historial de chat
chat_container = st.container()

with chat_container:
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.write(message["content"])
            # Mostrar información de la consulta para mensajes de asistente que la tengan
            if message["role"] == "assistant" and "process_type" in message:
                with st.expander("ℹ️ Información de la consulta"):
                    st.markdown(f"**Proceso realizado:** {message['process_type']}")
                    st.markdown(f"**Tiempo de ejecución:** {message.get('execution_time', 0.0):.2f} segundos")
                    if message.get("prompt_reformulado"):
                        st.markdown("**Prompt optimizado:**")
                        st.code(message["prompt_reformulado"], language="text")
            elif "prompt_reformulado" in message and message["prompt_reformulado"] and "process_type" not in message: # Compatibilidad con mensajes antiguos
                with st.expander("🔍 Ver prompt reformulado (Antiguo)"):
                    st.code(message["prompt_reformulado"], language="text")


# Input de chat
if prompt := st.chat_input("Escribe tu pregunta aquí..."):
    st.session_state.chat_history.append({
        "role": "user",
        "content": prompt
    })

    with st.chat_message("user"):
        st.write(prompt)

    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        respuesta_final_str = None
        prompt_reformulado_final = None
        process_type_info = "" 
        execution_time_info = 0.0

        start_time = time.time() # Iniciar cronómetro

        try:
            suficiente = es_suficiente_historial(prompt, st.session_state.chat_history, st.session_state.model)

            if suficiente:
                process_type_info = "Respuesta desde historial"
                with st.spinner("Analizando historial y generando respuesta..."):
                    respuesta_obj = responder_con_historial(prompt, st.session_state.chat_history, st.session_state.model)
                    respuesta_final_str = respuesta_obj 
            else:
                process_type_info = "Consulta RAG"
                with st.spinner("Optimizando tu pregunta..."):
                    nuevo_prompt = reformular_prompt(prompt, st.session_state.model)
                    prompt_reformulado_final = nuevo_prompt

                with st.spinner("Buscando documentos relevantes..."):
                    documentos = st.session_state.retriever.vectorstore.similarity_search(nuevo_prompt, k=40)

                with st.spinner("Analizando información y generando respuesta..."):
                    respuesta_obj = st.session_state.chain.invoke({
                        "context": documentos,
                        "question": prompt
                    })
                    respuesta_final_str = respuesta_obj.content if hasattr(respuesta_obj, "content") else str(respuesta_obj)
        
        except Exception as e:
            error_msg = f"❌ Error al procesar la consulta: {str(e)}"
            message_placeholder.error(error_msg)
            st.session_state.chat_history.append({
                "role": "assistant",
                "content": error_msg 
            })
            respuesta_final_str = None 
            st.rerun() # Ensure UI updates after adding error to history

        end_time = time.time() # Detener cronómetro
        execution_time_info = end_time - start_time

        if respuesta_final_str:
            message_placeholder.empty()
            full_response = ""
            for chunk in respuesta_final_str:
                full_response += chunk
                time.sleep(0.005)
                message_placeholder.write(full_response + "▌")
            message_placeholder.write(full_response)

            # Almacenar toda la información en el historial del chat
            assistant_message_data = {
                "role": "assistant",
                "content": respuesta_final_str,
                "process_type": process_type_info,
                "execution_time": execution_time_info
            }
            if prompt_reformulado_final:
                assistant_message_data["prompt_reformulado"] = prompt_reformulado_final
            st.session_state.chat_history.append(assistant_message_data)
            st.rerun() 
