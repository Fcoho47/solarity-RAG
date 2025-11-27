import os
import pickle
from datetime import datetime
from unstructured.partition.pdf import partition_pdf

# Preguntar nombre base
base_filename = input("¿Cómo quieres llamar al archivo de salida (sin extensión)? ")
pickle_path = f"{base_filename}.pkl"
log_path = f"{base_filename}.log"

# Directorio de entrada configurable por variable de entorno
input_folder = os.environ.get("DATA_INPUT_DIR", os.path.join("..", "data", "OC_data"))

pdf_files = []

# Recorre todos los archivos PDF
for root, dirs, files in os.walk(input_folder):
    for file in files:
        if file.endswith(".pdf"):
            pdf_files.append(os.path.join(root, file))

chunk_list = []

# Reanudar si ya existe un archivo pickle
if os.path.exists(pickle_path):
    with open(pickle_path, "rb") as f:
        chunk_list = pickle.load(f)
    print(f"Se cargaron {len(chunk_list)} archivos previamente procesados.")

start_index = len(chunk_list)

# Procesar con guardado incremental y logging
for i, pdf in enumerate(pdf_files[start_index:], start=start_index):
    print(f"[{i+1}/{len(pdf_files)}] Procesando {pdf}...")

    chunks_i = partition_pdf(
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

    for chunk in chunks_i:
        chunk.metadata.filename = os.path.basename(pdf)

    chunk_list.append(chunks_i)
    print(f"Procesado {pdf}, número de chunks: {len(chunks_i)}")

    # Guardar log con fecha y hora
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(log_path, "a", encoding="utf-8") as log_file:
        log_file.write(f"[{now_str}] Procesado: {os.path.basename(pdf)} ({len(chunks_i)} chunks)\n")

    # Guardado incremental cada 10 archivos
    if (i + 1) % 10 == 0 or (i + 1) == len(pdf_files):
        with open(pickle_path, "wb") as f:
            pickle.dump(chunk_list, f)
        print(f"Guardado incremental en '{pickle_path}' tras {i+1} archivos.")

print("Procesamiento completado.")
