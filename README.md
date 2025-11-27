# Solarity Knowledge Assistant (Initial Version)

Early, end-to-end prototype of a Retrieval-Augmented Generation (RAG) assistant for Solarity documents. The initial goal is to give the AI access to project knowledge so it can surface real-time information about project characteristics—primarily as a safety measure—making critical details available to teams working on-site. It ingests PDFs, summarizes them with AWS Bedrock, indexes summaries in a local vector store, and serves answers through a Streamlit chat UI.

## What It Does
- Extract PDF content (text, tables, images metadata) into structured chunks.
- Summarize documents with AWS Bedrock Nova Pro (`amazon.nova-pro-v1:0`) via LangChain.
- Embed summaries with AWS Bedrock Titan (`amazon.titan-embed-text-v2:0`) and store them in Chroma (multi-vector: summaries in the vector store, originals in an in-memory docstore).
- Serve a chat interface (Streamlit) that reformulates queries, retrieves top matches, and responds with context-grounded answers.

## Flow (Offline → Online)
1. **Data extraction**: `data_extraction/extract_data.py` reads PDFs into chunk lists (`<name>.pkl`). Input dir: `DATA_INPUT_DIR` (default `../data/OC_data`).
2. **Summarization**: `data_extraction/summarize_chunks.py` consumes the chunks and writes `description_<name>.pkl` (summaries) and `doc_texto_<name>.pkl` (joined text) inside a folder `<name>`.
3. **Vector DB build**: `vector_database/build_vector_db.py` loads those pickles, generates/reuses `doc_ids_<name>.pkl`, embeds with Titan, and persists Chroma to `CHROMA_DIR` (default `./chroma_db`).
4. **Chat app**: `app.py` loads the persisted Chroma DB, reformulates the query, retrieves top matches, and answers with Nova Pro.
5. **Playground**: `vector_database/demo_aurora.py` exposes helper functions (extract, summarize, embed) for interactive testing; no UI.

## Key Tools
- AWS Bedrock (Nova Pro, Titan v2)
- LangChain (`ChatPromptTemplate`, `MultiVectorRetriever`, Bedrock integrations)
- Chroma (local vector store)
- Unstructured (PDF partitioning/chunking)
- Streamlit (chat UI)
- Boto3, Pickle

## Run (high level)
- Ensure AWS credentials/roles can access Bedrock in `us-east-1`.
- Run extraction → summarization → vector build in order. Env vars: `DATA_INPUT_DIR`, `CHROMA_DIR`, `CHROMA_COLLECTION`, `EMBEDDING_MODEL_ID`, `CHAT_MODEL_ID`, `AWS_REGION`.
- Start the UI: `streamlit run app.py` (expects the Chroma directory to exist).

## Notes
- This is an initial version; prompts, security, and packaging still need production hardening.
