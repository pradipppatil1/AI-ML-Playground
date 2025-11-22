# Expert Knowledge Worker RAG Project:

This project demonstrates the end-to-end development of a **Retrieval Augmented Generation (RAG)** agent using LangChain, designed to serve as an **Expert Knowledge Worker** for **Insurance LLM**, an Insurance Technology company .

## I. Project Goal and Core Strategy

* **Objective:** To build a high-accuracy, low-cost question-answering agent grounded in proprietary company documentation (contracts, product specs).
* **Business Constraint:** The solution must be low-cost, leading to the selection of **`gpt-4o-mini`** as the core Generative LLM .
* **Strategy:** RAG provides a quick-to-market, cost-effective way to adapt a general LLM to a specific, domain-expert role by supplying relevant context from the knowledge base.

## II. Technical Stack and Architecture

| Component | Tool/Model | Rationale & Key Feature |
| :--- | :--- | :--- |
| **Generative LLM** | `gpt-4o-mini` | Selected for **low operational cost** while maintaining strong performance. |
| **Orchestration Framework** | **LangChain** | Used for managing the RAG pipeline: document loading, chunking, vector store interaction, and conversational memory. |
| **Embedding Model** | `OpenAIEmbeddings` | Converts text chunks into high-dimensional vectors for semantic search. |
| **Vector Store (Primary)** | **ChromaDB** | Open-source, persistent vector database used for indexing the knowledge base (persisted to `./vector_db`) [Source: day3.ipynb]. |
| **Vector Store (Alternative)** | **FAISS** | Facebook AI Similarity Search. Demonstrated the ability to swap out vector stores for deployment flexibility  |
| **User Interface** | **Gradio** | Used for rapid prototyping and deploying a simple chat interface (`gr.ChatInterface`) |

## III. Implementation Timeline (Day-by-Day Breakdown)

### Day 1: Brute-Force RAG 

* **Goal:** Establish a baseline RAG functionality without embeddings.
* **Retrieval:** Used a simple keyword-matching function (`get_relevant_context`) to search for document titles (e.g., "Lancaster") within the user's question.
* **Augmentation:** Appended the full text of matched documents to the user query (`add_context`).
* **Generation:** Used the OpenAI streaming API for the final answer generation.

### Day 2: LangChain Document Preparation

* **Loading:** Used `DirectoryLoader` to ingest all `.md` files from the `knowledge-base/*` directory structure.
* **Metadata:** Implemented custom logic to extract the folder name (e.g., `employees` or `products`) and assign it as the **`doc_type`** metadata field.
* **Chunking:** Utilized `CharacterTextSplitter` with the industry standard configuration:
    * `chunk_size`: **1000**
    * `chunk_overlap`: **200** (Crucial for maintaining context across splits).

### Day 3: Vector Store Creation and Visualization (Chroma) 

* **Indexing:** Created a vector index using `OpenAIEmbeddings` and stored it in a local **Chroma** database (`Chroma.from_documents`), persisted in the `./vector_db` folder.
* **Debugging/Validation:** Used **t-SNE** (T-distributed Stochastic Neighbor Embedding) to reduce the high-dimensional vectors to 3D.
* **Visualization:** Generated a **3D Plotly scatter plot** of the reduced embeddings, colored by the custom `doc_type` metadata, to visually verify that semantically related chunks clustered together.

### Day 4: Conversational RAG Chain

* **Memory:** Integrated **`ConversationBufferMemory`** to store and manage the history of the conversation, allowing the agent to handle follow-up questions.
* **Core Chain:** Implemented the **`ConversationalRetrievalChain`** (from LangChain), which intelligently:
    1.  Takes the current user question and chat history (from memory).
    2.  Formulates an optimized query for the retriever.
    3.  Retrieves the most relevant chunks from the vector store.
    4.  Passes the retrieved context, history, and user question to the LLM (`gpt-4o-mini`) for generation.

### Day 4.5: Vector Store Swapping (FAISS) 

* **Flexibility Demonstration:** Swapped the vector store implementation from Chroma to **FAISS** (`FAISS.from_documents`).
* **Persistence:** Used FAISS's native `save_local` and `load_local` methods to persist the index. This demonstrated mastery of integrating alternative indexing libraries into the LangChain RAG pipeline.

### Day 5: Local Embedding and Final Deployment 

* **Enterprise Consideration (Data Residency):** Provided an option to switch to an **Open-Source Embedding Model** (`HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")`). This addresses critical enterprise concerns around data residency and using proprietary data with external APIs.
* **Visualization Update:** Added a simpler **2D Matplotlib plot** visualization of the t-SNE reduced embeddings.
* **Final Deployment:** Deployed the full `ConversationalRetrievalChain` via `gr.ChatInterface` for the end-user application.

## IV. Key AI/ML Concepts Demonstrated

1.  **Model Types:** Distinction between **Auto-Encoding LLMs** (used for generating static embeddings/vectors, e.g., OpenAI Embeddings) and **Auto-Regressive LLMs** (used for sequential text generation, e.g., `gpt-4o-mini`).
2.  **Chunking Strategy:** Understanding the importance of `chunk_size` (information density) and `chunk_overlap` (contextual bridge) for effective retrieval.
3.  **Vector Space Visualization:** Using **t-SNE** to map high-dimensional vector space into a visual 2D/3D representation to validate the effectiveness of the embedding model in clustering semantically related concepts.
