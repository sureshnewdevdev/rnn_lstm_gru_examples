import chromadb

# Create local persistent ChromaDB database
client = chromadb.PersistentClient(path="./my_chroma_db")

# Create or get collection
collection = client.get_or_create_collection(name="student_notes")

# Insert documents
collection.add(
    documents=[
        "Python is a programming language.",
        "ChromaDB is a vector database.",
        "RAG means Retrieval Augmented Generation.",
        "Swapna is in USA for higher Salary."
    ],
    ids=["doc1", "doc2", "doc3", "doc4"]
)

# Search
results = collection.query(
    query_texts=["Where I get high Salary?"],
    n_results=1
)
print("******************************************")
print(results)
print("******************************************")
