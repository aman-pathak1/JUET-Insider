import chromadb

client = chromadb.PersistentClient(
    path="data/processed/juet_chroma_db"
)

collection = client.get_collection("juet_college_knowledge")

print("Total vectors:", collection.count())