
import json
from pathlib import Path
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient, models

ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = ROOT / "data" / "annotations" / "audit_data.json"
DB_DIR = ROOT / "data" / "qdrant_db"

with open(INPUT_FILE, "r", encoding="utf-8") as f:
    data = json.load(f)

documents = []

documents.append(
    "RoboInspect AI dataset contains "
    + str(data["total_images"])
    + " images and "
    + str(data["total_annotations"])
    + " object annotations."
)

for name, values in data["classes"].items():
    document = (
        "Component class: " + name
        + ". Annotation count: "
        + str(values["annotation_count"])
        + ". Average bounding box area: "
        + str(round(values["average_bbox_area"], 2))
        + " pixels."
    )

    documents.append(document)

model = SentenceTransformer("all-MiniLM-L6-v2")

embeddings = model.encode(documents)

client = QdrantClient(path=str(DB_DIR))

collection_name = "roboinspect_audit"

if client.collection_exists(collection_name):
    client.delete_collection(collection_name)

client.create_collection(
    collection_name=collection_name,
    vectors_config=models.VectorParams(
        size=embeddings.shape[1],
        distance=models.Distance.COSINE
    )
)

points = []

for i, document in enumerate(documents):
    points.append(
        models.PointStruct(
            id=i,
            vector=embeddings[i].tolist(),
            payload={
                "text": document,
                "source": "audit_data.json"
            }
        )
    )

client.upsert(
    collection_name=collection_name,
    points=points
)

print("Documents created:", len(documents))
print("Embedding dimensions:", embeddings.shape[1])
print("Qdrant collection:", collection_name)
print("RAG data stored successfully")

client.close()
