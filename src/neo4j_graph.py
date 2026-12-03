"""Optional Neo4j Community graph ingestion for image-component relationships."""
import json
import os
from pathlib import Path
from neo4j import GraphDatabase


def ingest(coco_file):
    data = json.loads(Path(coco_file).read_text())
    uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    user = os.getenv("NEO4J_USER", "neo4j")
    password = os.environ["NEO4J_PASSWORD"]
    driver = GraphDatabase.driver(uri, auth=(user, password))
    categories = {c["id"]: c["name"] for c in data["categories"]}
    images = {i["id"]: i for i in data["images"]}
    with driver.session() as session:
        session.run("CREATE CONSTRAINT image_id IF NOT EXISTS FOR (i:Image) REQUIRE i.id IS UNIQUE")
        session.run("CREATE CONSTRAINT component_name IF NOT EXISTS FOR (c:Component) REQUIRE c.name IS UNIQUE")
        for image in data["images"]:
            session.run("MERGE (i:Image {id:$id}) SET i.file_name=$name", id=image["id"], name=image["file_name"])
        for ann in data["annotations"]:
            name = categories.get(ann["category_id"], "unknown")
            session.run("MERGE (c:Component {name:$name}) MERGE (i:Image {id:$image_id}) MERGE (i)-[r:CONTAINS {annotation_id:$ann_id}]->(c) SET r.bbox=$bbox, r.area=$area",
                        name=name, image_id=ann["image_id"], ann_id=ann["id"], bbox=ann["bbox"], area=ann.get("area", 0))
    driver.close()
    print("Imported image-component graph to Neo4j")


if __name__ == "__main__":
    ingest(Path(__file__).resolve().parents[1] / "data" / "annotations" / "instances.json")
