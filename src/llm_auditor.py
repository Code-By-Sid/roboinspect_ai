"""Phase 3: local RAG auditor with Qdrant + Ollama Qwen tool calling.
Ollama is a convenient local route; vLLM can expose the same OpenAI-compatible API.
"""

import argparse
import json
import os
from pathlib import Path

import requests
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer


ROOT = Path(__file__).resolve().parents[1]

COCO_DEFAULT = ROOT / "data" / "annotations" / "instances_augmented.json"
METRICS_DEFAULT = ROOT / "runs" / "metrics.json"
DB_DIR = ROOT / "data" / "qdrant_db"

COLLECTION = "roboinspect_audit"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"


def load_data(coco_path, metrics_path):
    with open(coco_path, "r", encoding="utf-8") as f:
        coco = json.load(f)

    metrics = {}

    if Path(metrics_path).exists():
        with open(metrics_path, "r", encoding="utf-8") as f:
            metrics = json.load(f)

    return coco, metrics


def component_distribution(coco):
    categories = {
        item["id"]: item["name"]
        for item in coco.get("categories", [])
    }

    counts = {
        name: 0
        for name in categories.values()
    }

    for ann in coco.get("annotations", []):
        name = categories.get(ann["category_id"], "unknown")
        counts[name] = counts.get(name, 0) + 1

    return counts


def small_boxes(coco, ratio_limit=0.01):
    images = {
        item["id"]: item
        for item in coco.get("images", [])
    }

    result = []

    for ann in coco.get("annotations", []):
        image = images.get(ann["image_id"])

        if image is None:
            continue

        _, _, width, height = ann["bbox"]

        image_area = max(
            1,
            image["width"] * image["height"]
        )

        ratio = (width * height) / image_area

        if ratio < ratio_limit:
            result.append({
                "annotation_id": ann["id"],
                "image_id": ann["image_id"],
                "area_ratio": round(ratio, 6)
            })

    return {
        "ratio_limit": ratio_limit,
        "small_box_count": len(result),
        "annotations": result
    }


def bbox_statistics(coco):
    images = {
        item["id"]: item
        for item in coco.get("images", [])
    }

    values = []

    for ann in coco.get("annotations", []):
        image = images.get(ann["image_id"])

        if image is None:
            continue

        _, _, width, height = ann["bbox"]

        image_area = max(
            1,
            image["width"] * image["height"]
        )

        ratio = (width * height) / image_area
        values.append(ratio)

    if not values:
        return {
            "count": 0,
            "min": None,
            "max": None,
            "mean": None
        }

    return {
        "count": len(values),
        "min": round(min(values), 6),
        "max": round(max(values), 6),
        "mean": round(sum(values) / len(values), 6)
    }


def build_chunks(coco, metrics):
    chunks = []

    summary = {
        "image_count": len(coco.get("images", [])),
        "annotation_count": len(coco.get("annotations", [])),
        "categories": coco.get("categories", [])
    }

    chunks.append(
        "Dataset summary: " + json.dumps(summary)
    )

    distribution = component_distribution(coco)

    chunks.append(
        "Annotation class distribution: "
        + json.dumps(distribution)
    )

    chunks.append(
        "Bounding box area statistics: "
        + json.dumps(bbox_statistics(coco))
    )

    chunks.append(
        "Training metrics: " + json.dumps(metrics)
    )

    annotations_by_image = {}

    for ann in coco.get("annotations", []):
        image_id = ann["image_id"]

        if image_id not in annotations_by_image:
            annotations_by_image[image_id] = []

        annotations_by_image[image_id].append(ann)

    for image in coco.get("images", []):
        image_annotations = annotations_by_image.get(
            image["id"], []
        )

        image_record = {
            "image": image,
            "annotations": image_annotations[:25]
        }

        chunks.append(
            "Image record: " + json.dumps(image_record)
        )

    return chunks


def make_vector_store(chunks):
    client = QdrantClient(
        path=str(DB_DIR)
    )

    embedder = SentenceTransformer(
        EMBEDDING_MODEL
    )

    vectors = embedder.encode(
        chunks,
        normalize_embeddings=True
    ).tolist()

    if client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)

    client.create_collection(
        collection_name=COLLECTION,
        vectors_config=models.VectorParams(
            size=len(vectors[0]),
            distance=models.Distance.COSINE
        )
    )

    points = []

    for i, chunk in enumerate(chunks):
        points.append(
            models.PointStruct(
                id=i,
                vector=vectors[i],
                payload={
                    "text": chunk,
                    "source": "COCO dataset and training metrics"
                }
            )
        )

    client.upsert(
        collection_name=COLLECTION,
        points=points
    )

    return client, embedder


def retrieve(client, embedder, question, limit=4):
    vector = embedder.encode(
        question,
        normalize_embeddings=True
    ).tolist()

    results = client.query_points(
        collection_name=COLLECTION,
        query=vector,
        limit=limit
    ).points

    return [
        result.payload["text"]
        for result in results
    ]


def run_auditor(question, coco, metrics, context):
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_component_distribution",
                "description": "Calculate exact annotation counts by component class.",
                "parameters": {
                    "type": "object",
                    "properties": {}
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "find_small_bounding_boxes",
                "description": "Find bounding boxes smaller than a fraction of image area.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "ratio_limit": {
                            "type": "number",
                            "description": "Maximum fraction of image area.",
                            "default": 0.01
                        }
                    }
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "get_bbox_statistics",
                "description": "Calculate exact normalized bounding box area statistics.",
                "parameters": {
                    "type": "object",
                    "properties": {}
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "get_training_metrics",
                "description": "Return saved model training metrics.",
                "parameters": {
                    "type": "object",
                    "properties": {}
                }
            }
        }
    ]

    system = (
        "You are RoboInspect AI, an industrial robotic-arm dataset auditor. "
        "Use Python tools whenever exact numerical calculations are requested. "
        "Use retrieved context to answer dataset questions. "
        "Never invent missing training metrics. "
        "Explain findings in simple English."
    )

    messages = [
        {
            "role": "system",
            "content": system
        },
        {
            "role": "user",
            "content": (
                "Retrieved dataset context:\n"
                + "\n".join(context)
                + "\n\nQuestion: "
                + question
            )
        }
    ]

    model = os.getenv(
        "OLLAMA_MODEL",
        "qwen2.5:3b"
    )

    url = os.getenv(
        "OLLAMA_URL",
        "http://localhost:11434/api/chat"
    )

    response = requests.post(
        url,
        json={
            "model": model,
            "messages": messages,
            "tools": tools,
            "stream": False
        },
        timeout=(30, 600)
    )

    response.raise_for_status()

    msg = response.json()["message"]

    if msg.get("tool_calls"):
        messages.append(msg)

        for call in msg["tool_calls"]:
            function = call["function"]
            name = function["name"]
            args = function.get("arguments", {})

            if name == "get_component_distribution":
                result = component_distribution(coco)

            elif name == "find_small_bounding_boxes":
                ratio = float(
                    args.get("ratio_limit", 0.01)
                )
                result = small_boxes(coco, ratio)

            elif name == "get_bbox_statistics":
                result = bbox_statistics(coco)

            elif name == "get_training_metrics":
                result = metrics

            else:
                result = {
                    "error": "Unknown tool"
                }

            messages.append({
                "role": "tool",
                "content": json.dumps(result),
                "name": name
            })

        response = requests.post(
            url,
            json={
                "model": model,
                "messages": messages,
                "stream": False
            },
            timeout=(30, 600)
        )

        response.raise_for_status()
        msg = response.json()["message"]

    return msg.get(
        "content",
        "No response from model."
    )


def main():
    parser = argparse.ArgumentParser(
        description="RoboInspect AI - RAG Dataset Auditor"
    )

    parser.add_argument(
        "question",
        nargs="+",
        help="Question about the robotic-arm dataset"
    )

    parser.add_argument(
        "--coco",
        default=str(COCO_DEFAULT)
    )

    parser.add_argument(
        "--metrics",
        default=str(METRICS_DEFAULT)
    )

    args = parser.parse_args()

    if not Path(args.coco).exists():
        raise FileNotFoundError(
            "COCO annotation file not found: " + args.coco
        )

    coco, metrics = load_data(
        args.coco,
        args.metrics
    )

    question = " ".join(args.question)

    print("Building RAG knowledge base...")

    chunks = build_chunks(coco, metrics)

    client, embedder = make_vector_store(chunks)

    print("Retrieving relevant information...")

    context = retrieve(
    client,
    embedder,
    question,
    limit=2)

    print("\nRoboInspect AI Auditor:\n")

    try:
        answer = run_auditor(
            question,
            coco,
            metrics,
            context
        )

        print(answer)

    finally:
        client.close()


if __name__ == "__main__":
    main()
