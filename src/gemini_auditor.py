"""Optional Gemini API auditor. Local Qwen remains the default/offline option."""
import json
import os
from pathlib import Path

from google import genai


def ask_gemini(question, coco_path, metrics_path=None):
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("Set GEMINI_API_KEY to use Gemini API")
    coco = json.loads(Path(coco_path).read_text())
    metrics = {}
    if metrics_path and Path(metrics_path).exists():
        metrics = json.loads(Path(metrics_path).read_text())
    # Send only a compact summary; exact calculations should still use phase3_auditor.py tools.
    summary = {
        "images": len(coco.get("images", [])),
        "annotations": len(coco.get("annotations", [])),
        "categories": coco.get("categories", []),
        "metrics": metrics
    }
    client = genai.Client(api_key=key)
    response = client.models.generate_content(
        model=os.getenv("GEMINI_MODEL", "gemini-2.0-flash"),
        contents="You are RoboInspect AI. Use only this dataset summary and say when data is missing.\n"
                 + json.dumps(summary) + "\nQuestion: " + question
    )
    return response.text


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--coco", default="../data/annotations/instances.json")
    parser.add_argument("--metrics", default="../runs/robot_cnn/metrics.json")
    args = parser.parse_args()
    print(ask_gemini(args.question, args.coco, args.metrics))
