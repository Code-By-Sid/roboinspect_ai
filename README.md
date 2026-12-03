# RoboInspect AI
### Industrial Robotic Arm Vision & Data Intelligence System

RoboInspect AI is an AI-powered industrial robotic arm inspection system that combines computer vision, deep learning, and Retrieval-Augmented Generation (RAG) to analyze robotic arm images and audit dataset quality.

The project uses Grounding DINO for object detection, a custom CNN built with PyTorch for component classification, and an LLM-powered auditor using Qdrant and Ollama to answer questions about dataset statistics and training results.

---

## Project Objectives

- Collect industrial robotic arm images automatically.
- Detect robotic arm components using an open-source foundation model.
- Generate annotations in COCO JSON format.
- Apply image preprocessing and data augmentation.
- Build a custom CNN from scratch using PyTorch.
- Train and evaluate the classification model.
- Implement a RAG-based dataset auditor.
- Use Python tools to calculate exact dataset statistics.

---

## Project Architecture

The project is divided into three main phases.

### Phase 1: Data Engineering and Computer Vision

1. Image collection using Playwright.
2. Image cleaning and duplicate removal.
3. Object detection using Grounding DINO.
4. COCO annotation generation.
5. Image augmentation using OpenCV.
6. Bounding box geometry validation.

### Phase 2: Deep Learning

1. Custom PyTorch Dataset.
2. DataLoader implementation.
3. Custom CNN architecture from scratch.
4. Training and validation split.
5. Manual training loop.
6. Loss calculation using CrossEntropyLoss.
7. Learning rate scheduling.
8. Early stopping.
9. Model evaluation and confusion matrix.
10. TensorBoard training visualization.

### Phase 3: LLM and Agentic AI

1. COCO annotation and training metrics ingestion.
2. Text chunk generation.
3. Embedding generation using Sentence Transformers.
4. Vector storage using Qdrant.
5. Relevant information retrieval using RAG.
6. Local LLM integration using Ollama and Qwen.
7. Python tool calling for exact calculations.

---

## Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Image Collection | Playwright |
| Computer Vision | OpenCV |
| Object Detection | Grounding DINO |
| Deep Learning | PyTorch |
| Data Processing | NumPy, Pandas |
| Dataset Format | COCO JSON |
| Model Evaluation | Scikit-learn |
| Visualization | TensorBoard |
| Embeddings | Sentence Transformers |
| Vector Database | Qdrant |
| LLM | Qwen2.5 3B |
| Local LLM Runtime | Ollama |
| API Communication | Requests |

---

## Project Structure

```text
roboinspect_ai/
│
├── data/
│   ├── raw/
│   ├── cleaned/
│   ├── augmented/
│   │
│   ├── annotations/
│   │   ├── instances.json
│   │   ├── instances_augmented.json
│   │   └── audit_data.json
│   │
│   └── qdrant_db/
│
├── models/
│   └── best_robot_cnn.pth
│
├── runs/
│   └── robot_training/
│
├── src/
│   ├── collect_and_annotate.py
│   ├── augment_dataset.py
│   ├── validate_augmented.py
│   ├── dataset.py
│   ├── model.py
│   ├── split_dataset.py
│   ├── train.py
│   ├── evaluate.py
│   ├── prepare_audit_data.py
│   ├── ingest_audit.py
│   └── llm_auditor.py
│
├── requirements.txt
└── README.md
```

*Note: The structure above shows the main project files. Adjust filenames if your local scripts use different names.*

---

## Installation and Setup

### 1. Clone the Repository

```bash
git clone <your-private-github-repository-url>
cd roboinspect_ai
```

### 2. Create Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Install and Configure Ollama

Download Ollama from:

https://ollama.com/

Download the Qwen model:

```bash
ollama pull qwen2.5:3b
```

Check installed models:

```bash
ollama list
```

Make sure the Ollama service is running before using the LLM auditor.

---

## Execution Guide

Run commands from the `src` directory unless otherwise specified.

### Phase 1: Data Collection and Annotation

Collect robotic arm images using Playwright and generate object annotations using Grounding DINO.

```bash
python collect_and_annotate.py --collect --pages ../sources.txt
```
<img width="1472" height="590" alt="image" src="https://github.com/user-attachments/assets/ac3ec510-b301-4a7c-9ee2-3b789906570d" />


Clean and raw the collected images:

```bash
python clean_dataset.py
```
<img width="1473" height="1020" alt="image" src="https://github.com/user-attachments/assets/00f51d60-62c3-4c21-8621-64dd12876c8b" />

<img width="1468" height="977" alt="image" src="https://github.com/user-attachments/assets/35dfada1-5d3f-41bf-8a6f-ca53f029d7f5" />


Generate Annotate of Collected images:

```bash
python phase1_collect_annotate.py --annotate
```
<img width="1486" height="965" alt="image" src="https://github.com/user-attachments/assets/b47c55cc-3229-4da7-9e8a-12edafe8d172" />



Validate the augmented dataset:

```bash
python validate_augmented.py
```
<img width="1485" height="987" alt="image" src="https://github.com/user-attachments/assets/ea071ebd-15f6-413c-9496-23fddecc6c68" />

visualize:

```bash
python visualize_annotations.py
```

**Output:**
- Cleaned robotic arm images.
- COCO JSON annotations.
- Augmented images.
- Updated bounding box coordinates.
  <img width="1920" height="1440" alt="robot_0001" src="https://github.com/user-attachments/assets/d1b38312-4c7a-42dd-a00d-43cb1bc75a3c" />
  <img width="1280" height="960" alt="robot_0002" src="https://github.com/user-attachments/assets/1b8ece97-e331-45e2-957a-e97e05d24fe9" />
  <img width="1280" height="970" alt="robot_0003" src="https://github.com/user-attachments/assets/2f4436ae-db38-48cf-823e-839b260a97b7" />




### Phase 2: Deep Learning Model

Prepare the dataset:

```bash
python dataset.py
```
<img width="1468" height="985" alt="image" src="https://github.com/user-attachments/assets/c18cd0e2-1ddb-4a3b-91c4-bdb310897975" />


Create the training and validation split:

```bash
python split_dataset.py
```
<img width="1472" height="977" alt="image" src="https://github.com/user-attachments/assets/ef54f279-e27e-499b-b589-a167beb7f4aa" />


Train the custom CNN:

```bash
python train.py
```
<img width="1468" height="621" alt="image" src="https://github.com/user-attachments/assets/04e32b68-9172-4158-85bb-704e2f0a8e68" />


Evaluate the model:

```bash
python evaluate.py
```
<img width="1471" height="695" alt="image" src="https://github.com/user-attachments/assets/9e6bdaa4-33bd-49bf-9c27-6dfda5b921fc" />


**Output:**
- Trained CNN model.
- Training and validation metrics.
- Classification report.
- Confusion matrix.
- TensorBoard logs.

To view TensorBoard:

```bash
tensorboard --logdir=runs/robot_training
```

Open:

http://localhost:6006

### Phase 3: RAG-Based LLM Auditor

Prepare dataset audit information:

```bash
python prepare_audit_data.py
```
<img width="1471" height="967" alt="image" src="https://github.com/user-attachments/assets/af6430f3-e39c-460c-acf7-c139fa7b2bfa" />

Generate embeddings and store them in Qdrant:

```bash
python ingest_audit.py
```
<img width="1472" height="1026" alt="image" src="https://github.com/user-attachments/assets/edc46b24-23f9-452c-8013-c3f24c71c332" />


Start the LLM auditor:

```bash
python llm_auditor.py Which component has the highest number of annotations?
```


Other example queries:

```bash
python llm_auditor.py Show the annotation distribution of all components.
```

```bash
python llm_auditor.py Find small bounding boxes in the dataset.
```

```bash
python llm_auditor.py What are the training metrics?
```

<img width="1460" height="842" alt="image" src="https://github.com/user-attachments/assets/195865b0-362e-47e5-8cde-0b7c6b703900" />


---

## RAG and Agentic AI Features

The RoboInspect AI auditor combines vector retrieval with Python tool calling.

### RAG Pipeline

```text
COCO JSON + Training Metrics
          |
          v
     Text Chunking
          |
          v
Sentence Transformer
          |
          v
    Text Embeddings
          |
          v
    Qdrant Database
          |
          v
   Similarity Search
          |
          v
    Relevant Context
          |
          v
      Qwen LLM
          |
          v
     Final Answer
```

### Available Python Tools

| Tool | Description |
|---|---|
| get_component_distribution | Calculates annotation counts for each component. |
| find_small_bounding_boxes | Finds bounding boxes below a specified image-area ratio. |
| get_bbox_statistics | Calculates normalized bounding box area statistics. |
| get_training_metrics | Retrieves saved training metrics. |

The LLM can request these tools when exact numerical calculations are required.

---

## Dataset Information

The current augmented dataset contains:

- Total images: 573
- Total annotations: 5,775
- Annotated component classes: 2

### Component Distribution

| Component | Annotation Count |
|---|---:|
| robot_arm | 4,668 |
| gripper | 1,107 |
| robot_joint | 0 |
| robot_link | 0 |
| end_effector | 0 |
| robot_base | 0 |
| tool_flange | 0 |
| **Total** | **5,775** |

The current annotations are concentrated in the robot_arm and gripper classes. This class imbalance is an important limitation and should be considered when interpreting classification results.

---

## Model Evaluation

The custom CNN is trained using PyTorch and evaluated using Scikit-learn.

Evaluation includes:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix

The initial evaluation showed that the model predicted the robot_arm class for all validation samples. Although the reported accuracy was 80%, the model did not correctly identify the gripper class.

This highlights the need for improved class coverage, balanced training data, and further model tuning.

---

## Future Improvements

- Improve annotation coverage for all seven component classes.
- Reduce class imbalance.
- Improve classification performance.
- Add segmentation masks using Segment Anything Model (SAM).
- Improve training metrics visualization.
- Add more RAG tools for advanced dataset auditing.
- Build a web dashboard for interactive robotic arm inspection.

---

## Limitations

- The dataset currently has annotations for only two component classes.
- The CNN classification results require further improvement.
- Training and inference performance may be slower on CPU.
- The auditor can only report training metrics that have been saved and made available to it.
- Detection quality depends on image quality and Grounding DINO prompts.

---

## Conclusion

RoboInspect AI demonstrates an end-to-end AI workflow combining automated image collection, foundation-model-based object detection, custom deep learning, and agentic RAG-based dataset auditing.

The project aims to provide an intelligent approach to robotic arm component analysis and dataset quality inspection.

---


## Optional skills extensions

### Gemini API

Set `GEMINI_API_KEY` in your environment and run:

```bash
python gemini_auditor.py "Summarize the dataset health" --coco ../data/annotations/instances.json --metrics ../runs/robot_cnn/metrics.json
```

Gemini is optional and uses an API free tier only if available for your account/model. Do not send private company data without approval.

### Qwen with vLLM

Install vLLM in a compatible Linux/CUDA environment and serve a Qwen model using its OpenAI-compatible server, for example:

```bash
vllm serve Qwen/Qwen2.5-3B-Instruct --host 0.0.0.0 --port 8000
```

The included auditor currently uses Ollama's `/api/chat` tool-call format. To use vLLM, replace that request with the OpenAI-compatible `/v1/chat/completions` client and point it to `http://localhost:8000/v1`.

### LoRA fine-tuning

Create `data/lora_examples.jsonl` with curated, correct question/context/answer examples, then run `python lora_finetune.py`. The script is optional and should be used only after you have a working dataset and reliable baseline answers.



## Author

**Siddhesh More**

**Project:** RoboInspect AI – Industrial Robotic Arm Vision & Data Intelligence System
