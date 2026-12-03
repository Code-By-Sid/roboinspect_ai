"""Optional Qwen LoRA SFT on curated RoboInspect question/answer examples.
Prepare JSONL rows with {"instruction": "...", "input": "...", "output": "..."}.
Run only after the RAG + tool-calling system works. GPU strongly recommended.
"""
import argparse
import json
from pathlib import Path

from datasets import Dataset
from peft import LoraConfig, get_peft_model, TaskType
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="../data/lora_examples.jsonl")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--out", default="../models/qwen-roboinspect-lora")
    args = parser.parse_args()
    rows = [json.loads(line) for line in Path(args.data).read_text().splitlines() if line.strip()]
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model)
    config = LoraConfig(task_type=TaskType.CAUSAL_LM, r=8, lora_alpha=16, lora_dropout=0.05,
                        target_modules=["q_proj", "v_proj"])
    model = get_peft_model(model, config)

    def format_row(row):
        text = "### Instruction\n" + row["instruction"] + "\n### Context\n" + row.get("input", "") + "\n### Answer\n" + row["output"]
        tokens = tokenizer(text, truncation=True, max_length=512, padding="max_length")
        tokens["labels"] = tokens["input_ids"].copy()
        return tokens

    dataset = Dataset.from_list(rows).map(format_row, remove_columns=list(rows[0].keys()))
    training_args = TrainingArguments(
        output_dir=args.out, num_train_epochs=2, per_device_train_batch_size=1,
        gradient_accumulation_steps=8, learning_rate=2e-4, logging_steps=5,
        save_strategy="epoch", report_to="none"
    )
    trainer = Trainer(model=model, args=training_args, train_dataset=dataset)
    trainer.train()
    model.save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)
    print("LoRA adapter saved to", args.out)


if __name__ == "__main__":
    main()
