from sentence_transformers.cross_encoder import CrossEncoder, losses, CrossEncoderTrainer
from sentence_transformers.cross_encoder.training_args import CrossEncoderTrainingArguments
from datasets import load_dataset
import torch
import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)
import os
# os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

model = CrossEncoder(
    # "jinaai/jina-reranker-v2-base-multilingual",
    'namdp-ptit/ViRanker',
    model_kwargs={
        "torch_dtype": torch.bfloat16,
        "low_cpu_mem_usage": True
    },
    trust_remote_code=True,
)

tok = model.tokenizer
tok.model_max_length = 512
# tok.model_max_length = tok.model_max_length

# loss = losses.CachedMultipleNegativesRankingLoss(
#         model,
#         mini_batch_size=1
# )

loss = losses.LambdaLoss(model, mini_batch_size=1)

args = CrossEncoderTrainingArguments(
    per_device_train_batch_size=1,
    learning_rate=2e-5,
    weight_decay=0.01,
    fp16=False,
    bf16=True,
    gradient_accumulation_steps=2,
    max_grad_norm=1.0,
    warmup_ratio=0.05,

    eval_strategy="no",
    save_strategy="epoch",
    logging_strategy="epoch",
)
# def pairwise(epochs: list[int]):
#     dataset = load_dataset("json", data_files="/home/ngjabach/Documents/Bach/drill-vlsp/dataset/processed/finetune_cross/data.jsonl", split="train")
#     train_dataset = dataset.rename_columns({"query": "text_1", "positive": "text_2"})
#     for num_epochs in epochs:
#         args.num_train_epochs = num_epochs
#         args.warmup_steps = int(len(train_dataset) * num_epochs * 0.1)
#         trainer = CrossEncoderTrainer(
#             model=model,
#             train_dataset=train_dataset,
#             loss=loss,
#             args=args
#         )
#         trainer.train()
#         trainer.save_model(f'/home/ngjabach/Documents/Bach/drill-vlsp/src/training/models/viranker-e{num_epochs}-pairwise')

def triplet():
    train_dataset = load_dataset("json", data_files="dataset/processed/finetune_cross/data-triplet.jsonl", split="train")
    args.num_train_epochs = 2
    args.output_dir = "src/training/models/viranker-attempt3"
    trainer = CrossEncoderTrainer(
        model=model,
        train_dataset=train_dataset,
        loss=loss,
        args=args
    )
    trainer.train()

# pairwise([11, 17])
triplet()

# CUDA_VISIBLE_DEVICES=0,1 accelerate launch src/training/finetune_cross.py && CUDA_VISIBLE_DEVICES=0,1 python -m accelerate.commands.launch --module --num_processes=2 src.models.phase2.rerank_test