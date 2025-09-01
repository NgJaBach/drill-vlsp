from datasets import load_dataset
from sentence_transformers import InputExample
from torch.utils.data import DataLoader
import os
import torch
from sentence_transformers import SentenceTransformer, losses
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

def finetuning(dataset_id: str, 
               model_name_or_path="Alibaba-NLP/gte-multilingual-base"):

  dataset = load_dataset("json", data_files=dataset_id, split="train")
  print(f"- Examples look like this: {dataset[0]['set'][0]}")

  train_examples = []
  train_data = dataset['set']
  n_examples = dataset.num_rows

  for i in range(n_examples):
    example = train_data[i]
    train_examples.append(InputExample(texts=[example[0], example[1]]))

  train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=2)

  for epochs in [2]:
      steps_per_epoch = len(train_dataloader)
      total_steps     = steps_per_epoch * epochs
      warmup_steps    = int(0.10 * total_steps)

      model = SentenceTransformer(model_name_or_path, trust_remote_code=True)
      train_loss = losses.MultipleNegativesRankingLoss(model)

      model.fit(
          train_objectives=[(train_dataloader, train_loss)],
          epochs=epochs,
          scheduler="WarmupLinear",
          warmup_steps=warmup_steps,
          optimizer_params={"lr": 2e-5, "eps": 1e-6},
          max_grad_norm=1.0,
          output_path=f"/home/ngjabach/Documents/Bach/drill-vlsp/src/training/models/" + model_name_or_path.rsplit('/', 1)[-1] + f"-E{epochs}" 
          + ("-splitted" if "splitted" in dataset_id else "")
      )

      del model, train_loss
      torch.cuda.empty_cache()

finetuning("drill-vlsp/dataset/processed/finetune_bi/data.jsonl")