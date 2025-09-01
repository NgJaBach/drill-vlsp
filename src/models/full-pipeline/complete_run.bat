@REM python -m src.models.full-pipeline.faiss
@REM python -m accelerate.commands.launch --module --num_processes=1 src.models.full-pipeline.rerank
python -m src.models.full-pipeline.voting