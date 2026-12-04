# news-classifier-nlp

An NLP-based news classification system using RNN, LSTM, and GRU architectures to categorize articles into World, Sports, Business, and Sci/Tech.

## Run the training pipeline with Docker

The container runs all six experiments in `src/training/experiment.py`. Before starting, put these files in `data/processed/`:

- `train_stemmed.csv`
- `val_stemmed.csv`
- `test_stemmed.csv`

Each CSV must contain `text` and `label` columns. Build and run the pipeline from the project root:

```sh
docker compose build
docker compose run --rm trainer
```

The `data/`, `models/`, and `results/` directories are mounted from the host, so generated models, the tokenizer, and experiment results persist after the container exits. GloVe embeddings are downloaded on the first run and cached in a Docker volume; that first run requires internet access.
