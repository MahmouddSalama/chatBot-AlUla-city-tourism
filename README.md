# ChatBot AlUla — City Tourism Chatbot

## Project Overview
- **Description:** ChatBot AlUla is an Arabic-focused chatbot trained to answer questions about the city of AlUla. It combines a retrieval-style TF-IDF similarity check with a seq2seq neural response generator for matched queries.
- **Repository layout:**
  - **`deploy/`**: deployment scripts and model loader ([deploy/api.py](deploy/api.py), [deploy/load_model.py](deploy/load_model.py))
  - **`model.h5`**: trained model weights used by the seq2seq generator ([model.h5](model.h5))
  - **`tokenizer`**, **`vectorizer`**, **`question_vectors`**: supporting artifacts saved via `joblib`
  - **`model.ipynb`**: notebook used during model development
  - **`data/`**: source data files (questions/answers)

## Key Components
- **Retrieval (TF-IDF + cosine similarity):** uses `vectorizer` and `question_vectors`. Queries are vectorized and compared against stored question vectors; the best match's similarity is used to decide whether to generate a response or return a fallback message.
- **Generator (seq2seq model):** a Keras encoder-decoder model loaded from `model.h5`. The model uses embeddings and GRU layers (bidirectional encoder, single-layer decoder) and maps sequences back to text via the `tokenizer`.

## Model Architecture (as implemented in `deploy/load_model.py`)
- **Vocabulary size:** 913
- **Max sequence length:** 99
- **Encoder:** Embedding -> Bidirectional GRU (256 units each) -> concatenated encoder state
- **Decoder:** Embedding -> GRU (512 units, uses encoder state as initial state) -> Dense (vocab_size, softmax)
- Model weights are loaded from `model.h5` at startup.

## Prerequisites
- Python 3.8+ recommended
- pip packages:

```bash
pip install flask tensorflow scikit-learn joblib numpy
```

Notes:
- If using a GPU, install a compatible `tensorflow` build for your CUDA/cuDNN stack.
- Memory usage can be significant when loading large models in TensorFlow.

## Setup
1. Ensure the following files are in the repository root (same directory as `deploy/`):
   - `model.h5`
   - `tokenizer` (joblib file)
   - `vectorizer` (joblib file)
   - `question_vectors` (joblib file)
2. Install dependencies (see Prerequisites).
3. (Optional) Create a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt  # if you create one
```

## Running the API (Development)
- The simple Flask API is provided in [deploy/api.py](deploy/api.py). It loads `deploy/load_model.py` to get the model and exposes endpoints.

Start the server (default port 5000):

```bash
python deploy/api.py
```

Endpoints:
- `GET /` — health check, returns a simple "Hello world" string.
- `POST /predict` — expects form field `txt` (the user question in Arabic). Returns JSON with keys `text` and `uid`.

Example curl request:

```bash
curl -X POST -F "txt=ما هي اهم المعالم في العلا؟" http://127.0.0.1:5000/predict

# Example response
# {"text":"...response text...","uid":"bot"}
```

## How Responses Are Produced
1. The function `chatbot_response(user_question)` (in `deploy/load_model.py`) first checks for two simple hard-coded greetings:
   - `"مرحبا"` → returns a friendly Arabic greeting.
   - `"السلام عليكم"` → returns a greeting.
2. Otherwise, it vectorizes the `user_question` with the loaded `vectorizer` and computes cosine similarities against `question_vectors`.
3. If the highest similarity exceeds the threshold (default 0.7), the code calls `chatbot_response2(user_question)` which runs the seq2seq generator to produce a textual reply.
4. If similarity is below the threshold, it returns the fallback Arabic message: "عذراً : أنا لا أفهم سؤالك , من فضلك اسألنى سؤال متعلق بمدينة العلا".

## Customization
- Adjust the similarity threshold by editing the `similarity_threshold` parameter in `chatbot_response()`.
- Change port, debug mode, or host in `deploy/api.py` when calling `app.run()`.
- To retrain or modify the seq2seq model, use `model.ipynb` as a starting point.

## Deployment Notes
- For production, run the Flask app behind a production WSGI server (e.g., Gunicorn or uWSGI) and place it behind a reverse proxy (NGINX).
- Ensure the model artifacts are accessible to the process user and that file paths are correct.
- Consider disabling `debug=True` in production inside `deploy/api.py`.

Example Gunicorn run (single process):

```bash
gunicorn -w 1 -b 0.0.0.0:8000 deploy.api:app
```

## Troubleshooting
- If you see `joblib` load errors: verify the `tokenizer`, `vectorizer`, and `question_vectors` files are present and not corrupted.
- If TensorFlow fails to load `model.h5`: check TensorFlow version compatibility with the model, and confirm `model.h5` is the correct weights file.
- If predictions are degenerate (repeated tokens or empty), check that the `tokenizer` used at inference matches the one used during training and that `max_seq_length` and `vocab_size` values are consistent.

## Files of Interest
- `deploy/api.py` — Flask API server ([deploy/api.py](deploy/api.py))
- `deploy/load_model.py` — model and response logic ([deploy/load_model.py](deploy/load_model.py))
- `model.h5` — model weights ([model.h5](model.h5))
- `tokenizer`, `vectorizer`, `question_vectors` — `joblib` serialized artifacts

## Next Steps / Improvements
- Add a `requirements.txt` file for reproducible installs.
- Add Dockerfile and docker-compose for containerized deployment.
- Add unit tests for the API endpoints and model-loading logic.
- Add logging and metrics (latency, errors, request counts).

## License & Contact
- License: add your preferred license file (e.g., `LICENSE`).
- Author / Maintainer: add contact details or a `MAINTAINER.md` file if desired.

---

If you want, I can also:
- create a `requirements.txt` with exact package pins,
- add a `Dockerfile` and `docker-compose.yml`, or
- add a minimal test that exercises `/predict`.
