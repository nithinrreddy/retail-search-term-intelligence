# Running and hosting the demo

Three ways to run the app, from simplest to public. None needs paid infrastructure.

## 1. Locally (Windows, macOS or Linux)

Needs Python 3.11+ and the model files in `artifacts/serving/` (not in git: the TF-IDF file is 3.6 MB and is rebuilt by `python -m searchguard.serving.export_model`; the DistilBERT folder is the 268 MB checkpoint trained in `notebooks/phase2_colab.ipynb`).

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements/base.txt -r requirements/serving.txt
pip install -e . --no-deps
# optional, to serve DistilBERT on CPU:
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install transformers

python -m searchguard.serving.check_demo           # regression check of the demo scenarios
uvicorn searchguard.serving.app:app --port 8000    # demo: http://127.0.0.1:8000  results: /experiments  API: /docs
```

`artifacts/serving/distilbert/` must contain `config.json`, `model.safetensors`, `tokenizer.json` and `tokenizer_config.json`. The app checks for each file, checks that the tokenizer lowercases text (the model is uncased), and checks the label order; `/health` reports which models loaded and the SHA-256 prefix of the weights.

## 2. Docker (TF-IDF only, model mounted)

```bash
docker build -t searchguard-api .
docker run -p 8000:8000 -v "$(pwd)/artifacts/serving:/app/artifacts/serving:ro" searchguard-api
```

GitHub Actions builds this image on every push (`.github/workflows/ci.yml`).

## 3. Free public link: Hugging Face Spaces

**Status: prepared, not yet deployed.** The Space folder is assembled and was started locally with the same command the container runs, but building and running it on Hugging Face has not been tested (Hugging Face is not reachable from the environment where this was built).

1. Create a free account at huggingface.co, then **New Space** → name `searchguard` → SDK **Docker** → template **Blank** → hardware **CPU basic (free)** → Create.
2. Build the folder (from the repository root, with the model files in place):
   ```bash
   python deploy/huggingface/prepare_space.py              # add --no-distilbert for a 4 MB TF-IDF-only Space
   ```
3. Push it (needs Git LFS for the model files: https://git-lfs.com):
   ```bash
   git clone https://huggingface.co/spaces/<your-username>/searchguard hf_space
   cp -r build/hf_space/. hf_space/          # Windows: robocopy build\hf_space hf_space /E
   cd hf_space
   git lfs install
   git add .
   git commit -m "SearchGuard demo"
   git push                                  # log in with a Hugging Face access token (write)
   ```
4. The Space builds (about 5–10 minutes the first time, longer with DistilBERT because PyTorch is installed) and appears at `https://huggingface.co/spaces/<your-username>/searchguard`.

Free Spaces sleep after a period without visitors and take a minute to wake up. Only put the link on a résumé after opening it yourself and checking that `/health` lists the models you expect.

**Licences:** ESCI (Apache-2.0) and `distilbert-base-uncased` (Apache-2.0) allow redistribution of the fine-tuned model with attribution, which the Space README provides via the repository link. This repository itself has no licence file yet; choose one before inviting reuse.
