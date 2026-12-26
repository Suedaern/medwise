# MEDWISE: Multimodal Medical AI Assistant

Prototype of a multimodal assistant that supports healthcare professionals by combining **medical image classification** with a **large language model**. Developed as a graduation project.

## How it works

1. **Image understanding:** a **Swin Transformer** (`swin_base_patch4_window12_384`, via `timm`) fine-tuned on 38 classes from several public medical imaging collections, covering e.g. bone fractures, lung and colon histopathology, leukaemia, cervical and oral cancer, kidney tumours, breast cancer, lymphoma, brain tumours, Alzheimer's MRI stages and pneumonia on chest X-rays. A prediction is reported only when the softmax confidence is high enough (≥ 0.75 high, 0.40–0.75 low confidence, otherwise no answer).
2. **Language assistant:** questions are sent to a locally served LLM (e.g. Llama / Mistral 7B) through an OpenAI-compatible `/v1/chat/completions` endpoint. A system prompt restricts it to medical questions.
3. **Session memory:** each interaction (question, answer, predicted class, image path) is stored in a local SQLite database (`medical_history.db`).

## How to run

```bash
pip install -r requirements.txt
export LLM_API_URL="http://localhost:1234/v1/chat/completions"   # your local LLM server
python bitirme.py path/to/image.jpeg --prompt "What are the symptoms of pneumonia?"
```

Options: `--weights` sets the fine-tuned model file (default `swin_transformer_finetuned2.pth`).

The fine-tuned weights, the medical image datasets and the session database are **not included** in this repository.

## Note

This is a research prototype. It is not a medical device and must not be used for diagnosis.
