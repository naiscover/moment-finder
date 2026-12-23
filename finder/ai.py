"""The models. Each loads once, on first use, and everything runs on this computer."""
import subprocess
from functools import cache

import numpy as np

import finder  # noqa: F401  sets the model folder before the libraries read it

SPEECH, PICTURE = "large-v3-turbo", "google/siglip2-base-patch16-224"
MEANING = "BAAI/bge-base-en-v1.5"
WATCH, JUDGE = "Qwen/Qwen3-VL-Embedding-2B", "Qwen/Qwen3-VL-Reranker-2B"
SIDE = 224


@cache
def device():
    import torch  # also puts the CUDA files where the speech model can find them
    return "cuda" if torch.cuda.is_available() else "cpu"


def read_audio(path):
    """The sound as 16,000 numbers a second, which is what the speech model expects."""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", "16000", "-f", "s16le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.int16).astype(np.float32) / 32768


def transcribe(path, progress=lambda done: None):
    """Timed words, plus the language. The model is dropped afterwards to free graphics memory."""
    gpu = device() == "cuda"
    from faster_whisper import BatchedInferencePipeline, WhisperModel
    model = WhisperModel(SPEECH, device=device(), compute_type="float16" if gpu else "int8")
    segments, info = BatchedInferencePipeline(model).transcribe(read_audio(path), batch_size=8, word_timestamps=True, vad_filter=True)
    words = []
    for s in segments:
        words += [(float(w.start), float(w.end), w.word) for w in s.words or []]
        progress(s.end / info.duration)
    return words, info.language


@cache
def _meaning(where):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(MEANING, device=where)


def embed_text(texts, where=None):
    return _meaning(where or device()).encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)


def embed_question(q):
    return embed_text(["Represent this sentence for searching relevant passages: " + q], "cpu")[0]  # questions run on the processor, leaving the graphics card to the judge


@cache
def _picture(where):
    import torch
    from transformers import AutoModel, AutoTokenizer
    model = AutoModel.from_pretrained(PICTURE, dtype=torch.float16 if where == "cuda" else torch.float32).to(where).eval()
    return model, AutoTokenizer.from_pretrained(PICTURE)


def _unit(out):
    out = getattr(out, "pooler_output", out).float()
    return (out / out.norm(dim=-1, keepdim=True)).cpu().numpy().astype(np.float32)


def embed_frames(frames):
    """frames: uint8 array (n, 224, 224, 3)."""
    import torch
    model, _ = _picture(device())
    with torch.inference_mode():
        x = torch.from_numpy(frames).to(device()).permute(0, 3, 1, 2).to(model.dtype) / 127.5 - 1
        return _unit(model.get_image_features(pixel_values=x))


def embed_scene(q):
    import torch
    model, tok = _picture("cpu")
    with torch.inference_mode():
        ids = tok([q.lower()], padding="max_length", max_length=64, truncation=True, return_tensors="pt")["input_ids"]
        return _unit(model.get_text_features(input_ids=ids))[0]


# The two models below watch short clips: uint8 arrays (frames, height, width, 3) at CLIP_FPS frames a second.
CLIP_FPS = 2
JUDGE_NEEDS = 5.3e9  # bytes of graphics memory


def _qwen(kind, name, where):
    import torch
    import transformers
    model = getattr(transformers, kind).from_pretrained(name, dtype=torch.bfloat16,  # half the memory of full precision
                                                        attn_implementation="sdpa").to(where).eval()
    return model, transformers.AutoProcessor.from_pretrained(name, padding_side="left")


def _ready(proc, system, content, clips, where):
    """One prompt, repeated for each clip."""
    import torch
    chat = [{"role": "system", "content": [{"type": "text", "text": system}]}, {"role": "user", "content": content}]
    text = [proc.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)] * max(1, len(clips))
    video = {"videos": [torch.from_numpy(np.array(c)).permute(0, 3, 1, 2) for c in clips], "do_sample_frames": False,
             "video_metadata": [{"fps": CLIP_FPS, "frames_indices": list(range(len(c))), "total_num_frames": len(c)} for c in clips]} if clips else {}
    return proc(text=text, padding=True, return_tensors="pt", **video).to(where)


@cache
def _watcher(where):
    model, proc = _qwen("AutoModel", WATCH, where)
    if where == "cpu":
        model.visual = None  # questions are only text, so this half isn't needed
    return model, proc


def _watch(content, clips, where):
    import torch
    model, proc = _watcher(where)
    with torch.inference_mode():
        return _unit(model(**_ready(proc, "Represent the user's input.", content, clips, where)).last_hidden_state[:, -1])


def embed_clips(clips):
    return _watch([{"type": "video"}], clips, device())


def embed_action(q):
    return _watch([{"type": "text", "text": q}], [], "cpu")[0]


@cache
def _judge():
    return _qwen("Qwen3VLForConditionalGeneration", JUDGE, device())


def room_to_judge():
    """False when a game or another program is using the graphics card, so we never fight over it."""
    import torch
    return _judge.cache_info().currsize > 0 or (torch.cuda.is_available() and torch.cuda.mem_get_info()[0] > JUDGE_NEEDS)


def judge_clips(q, clips, batch=4):
    """Watch each clip with the question in mind. Above 0 leans yes, below 0 leans no."""
    import torch
    model, proc = _judge()
    words = proc.tokenizer.get_vocab()
    system = 'Judge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".'
    content = [{"type": "text", "text": t} for t in ("<Instruct>: Retrieve videos relevant to the user's query.", "<Query>:", q, "\n<Document>:")] + [{"type": "video"}]
    out = []
    with torch.inference_mode():
        for i in range(0, len(clips), batch):
            last = model(**_ready(proc, system, content, clips[i: i + batch], device()), logits_to_keep=1).logits[:, -1].float()
            out += (last[:, words["yes"]] - last[:, words["no"]]).cpu().tolist()
    return np.array(out)


def free(*models):
    """Give graphics memory back: every model, or only those named."""
    import gc

    import torch
    for f in models or (_meaning, _picture, _watcher, _judge):
        f.cache_clear()
    gc.collect()
    torch.cuda.empty_cache()


def free_judge():
    if _judge.cache_info().currsize:
        free(_judge)
