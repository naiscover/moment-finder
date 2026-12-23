# Moment Finder

Search a long video by describing what happened, and jump straight to it. "Someone hides in a desk" works, and so does a line you half remember. Everything runs on your own computer.

## How well it works

Tested on *His Girl Friday* (1940, 92 minutes). An answer is right if it drops you inside the correct scene, or at most 10 seconds before it. These questions were not used for tuning.

| Search | Scenes and lines (29): first | top 5 | Actions (14): first | top 5 |
|---|---|---|---|---|
| Keywords only | 34% | 52% | 0% | 7% |
| Meaning only | 52% | 72% | 7% | 7% |
| **Everything** (2 seconds) | **72%** | **93%** | 29% | **64%** |
| Everything, with the closer look | 55% | 97% | **36%** | 64% |

The closer look made the first result worse when speech was mixed in, so only the Seen search uses it. Across all 55 picture and action questions, Seen puts a right clip in the top 5 83% of the time, against 75% without the closer look and 58% with still frames alone. Those 55 include the questions used to choose the settings, so treat that as optimistic.

All questions were written by the project's author, about one film.

## How it works

1. **Listen.** Whisper large-v3-turbo turns speech into words with times, grouped into overlapping stretches of about 20 seconds.
2. **Look.** SigLIP 2 describes one still frame per second. Qwen3-VL-Embedding-2B watches overlapping four-second clips, so movement counts too.
3. **Search speech.** Keyword matching (BM25) finds exact words, and BGE embeddings find the same idea in other words.
4. **Search pictures.** The question is compared with every still and every clip.
5. **Look closer (Seen only).** Qwen3-VL-Reranker-2B watches the 40 likeliest clips again with the question in mind, then all three models vote.
6. **Combine.** Speech and picture scores can't be compared directly, so the two lists take turns. Pictures go first only when the match is strong.

On an RTX 4060 the film takes about 10 minutes to index, once. A search takes about 2 seconds, and the closer look about 12 (40 the first time, while the model loads). The closer look is skipped when another program needs the graphics card, and its memory is released after two idle minutes.

### Tried and dropped

- A text re-ranker for speech: 62% in the top 5 on described moments, against 88% without it.
- Playing clips backwards to tell "hat off" from "hat on": helped hats, hurt most other actions.

## Run it

Needs Python 3.13, ffmpeg and an NVIDIA GPU. It uses about 7 GB of memory. The models are about 12 GB and download on first use.

```
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt
.venv/Scripts/python -m finder.index videos/film.mp4 --title "Film"
.venv/Scripts/python -m finder.server
```

The accuracy tests use *His Girl Friday*, a public domain film on archive.org, saved as `videos/his_girl_friday.mp4`.

Then open http://127.0.0.1:8900. Use videos you have the right to copy.

Tests: `.venv/Scripts/python -m pytest`. Accuracy: `.venv/Scripts/python eval/run.py eval/his_girl_friday_final.json`

## Known limits

- It always shows its closest guesses, even when the moment isn't in the video.
- Small or directional movements are still weak. "Takes hat off" finds people handling hats, not reliably a hat coming off.
- It has only been tested on one black-and-white film in English.
