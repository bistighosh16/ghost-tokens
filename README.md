# Ghost Tokens

**See which words your AI was guessing.**

AI chatbots sound equally sure whether they know an answer or are making it up. Ghost Tokens reads the model's own uncertainty and makes the shaky words glow green, so you know what to double-check.

![Ghost Tokens demo](docs/demo.gif)

Built on **GlassBox**, our from-scratch NumPy inference engine that won Hacktoberfest X Hacktropica at Asansol Engineering College. No second AI checking the first, no PyTorch, no paid services.

<!--
Add these when they exist:
Demo video: https://...
Presentation: https://...
Static demo: https://...

Screenshots (put the images in docs/ first):
![Dashboard](docs/dashboard.png)
![Haunt Scan](docs/haunt-scan.png)
-->

## The problem

People paste AI answers into assignments, research and work. But a chatbot sounds just as confident when it is guessing as when it knows, and there is no easy way to see which words deserve a second look. Ghost Tokens shows the model's own uncertainty word by word, so you can check the shaky parts instead of either trusting everything or re-checking everything.

## What you can do

- **Spot ghosts.** Words the model was unsure about glow green. A word counts as a ghost when the model was undecided (high entropy) and the word it picked had low confidence. Whitespace and punctuation are ignored.
- **Tune the sensitivity.** One slider decides how picky the ghost rule is and re-flags the answer instantly. The haunt ring shows what share of the answer's words are ghosts.
- **Inspect any word.** Click a word to see its confidence, entropy, the gap between its top two choices, and the words the model almost said instead.
- **Follow the confidence trail.** A chart plots uncertainty by word position, with a shaded ghost zone above the threshold. Click a point to inspect that word.
- **Replay a seance.** Step through the answer and see the other leading candidates as faded ghost answers.
- **Exorcise a ghost.** Force the best other candidate and generate a new continuation, then compare the haunt level before and after.
- **Haunt Scan.** Paste any text and see which words the model found unexpected (details below).
- **Look under the hood.** Attention heatmap, next-token probabilities and a logit lens that shows what each layer would guess. Click a probability bar to branch the answer with any visible candidate.
- **Pick the atmosphere.** Spooky mode adds a fog effect and a heading font. Switch it off for a clean, plain interface.
- **Landing page and saved example.** A landing page introduces the project, and the dashboard opens with a saved example so you can explore before running the model.

## Quick start

Requires Python 3.11 or later. The SmolLM2-135M weights download separately and use about 270 MB of disk space.

```powershell
git clone https://github.com/bistighosh16/ghost-tokens.git
cd ghost-tokens
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -e .
python download_model.py
python run_server.py
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). On macOS or Linux, activate the environment with `source venv/bin/activate`.

- Choose the easy or obscure prompt (or type your own) and press **generate** for a live answer. Live generation defaults to eight tokens and runs on the CPU, so give it a few seconds.
- If port 8000 is busy, run `python run_server.py --port 8001` and open that address instead.
- If you see an old interface after updating, hard-refresh with Ctrl+Shift+R or use a private window. Browsers cache the page files.
- If PowerShell blocks the activation script, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned` first.
- A saved-trace-only page, `glassbox/web/demo.html`, can be hosted on any static host. It does not need the model server.

The model is [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) by Hugging Face; see its model card for licensing. The weights are not included in this repository.

## Haunt Scan: check text you already have

Paste any text and Ghost Tokens reads it in a single pass, measuring how surprised the model was by each word. Words the model gave a very low probability to glow as ghosts, using the same sensitivity slider. At the default setting, a word is a ghost when its surprise is at least 9.5 bits. Text is trimmed to 150 tokens.

Try the three presets: an ordinary sentence, a false claim, and an unusual name.

> Haunt Scan shows what a small 135M-parameter model found unexpected. Unexpected does not mean false, and an expected word can still be wrong. Rare names, typos and unusual phrasing can glow even when they are correct.

## Claude Skill

Haunt Scan is also packaged as a Claude Skill in `.claude/skills/ghost-tokens`, so an AI assistant that supports skills (such as Claude Code) can scan a piece of text and explain the result using the project's honesty rules. The skill is separate from the web dashboard and uses the same scan code.

You can also run the script on its own:

```powershell
python .claude\skills\ghost-tokens\scripts\scan.py --text "The capital of France is Berlin."
```

It prints JSON with `haunt_level_percent`, `counted_tokens`, `ghost_count`, `ghosts` (each with the word, its probability, its surprise in bits and the words the model expected instead), `trimmed` and `rule`. Use `--file path.txt` for longer text and `--threshold` to change the ghost cutoff in bits.

## How the ghost rule works

At every step the model gives a probability to each of its roughly 49,000 possible next tokens. Ghost Tokens computes two signals from that full distribution at temperature 1:

- **Entropy** measures how spread out the probabilities are. Zero bits means the model was certain, and the maximum is about 15.6 bits.
- **Raw confidence** is the probability of the token the model actually chose.

By default, a word is a ghost when entropy is at least 4.5 bits and raw confidence is below 15%. Because the signals come from the raw distribution, changing temperature, top-k or top-p does not change which words look unsure. The haunt level is the percentage of countable answer tokens that are flagged.

## Who it is for

- **Students and researchers** who copy AI answers into assignments or papers and want to know which words to verify.
- **Anyone learning how language models work.** Probabilities, alternatives, attention and layer-by-layer guesses are all in one place.
- **Developers** who want an inspectable inference engine: pure NumPy, runs on a normal laptop CPU, no GPU, no paid hosting, and no text sent to any AI service.

## Important limitations

- **Confidence is a risk signal, not a truth detector.** A ghost means the model's distribution looks uncertain under the chosen thresholds. It does not mean the claim is false, and a confident word can still be wrong. We have not run a formal benchmark of how well ghosts predict real errors.
- **Alternatives are not meanings.** A different token may be a synonym, a different spelling, or something that only fits a different continuation. The top-200 alternatives are local candidates, not a complete list of answers.
- **Two different percentages.** Raw confidence is computed over the full vocabulary. The probability bars are a temperature-scaled preview of the top 200 candidates, normalized within that shortlist.
- **Haunt Scan measures surprise to a small model.** It is not fact-checking.
- **Attention is not an explanation.** The heatmap shows weight allocation, not proof of why the model answered as it did. The logit lens shows what a layer would guess if it stopped there, not what the model is thinking.
- **SmolLM2-135M is a small base model.** It can drift or repeat, and its confidence is not well calibrated. Inference is CPU NumPy; GPU execution, batching and quantization are not implemented.

## How it is built

- **Engine:** Python and NumPy only (forward pass, KV cache, attention and logit-lens traces), inherited from GlassBox.
- **Server:** FastAPI, streaming each word and its numbers over a WebSocket.
- **Interface:** plain HTML, CSS and JavaScript with no build step. UI fonts load from Google Fonts when online.
- **Tests:** pytest, covering the numerical code and selected reference cases (not a broad benchmark).

```powershell
pip install -r requirements-dev.txt
python -m pytest -q
```

Main folders: `glassbox/` (engine, `ghost.py`, `scan.py`, `server/`, `web/`), `tests/`, `docs/`, and `.claude/skills/ghost-tokens/`. The Python package keeps the name `glassbox` because it is the engine underneath.

## Roadmap

- Done: ghost words, sensitivity slider, haunt ring, seance replay, Exorcise, Haunt Scan, Claude Skill.
- Next: measure how well ghosts predict real mistakes.
- Later: haunted vision, the same uncertainty view for image answers (a separate project, since it needs a vision model).

## Team, credits and license

Made by Team Logit Coven: Vivi and two teammates. Built on **GlassBox**, an open-source NumPy transformer inference and interpretability project by Vivi. The code is available under the [MIT License](LICENSE); the model has its own license terms.