---
name: ghost-tokens
description: Scans pasted text with Ghost Tokens' Haunt Scan to find words a small language model (SmolLM2-135M) found unexpected, and reports a haunt level plus the surprising words. Use when the user wants to check which words in a text look unusual or uncertain, or asks for a Haunt Scan or ghost scan.
---

# Ghost Tokens: Haunt Scan

Haunt Scan reads text in one pass and measures how surprised the model was by each word. Surprising words are called ghosts.

## Setup (once)
Run from the repository root with the project's virtual environment active:
- `pip install -e .`
- `python download_model.py` (about 270 MB)

## How to scan
1. Get the user's text (max about 150 tokens; longer text is trimmed).
2. Run: `python .claude/skills/ghost-tokens/scripts/scan.py --text "TEXT HERE"` (for longer text, save it to a file and use `--file path.txt`). Optional: `--threshold 9.5` sets how surprising a word must be, in bits, to count as a ghost.
3. The script prints JSON with: `haunt_level_percent`, `counted_tokens`, `ghost_count`, `ghosts` (each with `word`, `probability_percent`, `surprise_bits`, `expected_instead`), `trimmed`, and `rule`.

## How to report
- Give the haunt level and list the ghost words with the words the model expected instead.
- Whitespace and punctuation-only tokens are not counted.
- Always say that a ghost means the word was unexpected to a small 135M-parameter model. It does not mean the word is false, and an expected word can still be wrong.
- Never claim this detects hallucinations, misinformation or factual errors.
- If the text was trimmed, say so.