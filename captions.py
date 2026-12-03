"""Accurate captions: re-transcribe each FINAL clip with a better model, let the AI fix mistakes
(and optionally write Hindi in Roman letters), and translate every caption line into English."""
import json
import re
import subprocess

import ai_pick

_MODELS = {}


def get_model(size):
    if size not in _MODELS:
        from faster_whisper import WhisperModel
        _MODELS[size] = WhisperModel(size, device="cpu", compute_type="int8")
    return _MODELS[size]


def transcribe_clip(video, ss, length, size, language, work, name):
    """Words with times for exactly the audio of this clip (times start at 0)."""
    wav = work / f"{name}_cap.wav"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", str(ss), "-t", str(length), "-i", str(video), "-vn", "-ac", "1",
                    "-ar", "16000", str(wav)], check=True)
    segments, _ = get_model(size).transcribe(str(wav), vad_filter=True, language=language, word_timestamps=True)
    words = [{"start": w.start, "end": w.end, "word": w.word.strip()} for s in segments for w in (s.words or []) if w.word.strip()]
    wav.unlink(missing_ok=True)
    return words


def _parse(text, n_words, n_lines, want_english):
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    data = json.loads(text)
    if not isinstance(data, dict):
        return None
    words = data.get("words")
    words = [str(w).strip() or "…" for w in words] if isinstance(words, list) and len(words) == n_words else None
    english = data.get("english")
    english = [re.sub(r"[<>{}]", "", str(x)).strip()[:90] for x in english] if (want_english and isinstance(english, list) and len(english) == n_lines) else None
    return (words, english) if (words or english) else None


def polish(words, chunks, title, game, script="keep", english=False):
    """-> (fixed_words or None, english_lines or None). Never changes the number of words."""
    numbered = "\n".join(f"{i}: {w['word']}" for i, w in enumerate(words))
    ranges, k = [], 0
    for ch in chunks:
        ranges.append(f"{k}-{k + len(ch) - 1}")
        k += len(ch)
    script_note = ("Write every Hindi word in Roman letters (Hinglish), for example 'kya baat hai'. Keep English words as they are."
                   if script == "roman" else "Keep the script of the input (do not change Hindi into Roman letters or the reverse).")
    eng = (f'\n2. "english": an English translation of each caption line, one string per line, in order. The caption lines are these '
           f"word index ranges: {', '.join(ranges)}. Keep each translation short (max 60 characters)." if english else "")
    prompt = f"""You fix the captions of a gaming Shorts clip titled "{title}" (game: {game or 'unknown'}). The speech is Hindi, Hinglish or English.
Words with their index:
{numbered}

1. "words": the same list with transcription mistakes fixed (game and character names, slang, wrong words). It must have EXACTLY {len(words)} items: one per input word, in the same order, never merged or split. {script_note}{eng}

Return ONLY JSON: {{"words": ["..."]{', "english": ["..."]' if english else ''}}}"""
    return ai_pick.generate([{"text": prompt}], lambda t: _parse(t, len(words), len(chunks), english), "Caption polish", timeout=90)
