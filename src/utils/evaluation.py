"""Shared evaluation helpers to ensure consistent metrics across stages.

Provides:
- strip_special_and_decode: remove Whisper special tokens then decode
- normalize_for_metrics: apply consistent text normalization per config
- compute_wer_cer: compute WER/CER via jiwer with simple fallback
"""

from typing import List, Tuple, Iterable


def _special_token_ids(tokenizer) -> set:
    ids = set()
    # Common Whisper special tokens
    for key in [
        'sot', 'eot',
    ]:
        if hasattr(tokenizer, key):
            ids.add(getattr(tokenizer, key))
    # Look up known special tokens if available
    try:
        st = tokenizer.special_tokens
        for name in [
            "<|vi|>", "<|transcribe|>", "<|notimestamps|>",
            "<|en|>", "<|translate|>"
        ]:
            tok = st.get(name)
            if tok is not None:
                ids.add(tok)
    except Exception:
        pass
    return ids


def strip_special_and_decode(tokenizer, token_lists: Iterable[Iterable[int]]) -> List[str]:
    """Remove Whisper special tokens from sequences, then decode to text."""
    sp = _special_token_ids(tokenizer)
    texts: List[str] = []
    for seq in token_lists:
        filtered = [t for t in seq if t not in sp]
        try:
            texts.append(tokenizer.decode(filtered).strip())
        except Exception:
            try:
                # Some tokenizers offer decode_single or similar
                texts.append(tokenizer.decode_single(filtered).strip())
            except Exception:
                texts.append("")
    return texts


def normalize_for_metrics(texts: List[str], config, normalizer) -> List[str]:
    """Apply consistent normalization per config flags.

    - If data.normalize_text is true: use normalizer.normalize_text with
      remove_punctuation and lowercase flags
    - Else: use minimal_normalize
    """
    do_norm = bool(config.get('data.normalize_text', True)) if hasattr(config, 'get') else True
    lowercase = bool(config.get('data.lowercase', True)) if hasattr(config, 'get') else True
    remove_punc = bool(config.get('data.remove_punctuation', True)) if hasattr(config, 'get') else True

    out: List[str] = []
    for t in texts:
        if do_norm:
            out.append(normalizer.normalize_text(t or "", remove_punctuation=remove_punc, lowercase=lowercase))
        else:
            out.append(normalizer.minimal_normalize(t or ""))
    return out


def compute_wer_cer(references: List[str], predictions: List[str]) -> Tuple[float, float]:
    """Compute WER and CER using jiwer with simple fallbacks."""
    try:
        import jiwer
        wer = jiwer.wer(references, predictions)
        cer = jiwer.cer(references, predictions)
        return float(wer), float(cer)
    except Exception:
        # Basic fallbacks
        def _lev(a, b):
            m, n = len(a), len(b)
            dp = [[0]*(n+1) for _ in range(m+1)]
            for i in range(m+1): dp[i][0] = i
            for j in range(n+1): dp[0][j] = j
            for i in range(1, m+1):
                for j in range(1, n+1):
                    cost = 0 if a[i-1] == b[j-1] else 1
                    dp[i][j] = min(dp[i-1][j]+1, dp[i][j-1]+1, dp[i-1][j-1]+cost)
            return dp[m][n]

        # WER fallback
        total_err, total_words = 0, 0
        for r, p in zip(references, predictions):
            rw, pw = r.split(), p.split()
            total_err += _lev(rw, pw)
            total_words += max(1, len(rw))
        wer = total_err / max(1, total_words)

        # CER fallback
        total_err, total_chars = 0, 0
        for r, p in zip(references, predictions):
            rc, pc = list(r), list(p)
            total_err += _lev(rc, pc)
            total_chars += max(1, len(rc))
        cer = total_err / max(1, total_chars)
        return float(wer), float(cer)
