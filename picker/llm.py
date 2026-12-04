"""LLM integration. The LLM handles WORDS only: it reads headlines and writes prose.
All prices, dates, shares and fees are computed in code and merely quoted to it.

  local   : an open model run on this machine through Hugging Face transformers (Phi-3-mini, as in the
            course notebook). No API key, no account.
  offline : keyword lexicon + template text (used when the LLM toggle is off, or the model can't load)"""
import json
import os
import re
import threading

class LLMError(Exception):
    pass


# ---------------------------------------------------------------- local open model
LOCAL_DEFAULT = 'microsoft/Phi-3-mini-4k-instruct'
BACKENDS = ('offline', 'local')
_load_lock, _gen_lock, _models = threading.Lock(), threading.Lock(), {}


def local_model_name():
    return os.environ.get('LOCAL_LLM_MODEL', '').strip() or LOCAL_DEFAULT


def ram_gb():
    """Installed RAM in GB, or None if unknown (no extra dependency needed)."""
    try:
        import psutil
        return psutil.virtual_memory().total / 2 ** 30
    except Exception:
        pass
    try:
        if os.name == 'nt':
            import ctypes

            class MS(ctypes.Structure):
                _fields_ = [('l', ctypes.c_ulong), ('m', ctypes.c_ulong), ('total', ctypes.c_ulonglong)] + [(f'x{i}', ctypes.c_ulonglong) for i in range(5)]
            ms = MS(); ms.l = ctypes.sizeof(MS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
            return ms.total / 2 ** 30
        return os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 2 ** 30
    except Exception:
        return None


def load_local(name=None):
    """Load (once per model name) -> (model, tokenizer, info). The first use downloads from Hugging Face.
    Precision: float16 on a GPU; on CPU, bfloat16 when RAM < 20 GB (float32 Phi-3 needs ~15 GB and would swap)."""
    name = name or local_model_name()
    with _load_lock:
        if name in _models:
            return _models[name]
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as e:
            raise LLMError(f'Local model needs: pip install torch transformers accelerate ({e})')
        gpu = torch.cuda.is_available()
        ram = ram_gb()
        dtype = torch.float16 if gpu else (torch.bfloat16 if ram is not None and ram < 20 else torch.float32)
        try:
            model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype, device_map='auto' if gpu else None)
            tok = AutoTokenizer.from_pretrained(name)
        except Exception as e:
            raise LLMError(f'Could not load {name}: {e}')
        model.eval()
        tok.padding_side = 'left'                      # required for batched generation
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        info = f'{name.split("/")[-1]} on {"GPU" if gpu else "CPU"} ({str(dtype).split(".")[-1]}' + (f', {ram:.0f} GB RAM' if ram else '') + ')'
        _models[name] = (model, tok, info)
        return _models[name]


def call_local_batch(prompts, system='', max_tokens=60):
    """Generate for several prompts in ONE forward pass (much faster than one by one: CPU generation is
    memory-bound, so extra rows are nearly free). Greedy decoding, new tokens only."""
    import torch
    model, tok, _ = load_local()
    texts = []
    for p in prompts:
        content = (system + '\n\n' + p) if system else p          # no system role: not every chat template has one
        texts.append(tok.apply_chat_template([{'role': 'user', 'content': content}], tokenize=False, add_generation_prompt=True))
    enc = tok(texts, return_tensors='pt', padding=True, add_special_tokens=False).to(model.device)
    with _gen_lock, torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
    new = out[:, enc['input_ids'].shape[1]:]
    res = [tok.decode(r, skip_special_tokens=True).strip() for r in new]
    if not all(res):
        raise LLMError('Empty response from local model.')
    return res


def call_local(prompt, system='', max_tokens=200):
    return call_local_batch([prompt], system, max_tokens)[0]


def generate(prompt, backend, system='', max_tokens=300):
    """The single dispatch point for every LLM call."""
    if backend == 'local':
        return call_local(prompt, system, max_tokens)
    raise LLMError(f'No LLM backend: {backend}')


def resolve_backend(backend):
    """-> (effective_backend, note). Never raises; if the model can't load, degrade to offline and say why."""
    if backend == 'local':
        try:
            load_local()
        except LLMError as e:
            return 'offline', f'Local model unavailable ({str(e)[:140]}); offline mode was used.'
    return backend, ''


# ---------------------------------------------------------------- sentiment
SENT_SYSTEM = 'You judge the tone of news headlines about one company. Reply with one JSON object and nothing else.'


def sentiment_prompt(symbol, headlines):
    lines = '\n'.join(f'- {h}' for h in headlines)
    return (f'Headlines about {symbol}:\n{lines}\n\n'
            'Reply ONLY with JSON: {"score": <number -1 (very negative) to 1 (very positive), 0 = neutral>, '
            '"reason": "<max 10 words>"}')


def parse_sentiment(text):
    """Strict-ish parse: first {...} block, numeric score clamped to [-1,1], non-empty reason."""
    m = re.search(r'\{.*?\}', text, re.S)
    if not m:
        raise ValueError('no JSON object')
    obj = json.loads(m.group(0))
    score = obj['score']
    if isinstance(score, bool) or not isinstance(score, (int, float)) or score != score:
        raise ValueError('score not numeric')
    reason = str(obj.get('reason', '')).strip().replace('\n', ' ')
    if not reason:
        raise ValueError('missing reason')
    return max(-1.0, min(1.0, float(score))), reason[:200]


_POS_W = {'beats', 'beat', 'raises', 'record', 'upgrade', 'upgraded', 'wins', 'launch', 'growth', 'expanding',
          'strong', 'approved', 'surge', 'profit', 'expansion', 'improves'}
_NEG_W = {'misses', 'miss', 'cuts', 'recall', 'lawsuit', 'investigation', 'downgrade', 'downgraded', 'falling',
          'shrinking', 'resigns', 'losses', 'fraud', 'concerns', 'widen', 'bankruptcy', 'decline'}


def offline_sentiment(headlines):
    pos = neg = 0
    for h in headlines:
        w = set(re.findall(r'[a-z]+', h.lower()))
        pos += len(w & _POS_W)
        neg += len(w & _NEG_W)
    total = pos + neg
    score = 0.0 if total == 0 else (pos - neg) / total
    return score, f'keyword lexicon: {pos} positive vs {neg} negative cue(s)'


def score_stock(symbol, headlines, backend, retries=1):
    """-> dict(score, reason, source). Falls back to the lexicon on any LLM failure."""
    if not headlines:
        return dict(score=0.0, reason='No recent headlines.', source='none')
    if backend == 'local':
        err = ''
        for _ in range(retries + 1):
            try:
                text = generate(sentiment_prompt(symbol, headlines), backend, SENT_SYSTEM, max_tokens=60)
                s, r = parse_sentiment(text)
                return dict(score=s, reason=r, source=backend)
            except (LLMError, ValueError, KeyError, json.JSONDecodeError) as e:
                err = str(e)
        s, r = offline_sentiment(headlines)
        return dict(score=s, reason=r, source=f'offline ({backend} failed: {err[:50]})')
    s, r = offline_sentiment(headlines)
    return dict(score=s, reason=r, source='offline')


def recent_headlines(news, symbol, as_of, days, limit=6):
    if news is None:
        return []
    import pandas as pd
    lo = as_of - pd.Timedelta(days=days)
    n = news[(news.symbol == symbol) & (news.date <= as_of) & (news.date > lo)]   # never after as_of
    return n.tail(limit).headline.tolist()


def score_all(symbols, news, as_of, days, backend, progress=None, cancel=None, chunk=4):
    """-> {symbol: dict(score, reason, source, headlines)}.  Local model: prompts are generated in batches of
    `chunk`; unparseable replies get ONE batched retry, then fall back to the keyword scorer."""
    heads = {s: recent_headlines(news, s, as_of, days) for s in symbols}
    out, state = {}, dict(done=0)

    def put(sym, res):
        res['headlines'] = heads[sym]
        out[sym] = res
        state['done'] += 1
        if progress:
            progress(state['done'], len(symbols), sym, res)
    todo = []
    for s in symbols:
        if heads[s]:
            todo.append(s)
        else:
            put(s, dict(score=0.0, reason='No recent headlines.', source='none'))
    if backend != 'local':
        for s in todo:
            sc, r = offline_sentiment(heads[s])
            put(s, dict(score=sc, reason=r, source='offline'))
        return out
    pending, errs = todo, {}
    for _attempt in range(2):                                   # first pass + one retry
        failed = []
        for i in range(0, len(pending), chunk):
            if cancel is not None and cancel.is_set():
                raise InterruptedError('Cancelled')
            part = pending[i:i + chunk]
            try:
                texts = call_local_batch([sentiment_prompt(s, heads[s]) for s in part], SENT_SYSTEM, max_tokens=60)
            except LLMError as e:
                for s in part:
                    errs[s] = str(e)
                failed += part
                continue
            for s, t in zip(part, texts):
                try:
                    sc, r = parse_sentiment(t)
                    put(s, dict(score=sc, reason=r, source='local'))
                except (ValueError, KeyError, json.JSONDecodeError) as e:
                    errs[s] = str(e)
                    failed.append(s)
        pending = failed
        if not pending:
            break
    for s in pending:
        sc, r = offline_sentiment(heads[s])
        put(s, dict(score=sc, reason=r, source=f'offline (local failed: {errs.get(s, "")[:40]})'))
    return out


# ---------------------------------------------------------------- explanation
EXPL_SYSTEM = ('You write short, plain-English explanations of a trading plan for a non-expert. '
               'Use ONLY the facts and numbers in the user message. Do not add, compute, round or infer any '
               'number, price or date that is not written there. Do not give investment advice or promise returns.')


def explanation_prompt(facts):
    """facts is built entirely by code (see portfolio.facts_text)."""
    return (f'{facts}\n\nWrite one readable paragraph (4-5 sentences) explaining which stocks were picked and why, '
            'how the model prediction and the news sentiment each contributed, and what trades were planned and '
            'what they cost in fees. Quote numbers exactly as given. Mention that the predictions are estimates '
            'and may be wrong.')


def offline_explanation(facts_struct):
    f = facts_struct
    picks = '; '.join(f"{p['symbol']} (predicted {p['pred']:+.1%}, sentiment {p['sent']:+.2f}, {p['shares']} shares)"
                      for p in f['picks'])
    if f['trades']:
        plan = (f"The planner found a {len(f['trades'])}-trade sequence with total fees of ${f['total_fee']:,.2f}, "
                f"leaving ${f['cash_after']:,.2f} in cash.")
    else:
        plan = f"The planner status was '{f['status']}', so no trade sequence is available."
    return (f"Template summary (no LLM). The model ranked stocks on the {f['as_of']} snapshot by combining predicted "
            f"20-session return with news sentiment (sentiment weight {f['weight']}). The top {len(f['picks'])} picks were: "
            f"{picks}. {plan} These are model estimates and may be wrong.")


NUM = re.compile(r'\d[\d,]*\.?\d*')


def unsupported_numbers(text, prompt):
    """Numbers appearing in the response but nowhere in the prompt (invention check)."""
    have = {n.rstrip('.,').replace(',', '') for n in NUM.findall(prompt)}
    bad = []
    for n in NUM.findall(text):
        k = n.rstrip('.,').replace(',', '')
        if k and k not in have:
            bad.append(k)
    return sorted(set(bad))


def explain(prompt, facts_struct, backend):
    """-> (text, source, unsupported_numbers)."""
    if backend == 'local':
        try:
            text = generate(prompt, backend, EXPL_SYSTEM, max_tokens=300).strip()
            return text, backend, unsupported_numbers(text, prompt)
        except LLMError as e:
            return offline_explanation(facts_struct), f'offline ({backend} failed: {str(e)[:70]})', []
    return offline_explanation(facts_struct), 'offline', []
