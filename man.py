"""Records the man's voice for Listen mode with Qwen3-TTS (Apache 2.0) on a PC with an NVIDIA card.

It reads the lines to say from the `lines` branch, records each deck, checks the words with
speech recognition, and pushes <deck>-m.mp3 and <deck>-m.json to the `man-voice` branch.
It keeps looking for new decks every 2 minutes and stops by itself after 4 hours with nothing to do.
Close its window to stop it; it picks up where it left off next time.

  python man.py           record everything that's waiting
  python man.py test [n]  time n lines of the first deck (24) and stop (nothing is pushed)
"""
import ctypes, difflib, hashlib, json, os, re, subprocess, sys, time
from pathlib import Path
import numpy as np, torch, imageio_ffmpeg, sherpa_onnx
from num2words import num2words
from qwen_tts import Qwen3TTSModel

HOME = Path(__file__).resolve().parent.parent          # the recorder folder; this file sits in its `lines` clone
LINES, OUT, CLIPS = HOME / 'lines', HOME / 'man-voice', HOME / 'clips'
CLIPS.mkdir(exist_ok=True)
STYLE = 'Warm, relaxed and conversational, like a friend helping you study.'
IDLE_HOURS, GOOD = 4, .9


def key(t):
    return hashlib.md5(t.encode()).hexdigest()


def git(folder, *a):
    r = subprocess.run(['git', '-C', str(folder), *a], capture_output=True, text=True, encoding='utf-8')
    if r.returncode:
        raise RuntimeError(f'git {a[0]}: {r.stderr[-300:]}')
    return r.stdout


def words(t):
    t = re.sub(r'(?<=\d),(?=\d{3})', '', t.lower()).replace('%', ' percent')
    t = re.sub(r'\d+(\.\d+)?', lambda m: ' ' + num2words(float(m[0]) if m[1] else int(m[0])) + ' ', t)
    return re.sub('[^a-z]', '', t.replace(' kay ', ' k '))


def trim(s):
    s = np.asarray(s, 'f4').squeeze()
    x = np.where(np.abs(s) > .006)[0]
    s = s[max(0, x[0] - 1200):x[-1] + 2400]
    s = s * (.11 / np.sqrt(np.mean(s[np.abs(s) > .01] ** 2)))
    p = np.abs(s).max()
    return s * (.95 / p) if p > .95 else s


def mp3(s):
    b = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-v', 'error', '-f', 'f32le', '-ar', '24000', '-ac', '1', '-i', '-',
                        '-c:a', 'libmp3lame', '-b:a', '40k', '-reservoir', '0', '-write_xing', '0', '-id3v2_version', '0', '-f', 'mp3', '-'],
                       input=s.astype('<f4').tobytes(), capture_output=True, check=True).stdout
    assert len(b) % 120 == 0 and all(b[i] == 255 for i in range(0, len(b), 120)), 'unexpected mp3 frames'
    return b


m = HOME / 'asr'
EAR = sherpa_onnx.OfflineRecognizer.from_transducer(*(str(m / f) for f in ('encoder.int8.onnx', 'decoder.int8.onnx', 'joiner.int8.onnx', 'tokens.txt')),
                                                    num_threads=6, model_type='nemo_transducer')
VOICE = Qwen3TTSModel.from_pretrained('Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice', device_map='cuda:0', dtype=torch.bfloat16)
CODEC, DECODE = VOICE.model.speech_tokenizer, 0.          # turning codes into sound takes the most memory, so it's done two lines at a time
whole = CODEC.decode


def decode(codes):
    global DECODE
    t, out = time.time(), []
    torch.cuda.empty_cache()
    for i in range(0, len(codes), 2):
        w, sr = whole(codes[i:i + 2])
        out += w
    torch.cuda.empty_cache()
    DECODE += time.time() - t
    return out, sr


CODEC.decode = decode


def hear(s):
    st = EAR.create_stream()
    st.accept_waveform(24000, s)
    EAR.decode_stream(st)
    return st.result.text


def say(batch, seed):
    torch.manual_seed(seed)
    text = [re.sub(r'\b([Vv])itamin kay\b', r'\1itamin K', t) for t in batch]
    n = len(batch)
    try:
        with torch.inference_mode():
            w, sr = VOICE.generate_custom_voice(text=text, language=['English'] * n, speaker=['Aiden'] * n, instruct=[STYLE] * n,
                                                max_new_tokens=int(12.5 * (max(map(len, batch)) / 9 + 4)))
        assert sr == 24000
        return list(w)
    except torch.cuda.OutOfMemoryError:
        if n == 1:
            raise
    torch.cuda.empty_cache()
    print('   not enough graphics memory for', n, 'lines, splitting', flush=True)
    return say(batch[:n // 2], seed) + say(batch[n // 2:], seed)


def meta(t):
    f = CLIPS / (key(t) + '.json')
    return json.loads(f.read_text('utf-8')) if f.exists() else None


def record(todo, seed):
    """Records the lines, keeps the best take of each, and returns the ones whose words did not come out right."""
    todo, bad, sec, t0 = sorted(todo, key=len, reverse=True), [], 0, time.time()
    while todo:
        n = max(4, min(40, 6000 // max(len(todo[0]), 60)))
        batch, todo = todo[:n], todo[n:]
        for t, s in zip(batch, say(batch, seed)):
            try:
                s = trim(s)
            except (IndexError, ValueError):           # silence
                bad.append(t)
                continue
            d, h = len(s) / 24000, hear(s)
            r = difflib.SequenceMatcher(None, words(t), words(h), autojunk=False).ratio()
            if not .5 < d / (len(t) / 14 + .4) < 1.9:
                r = min(r, .5)                         # far too short or too long for the text
            old = meta(t)
            if not old or seed >= 100 or r > old['r']:  # a seed of 100 or more is a retake that was asked for
                (CLIPS / (key(t) + '.mp3')).write_bytes(mp3(s))
                (CLIPS / (key(t) + '.json')).write_text(json.dumps({'r': round(r, 3), 'heard': h, 'seed': seed}), 'utf-8')
            if r < GOOD:
                bad.append(t)
            sec += d
        print(f'   {len(todo)} lines left, {sec / 60:.1f} min of audio in {(time.time() - t0) / 60:.1f} min', flush=True)
    return bad


def deck(d):
    j = json.loads((LINES / 'lines' / f'{d}.json').read_text('utf-8'))
    L, redo = j['lines'], j.get('redo', {})            # redo: {md5 of a line: seed of 100 or more}
    sig, o = key(json.dumps(j, sort_keys=True)), OUT / f'{d}-m.json'
    if o.exists() and json.loads(o.read_text('utf-8'))['sig'] == sig:
        return False
    print(time.strftime('%H:%M'), d, len(L), 'lines', flush=True)
    U = list(dict.fromkeys(L))
    for s in sorted(set(redo.values())):
        record([t for t in U if redo.get(key(t)) == s and (meta(t) or {}).get('seed') != s], s)
    bad = [t for t in U if not meta(t)]
    for seed in (7, 8, 9):
        if bad:
            bad = record(bad, seed)
    b, at, check = [], [], {}
    pos = 0
    for t in L:
        c, x = (CLIPS / (key(t) + '.mp3')).read_bytes(), meta(t)
        b.append(c)
        at.append([pos // 120, len(c) // 120])
        pos += len(c)
        check[key(t)] = [x['r'], x['heard'], x['seed']]
    (OUT / f'{d}-m.mp3').write_bytes(b''.join(b))
    o.write_text(json.dumps({'sig': sig, 'lines': [key(t) for t in L], 'at': at, 'check': check}), 'utf-8')
    git(OUT, 'add', f'{d}-m.mp3', f'{d}-m.json')
    git(OUT, 'commit', '-q', '-m', f"Record {d}, man's voice")
    print(time.strftime('%H:%M'), d, 'done,', round(pos / 5000 / 60, 1), 'min,', sum(v[0] < GOOD for v in check.values()), 'lines to look at', flush=True)
    return True


def push():
    for i in range(4):
        r = subprocess.run(['git', '-C', str(OUT), 'push', '-q', '-u', 'origin', 'man-voice'], capture_output=True, text=True)
        if not r.returncode:
            return
        time.sleep(4 * 2 ** i)
    print('   could not upload yet, will try again:', r.stderr[-200:], flush=True)


if sys.argv[1:2] == ['test']:
    d = json.loads((LINES / 'order.json').read_text('utf-8'))[0]
    L = json.loads((LINES / 'lines' / f'{d}.json').read_text('utf-8'))['lines'][:int(sys.argv[2]) if len(sys.argv) > 2 else 24]
    t = time.time()
    bad = record(L, 7)
    print('TEST', len(L), 'lines in', round(time.time() - t), 's, of which', round(DECODE), 's turning codes into sound; words off in', len(bad), '; peak graphics memory', round(torch.cuda.max_memory_allocated() / 1e9, 1), 'GB')
    sys.exit()

if os.name == 'nt':
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)   # stay awake while this window is open; the Windows setting isn't changed
last = time.time()
while time.time() - last < IDLE_HOURS * 3600:
    try:
        git(LINES, 'pull', '-q', '--ff-only')
    except RuntimeError as e:
        print(e, flush=True)
    did = False
    for d in json.loads((LINES / 'order.json').read_text('utf-8')):
        try:
            if deck(d):
                did, last = True, time.time()
                push()
                break                                  # look for new or corrected lines before the next deck
        except Exception as e:
            print('  ', d, 'stopped:', repr(e)[:300], flush=True)
    if not did:
        time.sleep(120)
print('Nothing new for', IDLE_HOURS, 'hours, so I stopped. You can close this window.')
