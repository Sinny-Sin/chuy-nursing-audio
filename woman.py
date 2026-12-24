"""Records the woman's voice for Listen mode with Kokoro (Apache 2.0) on a PC. Runs on the graphics card, or on the processor if it can't.

It reads sounds/<deck>.json ([[line, how it sounds], ...]) from the `lines` branch, records each deck, checks the
words with speech recognition, and pushes <deck>-w.mp3 and <deck>-w.json to the `woman-voice` branch.
It stops when every deck is recorded. Run it again after new decks or pronunciation fixes: only what changed is redone.

  python woman.py         record everything that's waiting
  python woman.py test    time 24 lines and stop (nothing is pushed)
"""
import ctypes, difflib, hashlib, json, os, re, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, imageio_ffmpeg, sherpa_onnx, onnxruntime as ort
from kokoro_onnx import Kokoro
from num2words import num2words

HOME = Path(__file__).resolve().parent.parent
LINES, OUT, CLIPS = HOME / 'lines', HOME / 'woman-voice', HOME / 'clips-w'
CLIPS.mkdir(exist_ok=True)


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


def voice():
    if 'CUDAExecutionProvider' in ort.get_available_providers():
        if hasattr(ort, 'preload_dlls'):
            import torch                                # brings the CUDA files onnxruntime needs
            ort.preload_dlls()
        s = ort.InferenceSession(str(HOME / 'kokoro' / 'kokoro-v1.0.onnx'), providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
        if s.get_providers()[0].startswith('CUDA'):
            print('Kokoro runs on the graphics card', flush=True)
            return Kokoro.from_session(s, str(HOME / 'kokoro' / 'voices-v1.0.bin'))
    print('Kokoro runs on the processor', flush=True)
    return Kokoro(str(HOME / 'kokoro' / 'kokoro-v1.0.onnx'), str(HOME / 'kokoro' / 'voices-v1.0.bin'))


m = HOME / 'asr'
EAR = sherpa_onnx.OfflineRecognizer.from_transducer(*(str(m / f) for f in ('encoder.int8.onnx', 'decoder.int8.onnx', 'joiner.int8.onnx', 'tokens.txt')),
                                                    num_threads=2, model_type='nemo_transducer')
K, POOL = voice(), ThreadPoolExecutor(4)


def finish(text, sound, s):
    st = EAR.create_stream()
    st.accept_waveform(24000, s)
    EAR.decode_stream(st)
    r = difflib.SequenceMatcher(None, words(text), words(st.result.text), autojunk=False).ratio()
    (CLIPS / (key(sound) + '.mp3')).write_bytes(mp3(s))
    (CLIPS / (key(sound) + '.json')).write_text(json.dumps([round(r, 3), st.result.text]), 'utf-8')


def record(todo):
    jobs, sec, t0 = [], 0, time.time()
    for i, (text, sound) in enumerate(todo, 1):
        s, sr = K.create(sound, voice='af_heart', speed=1.0, lang='en-us', is_phonemes=True)
        assert sr == 24000
        s = trim(s)
        sec += len(s) / 24000
        jobs.append(POOL.submit(finish, text, sound, s))
        if len(jobs) > 40:
            jobs.pop(0).result()
    for j in jobs:
        j.result()
    print(f'   {len(todo)} lines, {sec / 60:.1f} min of audio in {(time.time() - t0) / 60:.1f} min', flush=True)


def push():
    for i in range(4):
        r = subprocess.run(['git', '-C', str(OUT), 'push', '-q', '-u', 'origin', 'woman-voice'], capture_output=True, text=True)
        if not r.returncode:
            return
        time.sleep(4 * 2 ** i)
    print('   could not upload yet:', r.stderr[-200:], flush=True)


if os.name == 'nt':
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)   # stay awake while this runs; the Windows setting isn't changed
git(LINES, 'pull', '-q', '--ff-only')
order = json.loads((LINES / 'order.json').read_text('utf-8'))
load = lambda d: json.loads((LINES / 'sounds' / f'{d}.json').read_text('utf-8'))
if sys.argv[1:] == ['test']:
    record(load(order[0])[:24])
    sys.exit()
for d in order:
    L = load(d)
    sig, o = key(json.dumps(L)), OUT / f'{d}-w.json'
    if o.exists() and json.loads(o.read_text('utf-8'))['sig'] == sig:
        continue
    print(time.strftime('%H:%M'), d, len(L), 'lines', flush=True)
    todo = {s: t for t, s in L if not (CLIPS / (key(s) + '.json')).exists()}
    if todo:
        record([(t, s) for s, t in todo.items()])
    b, at, check, pos = [], [], {}, 0
    for t, s in L:
        c = (CLIPS / (key(s) + '.mp3')).read_bytes()
        b.append(c)
        at.append([pos // 120, len(c) // 120])
        pos += len(c)
        check[key(t)] = json.loads((CLIPS / (key(s) + '.json')).read_text('utf-8'))
    (OUT / f'{d}-w.mp3').write_bytes(b''.join(b))
    o.write_text(json.dumps({'sig': sig, 'lines': [key(t) for t, _ in L], 'at': at, 'check': check}), 'utf-8')
    git(OUT, 'add', f'{d}-w.mp3', f'{d}-w.json')
    git(OUT, 'commit', '-q', '-m', f"Record {d}, woman's voice")
    push()
push()
print('ALL DONE')
