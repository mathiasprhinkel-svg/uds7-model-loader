"""Native CPU smoke test against an isolated, deterministic toy GGUF."""
import concurrent.futures
import json
import os
from pathlib import Path
import socket
import subprocess
import time
import urllib.error
import urllib.request

if __name__ != "__main__":
    import pytest


def fixture_model(tmp_path):
    import numpy as np
    from uds7modell_klein import gguf_schreiben
    from uds7modell import cli
    rng = np.random.default_rng(42)
    tokens = ['<unk>', '<s>', '</s>'] + ['<0x%02X>' % n for n in range(256)]
    tokens += ['▁'] + [chr(n) for n in range(33, 127)]
    size = len(tokens)
    meta = {'llama.context_length': np.uint32(8192), 'llama.embedding_length': np.uint32(32),
            'llama.block_count': np.uint32(1), 'llama.feed_forward_length': np.uint32(64),
            'llama.attention.head_count': np.uint32(2), 'llama.attention.head_count_kv': np.uint32(2),
            'llama.attention.layer_norm_rms_epsilon': 1e-5, 'tokenizer.ggml.model': 'llama',
            'tokenizer.ggml.bos_token_id': np.uint32(1), 'tokenizer.ggml.eos_token_id': np.uint32(2),
            'tokenizer.ggml.token_type': [2, 3, 3]+[6]*256+[1]*(size-259),
            'tokenizer.ggml.scores': [0.0]*size, 'tokenizer.chat_template': '<|im_start|> <|im_end|>'}
    def weight(rows, cols):
        return rng.normal(0, .13, (rows, cols)).astype('float32')
    weights = {'token_embd.weight': weight(size,32), 'output_norm.weight': np.ones(32,'float32'),
               'output.weight': weight(size,32)}
    weights['output.weight'][:260] = 0
    for name in ('attn_norm','ffn_norm'):
        weights['blk.0.'+name+'.weight'] = np.ones(32,'float32')
    for name in ('attn_q','attn_k','attn_v','attn_output','ffn_gate','ffn_up','ffn_down'):
        dims = (32,32) if name.startswith('attn') else (32,64) if name=='ffn_down' else (64,32)
        weights['blk.0.'+name+'.weight'] = weight(*dims)
    src = gguf_schreiben(tmp_path/'toy.gguf', {k:(v,0) for k,v in weights.items()},
                         tokens=tokens, metadaten=meta)
    model = tmp_path/'toy'
    assert cli.main(['konvertieren', str(src), str(model), '--quantisiert', '--lizenz', 'MIT', '--faeden', '1']) == 0
    return model



def run_server(exe, model, slots, mode):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    command = [str(exe), "--model", str(model), "--ctx", "2048", "--slots", str(slots),
               "--kv-pool", mode, "--threads", "1", "--batch", "64", "--ubatch", "64", "--port", str(port)]
    if mode == "unified":
        command.append("--kv-prefix")
    proc = subprocess.Popen(command, stdout=subprocess.DEVNULL,
                            env=dict(os.environ, CUDA_VISIBLE_DEVICES="-1"))
    url = f"http://127.0.0.1:{port}"
    def health():
        with urllib.request.urlopen(url+"/health", timeout=5) as r:
            return json.load(r)["kv_pool"]
    def ask(prompt, n=40, stream=False):
        data = {"messages":[{"role":"user","content":prompt}], "max_tokens":n, "stream":bool(stream)}
        req = urllib.request.Request(url+"/v1/chat/completions", json.dumps(data).encode(),
                                    {"Content-Type":"application/json"})
        try:
            with urllib.request.urlopen(req,timeout=20) as r:
                if stream == "abort":
                    assert r.readline().startswith(b"data:")
                    return
                if stream:
                    return "".join(json.loads(line[6:])["choices"][0]["delta"].get("content","")
                                   for line in r if line.startswith(b"data: {"))
                return json.load(r)["choices"][0]["message"]["content"]
        except urllib.error.HTTPError as error:
            return error.code
    try:
        for _ in range(300):
            if proc.poll() is not None:
                raise RuntimeError(f"server exited {proc.returncode}")
            try:
                status = health()
                break
            except OSError:
                time.sleep(.025)
        else:
            raise TimeoutError("health")
        assert status["mode"] == ("separate" if slots == 1 else "unified"),status
        queries = ["Alpha "*70, "Beta "*70]
        answers = [ask(q) for q in queries]
        assert all(isinstance(a, str) and a for a in answers) and answers[0]!=answers[1], answers
        if slots == 1:
            return answers
        assert ask("Z"*2000,128) == 413
        assert ask(queries[0],stream=True) == answers[0]
        with concurrent.futures.ThreadPoolExecutor(2) as workers:
            for pair in [queries,queries[::-1],queries[:1]*2]*3:
                actual = list(workers.map(ask,pair))
                assert actual == [answers[queries.index(q)] for q in pair],actual
            long = workers.submit(ask, "W"*1100, 800)
            for _ in range(80):
                poll = health()
                if poll["reserved"] > 1000:
                    break
            result = ask("x"*400,100)
            assert result == 429,(result,poll,health())
            assert len(long.result())==800
        ask("A", 1800, "abort")
        for _ in range(200):
            if not health()["reserved"]:
                break
            time.sleep(.01)
        assert not health()["reserved"]
        assert ask(queries[1]) == answers[1]
        stats = health()
        assert stats["reserved"] == 0 and stats["peak_reserved"] <= 2048,stats
        assert stats["combined_decode_batches"] > 0, stats
        print(mode, stats)
        return answers
    finally:
        if proc.poll() is None:
            proc.terminate()
        proc.wait(timeout=10)


def compare(exe,model):
    reference=run_server(exe,model,1,"auto")
    assert run_server(exe,model,2,"auto")==reference
    assert run_server(exe,model,2,"unified")==reference
    print("Native KV interleaving and streaming match single-slot output")


def test_kv_native(tmp_path):
    if not os.getenv("UDS7_KV_TEST_SERVER"):
        pytest.skip("Set UDS7_KV_TEST_SERVER and UDISCO_LIB for native integration")
    compare(os.environ["UDS7_KV_TEST_SERVER"],fixture_model(tmp_path))


if __name__ == "__main__":
    import sys
    compare(*sys.argv[1:])
