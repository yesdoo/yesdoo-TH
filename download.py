"""Read pinned public training and evaluation inputs. Separate test material from search."""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import requests, sys, time, os

BASE = "https://huggingface.co/"
PREFIX = "datasets/"
REVS = {
    "iapp/OpenThai2.1-ASR-Offline-20261212": "dc71e78f9f5b7e216bae785a13dab3f11266dda7",
    "nectec/LOTUSDIS": "45145d7ca2286498a31958b35628ab3c1969f808",
    "typhoon-ai/thai-dialect-isan-dataset": "dfc7e495b3069940880d184f0acfcc6b3cd4f364",
    "typhoon-ai/TVSpeech": "b5cca17eb2933e96badabb96531545ed1f1bc318",
    "speechcolab/gigaspeech2-test": "7c5aba075443894d971173df55104b5012405b61",
    "google/fleurs": "70bb2e84b976b7e960aa89f1c648e09c59f894dd",
}
M, L, I, V, G, F = REVS


def url(repo, name):
    return (
        BASE
        + ("" if repo == M else PREFIX)
        + repo
        + "/resolve/"
        + REVS[repo]
        + "/"
        + name
    )


def get(job):
    repo, f = job
    dst = Path("inputs") / repo.split("/")[-1] / Path(f).name
    dst.parent.mkdir(exist_ok=True, parents=True)
    if dst.exists():
        return
    for i in range(4):
        try:
            with requests.get(url(repo, f), timeout=(15, 100), stream=True) as r:
                if r.status_code != 200:
                    raise IOError(str(r.status_code))
                with dst.with_suffix(".part" + dst.suffix).open("wb") as fp:
                    for block in r.iter_content(1024 * 1024):
                        fp.write(block)
                if (
                    "Content-Length" in r.headers
                    and "Content-Encoding" not in r.headers
                ):
                    if dst.with_suffix(".part" + dst.suffix).stat().st_size != int(
                        r.headers["Content-Length"]
                    ):
                        raise IOError("short read")
                dst.with_suffix(".part" + dst.suffix).rename(dst)
                print("received", repo, f, dst.stat().st_size, flush=True)
                return
        except Exception as exc:
            print("retry", repo, f, type(exc).__name__, str(exc)[:38], flush=True)
            time.sleep(2**i)
    raise RuntimeError(str(job))


def parquet(k, s, n):
    return [(k, f"data/{s}-{i:05d}-of-{n:05d}.parquet") for i in range(n)]


def fleurs(s):
    return [(F, "parquet-data/th_th/" + s + "-00000-of-00001.parquet")]


def main(mode):
    sources = {
        "base": [
            (M, f)
            for f in [
                "config.json",
                "generation_config.json",
                "tokenizer_config.json",
                "tokenizer.json",
                "preprocessor_config.json",
                "normalizer.json",
                "added_tokens.json",
                "vocab.json",
                "special_tokens_map.json",
                "merges.txt",
                "model.safetensors",
                "NOTICE",
                "LICENSE",
            ]
        ],
        "fit": parquet(L, "validation", 3)
        + fleurs("validation")
        + fleurs("train")
        + parquet(L, "train", 17),
        "test": fleurs("test")
        + parquet(I, "test", 2)
        + parquet(V, "test", 1)
        + [(G, "th/test.tsv"), (G, "th/test.tar.gz")]
        + parquet(L, "test", 4),
    }
    jobs = sum((sources[m] for m in mode), [])
    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(get, jobs))
    print("READY", mode, flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
