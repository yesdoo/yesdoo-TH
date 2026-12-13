"""Transcribe a local audio file. No network or publishing required after fetching the base."""

from argparse import ArgumentParser
from pathlib import Path
import hashlib, json
from adapter import init, wav, Encoder, apply, scale
from decoding import decode
from download import M
from index_fit import folder
from evaluate import pieces
import torch


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    parser = ArgumentParser()
    parser.add_argument("audio", type=Path)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument(
        "--base", action="store_true", help="Use the unmodified recognizer"
    )
    choice.add_argument(
        "--conditional",
        action="store_true",
        help="Use the experimental audio-based selector",
    )
    parser.add_argument(
        "--beams",
        type=int,
        choices=(1, 5),
        default=1,
        help="1 for the main study, 5 for the secondary beam search",
    )
    args = parser.parse_args()
    if args.beams == 5:
        from beam5 import decode5 as recognize
    else:
        recognize = decode
    config = json.loads(Path("selection.json").read_text())
    if (
        sha(folder(M) / "model.safetensors")
        != "140cd6849cea900970d4e355edb45625f2e8e289378328ae46e4a3f50ad61b94"
    ):
        raise ValueError(
            "Unexpected base checkpoint. Verify download and model revision."
        )
    model, tok = init()
    if not args.base:
        delta = Path("adapter.safetensors")
        if sha(delta) != config["sha256"]:
            raise ValueError("Adapter checksum mismatch")
        apply(model, delta)
        scale(model, config["strength"])
    enc = Encoder(model)
    audio = wav(args.audio.read_bytes())
    segments = pieces(audio)
    h = enc([next(segments)])
    if args.conditional:
        from gate import gate_weights, route

        directory = Path("evidence/gate-study")
        gate = directory / "gate.safetensors"
        lock = json.loads((directory / "lock.json").read_text())
        if (
            lock["digest"] != sha(gate)
            or lock["code"] != sha(Path("gate.py"))
            or lock["primary_lock"] != sha(Path("evidence/lock.json"))
        ):
            raise ValueError("Gate provenance mismatch")
        active = bool(route(h, gate_weights(gate)).item())
        scale(model, config["strength"] if active else 0.0)
        print(
            "Selected",
            "adapter" if active else "backbone",
            file=__import__("sys").stderr,
        )
    result = [recognize(model, tok, h)[0]]
    for w in segments:
        result.append(recognize(model, tok, enc([w]))[0])
    print("".join(result))


if __name__ == "__main__":
    main()
