#!/usr/bin/env python3
"""
Convert official PP-OCRv5 mobile ONNX models into pre-optimized FlatBuffers `.ort`
files and package 4-file mangaOCR model bundles + `manifest.json`.

Requirements:
    pip install onnxruntime==1.20.0

Usage:
    python tools/convert_ppocrv5_to_ort.py --out-dir ./dist_packs --base-url https://github.com/<owner>/mangaOCR/releases/download/v1.0.0
"""
import argparse
import hashlib
import json
import os
import urllib.request
import zipfile
import onnxruntime as ort

MODELS = {
    "det": (
        "ch_PP-OCRv5_det_mobile.onnx",
        "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv5/det/ch_PP-OCRv5_det_mobile.onnx",
        "4d97c44a20d30a81aad087d6a396b08f786c4635742afc391f6621f5c6ae78ae",
    ),
    "rec_jp_zh": (
        "ch_PP-OCRv5_rec_mobile.onnx",
        "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv5/rec/ch_PP-OCRv5_rec_mobile.onnx",
        "5825fc7ebf84ae7a412be049820b4d86d77620f204a041697b0494669b1742c5",
    ),
    "rec_ko": (
        "korean_PP-OCRv5_rec_mobile.onnx",
        "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv5/rec/korean_PP-OCRv5_rec_mobile.onnx",
        "cd6e2ea50f6943ca7271eb8c56a877a5a90720b7047fe9c41a2e541a25773c9b",
    ),
}


def download_verified(cache_dir: str, filename: str, url: str, expected_sha: str) -> str:
    dest = os.path.join(cache_dir, filename)
    if not (os.path.isfile(dest) and os.path.getsize(dest) > 0):
        print(f"[download] {filename} <- {url}")
        req = urllib.request.Request(url, headers={"User-Agent": "mangaOCR-pack-builder/1.0"})
        tmp = dest + ".part"
        with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as out:
            while True:
                chunk = resp.read(262144)
                if not chunk:
                    break
                out.write(chunk)
        os.replace(tmp, dest)
    sha = hashlib.sha256(open(dest, "rb").read()).hexdigest()
    if sha.lower() != expected_sha.lower():
        raise RuntimeError(f"SHA-256 mismatch for {filename}: got {sha}, expected {expected_sha}")
    return dest


def convert_to_ort(onnx_path: str, ort_path: str) -> None:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
    opts.optimized_model_filepath = ort_path
    opts.add_session_config_entry("session.save_model_format", "ORT")
    sess = ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])
    del sess
    # Smoke-verify the produced FlatBuffers .ort file loads cleanly.
    ort.InferenceSession(ort_path, providers=["CPUExecutionProvider"])


def package_bundle(
    out_dir: str,
    pack_id: str,
    version: str,
    zip_name: str,
    det_ort: str,
    rec_onnx_meta: str,
    rec_ort: str,
    scripts: list[str],
    base_url: str,
) -> dict:
    meta_sess = ort.InferenceSession(rec_onnx_meta, providers=["CPUExecutionProvider"])
    chars = meta_sess.get_modelmeta().custom_metadata_map["character"].splitlines()
    vocab_lines = chars + [" "]
    vocab_dim = meta_sess.get_outputs()[0].shape[-1]
    assert len(vocab_lines) == vocab_dim - 1, f"Vocab mismatch: {len(vocab_lines)} vs {vocab_dim - 1}"

    config = {
        "packId": pack_id,
        "detectorInputSize": 640,
        "detectorOutputMode": "dbnet",
        "detectorNormalization": "imagenet",
        "dbNetThreshold": 0.30,
        "dbNetUnclipRatio": 1.6,
        "scoreThreshold": 0.45,
        "nmsIouThreshold": 0.45,
        "recognizerHeight": 48,
        "recognizerChannels": 3,
        "blankIndex": 0,
        "rotateVerticalLines": True,
        "maxEdgeReOcrPerFrame": 4,
        "recognizerOutputIsProbabilities": True,
    }

    zip_path = os.path.join(out_dir, zip_name)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        zf.write(det_ort, "detector.ort")
        zf.write(rec_ort, "recognizer.ort")
        zf.writestr("vocab.txt", ("\n".join(vocab_lines) + "\n").encode("utf-8"))
        zf.writestr("config.json", (json.dumps(config, indent=2) + "\n").encode("utf-8"))

    raw = open(zip_path, "rb").read()
    sha = hashlib.sha256(raw).hexdigest()
    print(f"[pack] {zip_name}: {len(raw) / 1024 / 1024:.2f} MiB sha256={sha}")
    return {
        "id": pack_id,
        "version": version,
        "fileName": zip_name,
        "sha256": sha,
        "sizeBytes": len(raw),
        "downloadUrl": f"{base_url.rstrip('/')}/{zip_name}",
        "scripts": scripts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build mangaOCR FlatBuffers .ort model bundles.")
    parser.add_argument("--out-dir", default="./dist_packs")
    parser.add_argument("--cache-dir", default="./.model_cache")
    parser.add_argument("--version", default="5.0.1-ort")
    parser.add_argument("--base-url", default="https://github.com/capwhite9-a11y/mangaOCR/releases/download/v1.0.0")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.cache_dir, exist_ok=True)
    ort_dir = os.path.join(args.cache_dir, "ort")
    os.makedirs(ort_dir, exist_ok=True)

    det_onnx = download_verified(args.cache_dir, *MODELS["det"])
    rec_jp_onnx = download_verified(args.cache_dir, *MODELS["rec_jp_zh"])
    rec_ko_onnx = download_verified(args.cache_dir, *MODELS["rec_ko"])

    det_ort = os.path.join(ort_dir, "det.ort")
    rec_jp_ort = os.path.join(ort_dir, "rec_jp_zh.ort")
    rec_ko_ort = os.path.join(ort_dir, "rec_ko.ort")
    convert_to_ort(det_onnx, det_ort)
    convert_to_ort(rec_jp_onnx, rec_jp_ort)
    convert_to_ort(rec_ko_onnx, rec_ko_ort)

    packs = [
        package_bundle(
            args.out_dir, "ppocrv5-jp-zh-mobile", args.version, "comic-jp-zh-v5.zip",
            det_ort, rec_jp_onnx, rec_jp_ort, ["JAPANESE", "CHINESE"], args.base_url,
        ),
        package_bundle(
            args.out_dir, "ppocrv5-ko-mobile", args.version, "comic-ko-v5.zip",
            det_ort, rec_ko_onnx, rec_ko_ort, ["KOREAN"], args.base_url,
        ),
    ]
    manifest_path = os.path.join(args.out_dir, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump({"packs": packs}, f, indent=2)
    print(f"[done] wrote {manifest_path}")


if __name__ == "__main__":
    main()
