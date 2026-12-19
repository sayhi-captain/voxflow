#!/usr/bin/env python3
"""Fetch and convert livekit/eot-bench-data into voxflow eval/dataset format.

Supports two modes:
  - api (default, zero Python dependencies): fetches rows via Hugging Face's
    Dataset Server API with multi-threaded, resumable audio downloads and
    16 kHz mono PCM16 WAV transcoding via stdlib wave / ffmpeg / afconvert.
  - parquet: downloads data/<lang>/*.parquet from Hugging Face Hub into a local
    cache and decodes locally via pyarrow.

Examples:
  # Full EN + ZH dataset (zero pip dependencies, 8 parallel workers, resumable)
  python3 scripts/fetch_eot_bench.py --mode api --langs en,zh --max-per-lang 0 --workers 8 --out eval/datasets/eot-bench

  # Quick smoke subset
  python3 scripts/fetch_eot_bench.py --mode api --langs en,zh --max-per-lang 20 --require-pause --out eval/datasets/eot-bench
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

TARGET_SR = 16000
LANG_CODE_MAP = {
    "en": "en-US",
    "zh": "zh-CN",
    "ja": "ja-JP",
    "ko": "ko-KR",
    "de": "de-DE",
    "es": "es-ES",
    "fr": "fr-FR",
    "it": "it-IT",
    "pt": "pt-BR",
    "nl": "nl-NL",
    "ar": "ar-SA",
    "hi": "hi-IN",
    "id": "id-ID",
    "tr": "tr-TR",
}


def http_get_json(url: str, timeout: int = 45) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": "voxflow-eot-bench/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def http_get_bytes(url: str, timeout: int = 60) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "voxflow-eot-bench/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def download_to_cache(url: str, cache_path: Path) -> Path:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists() and cache_path.stat().st_size > 0:
        return cache_path
    tmp = cache_path.with_suffix(cache_path.suffix + ".part")
    print(f"[eot-bench] Downloading {url} -> {cache_path}", file=sys.stderr, flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "voxflow-eot-bench/1.0"})
    with urllib.request.urlopen(req, timeout=300) as resp, open(tmp, "wb") as out:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
    tmp.replace(cache_path)
    return cache_path


def transcode_bytes_to_pcm16_16k(raw: bytes, ext_hint: str = ".wav") -> bytes:
    """Convert raw audio bytes (WAV/FLAC/OGG/MP3) to 16 kHz mono PCM16 bytes."""
    if raw[:4] == b"RIFF":
        try:
            with wave.open(io.BytesIO(raw), "rb") as wf:
                if wf.getnchannels() == 1 and wf.getsampwidth() == 2 and wf.getframerate() == TARGET_SR:
                    return wf.readframes(wf.getnframes())
        except wave.Error:
            pass

    ffmpeg = shutil.which("ffmpeg")
    afconvert = shutil.which("afconvert")

    with tempfile.TemporaryDirectory(prefix="voxflow-audio-") as td:
        src = Path(td) / f"in{ext_hint}"
        dst = Path(td) / "out.wav"
        src.write_bytes(raw)
        if ffmpeg:
            subprocess.run(
                [ffmpeg, "-y", "-loglevel", "error", "-i", str(src), "-ac", "1", "-ar", str(TARGET_SR), "-f", "wav", str(dst)],
                check=True,
            )
        elif afconvert:
            subprocess.run(
                [afconvert, "-f", "WAVE", "-d", f"LEI16@{TARGET_SR}", "-c", "1", str(src), str(dst)],
                check=True,
            )
        else:
            raise RuntimeError("Neither ffmpeg nor macOS afconvert is available to transcode audio")

        with wave.open(str(dst), "rb") as wf:
            return wf.readframes(wf.getnframes())


def write_wav_16k_bytes(path: Path, pcm_bytes: bytes, tail_silence_ms: int) -> None:
    tail_bytes = b"\x00\x00" * int(TARGET_SR * tail_silence_ms / 1000)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(TARGET_SR)
        wf.writeframes(pcm_bytes + tail_bytes)


def _causal_text_up_to(words: Any, cutoff_ms: int, is_cjk: bool) -> str:
    if not isinstance(words, list) or not words:
        return ""
    out: List[str] = []
    for w in words:
        if not isinstance(w, dict):
            continue
        end_s = w.get("end") if w.get("end") is not None else w.get("start")
        if end_s is None:
            continue
        if int(round(float(end_s) * 1000)) <= cutoff_ms + 80:
            tok = str(w.get("word") or w.get("text") or "").strip()
            if tok:
                out.append(tok)
    return ("" if is_cjk else " ").join(out).strip()


def extract_spans_and_text(row: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], bool]:
    """Map livekit/eot-bench-data row columns to voxflow Annotation spans."""
    lang = str(row.get("language") or "").lower()
    is_cjk = lang.startswith(("zh", "ja", "ko"))
    words = row.get("words")

    user_text = ""
    for key in ("transcript", "text", "user_text", "spoken_text"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            user_text = val.strip()
            break
    if not user_text and isinstance(row.get("messages"), list):
        for msg in reversed(row["messages"]):
            if isinstance(msg, dict) and msg.get("role") == "user" and msg.get("content"):
                user_text = str(msg["content"]).strip()
                break

    raw_spans = None
    for key in ("silence_spans", "spans", "silences", "labels", "segments"):
        val = row.get(key)
        if isinstance(val, str) and val.strip().startswith("["):
            try:
                val = json.loads(val)
            except json.JSONDecodeError:
                pass
        if isinstance(val, list) and val:
            raw_spans = val
            break

    spans: List[Dict[str, Any]] = []
    has_eot = False

    if raw_spans is not None:
        for sp in raw_spans:
            if not isinstance(sp, dict):
                continue
            label = str(sp.get("label") or sp.get("type") or sp.get("kind") or "").strip().lower()
            start = sp.get("start_ms")
            end = sp.get("end_ms")
            if start is None:
                s_sec = sp.get("start") if sp.get("start") is not None else sp.get("start_s")
                start = int(round(float(s_sec) * 1000)) if s_sec is not None else 0
            else:
                start = int(round(float(start)))
            if end is None:
                e_sec = sp.get("end") if sp.get("end") is not None else sp.get("end_s")
                end = int(round(float(e_sec) * 1000)) if e_sec is not None else start
            else:
                end = int(round(float(end)))

            start = max(0, start)
            end = max(start, end)
            sp_text = str(sp.get("text") or "").strip() or _causal_text_up_to(words, start, is_cjk)

            if label in ("eot", "end_of_turn", "complete", "turn_end"):
                entry: Dict[str, Any] = {"type": "eot", "start_ms": start, "end_ms": start}
                txt = sp_text or user_text
                if txt:
                    entry["text"] = txt
                spans.append(entry)
                has_eot = True
            elif label in ("hold", "pause", "incomplete", "mid_turn"):
                if end > start:
                    entry = {"type": "pause", "start_ms": start, "end_ms": end}
                    if sp_text:
                        entry["text"] = sp_text
                    spans.append(entry)

    spans.sort(key=lambda s: (s["start_ms"], 0 if s["type"] == "pause" else 1))
    return spans, has_eot


def hf_api_list_parquet(hf_endpoint: str, repo_id: str, lang: str) -> List[str]:
    url = f"{hf_endpoint.rstrip('/')}/api/datasets/{repo_id}/tree/main/data/{urllib.parse.quote(lang)}"
    entries = http_get_json(url)
    files = [
        e["path"]
        for e in entries
        if isinstance(e, dict) and e.get("type") == "file" and e.get("path", "").endswith(".parquet")
    ]
    files.sort()
    return files


def fetch_via_parquet(args: argparse.Namespace, out_dir: Path, langs: List[str]) -> List[Dict[str, str]]:
    try:
        import pyarrow.parquet as pq  # type: ignore
    except ImportError:
        print(
            "[eot-bench] --mode parquet requires pyarrow. Use --mode api (zero dependencies) or install pyarrow.",
            file=sys.stderr,
        )
        raise SystemExit(1)

    cache_dir = Path(args.cache_dir)
    manifest_items: List[Dict[str, str]] = []

    for lang in langs:
        parquets = hf_api_list_parquet(args.hf_endpoint, args.repo, lang)
        if not parquets:
            print(f"[eot-bench] Warning: no parquet files found for lang={lang}", file=sys.stderr)
            continue

        exported = 0
        for rel_path in parquets:
            url = f"{args.hf_endpoint.rstrip('/')}/datasets/{args.repo}/resolve/main/{rel_path}"
            local_pq = download_to_cache(url, cache_dir / rel_path)
            pf = pq.ParquetFile(local_pq)

            for batch in pf.iter_batches(batch_size=64):
                rows = batch.to_pylist()
                if args.inspect_only and rows:
                    sample = {
                        k: (f"<audio bytes={len(v.get('bytes') or b'')}>" if k == "audio" and isinstance(v, dict) else v)
                        for k, v in rows[0].items()
                    }
                    print(json.dumps(sample, ensure_ascii=False, indent=2)[:2500])
                    return []

                for row in rows:
                    if args.max_per_lang > 0 and exported >= args.max_per_lang:
                        break
                    spans, has_eot = extract_spans_and_text(row)
                    if not spans or not has_eot:
                        continue
                    if args.require_pause and not any(s["type"] == "pause" for s in spans):
                        continue

                    audio_obj = row.get("audio")
                    if not isinstance(audio_obj, dict) or not audio_obj.get("bytes"):
                        continue
                    ext = os.path.splitext(str(audio_obj.get("path") or ""))[1] or ".wav"
                    try:
                        pcm_bytes = transcode_bytes_to_pcm16_16k(audio_obj["bytes"], ext_hint=ext)
                    except Exception as exc:
                        print(f"[eot-bench] Skip {lang}#{row.get('id')}: {exc}", file=sys.stderr)
                        continue

                    item_id = f"{lang}-{exported + 1:04d}"
                    wav_name = f"{item_id}.wav"
                    ann_name = f"{item_id}.json"
                    write_wav_16k_bytes(out_dir / wav_name, pcm_bytes, args.tail_ms)
                    ann = {
                        "audio": wav_name,
                        "lang": LANG_CODE_MAP.get(lang, lang),
                        "spans": spans,
                    }
                    (out_dir / ann_name).write_text(
                        json.dumps(ann, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
                    )
                    manifest_items.append({"id": item_id, "annotation": ann_name})
                    exported += 1
                    if exported % 100 == 0:
                        print(f"[eot-bench] {lang}: exported {exported} turns...", file=sys.stderr, flush=True)

                if args.max_per_lang > 0 and exported >= args.max_per_lang:
                    break
            if args.max_per_lang > 0 and exported >= args.max_per_lang:
                break

        print(f"[eot-bench] Exported {exported} turns for lang={lang}", file=sys.stderr, flush=True)

    return manifest_items


def fetch_via_api(args: argparse.Namespace, out_dir: Path, langs: List[str]) -> List[Dict[str, str]]:
    manifest_items: List[Dict[str, str]] = []
    api_base = args.datasets_server.rstrip("/")

    def get_json_retry(url: str) -> Any:
        for attempt in range(5):
            try:
                return http_get_json(url, timeout=45)
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(1.5 * (attempt + 1))

    def process_one(lang: str, item_id: str, src_url: str, spans: List[Dict[str, Any]]) -> Tuple[str, str]:
        wav_name = f"{item_id}.wav"
        ann_name = f"{item_id}.json"
        wav_path = out_dir / wav_name
        ann_path = out_dir / ann_name
        if wav_path.exists() and wav_path.stat().st_size > 44 and ann_path.exists():
            return item_id, ann_name
        ext = os.path.splitext(urllib.parse.urlparse(src_url).path)[1] or ".wav"
        last_err: Optional[Exception] = None
        for attempt in range(4):
            try:
                raw = http_get_bytes(src_url, timeout=60)
                pcm_bytes = transcode_bytes_to_pcm16_16k(raw, ext_hint=ext)
                write_wav_16k_bytes(wav_path, pcm_bytes, args.tail_ms)
                ann = {
                    "audio": wav_name,
                    "lang": LANG_CODE_MAP.get(lang, lang),
                    "spans": spans,
                }
                ann_path.write_text(json.dumps(ann, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                return item_id, ann_name
            except Exception as exc:
                last_err = exc
                time.sleep(1.0 * (attempt + 1))
        raise RuntimeError(f"{item_id}: {last_err}")

    for lang in langs:
        tasks: List[Tuple[str, str, List[Dict[str, Any]]]] = []
        offset = 0
        page_size = 100
        total_reported = None
        while args.max_per_lang == 0 or len(tasks) < args.max_per_lang:
            params = urllib.parse.urlencode(
                {
                    "dataset": args.repo,
                    "config": lang,
                    "split": args.split,
                    "offset": offset,
                    "length": page_size,
                }
            )
            data = get_json_retry(f"{api_base}/rows?{params}")
            if total_reported is None:
                total_reported = data.get("num_rows_total")
                print(f"[eot-bench] lang={lang} total_rows={total_reported}", file=sys.stderr, flush=True)
            rows = data.get("rows") or []
            if not rows:
                break

            if args.inspect_only:
                sample = rows[0].get("row", rows[0])
                print(json.dumps(sample, ensure_ascii=False, indent=2)[:2500])
                return []

            for wrapped in rows:
                if args.max_per_lang > 0 and len(tasks) >= args.max_per_lang:
                    break
                row = wrapped.get("row", wrapped)
                spans, has_eot = extract_spans_and_text(row)
                if not spans or not has_eot:
                    continue
                if args.require_pause and not any(s["type"] == "pause" for s in spans):
                    continue

                audio_field = row.get("audio")
                src_url = ""
                if isinstance(audio_field, list) and audio_field and isinstance(audio_field[0], dict):
                    src_url = audio_field[0].get("src") or ""
                elif isinstance(audio_field, dict):
                    src_url = audio_field.get("src") or ""
                if not src_url:
                    continue

                item_id = f"{lang}-{len(tasks) + 1:04d}"
                tasks.append((item_id, src_url, spans))

            offset += len(rows)
            if len(rows) < page_size:
                break

        print(f"[eot-bench] lang={lang}: downloading {len(tasks)} valid turns ({args.workers} workers)...", file=sys.stderr, flush=True)
        done = 0
        skipped = 0
        lang_items: List[Dict[str, str]] = []
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futs = [pool.submit(process_one, lang, iid, url, sp) for iid, url, sp in tasks]
            for fut in as_completed(futs):
                try:
                    iid, ann_name = fut.result()
                    lang_items.append({"id": iid, "annotation": ann_name})
                except Exception as exc:
                    skipped += 1
                    print(f"[eot-bench] Skip: {exc}", file=sys.stderr)
                done += 1
                if done % 100 == 0 or done == len(tasks):
                    print(f"[eot-bench] lang={lang}: {done}/{len(tasks)} done (skipped={skipped})", file=sys.stderr, flush=True)

        lang_items.sort(key=lambda x: x["id"])
        manifest_items.extend(lang_items)

    return manifest_items


def main() -> int:
    parser = argparse.ArgumentParser(description="Import livekit/eot-bench-data into voxflow dataset format")
    parser.add_argument("--mode", choices=("parquet", "api"), default="api", help="Fetch mode")
    parser.add_argument("--repo", default="livekit/eot-bench-data", help="Hugging Face dataset repo ID")
    parser.add_argument("--split", default="validation", help="Dataset split name (api mode)")
    parser.add_argument("--hf-endpoint", default=os.environ.get("HF_ENDPOINT", "https://huggingface.co"))
    parser.add_argument(
        "--datasets-server",
        default=os.environ.get("HF_DATASETS_SERVER", "https://datasets-server.huggingface.co"),
        help="Hugging Face Datasets Server base URL (api mode)",
    )
    parser.add_argument("--langs", default="en,zh", help="Comma-separated language configs (e.g. en,zh)")
    parser.add_argument("--max-per-lang", type=int, default=0, help="Maximum turns per language (0=all)")
    parser.add_argument("--workers", type=int, default=8, help="Parallel download workers in api mode")
    parser.add_argument("--require-pause", action="store_true", help="Keep only turns containing >= 1 hold/pause span")
    parser.add_argument("--tail-ms", type=int, default=2500, help="Trailing silence appended to each WAV (ms)")
    parser.add_argument("--cache-dir", default="out/hf-cache/eot-bench", help="Parquet cache directory")
    parser.add_argument("--out", default="eval/datasets/eot-bench", help="Output dataset directory")
    parser.add_argument("--inspect-only", action="store_true", help="Print first row schema and exit")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    langs = [x.strip() for x in args.langs.split(",") if x.strip()]

    if args.mode == "parquet":
        manifest_items = fetch_via_parquet(args, out_dir, langs)
    else:
        manifest_items = fetch_via_api(args, out_dir, langs)

    if args.inspect_only:
        return 0
    if not manifest_items:
        print("[eot-bench] No valid turns exported. Run with --inspect-only to inspect row columns.", file=sys.stderr)
        return 2

    manifest = {
        "name": f"eot-bench-{'-'.join(langs)}",
        "lang": LANG_CODE_MAP.get(langs[0], langs[0]) if len(langs) == 1 else "multi",
        "synthetic": False,
        "items": manifest_items,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[eot-bench] Wrote {len(manifest_items)} items to {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
