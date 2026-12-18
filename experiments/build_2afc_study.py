"""Build the v11 pair study locally, or audit and package an existing build."""
import argparse
import hashlib
import json
import secrets
import subprocess
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "outputs_replay/study_2afc"
KEY = SITE / "private_key.json"
ARCHIVE = SITE.parent / "participants.zip"
MANIFESTS = {
    "results/benchmark_30scene/p0_fairness_v8.json": "758908df10a53a35a1273774f27c02fff0fdd42aa20275fa5bec5adf2cb4d9fc",
    "results/stress_test/killer_results_v9.json": "e3f84b0f8819878fa02027f1f37325c87fee66cab4345fcd81b57105a22f78df",
}
# Both mandatory GLM W0052 and D0032 are Dark in v8. Match the pooled
# strata with two distinct Warm-Complex Qwen stories, preserving v8 labels.
PLAN = {
    "glm_low/vvb_D0088/shot_03": "trustmark_q",
    "glm_low/vvb_W0052/shot_02": "trustmark_q",
    "glm_low/vvb_D0032/shot_01": "videoseal",
    "qwen_nothink/vvb_D0049/shot_05": "pixelseal",
    "qwen_nothink/vvb_D0072/shot_02": "videoseal",
    "qwen_nothink/vvb_W0441/shot_02": "pixelseal",
    "black_pythagorean_proof": "trustmark_q",
    "light_static_architecture": "trustmark_q",
    "dark_gradient_descent": "pixelseal",
    "black_unit_circle_sine": "videoseal",
    "light_polygon_morph": "videoseal",
    "rich_fourier_epicycles": "pixelseal",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def probe(path, frames, fmt):
    streams = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries",
        "stream=codec_name,width,height,avg_frame_rate,nb_frames,pix_fmt", "-of", "json", path
    ]))["streams"]
    require(streams == [dict(codec_name="h264", width=1280, height=720, pix_fmt=fmt,
                             avg_frame_rate="30/1", nb_frames=str(frames))],
            f"Unexpected video properties for {path}: {streams}")


def frozen_sources():
    for name, sha in MANIFESTS.items():
        require(digest(ROOT / name) == sha, f"Manifest changed: {name}")
    v8, v9 = [json.loads((ROOT / name).read_text()) for name in MANIFESTS]
    scenes = {s["scene"]: s for s in v8["scenes"]}
    require(len(scenes) == 30 and Counter(scenes[s]["bucket"] for s in PLAN) == {
        "Dark": 2, "Bright-Flat": 2, "Warm-Complex": 2, "Pure-Black": 2,
        "Light-White": 2, "Dark-Studio": 1, "Rich-Motion": 1}, "Invalid strata")
    require(Counter(PLAN.values()) == {"trustmark_q": 4, "videoseal": 4, "pixelseal": 4},
            "Unbalanced baseline assignments")
    tm = {r["scene"]: r["input"] for r in v9["records"]
          if r["method"] == "trustmark_q" and r["attack"] == "native"}
    sources = {}
    for name, method in PLAN.items():
        s = scenes[name]
        q = s["quality"]["unified"]
        refs = {"clean": q["clean_master"], "unified": q["marked_master"],
                method: tm[name] if method == "trustmark_q" else s["scores"][method]["native"]["input"]}
        for ref in refs.values():
            path = ROOT / ref["path"]
            require(digest(path) == ref["sha256"], f"SHA-256 mismatch: {path}")
            probe(path, q["frame_count"], "gbrp")
        sources[name] = dict(scene=name, bucket=s["bucket"], frames=q["frame_count"], sources=refs)
    print("Verified 2 frozen manifests and 36 native RGB masters.", flush=True)
    return sources


def encode(source, output, block):
    # Use distinct GOP limits across blocks to avoid byte-identical matching
    # across tasks. Within each pair the entire encoding pipeline is identical.
    subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-n", "-i", source, "-map", "0:v:0",
        "-map_metadata", "-1", "-an", "-vf", "scale=out_color_matrix=bt709:out_range=tv",
        "-c:v", "libx264", "-threads", "4", "-crf", "12", "-g", str(60 if block == 1 else 90),
        "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_range", "tv",
        "-movflags", "+faststart", output
    ], check=True)


def build(sources):
    require(not KEY.exists(), "Existing key protected. Use --verify or --package.")
    (SITE / "clips").mkdir(parents=True, exist_ok=True)
    for name in ("index.html", "app.js", "style.css"):
        (SITE / name).write_bytes((ROOT / "experiments/study_ui" / name).read_bytes())
    trials = {}
    for block in (1, 2):
        order = list(PLAN)
        secrets.SystemRandom().shuffle(order)
        for name in order:
            n = len(trials) + 1
            pair = ["unified", "clean" if block == 1 else PLAN[name]]
            secrets.SystemRandom().shuffle(pair)
            clips = {}
            for side, method in zip("xy", pair):
                filename = f"clips/trial_{n:02d}_{side}.mp4"
                output = SITE / filename
                encode(ROOT / sources[name]["sources"][method]["path"], output, block)
                clips[side] = dict(method=method, file=filename, sha256=digest(output))
            trials[str(n)] = dict(block=block, scene=name, clips=clips)
            print(f"Encoded {n}/24", flush=True)
    data = dict(version=11, manifests=MANIFESTS, scenes=sources, trials=trials)
    data["study_id"] = study_id(trials)
    KEY.write_text(json.dumps(data, indent=2) + "\n")
    (SITE / "study.js").write_text(f'const STUDY_ID = "{data["study_id"]}";\n')


def study_id(trials):
    return hashlib.sha256("".join(trials[str(i)]["clips"][s]["sha256"]
                                  for i in range(1, 25) for s in "xy").encode()).hexdigest()[:24]


def verify(sources):
    data = json.loads(KEY.read_text())
    trials = data["trials"]
    require(data["scenes"] == sources and data["manifests"] == MANIFESTS, "Source set mismatch")
    require(data["study_id"] == study_id(trials) and (SITE / "study.js").read_text() ==
            f'const STUDY_ID = "{data["study_id"]}";\n', "Study ID mismatch")
    public = ["index.html", "study.js", "app.js", "style.css"]
    for block in (1, 2):
        group = [trials[str(i + (block - 1) * 12)] for i in range(1, 13)]
        require({t["scene"] for t in group} == set(PLAN), "Scene mismatch")
        for i, t in enumerate(group, 1 + 12 * (block - 1)):
            scene = t["scene"]
            methods = {"unified", "clean" if block == 1 else PLAN[scene]}
            require(t["block"] == block and {c["method"] for c in t["clips"].values()} == methods,
                    "Condition mismatch")
            for side in "xy":
                c = t["clips"][side]
                file = f"clips/trial_{i:02d}_{side}.mp4"
                require(c["file"] == file and digest(SITE / file) == c["sha256"], file)
                probe(SITE / file, sources[scene]["frames"], "yuv420p")
                public.append(file)
    size = sum(f.stat().st_size for f in SITE.rglob("*") if f.is_file())
    print(f"Verified 48 H.264 clips. Site size {size:,} bytes.")
    require(size < 40_000_000, "Site exceeds 40 MB")
    return public


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--verify", action="store_true", help="Only audit the existing build")
    modes.add_argument("--package", action="store_true", help="Audit and zip public files only")
    args = parser.parse_args()
    masters = frozen_sources()
    if not (args.verify or args.package):
        build(masters)
    files = verify(masters)
    if args.package:
        with zipfile.ZipFile(ARCHIVE, "w", zipfile.ZIP_DEFLATED) as archive:
            for filename in files:
                archive.write(SITE / filename, filename)
        print(f"Participant ZIP: {ARCHIVE} ({ARCHIVE.stat().st_size:,} bytes)")

