"""Build the GitHub Pages site in .cache/pages using the shared dashboard templates."""

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, select_autoescape

ROOT = Path(__file__).resolve().parents[1]
STAGES = ("recognition", "architecture", "statistics", "history", "about")
FRONT = ROOT / "frontend"
REPO_URL = "https://github.com/quannger06/Handwritten-Digit-Recognition-CNN"
CHARTS = (
    "class_distribution",
    "confusion_matrix",
    "misclassified_samples",
    "precision_recall_f1",
    "training_accuracy",
    "training_loss",
)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def build(destination):
    info = load(ROOT / "models/model_info.json")
    export = ROOT / "models/browser"
    manifest = load(export / "manifest.json")
    metrics = load(export / "dashboard.json")
    evaluation = metrics["evaluation"]
    if (manifest["run_id"], manifest["epoch"]) != (info["run_id"], info["best_epoch"]) or (
        evaluation["run_id"],
        evaluation["best_epoch"],
    ) != (info["run_id"], info["best_epoch"]):
        raise ValueError("Export the selected weights and evaluate that checkpoint before publishing.")
    if hashlib.sha256((export / "weights.f32").read_bytes()).hexdigest() != manifest["sha256"]:
        raise ValueError("Browser weights failed integrity verification.")
    destination.mkdir(parents=True, exist_ok=True)
    env = Environment(loader=FileSystemLoader(FRONT / "templates"), autoescape=select_autoescape(["html"]))
    routes = {
        "/": "index.html",
        "/docs": REPO_URL + "/blob/main/docs/API_DOCUMENTATION.md",
        **{"/" + page: page + ".html" for page in STAGES[1:]},
    }

    def relative(match):
        attr, route = match.groups()
        url = routes.get(route, route.lstrip("/"))
        if (attr == "src" and url.endswith(".js")) or (attr == "href" and url.endswith(".css")):
            source = FRONT / url.replace("runtime/", "pages/", 1)
            url += "?v=" + hashlib.sha256(source.read_bytes()).hexdigest()[:12]
        return f'{attr}="{url}"'

    for page in STAGES:
        name = "index" if page == "recognition" else page
        html = env.get_template(name + ".html").render(page=page, structure=info, browser_demo=True)
        html = re.sub(r'(href|src)="(/[^"]*)"', relative, html)
        (destination / (name + ".html")).write_text(html, encoding="utf-8")
    for name in ("css", "js", "images"):
        shutil.copytree(FRONT / "static" / name, destination / "static" / name, dirs_exist_ok=True)
    shutil.copytree(FRONT / "pages", destination / "runtime", dirs_exist_ok=True)
    (destination / "model").mkdir(exist_ok=True)
    for name in ("weights.f32", "manifest.json"):
        shutil.copyfile(export / name, destination / "model" / name)
    (destination / "figures").mkdir(exist_ok=True)
    for name in CHARTS:
        shutil.copyfile(ROOT / "results/figures" / (name + ".png"), destination / "figures" / (name + ".png"))
    payload = {
        "model": {
            k: info[k] for k in ("parameters", "experiment", "best_epoch", "weight_bytes", "training_seconds")
        },
        "metrics": metrics,
    }
    (destination / "experiment.json").write_text(json.dumps(payload), encoding="utf-8")
    (destination / ".nojekyll").touch()
    print(f"Built {len(STAGES)} static pages in {destination.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / ".cache/pages")
    build(parser.parse_args().output)
