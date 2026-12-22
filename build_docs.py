"""Build docs/report.pdf and docs/slides.pdf. Every number is read from results/ (or git), never typed by hand."""
import csv
import json
import subprocess
from pathlib import Path
from string import Template

ROOT = Path(__file__).parent
RES, DOCS = ROOT / "results", ROOT / "docs"
DIMS = ("2", "8", "16")


def git_first_commit(path):
    """Short ID of the commit that first added `path`."""
    out = subprocess.run(["git", "log", "--diff-filter=A", "--format=%h", "--", path],
                         cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
    return out[-1] if out else "uncommitted"


def values():
    frozen = json.loads((RES / "frozen_setup.json").read_text())
    test = json.loads((RES / "test_results.json").read_text())
    rows = list(csv.DictReader(open(RES / "per_image_test_mse.csv")))
    per_image = {r["sample_id"]: {d: float(r[f"mse_d{d}"]) for d in DIMS} for r in rows}
    err = {d: [float(r[f"mse_d{d}"]) for r in rows] for d in DIMS}
    t = test["test_mse_by_d"]
    pct = lambda a, b: f"{100 * (b - a) / a:+.1f}%"
    v = {
        "n_test": len(rows),
        "seed": frozen["setup"]["seed"], "epochs": frozen["setup"]["epochs"],
        "batch": frozen["setup"]["batch_size"], "lr": frozen["setup"]["learning_rate"],
        "freeze_commit": git_first_commit("results/frozen_setup.json"),
        "test_commit": git_first_commit("results/test_results.json"),
        "base_val": f"{frozen['mean_image_val_mse']:.4f}", "base_test": f"{test['mean_image_test_mse']:.4f}",
        "chg_2_8": pct(t["2"]["test_mse"], t["8"]["test_mse"]),
        "chg_8_16": pct(t["8"]["test_mse"], t["16"]["test_mse"]),
        "chg_2_base": pct(test["mean_image_test_mse"], t["2"]["test_mse"]),
        "wins_8_over_2": sum(a < b for a, b in zip(err["8"], err["2"])),
        "wins_16_over_8": sum(a < b for a, b in zip(err["16"], err["8"])),
        "extra_params_8_16": t["16"]["params"] - t["8"]["params"],
        "params_per_dim": (t["16"]["params"] - t["8"]["params"]) // (16 - 8),
        "small_a": test["smallest_test_ids"][0], "small_b": test["smallest_test_ids"][1],
        "worst_a": test["worst_d2_test_ids"][0], "worst_b": test["worst_d2_test_ids"][1],
    }
    v |= {f"{pkg}_v": ver for pkg, ver in frozen["setup"]["versions"].items()}  # python_v, torch_v, ...
    for d in DIMS:
        v |= {f"params_{d}": f"{t[d]['params']:,}", f"epoch_{d}": t[d]["best_epoch"],
              f"val_{d}": f"{t[d]['best_val_mse']:.4f}", f"test_{d}": f"{t[d]['test_mse']:.4f}"}
        for tag in ("worst_a", "worst_b", "small_a", "small_b"):
            v[f"{tag}_{d}"] = f"{per_image[str(v[tag])][d]:.3f}"
    return v


def build(name, v):
    html = Template((DOCS / f"{name}.template.html").read_text()).substitute(v)  # fails on any missing value
    out_html = DOCS / f"{name}.html"
    out_html.write_text(html)
    subprocess.run(["google-chrome", "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={DOCS / f'{name}.pdf'}", out_html.resolve().as_uri()],
                   check=True, capture_output=True)
    print(f"built docs/{name}.pdf")


if __name__ == "__main__":
    v = values()
    for name in ("report", "slides"):
        build(name, v)
