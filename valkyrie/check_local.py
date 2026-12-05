"""Local check of the exported Harbor datasets, no Docker needed.

For every task folder in every variant:
  - run solution/solve.sh (with /app redirected to a temp dir) and grade it with tests/grade.py: must pass
  - grade a wrong answer (the negated oracle expression): must fail
  - grade both answers with wb.grade.grade too and check the verdicts agree
Also saves samples/details.json and samples/reward.json so `valk dataset check` can validate them.

usage: python3 valkyrie/check_local.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from wb.grade import grade as wb_grade  # noqa: E402


def run_verifier(task_dir, answer_path, out_dir):
    env = dict(os.environ, GG_TESTS=str(task_dir / "tests"), GG_ANSWER=str(answer_path), GG_OUT=str(out_dir))
    subprocess.run([sys.executable, str(task_dir / "tests" / "grade.py")], env=env, check=True, capture_output=True)
    return json.loads((out_dir / "reward.json").read_text())


def main():
    bad = 0
    total = 0
    for variant in ("noforward", "open"):
        ds = ROOT / "valkyrie" / "datasets" / variant
        sample_written = False
        for task_dir in sorted(p for p in ds.iterdir() if (p / "task.toml").is_file()):
            total += 1
            truth = json.loads((task_dir / "tests" / "truth.json").read_text())
            net = json.loads((task_dir / "environment" / "net.json").read_text())
            task = {"id": truth["id"], "family": "read", "table": truth["table"], "net": net}
            with tempfile.TemporaryDirectory() as tmp:
                tmp = Path(tmp)
                solve = (task_dir / "solution" / "solve.sh").read_text().replace("/app/", f"{tmp}/")
                subprocess.run(["sh", "-c", solve], check=True)
                good = tmp / "answer.json"
                ans = json.loads(good.read_text())
                wrong = tmp / "wrong.json"
                wrong.write_text(json.dumps({"expr": f"not ({ans['expr']})", "confidence": 50}))
                r_good = run_verifier(task_dir, good, tmp / "out_good")
                r_wrong = run_verifier(task_dir, wrong, tmp / "out_wrong")
                l_good = wb_grade(task, "```json\n" + good.read_text() + "\n```")
                l_wrong = wb_grade(task, "```json\n" + wrong.read_text() + "\n```")
                ok = (r_good["reward"] == 1.0 and r_wrong["reward"] == 0.0 and l_good["pass"] and not l_wrong["pass"]
                      and r_good["accuracy"] == l_good["acc"] and r_wrong["accuracy"] == l_wrong["acc"])
                if not ok:
                    bad += 1
                    print("FAIL", variant, task_dir.name, r_good, r_wrong, l_good, l_wrong)
                if not sample_written:
                    (ds / "samples").mkdir(exist_ok=True)
                    shutil.copy(tmp / "out_good" / "details.json", ds / "samples" / "details.json")
                    shutil.copy(tmp / "out_good" / "reward.json", ds / "samples" / "reward.json")
                    sample_written = True
    print(f"{total - bad}/{total} tasks: oracle passes, wrong answer fails, verifier agrees with wb.grade")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
