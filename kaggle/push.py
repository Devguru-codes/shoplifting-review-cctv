"""Push kaggle/<name>.py as a private Kaggle script: python kaggle/push.py audit [--gpu] [-d owner/dataset] [-k owner/kernel]"""
import argparse, json, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).parent
a = argparse.ArgumentParser()
a.add_argument("name"); a.add_argument("--gpu", action="store_true"); a.add_argument("--user", required=True)
a.add_argument("-d", action="append", default=[]); a.add_argument("-k", action="append", default=[])
a.add_argument("--set", action="append", default=[], help="KEY=VALUE written to os.environ at the top of the script")
a.add_argument("--slug"); o = a.parse_args()
slug = o.slug or f"theft-{o.name}".replace("_", "-")
env = "import os\n" + "".join("os.environ[%r] = %r\n" % tuple(s.split("=", 1)) for s in o.set)
# Kaggle runs one file, so the modules it imports are written next to it at start-up.
shared = {f.name: f.read_text(encoding="utf-8") for f in (HERE.parent / "theft" / "core.py", HERE / "train.py")}
boot = f"for n, t in {shared!r}.items():\n    if not os.path.exists(n): open(n, 'w', encoding='utf-8').write(t)\nimport sys; sys.path.insert(0, '.')\n"
with tempfile.TemporaryDirectory() as t:
    Path(t, "main.py").write_text(env + boot + (HERE / f"{o.name}.py").read_text(encoding="utf-8"), encoding="utf-8")
    Path(t, "kernel-metadata.json").write_text(json.dumps(dict(
        id=f"{o.user}/{slug}", title=slug, code_file="main.py", language="python", kernel_type="script", is_private=True,
        enable_gpu=o.gpu, enable_internet=True, dataset_sources=o.d, kernel_sources=o.k, competition_sources=[], model_sources=[])))
    sys.exit(subprocess.call([sys.executable, "-m", "kaggle", "kernels", "push", "-p", t] + (["--accelerator", "NvidiaTeslaT4"] if o.gpu else [])))
