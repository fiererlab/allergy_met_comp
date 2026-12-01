"""Turn a CUDA container's package list into a CPU-only one with the same versions.

Usage:
    python make_cpu_requirements.py env_snapshot/pip_freeze.txt > requirements-cpu.txt

Prints what it changed to stderr. Read that report: anything marked CHECK needs a decision.
"""
import re
import sys

# Packages that exist only to talk to an NVIDIA GPU. On CPU they are dead weight or fail to import.
DROP = re.compile(
    r"^(nvidia[-_].*|triton|pytorch[-_]triton.*|cupy.*|cudf.*|cuml.*|cugraph.*|cuspatial.*|cuvs.*|"
    r"rmm.*|raft.*|pylibraft.*|pylibcudf.*|dask[-_]cuda|ucx.*|distributed[-_]ucxx.*|libucx.*|"
    r"pynvml|nvidia-ml-py.*|gputil|jax[-_]cuda.*|tensorrt.*|torch[-_]tensorrt|"
    r"pycuda|numba[-_]cuda|cuda[-_]python|cuda[-_]bindings)$",
    re.I,
)
# GPU-flavoured package -> its CPU twin at the same version.
RENAME = {
    "tensorflow-gpu": "tensorflow",
    "onnxruntime-gpu": "onnxruntime",
    "faiss-gpu": "faiss-cpu",
    "paddlepaddle-gpu": "paddlepaddle",
}
# Ubuntu's own Python packages (installed by apt into the system Python, not from PyPI). pip can't install
# these at the old versions, and the modelling code doesn't use them, so they are left out.
UBUNTU_SYSTEM = {
    "python-apt", "pygobject", "dbus-python", "distro-info", "unattended-upgrades", "ssh-import-id",
    "command-not-found", "ubuntu-advantage-tools", "ufw", "systemd-python", "python-debian",
    "launchpadlib", "lazr.restfulclient", "lazr.uri", "wadllib", "software-properties", "pycairo",
}
# A version pip understands (PEP 440). Ubuntu-style versions like "0.23ubuntu1" fail this.
PEP440 = re.compile(r"^(\d+!)?\d+(\.\d+)*((a|b|rc)\d+)?(\.post\d+)?(\.dev\d+)?(\+[A-Za-z0-9.]+)?$")
# spaCy model packages, e.g. en-core-web-lg, de-core-news-sm, xx-ent-wiki-sm.
SPACY_MODEL = re.compile(r"^[a-z]{2}[-_](core|dep|ent|sent)[-_][a-z]+[-_](sm|md|lg|trf)$")
# PyTorch family: install the +cpu builds from PyTorch's CPU index (no CUDA libraries pulled in).
TORCH_FAMILY = {"torch", "torchvision", "torchaudio"}
TORCH_CPU_INDEX = "https://download.pytorch.org/whl/cpu"

out, report = [], []
need_torch_index = False

for raw in open(sys.argv[1]):
    line = raw.strip()
    if not line or line.startswith("#"):
        continue
    if " @ " in line or line.startswith("-e"):
        out.append(line)
        report.append(f"CHECK  {line}  (installed from a path/URL; replace with name==version if it's on PyPI)")
        continue
    m = re.match(r"^([A-Za-z0-9_.\-\[\]]+)==(.+)$", line)
    if not m:
        out.append(line)
        report.append(f"CHECK  {line}  (unrecognised line, kept as is)")
        continue
    name, ver = m.group(1), m.group(2)
    base = re.sub(r"\[.*\]", "", name).lower()

    # spaCy language models (en-core-web-lg etc.) aren't on PyPI; spaCy hosts them on GitHub.
    if SPACY_MODEL.match(base):
        pkg = base.replace("-", "_")
        out.append(f"{pkg} @ https://github.com/explosion/spacy-models/releases/download/"
                   f"{pkg}-{ver}/{pkg}-{ver}-py3-none-any.whl")
        report.append(f"spacy  {line} -> installed from spaCy's GitHub releases")
        continue
    if base in UBUNTU_SYSTEM or not PEP440.match(ver):
        report.append(f"system {line}  (Ubuntu/apt package, left out)")
        continue
    if DROP.match(base):
        report.append(f"drop   {line}")
        continue
    if "[and-cuda]" in name.lower():
        name = re.sub(r"\[and-cuda\]", "", name, flags=re.I)
        report.append(f"edit   {line} -> {name}=={ver}")
    if base in RENAME:
        report.append(f"rename {line} -> {RENAME[base]}=={ver}")
        name, base = RENAME[base], RENAME[base]

    if base in TORCH_FAMILY:
        pub = ver.split("+")[0]
        if re.search(r"(a|b|rc)\d", pub):
            report.append(f"CHECK  {line}  (NVIDIA/nightly build, not on PyPI; pick the nearest release, e.g. the next x.y.0)")
        out.append(f"{name}=={pub}+cpu")
        need_torch_index = True
        if ver != f"{pub}+cpu":
            report.append(f"cpu    {line} -> {name}=={pub}+cpu")
        continue

    if "+" in ver:
        pub = ver.split("+")[0]
        report.append(f"CHECK  {line} -> {name}=={pub}  (local/vendor build tag stripped; confirm {pub} exists on PyPI)")
        ver = pub

    out.append(f"{name}=={ver}")

# Drop exact duplicates (e.g. tensorflow listed both plain and as tensorflow[and-cuda])
out = list(dict.fromkeys(out))

if need_torch_index:
    out.insert(0, f"--extra-index-url {TORCH_CPU_INDEX}")

print("\n".join(out))
print("\n".join(report) or "nothing changed", file=sys.stderr)
