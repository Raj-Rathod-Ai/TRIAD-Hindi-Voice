# Contributing to TRIAD Hindi Voice

TRIAD is an experimental Hindi text-to-speech research project. Contributions to reproducible training, text processing, inference, evaluation, documentation and tests are welcome.

## Set up a development environment

From the repository root, create a Python virtual environment and install the dependencies for the component you are changing:

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements-v2.txt -r requirements-cloud.txt
python -m unittest discover -s tests
```

For GPU training, use a compatible CUDA-enabled PyTorch build. See the README for training manifests, checkpoint options and local service configuration. The tests do not establish natural speech quality or GPU performance.

## Submit a change

1. Open an issue or discuss the proposed change in a pull request.
2. Make a focused change on a branch; explain the problem and the intended behavior.
3. Add or update tests when changing behavior. Run the relevant tests and report the commands, results, and environment.
4. For model or training changes, include the configuration, dataset provenance, evaluation split, and reproducible metrics. Do not claim improvements without measured evidence.
5. Update documentation for new arguments, dependencies or limitations.

A useful bug report includes the commit, operating system, Python and PyTorch versions, hardware, a minimal reproduction, and an anonymized error message.

## Data and responsible use

- Use recordings only when you have permission to use them for the stated purpose.
- Respect dataset, dependency and checkpoint licenses. Keep provenance and attribution.
- Do not commit API tokens, private recordings, credentials, or private model files.
- Avoid misleading impersonation and disclose synthetic speech when appropriate.
- Do not post credentials or sensitive vulnerability details in public issues. Use a private security report if the repository offers one.

Contributions to the native source are subject to the repository's [Apache 2.0 license](LICENSE). See [README.md](README.md) for current capabilities and limitations.
