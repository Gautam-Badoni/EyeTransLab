# Contributing

Open an issue before making architectural or data-protocol changes. For bugs, describe the OS, Python/PyTorch versions, backend (CPU, CUDA or DirectML), configuration and steps to reproduce, using synthetic inputs where possible.

1. Fork the repository and create a focused branch.
2. Install the appropriate environment described in the README.
3. Run `python -m compileall -q scripts src tests` and `python -m unittest discover -s tests -v`.
4. Document configuration or behavioral changes and open a pull request.

Never attach patient information, retinal images, raw manifests, API credentials, private paths, checkpoints, or per-image predictions to public issues or pull requests. Do not select models or tune hyperparameters on test results.
