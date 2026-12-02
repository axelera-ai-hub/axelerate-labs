# Contributing to Axelerate Labs

First off — thank you for taking the time to contribute! 🎉

> ⚠️ **Please note:** Axelerate Labs is a collection of **experimental reference implementations**, not an Axelera product. It is maintained on a best-effort basis with no guarantee of response times or long-term support. Contributions are very welcome, but please set expectations accordingly: reviews may take time, and not every change will be merged.

This document explains how to contribute and the rules that all contributions must follow.

## Contents

*   [Developer Certificate of Origin (DCO)](#developer-certificate-of-origin-dco)
*   [How to sign off your commits](#how-to-sign-off-your-commits)
*   [Code of Conduct](#code-of-conduct)
*   [Ways to contribute](#ways-to-contribute)
*   [Reporting bugs](#reporting-bugs)
*   [Suggesting enhancements](#suggesting-enhancements)
*   [Development setup](#development-setup)
*   [Pull request process](#pull-request-process)
*   [Commit message guidelines](#commit-message-guidelines)
*   [Coding style](#coding-style)
*   [Testing](#testing)
*   [Reporting security issues](#reporting-security-issues)
*   [License](#license)

---

## Developer Certificate of Origin (DCO)

This project uses the [Developer Certificate of Origin (DCO)](DCO) to certify that contributors have the right to submit the code they are contributing.

**By contributing to this project, you agree to and certify the terms of the DCO (version 1.1), the full text of which is in the [`DCO`](DCO) file in this repository.** In short, the DCO is a statement that you wrote the contribution yourself, or otherwise have the right to submit it under the project's [open source license](LICENSE).

We **do not** use a separate Contributor License Agreement (CLA). Instead, we require that **every commit is signed off** to indicate agreement with the DCO. Pull requests that contain commits without a valid sign-off cannot be merged.

## How to sign off your commits

Signing off is done by adding a `Signed-off-by` line to your commit message that matches the author of the commit. Git can add it for you automatically with the `-s` (or `--signoff`) flag:

```
git commit -s -m "Add a --stride option to the depth pipeline"
```

This appends a line like the following to the end of your commit message:

```
Signed-off-by: Jane Developer <jane.developer@example.com>
```

A few important points:

*   The name and email in the sign-off **must match** your Git author identity. Set them once with:

    ```
    git config --global user.name "Jane Developer"
    git config --global user.email "jane.developer@example.com"
    ```

*   Use your **real name** and a valid email address. Anonymous or pseudonymous contributions cannot satisfy the DCO.

### Fixing a missing sign-off

If you forgot to sign off, you can fix it before pushing:

```
# Amend the most recent commit
git commit --amend -s --no-edit

# Sign off every commit on your branch (rebasing off the default branch)
git rebase --signoff main
```

After amending or rebasing you will need to force-push your branch:

```
git push --force-with-lease
```

> 💡 **Tip:** Configure a Git alias or a `prepare-commit-msg` hook, or simply get into the habit of always using `git commit -s`, so you never forget the sign-off.

## Code of Conduct

Be respectful, inclusive, and constructive. Harassment, discrimination, and other unwelcome behavior will not be tolerated. Assume good intent, keep discussions technical, and help make this a welcoming space for contributors of all backgrounds and experience levels. Maintainers may remove, edit, or reject contributions and comments that do not align with these principles.

## Ways to contribute

There are many ways to help, and not all of them involve writing code:

*   Reporting bugs and reproducible issues
*   Improving documentation (typos, clarifications, new guides, examples)
*   Suggesting or prototyping enhancements to a model's pipeline, pre- or post-processing
*   Testing on different hardware (Metis M.2/PCIe cards, host platforms) and reporting the numbers `benchmark.py` gives
*   Reviewing open pull requests
*   Answering questions from other users

## Reporting bugs

Bugs, questions, and usage help are handled on the **[Axelera developer community](https://community.axelera.ai/)**, not through GitHub issues. See [SUPPORT.md](SUPPORT.md) for details.

Before posting:

1.  **Search the [community](https://community.axelera.ai/)** to avoid duplicates and see if your question has already been answered.
2.  Make sure you are on a supported configuration: an Ubuntu 22.04 or 24.04 host with an Axelera Metis device and the `metis-dkms` driver, the model installed into a fresh venv from its `requirements.txt`, and its compiled model fetched with `scripts/fetch_artifacts.sh`, as described in the [models overview](models/README.md#install-convention).

A good bug report includes:

*   A clear, descriptive title.
*   The exact steps to reproduce, ideally as a minimal example.
*   What you **expected** to happen versus what **actually** happened.
*   Relevant logs, error output, and stack traces (as text, not screenshots where possible).
*   Your environment: OS, Voyager SDK and `axelera-rt` version, Metis hardware (M.2/PCIe), the model and variant, and the output of the failing command.

If you already have a fix, you are welcome to open a pull request directly (see [Pull request process](#pull-request-process)).

## Suggesting enhancements

For non-trivial changes — a new model, a new variant, or a change to a model's pipeline or output — **please raise the idea on the [Axelera developer community](https://community.axelera.ai/) before you start coding.** This avoids wasted effort on changes that may not fit the direction of these reference implementations. Describe the use case and motivation, not just the proposed solution — it helps others understand the problem you are solving.

## Development setup

Each model is self-contained in `models/<name>/` and follows the layout in the [models overview](models/README.md#layout-of-a-model-directory): `model.py`, `pipeline.py`, `benchmark.py`, `requirements.txt`, `scripts/fetch_artifacts.sh`, `README.md` and `IMPLEMENTATION.md`. To work on one:

```
cd models/<name>
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
./scripts/fetch_artifacts.sh
```

`pipeline.py` on a video of your own is the quickest way to try a change end to end. See the model's README for its options.

Typical contributor workflow:

1.  **Fork** the repository and clone your fork.

2.  Create a topic branch off `main`:

    ```
    git checkout -b my-feature main
    ```

3.  Make your changes in small, focused commits.

4.  Test locally (see [Testing](#testing)).

5.  Push to your fork and open a pull request.

Keep your branch up to date with `main` by rebasing rather than merging where practical, so history stays linear and easy to review.

## Pull request process

1.  Ensure the model **installs into an empty venv from its `requirements.txt`**, and that `pipeline.py` and `benchmark.py` run on a host with a Metis device (see [Testing](#testing)).
2.  Ensure **every commit is signed off** (see [above](#how-to-sign-off-your-commits)).
3.  Keep pull requests **focused and reasonably small** — one logical change per PR is far easier to review than a large, mixed changeset.
4.  Update the **documentation** when behavior changes: the model's `README.md` (including its Performance section if the numbers change) and `IMPLEMENTATION.md`.
5.  If your change needs a new or rebuilt compiled model, say so in the PR and describe how it was built. Compiled models are not committed to the repository: the maintainers host the ones that `scripts/fetch_artifacts.sh` downloads.
6.  Fill in the PR description: explain **what** changed and **why**, and link any related [community](https://community.axelera.ai/) discussion.
7.  Be responsive to review feedback. Maintainers may request changes; push follow-up commits (or amend and force-push) as needed.
8.  By opening a PR you confirm your contribution complies with the [DCO](#developer-certificate-of-origin-dco).

## Commit message guidelines

Well-formed commit messages make history easier to read and `git blame` more useful:

*   Use a short (≤ ~72 character) **imperative** summary line: _"Add pose smoothing filter"_, not _"Added"_ or _"Adds"_.
*   Leave a blank line, then a body explaining **what** and **why** (not just how) when the change is non-trivial.
*   Reference any related [community](https://community.axelera.ai/) discussion in the body or footer.
*   End every commit with your `Signed-off-by` line (added automatically by `git commit -s`).

Example:

```
Keep the tracker's box inside the frame after a fast pan

When the target moved past the image border, the search crop was
centred outside the frame and the box drifted off-screen. Clamp the
crop centre to the frame and add the case to the pipeline's checks.

Signed-off-by: Jane Developer <jane.developer@example.com>
```

## Coding style

*   **Python**: follow [PEP 8](https://peps.python.org/pep-0008/) and the conventions of the file you are editing (type hints, `from __future__ import annotations`, `argparse` command lines). Keep host-side processing in NumPy and OpenCV where the existing models do, and add a dependency to `requirements.txt` only when the model needs it at run time.
*   **Shell** (`scripts/`): keep scripts idempotent, start them with `set -euo pipefail`, quote variables and fail fast with a clear message.
*   **Layout and README**: a new model follows the [layout](models/README.md#layout-of-a-model-directory) and the README structure in the models overview.
*   Keep changes minimal and avoid unrelated reformatting in the same PR.

## Testing

The models run on real Metis devices. Run tests on a host where nothing else uses the device.

*   **Fresh install** — create an empty venv in the model directory, `pip install -r requirements.txt`, run `./scripts/fetch_artifacts.sh`, and make sure `pipeline.py` starts from there.
*   **End to end** — run `pipeline.py` on a video and check the output visually. For a change that should not alter the output, compare it with the demo in the model's README.
*   **Performance** — run `benchmark.py`. If your change moves the numbers, update the model's Performance section and name the host, card and SDK version you measured on.

For behavioral changes, describe in the PR how you verified them: the hardware, the command and the observed result.

## Reporting security issues

**Please do not report security vulnerabilities publicly** — not on the [developer community](https://community.axelera.ai/) and not through GitHub. Instead, report them privately via the [Axelera support channels](https://support.axelera.ai) or by contacting the maintainers directly, and allow reasonable time for a response before public disclosure. Note that, as experimental reference implementations, these models carry no security-support guarantees.

## License

By contributing, you agree that your contributions will be licensed under the license covering the code you are changing, and you certify the [Developer Certificate of Origin](DCO) as described above.

The code in this repository is released under the [Apache License 2.0](LICENSE). That covers only the source code in this repository — the upstream models keep their own licenses, in each model's `LICENSE` file and named in its README, and the Voyager SDK and the third-party libraries the models use keep theirs. Check the license that applies to anything you bundle or vendor.
