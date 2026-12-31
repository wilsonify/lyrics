# Developer guide

This guide shows developers how to set up the repository, run tests, build the docs, and work with the CI workflows.

[Back to the docs index](README.md)

## Get the code

```bash
git clone https://github.com/wilsonify/lyrics.git
cd lyrics
```

The main branch is `master`. The SonarCloud workflow also runs on `develop` and on pull requests.

## Repository layout

- `src/lyrics-api/lyrics_api` — FastAPI app (`controller.py`), Pydantic models (`model.py`), Uvicorn entry point (`__main__.py`), package version and AMQP settings (`__init__.py`).
- `src/python-consumer/python_consumer` — RabbitMQ consumer (`__main__.py`), strategies (`strategies.py`), config (`config.py`), grapheme-to-phoneme helpers (`utils.py`, `phonemes.py`, `throat.py`), helper scripts (`emit.py`, `genius.py`, `geniusLyrics.py`, `music.py`).
- `src/tensorflow-consumer/tensorflow_consumer` — RabbitMQ consumer (`__main__.py`), strategies (`strategies.py`), config (`config.py`), translation models (`translation/`), RNN scripts (`generation/beatles/rnn_train.py`, `rnn_play.py`).
- `src/scala-consumer` — RabbitMQ topic examples (`EmitLogTopic.scala`, `ReceiveLogsTopic.scala`) with `build.sbt` and `pom.xml`.
- `deploy` — Docker Compose files and the Helm chart template.
- `docs` — guides (these Markdown files) and the Jupyter Book in `docs/book/lyrics`.
- `tests` — pytest tests for the Python and TensorFlow consumers, with sample data in `tests/data`.
- `models`, `notebooks`, `scripts` — saved checkpoints, notebooks, and `scripts/install.sh`.

## Set up for development

Use a virtual environment:

```bash
python -m venv venv
source venv/bin/activate          # Windows PowerShell: venv\Scripts\Activate.ps1
```

Install the three packages in editable mode with `scripts/install.sh` (described in the [User guide](user-guide.md#install)):

```bash
./scripts/install.sh
python -m nltk.downloader cmudict
```

Then install the test tools:

```bash
python -m pip install -r test-requirements.txt
```

`test-requirements.txt` contains `pytest`. `tests/test-requirements.txt` contains `pytest` and `pylint`.

## Run the tests

From the repository root, with the virtual environment active and the packages installed:

```bash
python -m pytest
```

What the suites cover:

- `tests/test_python_consumer/test_grapheme2phoneme.py` — string reduction and grapheme-to-phoneme conversion tests.
- `tests/test_python_consumer/test_music_examples.py` — `music21` examples. Each test is marked `@pytest.mark.skip(reason="uses an external rendering software")`.
- `tests/test_tensorflow_consumer/test_nmt.py` — neural machine translation helpers and dataset creation. `test_download` downloads the Spanish-English sample data with `nmt.download_data()` if missing.
- `tests/test_tensorflow_consumer/test_phoneme2grapheme.py` — text normalization and dataset tests.
- `tests/test_tensorflow_consumer/test_recurrent.py` — RNN batching and encoding tests.

The suite needs TensorFlow and the other package requirements. Two test modules import paths that moved or were removed:

- `tests/test_python_consumer/test_grapheme2phoneme.py` imports `python_consumer.consumer`, but `python_consumer/consumer.py` does not exist in the current tree.
- `tests/test_tensorflow_consumer/test_recurrent.py` imports `tensorflow_consumer.rnn_train`, but `rnn_train.py` is now under `tensorflow_consumer/generation/beatles/`.

## Build the docs book

The book source is `docs/book/lyrics`. Its pages are listed in `docs/book/lyrics/_toc.yml` and configured by `docs/book/lyrics/_config.yml` (repository URL <https://github.com/wilsonify/lyrics>, branch `master`).

Install the docs tools (`docs/requirements.txt` lists `jupyter-book`, `matplotlib`, `numpy`, `ghp-import`):

```bash
python -m pip install -r docs/requirements.txt
```

The `deploy-documentation` workflow uses the same command with `--only-binary :all:`.

Build the book from the repository root:

```bash
jupyter-book build docs/book/lyrics
```

The HTML output is written to `docs/book/lyrics/_build/html`.
You can also run the helper script from the `docs` folder:

```bash
cd docs
./build-docs.sh
```

`docs/build-docs.sh` runs `jupyter-book build book/lyrics`.

The three audience guides live in `docs/*.md` and are not part of the Jupyter Book. Update them together with any change to commands, paths, flags or URLs.

## CI workflows

Two workflows are in `.github/workflows`:

- `build.yml` ("Build") — runs on pushes to `master` and `develop` and on pull requests. It checks out the full history (`fetch-depth: 0`) and runs the SonarCloud GitHub action. It needs the repository secret `SONAR_TOKEN` and uses the project settings in `sonar-project.properties` (`sonar.projectKey=wilsonify_lyrics`, `sonar.organization=wilsonify`).
- `deploy.yml` ("deploy-documentation") — runs on pushes to `master`. It installs `docs/requirements.txt` on Python 3.8, builds the book with `jupyter-book build docs/book/lyrics`, and publishes `docs/book/lyrics/_build/html` to the `gh-pages` branch with `peaceiris/actions-gh-pages`.

## Contribute

- Read [CONTRIBUTING.md](book/lyrics/CONTRIBUTING.md) for how to report bugs, propose features and open pull requests.
- Follow [CONDUCT.md](book/lyrics/CONDUCT.md).
- Run the checks above before you open a pull request.
