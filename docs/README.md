# lyrics documentation

`lyrics` is a project that uses recurrent neural networks (RNN) to generate song lyrics.
It is inspired by [tensorflow-rnn-shakespeare](https://github.com/martin-gorner/tensorflow-rnn-shakespeare).

- Repository: <https://github.com/wilsonify/lyrics>
- Documentation site (book): <https://wilsonify.github.io/lyrics>
- License: MIT (see `LICENSE` in the repository root)

The book site is built from `docs/book/lyrics` with Jupyter Book.
The GitHub Actions workflow `deploy-documentation` publishes it to the `gh-pages` branch on each push to `master`.

## Choose a guide

| You are a... | Read this | It covers |
| --- | --- | --- |
| User | [User guide](user-guide.md) | How to install, run and use the REST API, the consumers, the lyric generation scripts and the book site. |
| Developer | [Developer guide](developer-guide.md) | Repository layout, development setup, tests, docs build, CI workflows and how to contribute. |
| Admin or operator | [Admin guide](admin-guide.md) | Configuration (environment variables), deployment (RabbitMQ, Docker Compose, Helm chart, GitHub Actions), maintenance and known issues. |

Also see [CONTRIBUTING.md](book/lyrics/CONTRIBUTING.md) and [CONDUCT.md](book/lyrics/CONDUCT.md).

## Repository layout

| Path | Contents |
| --- | --- |
| `src/lyrics-api` | FastAPI REST service (`lyrics_api`). |
| `src/python-consumer` | RabbitMQ consumer (`python_consumer`) for grapheme-to-phoneme conversion, plus helper scripts. |
| `src/tensorflow-consumer` | TensorFlow consumer (`tensorflow_consumer`) for translation and phoneme/grapheme models, plus RNN lyric generation scripts. |
| `src/scala-consumer` | RabbitMQ tutorial examples in Scala (sbt and Maven files). |
| `deploy` | Docker Compose files for RabbitMQ and the consumers, and a Helm chart template. |
| `docs` | These guides and the Jupyter Book source in `docs/book/lyrics`. |
| `models` | Saved TensorFlow checkpoints (`Beatles2NN`, `BeatlesNN`, `EmiNN`). |
| `notebooks`, `scripts`, `tests` | Notebooks, `scripts/install.sh` and the test suite. |

## Docs sources

- Guides: `docs/README.md`, `docs/user-guide.md`, `docs/developer-guide.md`, `docs/admin-guide.md`.
- Book: `docs/book/lyrics`, configured by `_toc.yml` and `_config.yml`.
  Build steps are in the [Developer guide](developer-guide.md#build-the-docs-book).
