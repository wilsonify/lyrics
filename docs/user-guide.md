# User guide

This guide shows users how to install `lyrics`, run the REST API and the consumers, generate lyrics with the RNN scripts, and use the book site.

[Back to the docs index](README.md)

## Requirements

- Python 3.9 is the version used in the Dockerfiles (`python:3.9-slim-buster`, and `tensorflow-2.4.0-cp39-cp39` wheel in `src/lyrics-api/Dockerfile`). The docs workflow uses Python 3.8.
- Linux, macOS or WSL is recommended. `scripts/install.sh` is a bash script, and `src/python-consumer/python_consumer/music.py` sets Linux tool paths (`/usr/bin/musescore`, `/usr/bin/timidity`, `/usr/bin/gpicview`).
- `tensorflow-consumer` needs TensorFlow 2 (`requirements.txt` asks for `tensorflow>=2.0.0`).
  The old GPU notes in the repository root `README.md` (GTX 650, `tensorflow-gpu==1.12`, CUDA 9.0) describe a legacy setup from before TensorFlow 2.
- Docker and Docker Compose if you want to run RabbitMQ and the consumers in containers (see the [Admin guide](admin-guide.md#deploy-with-docker-compose)).

## Install

```bash
git clone https://github.com/wilsonify/lyrics.git
cd lyrics
python -m venv venv
source venv/bin/activate          # Windows PowerShell: venv\Scripts\Activate.ps1
./scripts/install.sh
python -m nltk.downloader cmudict
```

`scripts/install.sh` runs these commands for each of `src/lyrics-api`, `src/python-consumer` and `src/tensorflow-consumer`:

```bash
python setup.py develop
python -m pip install --only-binary :all: -r requirements.txt
```

If you cannot run the bash script, run those two commands inside each of the three directories yourself.
The `--only-binary :all:` flag makes pip accept only prebuilt wheels; if a package has no wheel for your platform, remove the flag for that package.

The `cmudict` NLTK corpus is needed for grapheme-to-phoneme conversion. `python -m python_consumer.cmudictinstall` does the same download.

## Run the REST API

After installation, start the FastAPI service:

```bash
python -m lyrics_api
```

`lyrics_api/__main__.py` starts Uvicorn with `lyrics_api.controller:app` on host `localhost`, port `8000`.

Interactive pages:

- Swagger UI: <http://localhost:8000/docs>
- ReDoc: <http://localhost:8000/redoc>
- OpenAPI schema: <http://localhost:8000/openapi.json>

### Endpoints

All endpoints are `POST` and take JSON. Field names match the models in `src/lyrics-api/lyrics_api/model.py`.

| Endpoint | Request body | Response body | Notes |
| --- | --- | --- | --- |
| `/grapheme2phoneme` | `{"name": "Yesterday", "text": "yesterday all my troubles seemed so far away"}` | `{"name": ..., "text": "<phonemes>"}` | Sends the request through RabbitMQ to the `python` consumer. RabbitMQ and `python-consumer` must run. |
| `/phoneme2grapheme` | `{"name": "Yesterday", "text": "Y EH1 S T ER0 ..."}` | `{"name": ..., "text": "<words>"}` | Runs in the API process with `tensorflow_consumer`. |
| `/preprocess-sentence` | `{"name": "Yesterday", "text": "he is a boy."}` | `{"name": ..., "text": "<start> he is a boy . <end>"}` | Runs in the API process. |
| `/translate-spanish-to-english` | `{"text": "¿todavia estan en casa?"}` | `{"text": "<english>"}` | Runs in the API process. |
| `/translate-english-to-spanish` | `{"text": "are you still at home?"}` | `{"text": "<spanish>"}` | Runs in the API process. |

Example with `curl`:

```bash
curl -X POST http://localhost:8000/preprocess-sentence \
  -H "Content-Type: application/json" \
  -d '{"name": "Yesterday", "text": "he is a boy."}'
```

## Run RabbitMQ and the consumers

`/grapheme2phoneme` uses a remote procedure call over RabbitMQ. The API publishes to a topic exchange named `try_<routing_key>` and waits for a reply on a private reply queue.

Start RabbitMQ from the repository root:

```bash
docker compose -f deploy/rabbit/docker-compose.yaml up -d
```

- Management UI: <http://localhost:32775> (RabbitMQ default login `guest` / `guest`)
- AMQP port on the host: `32777` (container port `5672`). This is the default `AMQP_PORT` in the consumer configs and the default `LYRICS_AMQP_PORT` in the API.

Start the Python consumer (routing key `python`, strategy `grapheme2phoneme`):

```bash
python -m python_consumer
```

Start the TensorFlow consumer (routing key `tensorflow`, strategies `eng2spa` and `spa2eng`):

```bash
python -m tensorflow_consumer
```

Both consumers read `AMQP_HOST`, `AMQP_PORT` and `AMQP_ROUTING_KEY` (see the env var tables in the [Admin guide](admin-guide.md#configuration)). Both create `~/recurrent_data` on start.

Extra tools in `python_consumer`:

- `python -m python_consumer.emit` publishes every `*.txt` file in `~/recurrent_data/beatles_lyrics` to RabbitMQ (see `python_consumer/emit.py`).
- `python -m python_consumer.geniusLyrics` downloads lyrics for artists listed in `main()` in `geniusLyrics.py`. It needs the `GENIUS_TOKEN` environment variable.

## Generate lyrics with the RNN scripts

The RNN training and generation scripts are in `src/tensorflow-consumer/tensorflow_consumer/generation/beatles/`:

- `rnn_train.py` — trains a character-level model on the text files found at `~/recurrent_data/data/beatles_lyrics/*.txt` (set in `tensorflow_consumer/config.py`), saves checkpoints and TensorBoard logs.
- `rnn_play.py` — generates new text from a saved checkpoint.

After installation, run them with Python from that folder, for example:

```bash
cd src/tensorflow-consumer/tensorflow_consumer/generation/beatles
python rnn_train.py
python rnn_play.py
```

Saved checkpoints are kept in `models/` in the repository (`Beatles2NN`, `BeatlesNN`, `EmiNN`).

## Use the book site

The documentation site is published at <https://wilsonify.github.io/lyrics>.
It is built from `docs/book/lyrics` with Jupyter Book. Each push to `master` triggers the `deploy-documentation` workflow, which builds the book and publishes it to the `gh-pages` branch.

To read or build the book locally, see [Build the docs book](developer-guide.md#build-the-docs-book) in the Developer guide.

## Known limits

The project is research-quality code. Before you rely on it, read the [Known issues](admin-guide.md#known-issues) list in the Admin guide. It lists each current gap in the code and the Docker and Kubernetes files.
