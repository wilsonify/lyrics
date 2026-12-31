# Admin and operator guide

This guide shows admins and operators how to configure, deploy and maintain `lyrics`, and lists the current gaps in the code and deployment files.

[Back to the docs index](README.md)

## Components and message flow

| Component | Package | Entry point | Role |
| --- | --- | --- | --- |
| REST API | `lyrics_api` (`src/lyrics-api`) | `python -m lyrics_api` | FastAPI service on `localhost:8000`. |
| Python consumer | `python_consumer` (`src/python-consumer`) | `python -m python_consumer` | RabbitMQ consumer for grapheme-to-phoneme conversion. |
| TensorFlow consumer | `tensorflow_consumer` (`src/tensorflow-consumer`) | `python -m tensorflow_consumer` | RabbitMQ consumer for translation strategies. |
| RabbitMQ | `rabbitmq:3-management-alpine` | Docker Compose | Message broker between API and consumers. |

Message flow for `/grapheme2phoneme` (from `lyrics_api/controller.py`, `python_consumer/__main__.py`, `tensorflow_consumer/__main__.py`):

1. The API opens a RabbitMQ connection with `LYRICS_AMQP_HOST`, `LYRICS_AMQP_PORT`, `LYRICS_AMQP_USERNAME` and `LYRICS_AMQP_PASSWORD`.
2. It declares topic exchanges and durable queues `try_python` and `try_tensorflow`, and a private reply queue.
3. It publishes the JSON body `{"strategy": "grapheme2phoneme", "text": "..."}` with routing key `python` to exchange `try_python`.
4. The Python consumer consumes `try_python`, replies on the `reply_to` queue, and publishes to `done_python` or `fail_python`.
5. The API reads the reply and returns the result.

Each consumer declares topic exchanges and queues `try_<key>`, `done_<key>` and `fail_<key>`, where `<key>` is `AMQP_ROUTING_KEY` (`python` by default for the Python consumer, `tensorflow` for the TensorFlow consumer).
The TensorFlow consumer handles the `eng2spa` and `spa2eng` strategies.
The other API endpoints (`/phoneme2grapheme`, `/preprocess-sentence`, `/translate-spanish-to-english`, `/translate-english-to-spanish`) call `tensorflow_consumer` functions directly in the API process and do not use RabbitMQ.

Both consumers create `~/recurrent_data` on start (`python_consumer/config.py`, `tensorflow_consumer/config.py`).

## Configuration

### `lyrics-api`

Settings are read in `src/lyrics-api/lyrics_api/__init__.py`:

| Variable | Default | Meaning |
| --- | --- | --- |
| `LYRICS_AMQP_HOST` | `localhost` | RabbitMQ host. |
| `LYRICS_AMQP_PORT` | `32777` | RabbitMQ AMQP port. |
| `LYRICS_AMQP_USERNAME` | `guest` | RabbitMQ user. |
| `LYRICS_AMQP_PASSWORD` | `guest` | RabbitMQ password. |

### `python-consumer`

Settings are read in `src/python-consumer/python_consumer/config.py` (and `genius.py` / `geniusLyrics.py`):

| Variable | Default | Meaning |
| --- | --- | --- |
| `AMQP_HOST` | `localhost` | RabbitMQ host (`localhost` in the Docker images). |
| `AMQP_PORT` | `32777` | RabbitMQ AMQP port (`5672` in the Dockerfiles and Compose services). |
| `AMQP_ROUTING_KEY` | `python` | Routing key prefix for the exchanges and queues. |
| `GENIUS_TOKEN` | none (required) | Genius API token, read at import time by `genius.py` and `geniusLyrics.py`. |
| `NLTK_DATA` | set to `/usr/local/share/nltk_data` in the Dockerfile | NLTK data folder, where `cmudict` is downloaded during the image build. |

The RabbitMQ credentials are hardcoded as `guest` / `guest` in `config.py`.

### `tensorflow-consumer`

Settings are read in `src/tensorflow-consumer/tensorflow_consumer/config.py`:

| Variable | Default | Meaning |
| --- | --- | --- |
| `AMQP_HOST` | `localhost` | RabbitMQ host (`localhost` in the Dockerfile). |
| `AMQP_PORT` | `32777` | RabbitMQ AMQP port (`5672` in the Dockerfile and Compose service). |
| `AMQP_ROUTING_KEY` | `tensorflow` | Routing key prefix for the exchanges and queues. |

The RabbitMQ credentials are hardcoded as `guest` / `guest` in `config.py`.
Data paths are fixed in that file: `~/recurrent_data/data` (training text), `~/recurrent_data/models`, `~/recurrent_data/checkpoints`, and `logs` under the current working directory.

## Deploy with Docker Compose

### RabbitMQ

`deploy/rabbit/docker-compose.yaml` starts `rabbitmq:3-management-alpine` with host name `rabbit-host`:

```bash
docker compose -f deploy/rabbit/docker-compose.yaml up -d
```

Published host ports: `32779` → `4369`, `32778` → `5671`, `32777` → `5672` (AMQP), `32776` → `15671`, `32775` → `15672` (management UI).

### Consumers

`deploy/lyrics/docker-compose.yaml` starts three services:

```bash
docker compose -f deploy/lyrics/docker-compose.yaml up -d --build
```

- `some-rabbitmq`: `rabbitmq:3-management-alpine`, management UI on <http://localhost:32775>, plugins from `deploy/lyrics/enabled_plugins`, restart `unless-stopped`.
- `python-consumer`: builds `src/python-consumer`, `AMQP_HOST=some-rabbitmq`, `AMQP_PORT=5672`, volume `~/phoneme:/local_data`.
- `tensorflow-consumer`: builds `src/tensorflow-consumer`, `AMQP_HOST=some-rabbitmq`, `AMQP_PORT=5672`, volume `~/phoneme:/local_data`.

The volume mount target `/local_data` is not read by the consumers: the code uses `~/recurrent_data` in the container home folder. Do not expect data in `~/phoneme` to show up in the consumers.

## Container images

- `src/python-consumer/Dockerfile`: base `python:3.9-slim-buster`. Installs `requirements.txt`, runs `python setup.py install`, downloads `cmudict`, creates `appuser`, and starts `python -m python_consumer`. Build context: `src/python-consumer`.
- `src/tensorflow-consumer/Dockerfile`: base `tensorflow/tensorflow`. Installs `requirements.txt` and `setup.py install`, creates `appuser`, and starts `python -m python_consumer`. This command names the wrong module; that image does not contain `python_consumer`. Start it with `python -m tensorflow_consumer` instead, for example by overriding the command in Compose or Kubernetes.
- `src/lyrics-api/Dockerfile`: multi-stage build on `python:3.9.0-slim-buster`. It installs these wheels from `src/lyrics-api/external/`:
  - `tensorflow-2.4.0-cp39-cp39-linux_x86_64.whl`
  - `python_consumer-0.1.0-py3-none-any.whl`
  - `tensorflow_consumer-0.1.0-py3-none-any.whl`

  The `external/` folder is not in the repository, so the image cannot be built from the repository alone. Build those wheels first and copy them into `src/lyrics-api/external/`. The image exposes port `8000` and starts `python -m lyrics_api`, but `lyrics_api/__main__.py` binds Uvicorn to `localhost`, so the port is not reachable from outside the container until the host is changed.
- `src/lyrics-api/docker-compose.yaml`: runs image `fastapi-example:latest` on `127.0.0.1:8000:8000`. The repository does not contain a build section or an image with that name.

## Kubernetes (Helm chart template)

`deploy/lyrics/chart/svtpythontemplate` is a Helm chart template:

- `Chart.yaml`: `name: svtpythontemplate`, `version: 0.1.0`, `appVersion: '1.0'`.
- `values.yaml`: `replicaCount: 1`, `image.repository: sample`, `image.tag: v0.1.0`, `image.pullPolicy: Always`, `service.type: NodePort`, `service.servicePort: 5000`.
- `templates/deployment.yaml`: uses `apiVersion: extensions/v1beta1` for the Deployment. Kubernetes 1.16 and later removed this API version. The container gets a `PORT` environment variable, but the API code does not read `PORT` and always uses port `8000`.

This chart is not ready for a current cluster without updates. Treat it as a starting template.

## GitHub Actions and the docs site

- `.github/workflows/deploy.yml` (`deploy-documentation`): on push to `master`, installs `docs/requirements.txt` with `--only-binary :all:`, runs `jupyter-book build docs/book/lyrics`, and publishes `docs/book/lyrics/_build/html` to `gh-pages` with `peaceiris/actions-gh-pages`. The site is <https://wilsonify.github.io/lyrics>. It uses the automatic `GITHUB_TOKEN`.
- `.github/workflows/build.yml` (`Build`): runs the SonarCloud scan on pushes to `master` and `develop` and on pull requests. It needs the secret `SONAR_TOKEN`. Project settings: `sonar-project.properties` (`sonar.projectKey=wilsonify_lyrics`, `sonar.organization=wilsonify`).
- `src/lyrics-api/start.sh` runs `python -m first_step`; no `first_step` module exists in the repository. Do not use that script.

## Maintenance

- Dependencies: three separate `requirements.txt` files plus `pyproject.toml` and `setup.py` in `src/lyrics-api`, `src/python-consumer` and `src/tensorflow-consumer`. Update and test all three together. Docs tools are in `docs/requirements.txt`.
- RabbitMQ: consumer code uses the `guest` / `guest` account and `AMQP_*` variables. Change the credentials in the consumer `config.py` files, or keep RabbitMQ on a private network.
- Data folders: consumers use `~/recurrent_data` (`data/beatles_lyrics/*.txt`, `models`, `checkpoints`) and `logs/`; `logs/` is ignored by git. `_build/`, `.scannerwork/`, `.venv`, `venv/` and `__pycache__/` are ignored by `.gitignore`.
- Committed models: `models/Beatles2NN`, `models/BeatlesNN` and `models/EmiNN` hold legacy TensorFlow checkpoint files. Check them before moving them into the new checkpoint folder.
- Book: edit `docs/book/lyrics`, keep `_toc.yml` and `_config.yml` in sync, and let `deploy-documentation` publish on merge to `master`. The local MkDocs helper `docs/docs-live.sh` was removed; MkDocs is not used (there is no MkDocs configuration).

## Known issues

1. `src/lyrics-api/lyrics_api/__init__.py` calls `os.getenv` without `import os`, so importing `lyrics_api` raises `NameError` until the import is added.
2. `src/tensorflow-consumer/tensorflow_consumer/__main__.py` treats the message `body` as a dictionary and decodes it to a string before reading `body['strategy']`; the TensorFlow consumer callback fails on the first message until this is fixed.
3. `src/tensorflow-consumer/Dockerfile` starts `python -m python_consumer` instead of `python -m tensorflow_consumer`.
4. `src/lyrics-api/Dockerfile` needs wheels in `src/lyrics-api/external/` that are not in the repository, and the API binds to `localhost` inside the container.
5. `src/lyrics-api/docker-compose.yaml` refers to `fastapi-example:latest`, which the repository does not build.
6. `deploy/lyrics/docker-compose.yaml` mounts `~/phoneme:/local_data`, but the consumers use `~/recurrent_data`.
7. `deploy/lyrics/chart/svtpythontemplate` uses the removed `extensions/v1beta1` Deployment API and values that do not match the API (`sample:v0.1.0`, port `5000`).
8. `src/lyrics-api/start.sh` runs the missing module `first_step`.
9. `tests/test_python_consumer/test_grapheme2phoneme.py` imports the missing module `python_consumer.consumer`; `tests/test_tensorflow_consumer/test_recurrent.py` imports `tensorflow_consumer.rnn_train`, which is now at `tensorflow_consumer/generation/beatles/rnn_train.py`.
10. The legacy GPU instructions in the repository root `README.md` (`tensorflow-gpu==1.12`, CUDA 9.0, GTX 650) do not match the TensorFlow 2 code and `requirements.txt` in `src/tensorflow-consumer`.
