![Logo of Lyrics](img/logo-lyric.png)

<p align="center">
    <em> generative song lyrics </em>
</p>

---

- **Source Code**: <https://github.com/wilsonify/lyrics>
- **Documentation site**: <https://wilsonify.github.io/lyrics>

---

`lyrics` is a project for using recurrent neural networks (RNN) to generate song lyrics.
It is inspired by [tensorflow-rnn-shakespeare](https://github.com/martin-gorner/tensorflow-rnn-shakespeare).

The repository contains:

- a FastAPI REST service (`src/lyrics-api`) with endpoints for grapheme-to-phoneme conversion, phoneme-to-grapheme conversion, sentence preprocessing and machine translation;
- a Python consumer (`src/python-consumer`) and a TensorFlow consumer (`src/tensorflow-consumer`) that work with RabbitMQ;
- RNN training and text generation scripts in `src/tensorflow-consumer/tensorflow_consumer/generation/beatles/`;
- saved checkpoints in `models/`.

## Documentation

The full documentation is in the repository on GitHub:

- [Documentation index](https://github.com/wilsonify/lyrics/blob/master/docs/README.md)
- [User guide](https://github.com/wilsonify/lyrics/blob/master/docs/user-guide.md) — install, run the API and consumers, generate lyrics.
- [Developer guide](https://github.com/wilsonify/lyrics/blob/master/docs/developer-guide.md) — set up, test, build this book, contribute.
- [Admin and operator guide](https://github.com/wilsonify/lyrics/blob/master/docs/admin-guide.md) — configure, deploy, maintain, and known issues.

## Install and run quickly

```bash
git clone https://github.com/wilsonify/lyrics.git
cd lyrics
python -m venv venv
source venv/bin/activate
./scripts/install.sh
python -m lyrics_api
```

Then open <http://localhost:8000/docs> for the API pages.
See the [User guide](https://github.com/wilsonify/lyrics/blob/master/docs/user-guide.md) for RabbitMQ, the consumers and the RNN scripts.

## License

This project is licensed under the terms of the MIT license.
