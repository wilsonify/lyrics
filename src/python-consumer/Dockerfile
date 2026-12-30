FROM python:3.9-slim-buster
ENV AMQP_HOST "localhost"
ENV AMQP_PORT "5672"
ENV NLTK_DATA /usr/local/share/nltk_data
WORKDIR /src/python-consumer
COPY pyproject.toml requirements.txt setup.py ./
COPY python_consumer ./python_consumer
RUN pip install --only-binary :all: -r requirements.txt
RUN python setup.py install
RUN python -m nltk.downloader cmudict
RUN useradd --create-home --shell /usr/sbin/nologin appuser
USER appuser
ENTRYPOINT ["python"]
CMD ["-m", "python_consumer"]