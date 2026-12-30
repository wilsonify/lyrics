FROM tensorflow/tensorflow
ENV AMQP_HOST "localhost"
ENV AMQP_PORT "5672"
WORKDIR /src/tensorflow-consumer
COPY pyproject.toml requirements.txt setup.py ./
COPY tensorflow_consumer ./tensorflow_consumer
RUN pip install --only-binary :all: -r requirements.txt
RUN python setup.py install
RUN useradd --create-home --shell /usr/sbin/nologin appuser
USER appuser
ENTRYPOINT ["python"]
CMD ["-m", "python_consumer"]