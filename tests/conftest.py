from io import BytesIO


class UploadedFileStub:
    def __init__(self, name, content):
        self.name = name
        self._buffer = BytesIO(content)

    def read(self):
        return self._buffer.read()