from typing import Any


class PyTree:
    def __class_getitem__(cls, item):
        return Any
