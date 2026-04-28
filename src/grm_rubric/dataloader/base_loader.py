from abc import ABC, abstractmethod


class BaseLoader(ABC):

    def __init__(self, args):
        self.args = args
    
    @abstractmethod
    def load_iter(self, *args, **kwargs):
        pass
