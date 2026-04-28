class Registry:

    def __init__(self, name):
        self.name = name
        self._dict = {}

    def register(self, name):

        def decorator(cls):
            self._dict[name] = cls
            return cls

        return decorator

    def build(self, name, **kwargs):
        return self._dict[name](**kwargs)