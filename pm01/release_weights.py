import pickle


class Metadata:
    def __init__(self, *args, **kwargs):
        pass


class WeightUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.startswith(("trl.", "transformers.", "accelerate.")):
            return Metadata
        if module.startswith("torch") or module in ("collections", "builtins"):
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"Unexpected checkpoint class: {module}.{name}")
