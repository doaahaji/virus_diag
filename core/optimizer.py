class SGD:
    """Descente de gradient simple (mise à jour en place des paramètres)."""

    def __init__(self, lr=0.1):
        self.lr = lr

    def step(self, params, grads):
        for p, g in zip(params, grads):
            p -= self.lr * g
