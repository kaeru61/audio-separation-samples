from abc import ABC, abstractmethod

import numpy as np

class BaseFilter:
    def __init__(self, numtaps: int = 256, learning_rate: float = 0.5):
        self.numtaps = numtaps
        self.learning_rate = learning_rate

    @abstractmethod
    def predict_error(self, x: np.ndarray, d: np.ndarray) -> np.ndarray:
        pass
