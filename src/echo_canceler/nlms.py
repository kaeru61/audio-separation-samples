import numpy as np
from .base_filter import BaseFilter

class NLMS(BaseFilter):
    def __init__(self, numtaps: int, learning_rate: float, eps: float = 1e-8):
        super().__init__(numtaps, learning_rate)
        self.eps = eps
        self.w = np.zeros(numtaps)
        self.x_buf = np.zeros(numtaps)
        

    def predict_error(self, x: np.ndarray, d: np.ndarray) -> np.ndarray:
        if x.ndim != 1 or d.ndim != 1:
            raise ValueError("x and d must be 1D arrays")
        if len(x) != len(d):
            raise ValueError("x and d must have the same length")
        
        e = np.zeros(len(x))
        for i in range(len(x)):
            self.x_buf[1:] = self.x_buf[:-1]
            self.x_buf[0] = x[i]
            
            y = np.inner(self.w, self.x_buf)
            e[i] = d[i] - y
            self.w += self.learning_rate / (np.inner(self.x_buf, self.x_buf) + self.eps) * e[i] * self.x_buf

        return e
