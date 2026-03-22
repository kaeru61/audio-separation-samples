import numpy as np
from .base_filter import BaseFilter

class RLS(BaseFilter):
    def __init__(self, numtaps: int, forgetting_factor: float = 0.99, delta: float = 100):
        super().__init__(numtaps)
        self.w = np.zeros(numtaps)
        self.lambda_ = forgetting_factor
        self.x_buf = np.zeros(numtaps)
        self.P = np.eye(numtaps)/delta
        self.g = np.zeros(numtaps)
        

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
            self.g = 1 * self.P @ self.x_buf / (self.lambda_ + self.x_buf @ self.P @ self.x_buf)
            self.w += self.g * e[i]
            self.P = (self.P - np.outer(self.g, self.x_buf) @ self.P) / self.lambda_
            
        return e
