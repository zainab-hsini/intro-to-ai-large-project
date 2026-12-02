import sys
from collections import Counter
sys.path.insert(0, "src")
import numpy as np
from board import load_mnist_test
from digit_classifier.classifier import DigitClassifier

x, y = load_mnist_test()
print("repo images:", x.shape, x.dtype, "min", x.min(), "max", x.max(), "mean", round(float(x.mean()), 2))
print("labels:", y.shape, y.dtype, "first 10:", y[:10].tolist())

clf = DigitClassifier()
print("threshold in use:", clf.threshold)

n = 2000
preds = [clf.classify_digit(x[i]) for i in range(n)]
acc = np.mean([p[0] == int(y[i]) for i, p in enumerate(preds)])
print(f"accuracy on repo images (notebook: 98.6%): {acc:.4f}")
print("predicted:", sorted(Counter(p[0] for p in preds).items()))
print("true     :", sorted(Counter(int(v) for v in y[:n]).items()))

try:
    import tensorflow as tf
    (_, _), (xk, yk) = tf.keras.datasets.mnist.load_data()
    print("repo x_test identical to keras x_test:", np.array_equal(x, xk),
          "| labels identical:", np.array_equal(y, yk))
    pk = [clf.classify_digit(xk[i]) for i in range(n)]
    print("accuracy on keras images:", np.mean([p[0] == int(yk[i]) for i, p in enumerate(pk)]))
except Exception as e:
    print("could not compare with keras mnist:", e)