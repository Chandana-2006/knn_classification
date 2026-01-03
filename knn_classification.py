from sklearn.datasets import load_iris
from sklearn.neighbors import KNeighborsClassifier

X, y = load_iris(return_X_y=True)
m = KNeighborsClassifier(n_neighbors=3)
m.fit(X, y)
print(m.predict([X[0]]))
