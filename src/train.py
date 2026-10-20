"""Train and evaluate sklearn models (phases 2-3)."""
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from load import X, y

train_X, val_X, train_y, val_y = train_test_split(X, y, test_size=0.2, random_state=0, stratify=y)

kepler_model = DecisionTreeClassifier(random_state=1)
kepler_model.fit(train_X, train_y)
print(accuracy_score(val_y, kepler_model.predict(val_X)))