"""Train and evaluate sklearn models (phases 2-3)."""
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix, classification_report
from load import X, y

train_X, val_X, train_y, val_y = train_test_split(X, y, test_size=0.2, random_state=0, stratify=y)

kepler_model = DecisionTreeClassifier(random_state=1)
kepler_model.fit(train_X, train_y)


preds = kepler_model.predict(val_X)
print(accuracy_score(val_y, preds))
print(confusion_matrix(val_y, preds))
print(classification_report(val_y, preds))

for depth in range(2, 16):
    m = DecisionTreeClassifier(max_depth=depth, random_state=1)
    m.fit(train_X, train_y)
    print(depth, accuracy_score(train_y, m.predict(train_X)), accuracy_score(val_y, m.predict(val_X)))