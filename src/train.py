"""Train and evaluate sklearn models (phases 2-3)."""
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from load import X, y

# 80/20 split; stratify keeps class proportions equal, random_state makes it repeatable
train_X, val_X, train_y, val_y = train_test_split(X, y, test_size=0.2, random_state=0, stratify=y)

# baseline: single decision tree with no depth limit
kepler_model = DecisionTreeClassifier(random_state=1)
kepler_model.fit(train_X, train_y)


preds = kepler_model.predict(val_X)
print(accuracy_score(val_y, preds))
# rows = true class, columns = predicted class (alphabetical order)
print(confusion_matrix(val_y, preds))
# precision and recall per class
print(classification_report(val_y, preds))

# sweep max_depth: train accuracy keeps rising, validation peaks then falls (overfitting)
for depth in range(2, 16):
    m = DecisionTreeClassifier(max_depth=depth, random_state=1)
    m.fit(train_X, train_y)
    print(depth, accuracy_score(train_y, m.predict(train_X)), accuracy_score(val_y, m.predict(val_X)))

# random forest: 200 trees voting, usually beats a single tree
rf_model = RandomForestClassifier(n_estimators=200, random_state=1)
rf_model.fit(train_X, train_y)
rf_preds = rf_model.predict(val_X)
print(accuracy_score(val_y, rf_preds))
print(classification_report(val_y, rf_preds))

# 5-fold cross-validation on all data: more reliable than the single split above
print(cross_val_score(rf_model, X, y, cv=5).mean())