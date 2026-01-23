import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import cross_val_score
from sklearn.metrics import accuracy_score

data = pd.read_csv('CTG.csv', skiprows=1)
selected_cols = ['LB', 'AC', 'FM', 'UC', 'DL', 'DS', 'DP', 'ASTV', 'MSTV', 'ALTV',
                'MLTV', 'Width', 'Min', 'Max', 'Nmax', 'Nzeros', 'Mode', 'Mean',
                'Median', 'Variance', 'Tendency', 'NSP']
data = data[selected_cols].dropna()
data_shuffled = data.sample(frac=1.0, random_state=0)
X = data_shuffled.drop('NSP', axis=1)
def to_label(y):
    return [None, 'normal', 'suspect', 'pathologic'][(int(y))]
Y = data_shuffled['NSP'].apply(to_label)
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=0)
clf_dummy = DummyClassifier(strategy='most_frequent')
cross_val_score(clf_dummy, X_train, Y_train)
clf_dummy.fit(X_train, Y_train)
Yguess_dummy = clf_dummy.predict(X_test)
print("Dummy Accuracy:",accuracy_score(Y_test, Yguess_dummy))

print("-------------------------------------------")

clf_random_forest = RandomForestClassifier(n_estimators=100, random_state=0)
cross_val_score(clf_random_forest, X_train, Y_train)
clf_random_forest.fit(X_train, Y_train)
Yguess_rf = clf_random_forest.predict(X_test)
print("Random Forest Accuracy:",accuracy_score(Y_test, Yguess_rf))

print("-------------------------------------------")

clf_decision_tree = DecisionTreeClassifier(random_state=0)
cross_val_score(clf_decision_tree, X_train, Y_train)
clf_decision_tree.fit(X_train, Y_train)
Yguess_dt = clf_decision_tree.predict(X_test)
print("Decision Tree Accuracy:", accuracy_score(Y_test, Yguess_dt))

print("-------------------------------------------")
clf_mlp = MLPClassifier(hidden_layer_sizes=(100,), max_iter=300, random_state=0)
cross_val_score(clf_mlp, X_train, Y_train)
clf_mlp.fit(X_train, Y_train)
Yguess_mlp = clf_mlp.predict(X_test)
print("MLP Classifier Accuracy:", accuracy_score(Y_test, Yguess_mlp))