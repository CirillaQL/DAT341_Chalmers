import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
import pandas as pd
from sklearn.feature_extraction import DictVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

plt.style.use('seaborn-v0_8')


depths = range(1, 31)
ensemble_sizes = [1, 10, 100]

plt.figure(figsize=(12, 8))

train_df = pd.read_csv('adult_train.csv')
test_df = pd.read_csv('adult_test.csv')

X_train_raw = train_df.drop('target', axis=1)
Y_train = train_df['target']

X_test_raw = test_df.drop('target', axis=1)
Y_test = test_df['target']

X_train_dicts = X_train_raw.to_dict('records')
X_test_dicts = X_test_raw.to_dict('records')

for n in ensemble_sizes:
    train_scores = []
    test_scores = []
    for d in depths:
      pipeline = make_pipeline(
        DictVectorizer(),
        RandomForestClassifier(max_depth=d,n_estimators=n)
      )
      pipeline.fit(X_train_dicts, Y_train)
      Y_train_pred = pipeline.predict(X_train_dicts)
      Y_test_pred = pipeline.predict(X_test_dicts)

      train_scores.append(accuracy_score(Y_train, pipeline.predict(X_train_dicts)))
      test_scores.append(accuracy_score(Y_test, pipeline.predict(X_test_dicts)))

    line, = plt.plot(depths, test_scores, label=f'Test (n={n})')
    plt.plot(depths, train_scores, '--', color=line.get_color(), alpha=0.3, label=f'Train (n={n})')
plt.title('Underfitting/Overfitting Curve: RF Ensemble Size vs. Depth')
plt.xlabel('Max Depth of Trees')
plt.ylabel('Accuracy')
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
plt.grid(True)
plt.tight_layout()
plt.show()
