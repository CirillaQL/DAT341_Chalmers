import pandas as pd
import time
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

# 1. 数据准备
column_names = ['age', 'workclass', 'education', 'education-num', 'marital-status', 
                'occupation', 'relationship', 'race', 'sex', 'capital-gain', 
                'capital-loss', 'hours-per-week', 'native-country', 'target']

# 建议手动指定 names 并处理空格
train_df = pd.read_csv('adult_train.csv', names=column_names, skipinitialspace=True, header=None, skiprows=1)
test_df = pd.read_csv('adult_test.csv', names=column_names, skipinitialspace=True, header=None, skiprows=1)

target_column = 'target'
X_train, y_train = train_df.drop(columns=[target_column]), train_df[target_column]
X_test, y_test = test_df.drop(columns=[target_column]), test_df[target_column]

# 2. 预处理
categorical_cols = X_train.select_dtypes(include=['object']).columns.tolist()
preprocessor = ColumnTransformer(
    transformers=[('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)],
    remainder='passthrough'
)

# 3. 实验配置
depths = range(1, 21)
ensemble_sizes = [1, 10, 50, 100] # 不同的森林规模

plt.figure(figsize=(12, 8))

for n in ensemble_sizes:
    train_scores = []
    test_scores = []
    start_time = time.time()
    
    for d in depths:
        # 实验要求：对比单棵决策树和随机森林
        if n == 1:
            # 当 n=1 时，我们也可以直接用 DecisionTreeClassifier 来对比
            clf = DecisionTreeClassifier(max_depth=d, random_state=42)
        else:
            clf = RandomForestClassifier(n_estimators=n, max_depth=d, n_jobs=-1, random_state=42)
            
        model = Pipeline(steps=[('preprocessor', preprocessor), ('classifier', clf)])
        model.fit(X_train, y_train)
        
        train_scores.append(model.score(X_train, y_train))
        test_scores.append(model.score(X_test, y_test))
    
    end_time = time.time()
    print(f"Ensemble size {n} took {end_time - start_time:.2f} seconds.")
    
    # 绘图：每个 n 产生一组曲线
    plt.plot(depths, train_scores, label=f'Train (n={n})', linestyle='--')
    plt.plot(depths, test_scores, label=f'Test (n={n})', linewidth=2)

plt.xlabel('Max Depth')
plt.ylabel('Accuracy')
plt.title('Effect of Tree Depth and Ensemble Size on Overfitting')
plt.legend()
plt.grid(True)
plt.show()