import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import chi2_contingency, ttest_ind
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

# Läs data
df = pd.read_csv("titanic.csv")

# ===== DATA CLEANING =====
df["Age"] = df["Age"].fillna(df["Age"].median())
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

df["FamilySize"] = df["SibSp"] + df["Parch"] + 1

df["Sex"] = df["Sex"].map({"male":0, "female":1})
df = pd.get_dummies(df, columns=["Embarked"], drop_first=True)

# ===== EDA =====
print(df.describe())

sns.countplot(x="Survived", data=df)
plt.show()

sns.barplot(x="Sex", y="Survived", data=df)
plt.show()

sns.barplot(x="Pclass", y="Survived", data=df)
plt.show()

sns.boxplot(x="Survived", y="Fare", data=df)
plt.show()

numeric_df = df.select_dtypes(include=["number"])

sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm")
plt.title("Korrelationsmatris")
plt.show()
# ===== HYPOTESTEST =====
cont = pd.crosstab(df["Sex"], df["Survived"])
chi2, p, _, _ = chi2_contingency(cont)
print("p-värde (kön vs överlevnad):", p)

# ===== REGRESSION =====
X = df[["Pclass", "Sex", "Age", "Fare"]]
y = df["Survived"]

X = df[["Pclass", "Sex", "Age", "Fare", "FamilySize"]]

X_train, X_test, y_train, y_test = train_test_split(X, y)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("R2:", r2_score(y_test, y_pred))

# ===== REGRESSIONSGRAF =====
plt.scatter(y_test, y_pred, alpha=0.5)
plt.xlabel("Verklig överlevnad")
plt.ylabel("Predikterad överlevnad")
plt.title("Regression: verkliga vs predikterade värden")
plt.show()

results_df = pd.DataFrame({
    "Verklig överlevnad": y_test,
    "Predikterad överlevnad": y_pred
})

sns.boxplot(x="Verklig överlevnad", y="Predikterad överlevnad", data=results_df)
plt.title("Predikterade värden per verklig överlevnad")
plt.show()