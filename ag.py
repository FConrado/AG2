import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
import warnings
warnings.simplefilter("ignore", FutureWarning)

df = pd.read_csv('iris.csv')

df['species'] = df['species'].replace({'Iris-setosa':1,'Iris-versicolor':2,'Iris-virginica':3})

IN, OUT  = df.iloc[:,:-1], df.iloc[:,-1]

Xtr, Xte, ytr, yte = train_test_split(IN, OUT, test_size=0.2, shuffle=True)

treinamento = KNeighborsClassifier().fit(Xtr, ytr)

print("Acurácia:", accuracy_score(yte, treinamento.predict(Xte)), "%")

a = list(map(float, input("Comprimento das Sépalas, Largura das Sépalas, Comprimento das Pétalas, Largura das Pétalas: ").split()))
r = treinamento.predict([a])[0]
print(["Setosa","Versicolor","Virginica"][r-1])