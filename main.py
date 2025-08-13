from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

def main():
    iris = load_iris()
    X = iris.data
    y = iris.target

    # Veriyi eğitim ve test olarak bölüyoruz
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    # Modeli oluştur ve eğit
    model = DecisionTreeClassifier()
    model.fit(X_train, y_train)

    # Test verisi ile doğruluk hesapla
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Model doğruluk oranı: %{accuracy * 100:.2f}")

    # Kullanıcıdan veri al ve tahmin yap
    print("\nŞimdi kendi çiçeğinin özelliklerini girerek tahmin yapabilirsin.")
    try:
        sepal_length = float(input("Sepal uzunluğu (cm): "))
        sepal_width = float(input("Sepal genişliği (cm): "))
        petal_length = float(input("Petal uzunluğu (cm): "))
        petal_width = float(input("Petal genişliği (cm): "))
    except ValueError:
        print("Lütfen sayısal değer gir.")
        return

    user_data = [[sepal_length, sepal_width, petal_length, petal_width]]
    prediction = model.predict(user_data)
    iris_target_names = load_iris().target_names
    print(f"Tahmin edilen çiçek türü: {iris_target_names[prediction[0]]}")

if __name__ == "__main__":
    main() 