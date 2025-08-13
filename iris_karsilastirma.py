from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
def optimize_and_evaluate(model, param_grid, X_train, y_train, X_test, y_test, model_name):
    """Modeli optimize eder, en iyi parametreleri döndürür ve sonuçları yazdırır."""
    grid = GridSearchCV(model, param_grid, cv=5, scoring="accuracy")
    grid.fit(X_train, y_train)
    print(f"\n===== {model_name} Sonuçları =====")
    print("En iyi parametreler:", grid.best_params_)
    print(f"En iyi çapraz doğrulama skoru: %{grid.best_score_ * 100:.2f}")
    best_model = grid.best_estimator_
    best_model.fit(X_train, y_train)
    y_pred = best_model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Test seti doğruluk oranı: %{accuracy * 100:.2f}")
    print("\nClassification Report:\n")
    print(classification_report(y_test, y_pred, target_names=load_iris().target_names))
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=load_iris().target_names,
                yticklabels=load_iris().target_names)
    plt.xlabel("Tahmin Edilen")
    plt.ylabel("Gerçek")
    plt.title(f"Confusion Matrix - {model_name}")
    plt.show()
    return best_model, accuracy
def main():
    iris = load_iris()
    X = iris.data
    y = iris.target
    # Eğitim ve test seti
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    # Decision Tree parametre aralığı
    dt_params = {
        "criterion": ["gini", "entropy", "log_loss"],
        "max_depth": [None, 2, 3, 4, 5, 6],
        "min_samples_split": [2, 3, 4, 5]}
    # Random Forest parametre aralığı
    rf_params = {
        "n_estimators": [50, 100, 150],
        "criterion": ["gini", "entropy", "log_loss"],
        "max_depth": [None, 2, 3, 4, 5, 6],
        "min_samples_split": [2, 3, 4]}
    # Modelleri optimize et ve karşılaştır
    best_dt, acc_dt = optimize_and_evaluate(DecisionTreeClassifier(random_state=42), dt_params, X_train, y_train, X_test, y_test, "Decision Tree")
    best_rf, acc_rf = optimize_and_evaluate(RandomForestClassifier(random_state=42), rf_params, X_train, y_train, X_test, y_test, "Random Forest")
    print("\n===== Karşılaştırma =====")
    print(f"Decision Tree Doğruluk: %{acc_dt * 100:.2f}")
    print(f"Random Forest Doğruluk: %{acc_rf * 100:.2f}")
    # Kullanıcıdan veri alıp tahmin yapma (Random Forest daha iyi ise onu kullan)
    final_model = best_rf if acc_rf >= acc_dt else best_dt
    print(f"\nTahmin için en iyi model: {'Random Forest' if acc_rf >= acc_dt else 'Decision Tree'}")
    try:
        print("\nŞimdi kendi çiçeğinin özelliklerini girerek tahmin yapabilirsin.")
        sepal_length = float(input("Sepal uzunluğu (cm): "))
        sepal_width = float(input("Sepal genişliği (cm): "))
        petal_length = float(input("Petal uzunluğu (cm): "))
        petal_width = float(input("Petal genişliği (cm): "))
    except ValueError:
        print("Lütfen sayısal değer gir.")
        return
    user_data = [[sepal_length, sepal_width, petal_length, petal_width]]
    prediction = final_model.predict(user_data)
    print(f"Tahmin edilen çiçek türü: {iris.target_names[prediction[0]]}")
if __name__ == "__main__":
    main()
