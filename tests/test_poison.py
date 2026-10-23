from src.data import loading_bank_data
from src.split import split_data
from src.poison import generate_poison

X, y = loading_bank_data()
X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)

for poison_type in ["P1", "P2", "P3", "P4"]:
    X_train_poisoned, y_train_poisoned, is_poisoned = generate_poison(
        X_train, y_train, poison_type=poison_type, poison_rate=0.10, random_seed=42
    )
    print(f"\n--- {poison_type} ---")
    print("Nb de lignes train avant :", len(y_train))
    print("Nb de lignes train apres :", len(y_train_poisoned))
    print("Nb de lignes marquees poisoned :", is_poisoned.sum())