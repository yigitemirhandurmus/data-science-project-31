"""
DS-31 — Titanic Survival Prediction (Logistic Regression)
Klasifier akışını uçtan uca uygulayacaksın: yükle → keşfet → temizle → encode
→ böl → pipeline kur → eğit → değerlendir → coef yorumla → threshold tune
→ cross-validate → tahmin yap.

Her fonksiyonun pass kısmını doldur. Testleri çalıştır, hepsi geçene kadar
iterate et: `python watch.py` veya `pytest tests/test_question.py -v`
"""

import pandas as pd
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# 1. Titanic veri setini yükle
def load_titanic_data():
    """
    seaborn.load_dataset('titanic') ile veri yükle.

    Returns:
        dict: {
            'df': pandas DataFrame (shape (891, 15)),
            'target_col': 'survived' (str)
        }
    """
    df = sns.load_dataset('titanic')
    return {
        'df': df,
        'target_col': 'survived',
    }


# 2. Veriyi keşfet
def explore_data(df):
    """
    Temel istatistikleri hesapla.

    Args:
        df: titanic DataFrame

    Returns:
        dict: {
            'shape': (891, 15) tuple,
            'missing': {col: count} dict (sadece missing > 0 olanlar),
            'class_distribution': {0: 549, 1: 342} dict,
            'survival_rate': float (~0.38)
        }

    İpucu: df.isnull().sum() → series, df['survived'].value_counts() → series
    """
    missing_series = df.isnull().sum()
    missing = {col: int(count) for col, count in missing_series.items() if count > 0}
    class_distribution = {
        int(k): int(v) for k, v in df['survived'].value_counts().items()
    }
    return {
        'shape': tuple(df.shape),
        'missing': missing,
        'class_distribution': class_distribution,
        'survival_rate': float(df['survived'].mean()),
    }


# 3. Missing değerleri doldur
def handle_missing(df):
    """
    Eksik değerleri uygun stratejilerle doldur:
    - age → median
    - embarked → mode (en sık görülen)
    - deck → 'Unknown' (çok missing olduğu için constant)

    Önemli: df.copy() ile çalış, orijinal DataFrame'i değiştirme!

    Args:
        df: orijinal DataFrame

    Returns:
        pandas DataFrame: missing değerleri doldurulmuş yeni df
    """
    df_clean = df.copy()
    df_clean['age'] = df_clean['age'].fillna(df_clean['age'].median())
    df_clean['embarked'] = df_clean['embarked'].fillna(df_clean['embarked'].mode()[0])
    if isinstance(df_clean['deck'].dtype, pd.CategoricalDtype):
        if 'Unknown' not in df_clean['deck'].cat.categories:
            df_clean['deck'] = df_clean['deck'].cat.add_categories('Unknown')
    df_clean['deck'] = df_clean['deck'].fillna('Unknown')
    return df_clean


# 4. Feature ve target ayır
def select_features(df):
    """
    Modelde kullanılacak feature'ları seç ve target'ı ayır.

    Feature'lar: ['pclass', 'sex', 'age', 'sibsp', 'parch', 'fare', 'embarked']
    Target: 'survived'

    Args:
        df: temizlenmiş DataFrame (handle_missing'den sonra)

    Returns:
        tuple: (X, y)
            X: DataFrame (n, 7) seçilen feature'lar
            y: Series (n,) survived
    """
    feature_cols = ['pclass', 'sex', 'age', 'sibsp', 'parch', 'fare', 'embarked']
    X = df[feature_cols].copy()
    y = df['survived'].copy()
    return X, y


# 5. Kategorik feature'ları encode et
def encode_categoricals(X):
    """
    İki dönüşüm:
    - sex: 'male' → 0, 'female' → 1 (manuel map)
    - embarked: one-hot encoding (drop_first=True ile multicollinearity'den kaçın)

    Args:
        X: DataFrame (sex ve embarked str içerir)

    Returns:
        pandas DataFrame: tüm sütunlar numeric

    İpucu: pd.get_dummies(X, columns=['embarked'], drop_first=True)
           ile embarked_Q ve embarked_S kolonları üretilir.
    """
    X_encoded = X.copy()
    X_encoded['sex'] = X_encoded['sex'].map({'male': 0, 'female': 1})
    X_encoded = pd.get_dummies(
        X_encoded, columns=['embarked'], drop_first=True, dtype=int
    )
    return X_encoded


# 6. Train-test split
def split_data(X, y):
    """
    train_test_split kullan:
    - test_size=0.2
    - random_state=42
    - stratify=y (sınıf oranı korunsun)

    Returns:
        tuple: (X_train, X_test, y_train, y_test)
    """
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


# 7. Pipeline kur (Scaler + Logistic Regression)
def build_pipeline():
    """
    sklearn.pipeline.Pipeline kullan:
    - Step 1: ('scaler', StandardScaler())
    - Step 2: ('lr', LogisticRegression(max_iter=1000, random_state=42))

    Returns:
        sklearn.pipeline.Pipeline: henüz fit edilmemiş pipeline
    """
    return Pipeline([
        ('scaler', StandardScaler()),
        ('lr', LogisticRegression(max_iter=1000, random_state=42)),
    ])


# 8. Pipeline'ı eğit
def train_model(pipeline, X_train, y_train):
    """
    pipeline.fit(X_train, y_train) ile eğit.

    Returns:
        sklearn.pipeline.Pipeline: fit edilmiş pipeline
    """
    pipeline.fit(X_train, y_train)
    return pipeline


# 9. Modeli değerlendir (default threshold = 0.5)
def evaluate_model(pipeline, X_test, y_test):
    """
    5 metrik hesapla.

    Returns:
        dict: {
            'accuracy': float,
            'precision': float,
            'recall': float,
            'f1': float,
            'confusion_matrix': numpy array shape (2, 2)
        }

    İpucu: sklearn.metrics → accuracy_score, precision_score, recall_score,
           f1_score, confusion_matrix
    """
    y_pred = pipeline.predict(X_test)
    return {
        'accuracy': float(accuracy_score(y_test, y_pred)),
        'precision': float(precision_score(y_test, y_pred)),
        'recall': float(recall_score(y_test, y_pred)),
        'f1': float(f1_score(y_test, y_pred)),
        'confusion_matrix': confusion_matrix(y_test, y_pred),
    }


# 10. Coefficient'ları çek ve sırala
def get_coefficients(pipeline, feature_names):
    """
    Pipeline'daki LR step'inden coefficient'ları çek, abs değere göre
    büyükten küçüğe sırala.

    Args:
        pipeline: fit edilmiş pipeline
        feature_names: list of str (X kolonları sırasıyla)

    Returns:
        list of tuples: [(feature_name, coef), ...]
            mutlak değere göre azalan sıralı (en etkili önce).

    İpucu: pipeline.named_steps['lr'].coef_[0] → 1D array
           sorted(..., key=lambda x: abs(x[1]), reverse=True)
    """
    coefs = pipeline.named_steps['lr'].coef_[0]
    paired = [(name, float(coef)) for name, coef in zip(feature_names, coefs)]
    return sorted(paired, key=lambda x: abs(x[1]), reverse=True)


# 11. Yeni yolcu için tahmin
def predict_passenger(pipeline, passenger_dict):
    """
    Encoded feature dict alır, tahmin + olasılık döner.

    Args:
        pipeline: fit edilmiş pipeline
        passenger_dict: dict, tüm encoded feature'ları içerir.
            Örnek: {'pclass': 3, 'sex': 0, 'age': 22.0, 'sibsp': 1,
                    'parch': 0, 'fare': 7.25, 'embarked_Q': 0, 'embarked_S': 1}

    Returns:
        dict: {
            'predicted': 0 veya 1,
            'probability': float (positive class olasılığı, 0-1 arası)
        }

    İpucu: pd.DataFrame([passenger_dict]) → 1 satırlık df.
           pipeline.predict(...)[0] → int.
           pipeline.predict_proba(...)[0, 1] → positive class olasılığı.
    """
    passenger_df = pd.DataFrame([passenger_dict])
    if hasattr(pipeline, 'feature_names_in_'):
        passenger_df = passenger_df[list(pipeline.feature_names_in_)]
    predicted = int(pipeline.predict(passenger_df)[0])
    probability = float(pipeline.predict_proba(passenger_df)[0, 1])
    return {
        'predicted': predicted,
        'probability': probability,
    }


# 12. Hedef recall için threshold bul
def find_threshold_for_recall(pipeline, X_test, y_test, target_recall=0.85):
    """
    precision_recall_curve kullanarak, recall ≥ target_recall'u sağlayan
    en yüksek precision'lı (yani en sıkı) threshold'u bul.

    Args:
        target_recall: float (default 0.85)

    Returns:
        dict: {
            'threshold': float,
            'recall_achieved': float (>= target_recall),
            'precision_at_threshold': float
        }

    İpucu: from sklearn.metrics import precision_recall_curve
           precisions, recalls, thresholds = precision_recall_curve(y_test, y_proba)
           Not: thresholds array, precisions/recalls'tan 1 kısa.
           Recall ≥ target olan indeksler içinden precision en yüksek olanı seç.
    """
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    precisions, recalls, thresholds = precision_recall_curve(y_test, y_proba)

    precisions = precisions[:-1]
    recalls = recalls[:-1]

    valid_indices = [i for i, r in enumerate(recalls) if r >= target_recall]
    best_idx = max(valid_indices, key=lambda i: (precisions[i], thresholds[i]))

    return {
        'threshold': float(thresholds[best_idx]),
        'recall_achieved': float(recalls[best_idx]),
        'precision_at_threshold': float(precisions[best_idx]),
    }


# 13. Belirli bir threshold ile değerlendir
def evaluate_at_threshold(pipeline, X_test, y_test, threshold):
    """
    Custom threshold ile predict yap (default 0.5 yerine).

    Args:
        threshold: float (örn 0.3 → daha "iyimser" model, recall yüksek)

    Returns:
        dict: {
            'accuracy': float,
            'precision': float,
            'recall': float,
            'f1': float
        }

    İpucu: y_proba = pipeline.predict_proba(X_test)[:, 1]
           y_pred = (y_proba >= threshold).astype(int)
    """
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= threshold).astype(int)
    return {
        'accuracy': float(accuracy_score(y_test, y_pred)),
        'precision': float(precision_score(y_test, y_pred, zero_division=0)),
        'recall': float(recall_score(y_test, y_pred, zero_division=0)),
        'f1': float(f1_score(y_test, y_pred, zero_division=0)),
    }


# 14. Cross-validation
def cross_validate_model(pipeline, X, y, cv=5):
    """
    5-fold cross-validation çalıştır (accuracy üzerinden).

    Args:
        cv: int (default 5)

    Returns:
        dict: {
            'mean_accuracy': float,
            'std_accuracy': float,
            'scores': list of float (her fold)
        }

    İpucu: from sklearn.model_selection import cross_val_score
           scores = cross_val_score(pipeline, X, y, cv=cv, scoring='accuracy')
    """
    scores = cross_val_score(pipeline, X, y, cv=cv, scoring='accuracy')
    return {
        'mean_accuracy': float(scores.mean()),
        'std_accuracy': float(scores.std()),
        'scores': [float(s) for s in scores],
    }


# 15. Tüm pipeline'ı uçtan uca çalıştır
def run_pipeline():
    """
    Yukarıdaki fonksiyonları kullanarak tam akışı yap:
    1. load_titanic_data
    2. handle_missing
    3. select_features
    4. encode_categoricals
    5. split_data
    6. build_pipeline + train_model
    7. evaluate_model
    8. get_coefficients (top 3 dön)
    9. predict_passenger (örnek bir yolcu)
    10. cross_validate_model

    Returns:
        dict: {
            'test_accuracy': float,
            'test_f1': float,
            'cv_mean_accuracy': float,
            'top_3_features': list of (name, coef),
            'sample_prediction': dict ({'predicted': ..., 'probability': ...})
        }
    """
    data = load_titanic_data()
    df = handle_missing(data['df'])
    X, y = select_features(df)
    X_encoded = encode_categoricals(X)
    X_train, X_test, y_train, y_test = split_data(X_encoded, y)

    pipeline = build_pipeline()
    pipeline = train_model(pipeline, X_train, y_train)

    metrics = evaluate_model(pipeline, X_test, y_test)
    coefs = get_coefficients(pipeline, list(X_encoded.columns))
    top_3_features = coefs[:3]

    sample_passenger = {
        'pclass': 3,
        'sex': 0,
        'age': 22.0,
        'sibsp': 1,
        'parch': 0,
        'fare': 7.25,
        'embarked_Q': 0,
        'embarked_S': 1,
    }
    sample_prediction = predict_passenger(pipeline, sample_passenger)

    cv_results = cross_validate_model(build_pipeline(), X_encoded, y)

    return {
        'test_accuracy': metrics['accuracy'],
        'test_f1': metrics['f1'],
        'cv_mean_accuracy': cv_results['mean_accuracy'],
        'top_3_features': top_3_features,
        'sample_prediction': sample_prediction,
    }


if __name__ == "__main__":
    result = run_pipeline()
    print("📊 Pipeline Sonuçları:")
    print(f"  Test Accuracy   : {result['test_accuracy']:.2%}")
    print(f"  Test F1         : {result['test_f1']:.3f}")
    print(f"  CV Mean Accuracy: {result['cv_mean_accuracy']:.2%}")
    print(f"  Top 3 Features  : {result['top_3_features']}")
    print(f"  Sample Pred     : {result['sample_prediction']}")
    