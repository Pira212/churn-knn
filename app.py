import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, f1_score


@st.cache_resource
def load_and_prepare_data():
    df = pd.read_excel('Churn_Modelling.xlsx')
    df_prep = df.drop(columns=['customer_id'])
    df_prep = pd.get_dummies(df_prep, columns=['country', 'gender'], drop_first=True)

    feature_cols = [c for c in df_prep.columns if c != 'churn']
    X = df_prep[feature_cols].astype(float).values
    y = df_prep['churn'].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    return X_train_s, X_test_s, y_train, y_test, scaler


@st.cache_resource
def train_knn(k):
    X_train_s, X_test_s, y_train, y_test, scaler = load_and_prepare_data()
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train_s, y_train)
    y_pred = model.predict(X_test_s)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    return model, scaler, acc, f1


st.title('Прогноз оттока клиентов банка (метод KNN)')

k = st.sidebar.slider('Количество соседей (K)', min_value=1, max_value=21, value=7, step=2)
model, scaler, acc, f1 = train_knn(k)

st.write(f'Точность модели KNN (K={k}) на тестовой выборке: **{acc:.4f}**, F1-мера: **{f1:.4f}**')
st.subheader('Введите данные клиента:')

col1, col2 = st.columns(2)
with col1:
    credit_score = st.number_input('Кредитный рейтинг (credit_score)', 350, 850, 650)
    country = st.selectbox('Страна (country)', ['France', 'Germany', 'Spain'])
    gender = st.selectbox('Пол (gender)', ['Female', 'Male'])
    age = st.slider('Возраст (age)', 18, 92, 39)
    tenure = st.slider('Срок обслуживания в банке, лет (tenure)', 0, 10, 5)

with col2:
    balance = st.number_input('Баланс счёта (balance)', 0.0, 260000.0, 76000.0, step=1000.0)
    products_number = st.slider('Количество продуктов банка (products_number)', 1, 4, 1)
    credit_card = st.selectbox('Есть кредитная карта (credit_card)', [1, 0], format_func=lambda x: 'Да' if x == 1 else 'Нет')
    active_member = st.selectbox('Активный клиент (active_member)', [1, 0], format_func=lambda x: 'Да' if x == 1 else 'Нет')
    estimated_salary = st.number_input('Примерная зарплата (estimated_salary)', 0.0, 200000.0, 100000.0, step=1000.0)

if st.button('Сделать прогноз'):
    row = np.array([[
        credit_score,
        age,
        tenure,
        balance,
        products_number,
        credit_card,
        active_member,
        estimated_salary,
        1.0 if country == 'Germany' else 0.0,
        1.0 if country == 'Spain' else 0.0,
        1.0 if gender == 'Male' else 0.0
    ]])
    row_scaled = scaler.transform(row)
    pred = model.predict(row_scaled)[0]
    proba = model.predict_proba(row_scaled)[0, 1]

    st.write('**Результат классификации:**')
    if pred == 1:
        st.error(f'Клиент скорее всего ПОКИНЕТ банк (класс 1). Вероятность ухода: {proba:.2%}')
    else:
        st.success(f'Клиент скорее всего ОСТАНЕТСЯ в банке (класс 0). Вероятность ухода: {proba:.2%}')
