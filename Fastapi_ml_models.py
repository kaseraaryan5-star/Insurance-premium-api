import pickle
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

import features

if __name__ == "__main__":
    df = pd.read_csv(Path(__file__).parent / 'insurance.csv')
    print(df.sample(5))

    print(df['occupation'].unique())

    df_feat = df.copy()

    # Same feature rules as the API (see features.py)
    df_feat['bmi'] = features.bmi(df_feat['weight'], df_feat['height'])
    df_feat['age_group'] = df_feat['age'].apply(features.age_group)
    df_feat['lifestyle_risk'] = [features.lifestyle_risk(s, b) for s, b in zip(df_feat['smoker'], df_feat['bmi'])]
    df_feat['city_tier'] = df_feat['city'].apply(features.city_tier)

    print(df_feat.drop(columns=['age','weight','height','smoker','city'])[['income_lpa','occupation','bmi','age_group','lifestyle_risk','city_tier','insurance_premium_category']].sample(5))

    # Select features and target 
    X = df_feat[['bmi','age_group','lifestyle_risk','city_tier','income_lpa','occupation']]
    y = df_feat['insurance_premium_category']

    print(X)
    print(y)

    # Define Categorical and Numerical features 
    categorical_features = ['age_group','lifestyle_risk','occupation','city_tier']
    numeric_features = ['bmi','income_lpa']

    # Create ColumnTransformer for OHE
    preprocessor = ColumnTransformer(
        transformers=[
            ('cat',OneHotEncoder(),categorical_features),
            ('num','passthrough',numeric_features)
        ]
    )

    # Create a pipeline with preprocessing and random forest classifier
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(random_state=42))
    ])

    # Split data and train model
    X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)
    pipeline.fit(X_train, y_train)

    # Predict and evaluate
    y_pred = pipeline.predict(X_test)
    print(accuracy_score(y_test, y_pred))
    scores = cross_val_score(pipeline, X, y, cv=5)
    print("CV accuracy:", scores.mean().round(2), "+/-", scores.std().round(2))

    print(X_test.sample(5))


    # Save the trained pipeline using pickle
    pickle_model_path = 'model.pkl'
    with open(pickle_model_path, 'wb') as f:
        pickle.dump(pipeline,f)
