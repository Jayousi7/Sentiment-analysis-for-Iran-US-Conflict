import pandas as pd
from sklearn.model_selection import train_test_split


def split_and_save_dataset(file_path='data/full_data.csv'):

    df = pd.read_csv(file_path)

    X = df.drop('Sentiment', axis=1)
    y = df['Sentiment']

    print(f"Original dataset size: {len(df)} samples")

    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y,
        test_size=0.10,
        stratify=y,
        random_state=42
    )

    val_fraction = 20 / 90

    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp,
        test_size=val_fraction,
        stratify=y_temp,
        random_state=42
    )

    train_df = pd.concat([X_train, y_train], axis=1)
    val_df = pd.concat([X_val, y_val], axis=1)
    test_df = pd.concat([X_test, y_test], axis=1)

    train_df.to_csv('train.csv', index=False, encoding='utf-8')
    val_df.to_csv('val.csv', index=False, encoding='utf-8')
    test_df.to_csv('test.csv', index=False, encoding='utf-8')

    print("\nSplitting complete. File exports successful.")
    print("-" * 45)
    print(f"Training set:   {len(train_df)} samples ({len(train_df) / len(df):.1%}) saved as 'train.csv'")
    print(f"Validation set: {len(val_df)} samples ({len(val_df) / len(df):.1%}) saved as 'val.csv'")
    print(f"Test set:       {len(test_df)} samples ({len(test_df) / len(df):.1%}) saved as 'test.csv'")


split_and_save_dataset()