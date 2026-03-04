from sklearn.ensemble import RandomForestClassifier

def get_model(random_state=42):
    """
    Returns an instantiated scikit-learn model suitable for our problem.
    Random Forest is chosen because it handles non-linearities well,
    doesn't require feature scaling, and handles noise decently.
    """
    # Use class_weight='balanced_subsample' to handle class imbalance 
    # (incidents are rare compared to normal operation)
    model = RandomForestClassifier(
        n_estimators=100, 
        max_depth=10, 
        random_state=random_state,
        class_weight='balanced_subsample',
        n_jobs=-1 # Use all cores
    )
    return model
