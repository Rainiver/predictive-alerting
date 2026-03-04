import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.metrics import precision_recall_curve, roc_curve, auc, classification_report, confusion_matrix
import seaborn as sns

from dataset import load_and_preprocess_data
from model import get_model

def evaluate_and_plot(y_true, y_probs, test_timestamps=None, save_dir='results'):
    os.makedirs(save_dir, exist_ok=True)
    
    # Calculate Precision-Recall Curve
    precision, recall, thresholds_pr = precision_recall_curve(y_true, y_probs)
    pr_auc = auc(recall, precision)
    
    # Calculate ROC Curve
    fpr, tpr, thresholds_roc = roc_curve(y_true, y_probs)
    roc_auc = auc(fpr, tpr)
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Plot PR Curve
    axes[0].plot(recall, precision, label=f'PR AUC = {pr_auc:.3f}', color='blue')
    axes[0].set_xlabel('Recall (Detection Rate)')
    axes[0].set_ylabel('Precision (True Alert Rate)')
    axes[0].set_title('Precision-Recall Curve')
    axes[0].legend(loc='lower left')
    axes[0].grid(True)
    
    # Plot ROC Curve
    axes[1].plot(fpr, tpr, label=f'ROC AUC = {roc_auc:.3f}', color='red')
    axes[1].plot([0, 1], [0, 1], linestyle='--', color='grey')
    axes[1].set_xlabel('False Positive Rate')
    axes[1].set_ylabel('True Positive Rate')
    axes[1].set_title('Receiver Operating Characteristic (ROC)')
    axes[1].legend(loc='lower right')
    axes[1].grid(True)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'evaluation_curves.png'))
    plt.close()
    print(f"Saved evaluation curves to {save_dir}/evaluation_curves.png")
    
    # Choose an operational threshold
    # For alerting, we usually want high Recall (don't miss actual incidents)
    # Let's say we target at least 80% recall, and then maximize precision.
    target_recall = 0.80
    
    # Find the threshold that gets closest to our target recall while maintaining good precision
    valid_idx = np.where(recall >= target_recall)[0]
    if len(valid_idx) > 0:
        # Get the index of the highest precision among those that meet the recall target
        best_idx = valid_idx[np.argmax(precision[valid_idx])]
        operational_threshold = thresholds_pr[best_idx] if best_idx < len(thresholds_pr) else 0.5
    else:
        best_idx = 0
        operational_threshold = 0.5
        
    print(f"\\n--- Operational Threshold Tuning ---")
    print(f"Chosen threshold for >{int(target_recall*100)}% recall: {operational_threshold:.3f}")
    
    # Apply chosen threshold
    y_pred = (y_probs >= operational_threshold).astype(int)
    
    print("\\nClassification Report at chosen threshold:")
    print(classification_report(y_true, y_pred))
    
    # Plot Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Normal', 'Incident'], 
                yticklabels=['Normal', 'Incident'])
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.title(f'Confusion Matrix (Threshold={operational_threshold:.2f})')
    plt.savefig(os.path.join(save_dir, 'confusion_matrix.png'))
    plt.close()
    print(f"Saved confusion matrix to {save_dir}/confusion_matrix.png")
    
    return operational_threshold

def main():
    print("1. Loading and preprocessing dataset...")
    X_train, X_test, y_train, y_test, test_timestamps = load_and_preprocess_data(
        filepath='data/synthetic_metrics.csv',
        window_size=30, # Look back 30 mins
        horizon=15      # Predict if incident occurs in the next 15 mins
    )
    
    print(f"\\n2. Training Model (Train shape: {X_train.shape})...")
    model = get_model()
    model.fit(X_train, y_train)
    print("Training complete.")
    
    print("\\n3. Evaluating Model...")
    # Get probabilities for the positive class (incident)
    y_probs = model.predict_proba(X_test)[:, 1]
    
    evaluate_and_plot(y_test, y_probs, test_timestamps)

if __name__ == '__main__':
    main()
