import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import xgboost as xgb
from sklearn.metrics import (
    mean_squared_error, mean_absolute_percentage_error,
    r2_score, mean_absolute_error, accuracy_score,
    classification_report, confusion_matrix
)
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

class ModelEvaluator:
    """Class for evaluating model performance."""
    
    def __init__(self, figsize=(10, 6)):
        """Initialize the evaluator."""
        self.figsize = figsize
    
    def evaluate_regression(self, y_true, y_pred, prefix=""):
        """
        Evaluate regression model performance.
        
        Parameters:
        -----------
        y_true : array-like
            Ground truth values
        y_pred : array-like
            Predicted values
        prefix : str, optional
            Prefix for metric names in output
            
        Returns:
        --------
        dict
            Dictionary of evaluation metrics
        """
        # Calculate metrics
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        mae = mean_absolute_error(y_true, y_pred)
        mape = mean_absolute_percentage_error(y_true, y_pred) * 100
        r2 = r2_score(y_true, y_pred)
        
        # Custom SMAPE calculation
        def smape(actual, predicted):
            numerator = np.abs(actual - predicted)
            denominator = (np.abs(actual) + np.abs(predicted)) / 2
            return np.mean(numerator / denominator) * 100
        
        smape_val = smape(y_true, y_pred)
        
        # Create metrics dictionary
        metrics = {
            f"{prefix}RMSE": rmse,
            f"{prefix}MAE": mae,
            f"{prefix}MAPE": mape,
            f"{prefix}SMAPE": smape_val,
            f"{prefix}R²": r2
        }
        
        # Print metrics
        print("Regression Evaluation Metrics:")
        print(f"  RMSE: {rmse:.4f}")
        print(f"  MAE: {mae:.4f}")
        print(f"  MAPE: {mape:.4f}%")
        print(f"  SMAPE: {smape_val:.4f}%")
        print(f"  R² Score: {r2:.4f}")
        
        return metrics
    
    def evaluate_classification(self, y_true, y_pred):
        """
        Evaluate classification model performance.
        
        Parameters:
        -----------
        y_true : array-like
            Ground truth values
        y_pred : array-like
            Predicted values
            
        Returns:
        --------
        dict
            Dictionary of evaluation metrics
        """
        # Calculate metrics
        accuracy = accuracy_score(y_true, y_pred)
        report = classification_report(y_true, y_pred, output_dict=True)
        
        # Print classification report
        print("Classification Evaluation Metrics:")
        print(f"  Accuracy: {accuracy:.4f}")
        print(classification_report(y_true, y_pred))
        
        # Create metrics dictionary
        metrics = {
            "Accuracy": accuracy,
            "Classification_Report": report
        }
        
        return metrics
    
    def plot_actual_vs_predicted(self, y_true, y_pred, title="Actual vs Predicted"):
        """
        Plot actual vs predicted values.
        
        Parameters:
        -----------
        y_true : array-like
            Ground truth values
        y_pred : array-like
            Predicted values
        title : str, optional
            Plot title
        """
        plt.figure(figsize=self.figsize)
        
        # Create scatter plot
        plt.scatter(y_true, y_pred, alpha=0.6, color='blue')
        
        # Add perfect prediction line
        min_val = min(y_true.min(), y_pred.min())
        max_val = max(y_true.max(), y_pred.max())
        plt.plot([min_val, max_val], [min_val, max_val], 'r--')
        
        # Add labels
        plt.xlabel("Actual Values")
        plt.ylabel("Predicted Values")
        plt.title(title)
        
        # Add stats as text
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        r2 = r2_score(y_true, y_pred)
        plt.annotate(f"RMSE: {rmse:.4f}\nR²: {r2:.4f}", 
                    xy=(0.05, 0.95), xycoords='axes fraction',
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.8))
        
        plt.grid(True, alpha=0.3)
        plt.show()
    
    def plot_residuals(self, y_true, y_pred, title="Residual Plot"):
        """
        Plot residuals analysis.
        
        Parameters:
        -----------
        y_true : array-like
            Ground truth values
        y_pred : array-like
            Predicted values
        title : str, optional
            Plot title
        """
        # Calculate residuals
        residuals = y_true - y_pred
        
        # Create figure with 2 subplots
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Plot 1: Residuals vs Predicted
        ax1.scatter(y_pred, residuals, alpha=0.6, color='blue')
        ax1.axhline(y=0, color='r', linestyle='--')
        ax1.set_xlabel("Predicted Values")
        ax1.set_ylabel("Residuals")
        ax1.set_title("Residuals vs Predicted Values")
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Residuals Distribution
        sns.histplot(residuals, kde=True, ax=ax2, color='blue')
        ax2.axvline(x=0, color='r', linestyle='--')
        ax2.set_xlabel("Residuals")
        ax2.set_ylabel("Frequency")
        ax2.set_title("Distribution of Residuals")
        
        plt.suptitle(title, fontsize=16)
        plt.tight_layout()
        plt.show()
    
    def plot_confusion_matrix(self, y_true, y_pred, title="Confusion Matrix", normalize=True):
        """
        Plot confusion matrix for classification results.
        
        Parameters:
        -----------
        y_true : array-like
            Ground truth values
        y_pred : array-like
            Predicted values
        title : str, optional
            Plot title
        normalize : bool, default=True
            Whether to normalize values
        """
        # Compute confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        
        # Normalize if required
        if normalize:
            cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            fmt = '.2f'
        else:
            fmt = 'd'
        
        # Plot
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt=fmt, cmap='Blues',
                   xticklabels=['Class 0', 'Class 1'],
                   yticklabels=['Class 0', 'Class 1'])
        plt.title(title)
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.show()

    def evaluate_model(self, model, X_val, y_val, model_name="Model"):
        """
        Evaluate model - automatically selects appropriate evaluation method
        """
        # Determine model type based on predictions
        preds = model.predict(X_val)
        
        # Check if model is classifier (predictions are 0/1 or probabilities)
        if hasattr(model, 'predict_proba'):
            return self.evaluate_classification_model(model, X_val, y_val, model_name)
        else:
            return self.evaluate_regression_model(model, X_val, y_val, model_name)
    
    def evaluate_regression_model(self, model, X_val, y_val, model_name="Regression Model", save_dir=None):
        """
        Evaluate regression model performance
        
        Parameters:
        -----------
        model : trained model
            Model to evaluate
        X_val : pandas.DataFrame
            Validation features
        y_val : array-like
            Validation target values
        model_name : str, optional
            Name of the model for display
        save_dir : str, optional
            Directory to save evaluation results. If None, results are not saved.
            
        Returns:
        --------
        dict
            Dictionary containing evaluation metrics
        """
        import os
        
        # Make predictions
        y_pred = model.predict(X_val)
        
        # Calculate metrics
        rmse = np.sqrt(mean_squared_error(y_val, y_pred))
        mae = mean_absolute_error(y_val, y_pred)
        r2 = r2_score(y_val, y_pred)
        
        # Print results
        print(f"\nEvaluation of {model_name}:")
        print(f"RMSE: {rmse:.4f}")
        print(f"MAE: {mae:.4f}")
        print(f"R²: {r2:.4f}")
        
        # Create metrics dictionary
        metrics = {
            'rmse': rmse,
            'mae': mae,
            'r2': r2,
            'predictions': y_pred
        }
        
        # Save results if directory is provided
        if save_dir is not None:
            os.makedirs(save_dir, exist_ok=True)
            
            # Sanitize model name for filename
            safe_model_name = model_name.replace(' ', '_').replace('/', '_')
            
            # Save metrics to CSV
            metrics_df = pd.DataFrame([{
                'model': model_name,
                'rmse': rmse,
                'mae': mae,
                'r2': r2
            }])
            metrics_path = os.path.join(save_dir, f"{safe_model_name}_metrics.csv")
            metrics_df.to_csv(metrics_path, index=False)
            print(f"  → Metrics saved to: {metrics_path}")
            
            # Save predictions to CSV
            predictions_df = pd.DataFrame({
                'y_true': y_val,
                'y_pred': y_pred,
                'residual': y_val - y_pred
            })
            predictions_path = os.path.join(save_dir, f"{safe_model_name}_predictions.csv")
            predictions_df.to_csv(predictions_path, index=False)
            print(f"  → Predictions saved to: {predictions_path}")
        
        # Plot predictions vs actual
        plt.figure(figsize=(10, 6))
        plt.scatter(y_val, y_pred, alpha=0.5)
        plt.plot([min(y_val), max(y_val)], [min(y_val), max(y_val)], 'r--')
        plt.xlabel('Actual')
        plt.ylabel('Predicted')
        plt.title(f'{model_name}: Predicted vs Actual')
        
        # Add metrics text box
        textstr = f'RMSE: {rmse:.4f}\nMAE: {mae:.4f}\nR²: {r2:.4f}'
        props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
        plt.gca().text(0.05, 0.95, textstr, transform=plt.gca().transAxes, fontsize=10,
                      verticalalignment='top', bbox=props)
        
        plt.tight_layout()
        
        # Save plot if directory is provided
        if save_dir is not None:
            plot_path = os.path.join(save_dir, f"{safe_model_name}_predictions_plot.png")
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            print(f"  → Plot saved to: {plot_path}")
            plt.close()
        else:
            plt.show()
        
        return metrics
    
    def evaluate_classification_model(self, model, X_val, y_val, model_name="Classification Model"):
        """
        Evaluate classification model performance
        
        Parameters:
        -----------
        model : trained model
            Model to evaluate
        X_val : pandas.DataFrame
            Validation features
        y_val : array-like
            Validation target values (binary)
        model_name : str, optional
            Name of the model for display
            
        Returns:
        --------
        dict
            Dictionary containing evaluation metrics
        """
        # Make predictions
        y_pred = model.predict(X_val)
        
        # For probabilities
        if hasattr(model, 'predict_proba'):
            y_prob = model.predict_proba(X_val)[:, 1]
        else:
            y_prob = y_pred
        
        # Calculate metrics
        accuracy = accuracy_score(y_val, y_pred)
        precision = precision_score(y_val, y_pred, zero_division=0)
        recall = recall_score(y_val, y_pred, zero_division=0)
        f1 = f1_score(y_val, y_pred, zero_division=0)
        
        # Calculate AUC only if we have probability predictions
        try:
            auc = roc_auc_score(y_val, y_prob)
        except (ValueError, TypeError):
            auc = None
        
        # Confusion matrix
        cm = confusion_matrix(y_val, y_pred)
        
        # Print results
        print(f"\nEvaluation of {model_name}:")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1 Score: {f1:.4f}")
        if auc is not None:
            print(f"AUC: {auc:.4f}")
        
        # Plot confusion matrix
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=['Negative', 'Positive'],
                   yticklabels=['Negative', 'Positive'])
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.title(f'{model_name}: Confusion Matrix')
        plt.tight_layout()
        
        # Return metrics
        metrics = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'confusion_matrix': cm,
            'predictions': y_pred
        }
        
        if auc is not None:
            metrics['auc'] = auc
        
        return 
    
        # Helper function to prepare data for XGBoost (removing non-numeric columns)
    def prepare_data_for_xgboost(self,X_train, X_val, y_train, y_val):
        # Keep only numeric columns
        numeric_cols = X_train.select_dtypes(include=['number']).columns
        X_train_numeric = X_train[numeric_cols]
        X_val_numeric = X_val[numeric_cols]
        
        print(f"DEBUG: Filtered to {len(numeric_cols)} numeric features, removed non-numeric columns")
        
        # Convert to DMatrix for XGBoost
        dtrain = xgb.DMatrix(X_train_numeric, label=y_train)
        dval = xgb.DMatrix(X_val_numeric, label=y_val)

        return dtrain, dval, X_train_numeric.shape[1]
    
    def calculate_metrics(self, y_true, y_pred):
        """
        Calculate evaluation metrics for the model based on whether 
        it's a regression or classification task.
        
        Parameters:
        -----------
        y_true : array-like
            Ground truth target values
        y_pred : array-like
            Predicted target values
        
        Returns:
        --------
        dict
            Dictionary of calculated metrics
        """
        # Determine if regression or classification based on model type
        is_regression = True
        if hasattr(self, 'model_type') and self.model_type == "classification":
            is_regression = False
        
        if is_regression:
            # Calculate regression metrics
            rmse = np.sqrt(mean_squared_error(y_true, y_pred))
            r2 = r2_score(y_true, y_pred)
            mae = mean_absolute_error(y_true, y_pred)
            
            # Calculate MAPE and SMAPE if no zeros in y_true
            if not np.any(y_true == 0):
                mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
                smape = np.mean(2 * np.abs(y_pred - y_true) / (np.abs(y_pred) + np.abs(y_true))) * 100
                return {
                    'rmse': rmse,
                    'r2': r2,
                    'mae': mae,
                    'mape': mape,
                    'smape': smape
                }
            else:
                return {
                    'rmse': rmse,
                    'r2': r2,
                    'mae': mae
                }
        else:
            # For classification, convert probabilities to binary predictions if needed
            if len(y_pred.shape) > 1 and y_pred.shape[1] > 1:
                # Multi-class predictions - get class with highest probability
                y_pred_class = np.argmax(y_pred, axis=1)
            elif len(y_pred.shape) > 1:
                # Binary classification with probability outputs
                y_pred_class = (y_pred > 0.5).astype(int)
            elif np.max(y_pred) <= 1 and np.min(y_pred) >= 0:
                # Probabilities for binary classification
                y_pred_class = (y_pred > 0.5).astype(int)
            else:
                # Already class predictions
                y_pred_class = y_pred
            
            # Import metrics as needed
            from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix
            
            # Calculate classification metrics
            accuracy = accuracy_score(y_true, y_pred_class)
            f1 = f1_score(y_true, y_pred_class, average='weighted')
            
            # Calculate AUC if appropriate (binary classification with probabilities)
            metrics = {
                'accuracy': accuracy,
                'f1': f1
            }
            
            try:
                if len(np.unique(y_true)) == 2:  # Binary classification
                    auc = roc_auc_score(y_true, y_pred)
                    metrics['auc'] = auc
            except (ValueError, TypeError):
                # If AUC can't be calculated, just skip it
                pass
                
            return metrics
